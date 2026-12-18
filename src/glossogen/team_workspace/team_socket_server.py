"""Unix-socket front end of a TeamLog: one socket per agent, so the author of a write is the socket.

Inside its sandbox each agent sees only its own socket at /run/team/team.sock. The `board`,
`know` and `team` commands send their argv there as one JSON line and print the reply.
"""

import json
import logging
import socketserver
import tempfile
import threading
from pathlib import Path

from glossogen.runtime.scenario_mcp_tool import calling_agent_id

from .team_log import TeamLog

logger = logging.getLogger(__name__)

SANDBOX_SOCKET = "/run/team/team.sock"
REQUEST_LIMIT = 200_000

CLIENT_SCRIPT = """#!/usr/bin/python3
import json, os, socket, sys
request = {"tool": os.path.basename(sys.argv[0]), "argv": sys.argv[1:]}
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.environ.get("TEAM_SOCK", "/run/team/team.sock"))
    s.sendall((json.dumps(request) + "\\n").encode())
    reply = json.loads(s.makefile().readline())
print(reply.get("output", ""))
sys.exit(reply.get("returncode", 2))
"""


def install_commands(bin_dir: Path, names: tuple[str, ...]) -> None:
    """Write the named team commands into `bin_dir`."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = bin_dir / name
        path.write_text(CLIENT_SCRIPT)
        path.chmod(0o755)


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


class TeamSocketServer:
    """Serves a TeamLog on one socket per seat under a short temporary directory."""

    def __init__(self, team_log: TeamLog) -> None:
        self.team_log = team_log
        self._tmp = tempfile.TemporaryDirectory(prefix="team_")
        self.root = Path(self._tmp.name)
        self.bin_dir = self.root / "bin"
        install_commands(bin_dir=self.bin_dir, names=team_log.commands())
        self.sockets: dict[str, Path] = {}
        self._servers: list[_UnixServer] = []
        self._threads: list[threading.Thread] = []
        for seat in team_log.seats:
            path = self.root / f"{seat}.sock"
            server = _UnixServer(str(path), self._handler_for(seat=seat))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.sockets[seat] = path
            self._servers.append(server)
            self._threads.append(thread)

    def _handler_for(self, seat: str) -> type[socketserver.StreamRequestHandler]:
        team_log = self.team_log

        class Handler(socketserver.StreamRequestHandler):
            def handle(self) -> None:
                # The record's time is its author's: per-agent virtual clocks read this context.
                calling_agent_id.set(seat)
                try:
                    request = json.loads(self.rfile.readline(REQUEST_LIMIT))
                    if not isinstance(request, dict):
                        raise ValueError("the request is not a JSON object")
                    tool = str(request.get("tool", ""))
                    argv = [str(a) for a in request.get("argv", [])]
                    result = team_log.handle(agent=seat, tool=tool, argv=argv)
                    reply = {"returncode": result.returncode, "output": result.output}
                except (ValueError, OSError) as exc:
                    logger.exception("team command from %s failed", seat)
                    reply = {"returncode": 2, "output": f"team command failed: {exc}"}
                self.wfile.write((json.dumps(reply) + "\n").encode())

        return Handler

    def close(self) -> None:
        for server in self._servers:
            server.shutdown()
            server.server_close()
        for thread in self._threads:
            thread.join(timeout=2)
        self._tmp.cleanup()
