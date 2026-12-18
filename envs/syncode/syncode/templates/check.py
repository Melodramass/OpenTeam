"""Score the current program on the development test set (progress feedback). Usage: python check.py

Separate from the final hidden tests. Each check that sees changed code uses one of the team's checks."""
import json
import sys
from pathlib import Path


def _service(req):
    """Send one request to the environment service; returns the decoded response or None if unavailable."""
    import os
    import socket
    from pathlib import Path
    path = os.environ.get("SYNCODE_PROBE_SOCK")
    cfg = Path(__file__).resolve().parent / ".probe_socket"
    if not path and cfg.exists():
        path = cfg.read_text().strip()
    if not path:
        return None
    req = dict(req, agent=os.environ.get("SYNCODE_AGENT", ""))
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(30)
    s.connect(path)
    s.sendall(json.dumps(req).encode() + b"\n")
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    return json.loads(buf)


def _print_notices(resp):
    for note in (resp or {}).get("notices", []):
        print("\n" + "=" * 70 + "\n" + note + "\n" + "=" * 70)


def main():
    here = Path(__file__).resolve().parent
    files = {p.name: p.read_text() for p in sorted((here / "pipeline").glob("*.py"))}
    resp = _service({"op": "check", "files": files})
    if resp is None:
        print("environment service is not available")
        return 2
    if not resp.get("ok"):
        print("error: " + resp.get("error", "unknown"))
        _print_notices(resp)
        return 1
    if resp.get("unchanged"):
        print("this code was already checked (not charged)")
    delta = resp.get("delta")
    print(f"development score: {resp['score']:.3f}" + ("" if delta is None else f"  (change {delta:+.3f})"))
    print(f"end-to-end pass rate: {resp['integration_score']:.3f}")
    for name, v in sorted(resp["component_scores"].items()):
        print(f"  {name:22s} {v:.3f}")
    print(f"(checks remaining for the team: {resp.get('remaining')})")
    _print_notices(resp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
