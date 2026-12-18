"""Shared board and file-coordination tools for teams in one workspace.

Agents call `board` and `ws` from Bash. Both talk to the episode's probe socket, which routes
them here. The scenario reads `pending(agent)` after each command to append teammates' new
board entries and changes to files the agent claimed.

  board write TYPE "TEXT" [--detail "..."]   TYPE: OBSERVED FACT FAIL CLAIM PATCH_SUMMARY
  board read [N] | board grep KEY[,KEY|&KEY] | board unfold ID
  ws status | ws claim PATH | ws release PATH | ws put PATH --base HASH|new  (content on stdin)
"""
import hashlib
import json
import threading
from pathlib import Path

TYPES = ("OBSERVED", "FACT", "FAIL", "CLAIM", "PATCH_SUMMARY")
LIMITS = {"PATCH_SUMMARY": 300}


def short_hash(data):
    return hashlib.sha256(data).hexdigest()[:8]


class TeamState:
    def __init__(self, workspace, agents):
        self.workspace, self.agents = Path(workspace), list(agents)
        self.lock = threading.Lock()
        self.board = []  # dicts: id, agent, type, text, detail, t
        self.claims = {}  # path -> agent
        self.files = {}  # path -> (hash, last writer)
        self.notices = {a: [] for a in self.agents}
        self.cursor = dict.fromkeys(self.agents, 0)
        self.clock = lambda: 0.0
        self.log = []

    # ---------------------------------------------------------------- board
    def post(self, agent, kind, text, detail="", origin="agent"):
        with self.lock:
            entry = dict(id=f"B{len(self.board) + 1}", agent=agent, type=kind, text=text, detail=detail,
                         t=round(self.clock(), 1), origin=origin)
            self.board.append(entry)
            self.log.append(dict(op="board_write", **entry))
            return entry

    def _line(self, e):
        more = " (+detail)" if e["detail"] else ""
        return f"[{e['id']} {e['agent']} t={e['t']:g}] {e['type']}: {e['text']}{more}"

    def board_op(self, agent, args):
        op = args.get("op")
        if op == "write":
            kind, text = str(args.get("type", "")).upper(), str(args.get("text", "")).strip()
            if kind not in TYPES:
                return 2, f"board: TYPE must be one of {' '.join(TYPES)}"
            limit = LIMITS.get(kind, 100)
            if not text or len(text) > limit:
                return 2, f"board: TEXT must be 1-{limit} characters (got {len(text)}); put the long version in --detail"
            e = self.post(agent, kind, text, str(args.get("detail", "")))
            return 0, f"posted {e['id']}"
        with self.lock:
            entries = list(self.board)
        if op == "read":
            n = int(args.get("n") or 30)
            return 0, "\n".join(self._line(e) for e in entries[-n:]) or "(board is empty)"
        if op == "grep":
            alts = [[w.strip().lower() for w in alt.split("&") if w.strip()] for alt in str(args.get("key", "")).split(",")]
            hits = [e for e in entries if any(all(w in (e["type"] + " " + e["text"] + " " + e["detail"]).lower() for w in alt)
                                              for alt in alts if alt)]
            return 0, "\n".join(self._line(e) for e in hits) or "(no matching entries)"
        if op == "unfold":
            e = next((e for e in entries if e["id"] == args.get("id")), None)
            if e is None:
                return 2, "board: no such entry"
            return 0, self._line(e) + ("\n" + e["detail"] if e["detail"] else "")
        return 2, "board: use write, read, grep or unfold"

    # ---------------------------------------------------------------- files
    def scan(self, agent):
        """Attribute workspace file changes to the agent whose command just ran."""
        current = {}
        for p in sorted(self.workspace.rglob("*")):
            rel = p.relative_to(self.workspace).as_posix()
            if p.is_file() and not any(part.startswith(".") or part == "__pycache__" for part in p.relative_to(self.workspace).parts):
                current[rel] = short_hash(p.read_bytes())
        with self.lock:
            for path, h in current.items():
                old = self.files.get(path)
                if old is None or old[0] != h:
                    self.files[path] = (h, agent)
                    owner = self.claims.get(path)
                    if old is not None and owner and owner != agent:
                        self.notices[owner].append(f"{agent} changed {path}, which you claimed (now {h})")
            for path in [p for p in self.files if p not in current]:
                del self.files[path]

    def ws_op(self, agent, args):
        op, path = args.get("op"), str(args.get("path", "")).strip().lstrip("./")
        if op == "status":
            with self.lock:
                rows = [f"{p}  {h}  last={w}  claimed={self.claims.get(p, '-')}" for p, (h, w) in sorted(self.files.items())]
                extra = [f"{p}  (not created)  claimed={a}" for p, a in sorted(self.claims.items()) if p not in self.files]
            return 0, "\n".join(rows + extra) or "(no files)"
        if not path or ".." in path.split("/"):
            return 2, "ws: give a path inside the workspace"
        if op == "claim":
            with self.lock:
                owner = self.claims.get(path)
                if owner and owner != agent:
                    return 1, f"ws: {path} is claimed by {owner}; message them before editing it"
                self.claims[path] = agent
                self.log.append(dict(op="claim", agent=agent, path=path, t=round(self.clock(), 1)))
            return 0, f"claimed {path}"
        if op == "release":
            with self.lock:
                if self.claims.get(path) == agent:
                    del self.claims[path]
            return 0, f"released {path}"
        if op == "put":
            target = self.workspace / path
            root = self.workspace.resolve()
            if root not in target.resolve().parents:  # a symlink must not lead the host write outside
                return 2, "ws: path must stay inside the workspace"
            data = str(args.get("content", "")).encode()
            with self.lock:
                now = short_hash(target.read_bytes()) if target.is_file() else "new"
                base = str(args.get("base", ""))
                if base != now:
                    writer = self.files.get(path, (None, "?"))[1]
                    return 1, f"ws: {path} changed since {base} (now {now}, last written by {writer}); merge and retry"
                existed = target.is_file()
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                if not existed and data.startswith(b"#!"):
                    target.chmod(0o755)
                h = short_hash(data)
                self.files[path] = (h, agent)
                self.log.append(dict(op="put", agent=agent, path=path, t=round(self.clock(), 1)))
            return 0, f"wrote {path} ({h})"
        return 2, "ws: use status, claim, release or put"

    def handle(self, payload):
        agent, kind, args = payload.get("agent", "?"), payload.get("kind"), payload.get("args") or {}
        code, text = self.board_op(agent, args) if kind == "board" else self.ws_op(agent, args)
        return {"ok": True, "returncode": code, "output": text}

    def pending(self, agent):
        """Teammates' board entries and claim notices the agent has not been shown yet."""
        with self.lock:
            new = [self._line(e) for e in self.board[self.cursor[agent]:] if e["agent"] != agent]
            self.cursor[agent] = len(self.board)
            notes, self.notices[agent] = self.notices[agent], []
        return new, notes


CLIENT = '''#!/usr/bin/python3
import json, os, socket, sys
def call(kind, args):
    req = {"agent": os.environ.get("SYNCODE_AGENT", "agent_1"), "kind": kind, "args": args}
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(os.environ["SYNCODE_PROBE_SOCK"])
        s.sendall((json.dumps(req) + "\\n").encode())
        resp = json.loads(s.makefile().readline())
    print(resp.get("output", resp.get("error", "")))
    sys.exit(resp.get("returncode", 2))
a = sys.argv[1:]
KIND = os.path.basename(sys.argv[0])
if KIND == "board":
    if not a: call("board", {})
    if a[0] == "write":
        detail = ""
        if "--detail" in a:
            i = a.index("--detail"); detail = " ".join(a[i + 1:]); a = a[:i]
        call("board", {"op": "write", "type": a[1] if len(a) > 1 else "", "text": " ".join(a[2:]), "detail": detail})
    if a[0] == "read": call("board", {"op": "read", "n": a[1] if len(a) > 1 else 30})
    if a[0] == "grep": call("board", {"op": "grep", "key": " ".join(a[1:])})
    if a[0] == "unfold": call("board", {"op": "unfold", "id": a[1] if len(a) > 1 else ""})
    call("board", {"op": a[0]})
else:
    if not a: call("ws", {})
    if a[0] == "put":
        base = a[a.index("--base") + 1] if "--base" in a and a.index("--base") + 1 < len(a) else ""
        call("ws", {"op": "put", "path": a[1] if len(a) > 1 else "", "base": base, "content": sys.stdin.read()})
    call("ws", {"op": a[0], "path": a[1] if len(a) > 1 else ""})
'''


def install(bin_dir):
    """Write the `board` and `ws` commands into bin_dir (mounted on PATH inside the sandbox)."""
    bin_dir = Path(bin_dir)
    bin_dir.mkdir(parents=True, exist_ok=True)
    for name in ("board", "ws"):
        (bin_dir / name).write_text(CLIENT)
        (bin_dir / name).chmod(0o755)
