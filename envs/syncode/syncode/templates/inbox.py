"""List the requirement updates you have received. Usage: python inbox.py"""
import json
import sys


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
    resp = _service({"op": "inbox"})
    if resp is None:
        print("environment service is not available")
        return 2
    ups = resp.get("updates", [])
    if not ups:
        print("no requirement updates received")
    names = set(sys.argv[1:])
    for u in ups:
        if names and "\n### " in u:  # keep the header and only the named contract sections
            head, *parts = u.split("\n### ")
            u = "\n### ".join([head] + [p for p in parts if p.split("\n", 1)[0].strip() in names])
        print("\n" + u)
    return 0


if __name__ == "__main__":
    sys.exit(main())
