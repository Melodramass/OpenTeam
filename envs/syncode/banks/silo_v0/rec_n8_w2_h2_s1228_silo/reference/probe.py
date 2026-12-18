"""Query the legacy implementation of a component.

Usage: python probe.py COMPONENT '<json list of arguments>'
Each call counts against the team's probe allowance.
"""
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
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    try:
        args = json.loads(sys.argv[2])
    except json.JSONDecodeError as e:
        print(f"arguments are not valid JSON: {e}")
        return 2
    resp = _service({"op": "probe", "component": sys.argv[1], "args": args})
    if resp is None:
        print("probe service is not available")
        return 2
    if resp.get("ok"):
        print(json.dumps(resp["result"]))
    else:
        print("error: " + resp.get("error", "unknown"))
    print(f"(probes remaining for the team: {resp.get('remaining')})")
    _print_notices(resp)
    return 0 if resp.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
