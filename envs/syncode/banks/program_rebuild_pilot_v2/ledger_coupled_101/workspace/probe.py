import json, os, socket, sys
request = {"agent": os.environ.get("SYNCODE_AGENT", "agent_1"), "request": json.loads(sys.argv[1])}
with socket.socket(socket.AF_UNIX) as s:
    s.connect(os.environ.get("SYNCODE_PROBE_SOCK") or open(".probe_socket").read().strip())
    s.sendall((json.dumps(request)+"\n").encode())
    print(s.makefile().readline().strip())
