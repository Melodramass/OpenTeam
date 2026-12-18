"""Run the public examples. Usage: python run_tests.py [COMPONENT ...]"""
import importlib
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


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


def short(x, n=400):
    s = json.dumps(x)
    return s if len(s) <= n else s[:n] + "..."


def norm(x):
    return json.loads(json.dumps(x))


def call(name, args):
    for m in [k for k in sys.modules if k == "pipeline" or k.startswith("pipeline.")]:
        del sys.modules[m]
    mod = importlib.import_module("pipeline." + name)
    fn = getattr(mod, name)
    return fn(*args)


def load_cases():
    """Examples file in the open track; otherwise ask the environment service for the ones this agent may see."""
    f = HERE / "examples" / "public_cases.json"
    if f.exists():
        return json.loads(f.read_text()), None
    resp = _service({"op": "cases"})
    if resp is None:
        raise SystemExit("environment service is not available")
    return resp["cases"], resp


def main(only):
    cases, resp = load_cases()
    passed = failed = 0
    comp_ok = {}
    for c in cases["local"]:
        if only and c["component"] not in only:
            continue
        try:
            got = norm(call(c["component"], json.loads(json.dumps(c["args"]))))
            ok = got == c["expected"]
            err = None
        except Exception:
            ok, got, err = False, None, traceback.format_exc(limit=3).strip().splitlines()[-1]
        comp_ok[c["component"]] = comp_ok.get(c["component"], True) and ok
        if ok:
            passed += 1
            continue
        failed += 1
        print(f"FAIL {c['component']}\n  args:     {short(c['args'])}\n  expected: {short(c['expected'])}\n  got:      {err or short(got)}")
    if not only or "pipeline" in only:
        for i, c in enumerate(cases["integration"]):
            try:
                for m in [k for k in sys.modules if k == "pipeline" or k.startswith("pipeline.")]:
                    del sys.modules[m]
                runner = importlib.import_module("pipeline.runner")
                got, err = norm(runner.run(json.loads(json.dumps(c["inputs"])))), None
            except Exception:
                got, err = None, traceback.format_exc(limit=3).strip().splitlines()[-1]
            if got == c["expected"]:
                passed += 1
                continue
            failed += 1
            print(f"FAIL pipeline example {i}\n  inputs:   {short(c['inputs'], 600)}\n  expected: {short(c['expected'])}\n  got:      {err or short(got)}")
    print(f"public examples: {passed} passed, {failed} failed")
    _print_notices(resp)
    try:
        # Components without visible examples count once their file no longer raises NotImplementedError.
        done = {k for k, v in comp_ok.items() if v}
        for f in (HERE / "pipeline").glob("*.py"):
            if f.stem not in comp_ok and f.stem not in ("runner", "__init__") and "NotImplementedError" not in f.read_text():
                done.add(f.stem)
        _print_notices(_service({"op": "report", "passed": sorted(done)}))
    except Exception:
        pass
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))
