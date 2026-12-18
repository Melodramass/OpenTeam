"""Run the public examples. Usage: python run_tests.py [COMPONENT ...]"""
import importlib
import json
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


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


def main(only):
    cases = json.loads((HERE / "examples" / "public_cases.json").read_text())
    passed = failed = 0
    for c in cases["local"]:
        if only and c["component"] not in only:
            continue
        try:
            got = norm(call(c["component"], json.loads(json.dumps(c["args"]))))
            ok = got == c["expected"]
            err = None
        except Exception:
            ok, got, err = False, None, traceback.format_exc(limit=3).strip().splitlines()[-1]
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
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(set(sys.argv[1:])))
