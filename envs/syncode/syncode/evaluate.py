"""Hidden-test evaluator. Runs the candidate in a separate interpreter."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

PYTHON = "/usr/bin/python3"

DRIVER = r'''
import importlib, json, sys, traceback
ws = sys.argv[1]
sys.path.insert(0, ws)
cases = json.load(sys.stdin)
def fresh():
    for m in [k for k in sys.modules if k == "pipeline" or k.startswith("pipeline.")]:
        del sys.modules[m]
out = {"local": [], "integration": []}
for c in cases["local"]:
    try:
        fresh()
        fn = getattr(importlib.import_module("pipeline." + c["component"]), c["component"])
        out["local"].append({"ok": True, "value": json.loads(json.dumps(fn(*c["args"])))})
    except BaseException as e:
        out["local"].append({"ok": False, "error": type(e).__name__ + ": " + str(e)[:200]})
for c in cases["integration"]:
    try:
        fresh()
        r = importlib.import_module("pipeline.runner")
        out["integration"].append({"ok": True, "value": json.loads(json.dumps(r.run(c["inputs"])))})
    except BaseException as e:
        out["integration"].append({"ok": False, "error": type(e).__name__ + ": " + str(e)[:200]})
print(json.dumps(out))
'''


def _restore_rates(cases):
    # Hidden cases store RATES maps as JSON lists; tuples vs lists does not matter for unpacking.
    return cases


def evaluate(ws: Path, private: Path, timeout: int = 120, cases_path: Path | None = None) -> dict:
    """Grade workspace ``ws`` on the hidden suite (or on ``cases_path``, e.g. the development set)."""
    cases = json.loads(Path(cases_path or Path(private) / "hidden_cases.json").read_text())
    # The trusted runner is restored from the private reference before grading.
    ref_runner = (Path(private) / "reference" / "pipeline" / "runner.py").read_text()
    runner_modified = (Path(ws) / "pipeline" / "runner.py").read_text() != ref_runner
    (Path(ws) / "pipeline" / "runner.py").write_text(ref_runner)
    try:
        p = subprocess.run([PYTHON, "-I", "-c", DRIVER, str(ws)], input=json.dumps(cases), capture_output=True,
                           text=True, timeout=timeout, cwd=str(ws))
        res = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"success": False, "error": f"evaluation crashed: {e}", "local_score": 0.0, "integration_score": 0.0}
    per = {}
    for c, r in zip(cases["local"], res["local"]):
        ok = r["ok"] and r["value"] == c["expected"]
        per.setdefault(c["component"], []).append(ok)
    integ = [r["ok"] and r["value"] == c["expected"] for c, r in zip(cases["integration"], res["integration"])]
    comp_scores = {k: sum(v) / len(v) for k, v in per.items()}
    comp_pass = {k: all(v) for k, v in per.items()}
    return {
        "success": all(comp_pass.values()) and all(integ),
        "local_score": sum(comp_scores.values()) / len(comp_scores),
        "components_passed": sum(comp_pass.values()),
        "components_total": len(comp_pass),
        "integration_score": sum(integ) / len(integ) if integ else 1.0,
        "component_scores": comp_scores,
        "runner_modified": runner_modified,
    }
