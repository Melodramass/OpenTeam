#!/usr/bin/env python3
"""Grade a run_cc_task.py run the way our own runs of the task are graded: origin/main at the chosen snapshots.

  grade_cc_task.py OUT [--all]               lean, kernel (GPU=<idle gpu>), diligence (extracts the report)
  grade_cc_task.py BATCH_DIR --bcp           every question run under BATCH_DIR, with the official judge
                                             (Qwen3-32B served at JUDGE_URL, official sampling)

Results are appended to OUT/grades.jsonl (one row per graded commit) and printed.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_cc_task import AB, AC, AK, task_spec  # noqa: E402

BWRAP = os.environ.get("SYNCODE_BWRAP", "bwrap")
# browsecomp_plus.regrade_official's settings: the official BrowseComp-Plus evaluation.
OFFICIAL = dict(SYNCODE_JUDGE_MODEL="Qwen/Qwen3-32B", SYNCODE_JUDGE_MAX_TOKENS="4096",
                SYNCODE_JUDGE_EXTRA_BODY=json.dumps({"temperature": 0.7, "top_p": 0.8, "top_k": 20,
                                                     "chat_template_kwargs": {"enable_thinking": False}}))


def export(origin, commit, dest):
    """origin's tree at `commit` into dest."""
    archive = subprocess.run(["git", "--git-dir", str(origin), "archive", commit], capture_output=True, check=True)
    subprocess.run(["tar", "-x", "-C", str(dest)], input=archive.stdout, check=True)


def last_json(text):
    """The JSON object a grader printed last (graders print one indented object)."""
    start = text.rfind("\n{")
    start = 0 if start < 0 and text.startswith("{") else start + 1
    return json.loads(text[start:])


def grade_tree(task, tree, out):
    spec = task_spec(task)
    if task == "lean":
        env = dict(os.environ, SYNCODE_BWRAP=BWRAP)
        r = subprocess.run([str(AC / ".venv/bin/python"), "-m", "leanproj.task", "grade", str(tree), str(spec["instance"])],
                           cwd=AC / "envs/lean", env=env, capture_output=True, text=True)
    elif task == "kernel":
        env = {k: v for k, v in os.environ.items() if k not in ("CC", "CXX")}
        env["KERNEL_LOCK_DIR"] = tempfile.mkdtemp(prefix="kernel_lock_")
        r = subprocess.run([str(AK / ".venv/bin/python"), "-m", "kernelopt.task", "grade", str(tree), str(spec["instance"]),
                            "--mode", "final", "--gpu", os.environ["GPU"]], cwd=AK, env=env, capture_output=True, text=True)
    elif task == "diligence":
        report = tree / "red-flags-report.md"
        text = report.read_text(errors="replace") if report.exists() else ""
        (out / "red-flags-report.md").write_text(text)
        return dict(report_chars=len(text), note="GPT-5.5 rubric grading runs separately")
    else:
        sys.exit(f"grade {task} with --bcp")
    if r.returncode != 0:
        return dict(error=r.stderr[-3000:])
    return last_json(r.stdout)


def grade_run(out, every):
    run = json.loads((out / "run.json").read_text())
    rows = [s for s in run["snapshots"] if s["main"] and (every or s["label"] == "final")]
    for snap in rows:
        with tempfile.TemporaryDirectory(prefix="ccgrade_") as tmp:
            export(out / "origin.git", snap["main"], Path(tmp))
            result = grade_tree(run["task"], Path(tmp), out)
        row = dict(snap, result=result)
        with open(out / "grades.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(dict(t=snap["t"], label=snap["label"], **{k: v for k, v in result.items() if not isinstance(v, (dict, list))})))


def grade_bcp(batch):
    sys.path.insert(0, str(AB / "envs/browsecomp"))
    os.environ.update(OFFICIAL, SYNCODE_JUDGE_BASE_URL=os.environ["JUDGE_URL"],
                      SYNCODE_JUDGE_API_KEY=os.environ.get("JUDGE_API_KEY", "glossogen-local"))
    from browsecomp_plus import task as bcp

    correct, total = 0, 0
    for out in sorted(p.parent for p in batch.glob("q*/run.json")):
        run = json.loads((out / "run.json").read_text())
        final = [s for s in run["snapshots"] if s["label"] == "final"][-1]
        with tempfile.TemporaryDirectory(prefix="ccgrade_") as tmp:
            export(out / "origin.git", final["main"], Path(tmp))
            result = bcp.evaluate(tmp, task_spec(run["task"])["instance"])
        (out / "grade_official.json").write_text(json.dumps(dict(final, result=result), indent=1))
        correct += bool(result.get("success"))
        total += 1
        print(f"{out.name} success={result.get('success')} wall={final['t']}s", flush=True)
    summary = dict(correct=correct, total=total)
    (batch / "official_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--all", action="store_true", help="every snapshot, not just the final one")
    ap.add_argument("--bcp", action="store_true")
    a = ap.parse_args()
    if a.bcp:
        grade_bcp(a.out.resolve())
    else:
        grade_run(a.out.resolve(), a.all)
