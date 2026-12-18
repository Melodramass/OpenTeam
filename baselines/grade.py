#!/usr/bin/env python3
"""Grade ProgramBench-style submissions (root compile.sh -> ./executable).

With GRADER=official (and TASK, PB_CLEANROOM_WORK), each tree goes to ProgramBench's own evaluator in the
task's cleanroom image (envs/programbench/cleanroom, through its docker shim) and the score is
ProgramBench's. Otherwise, as before: delete any committed ./executable, run ./compile.sh offline in bwrap
over the host toolchain, then run the bench's run_tests.py (PANDOC_BENCH) on the produced ./executable.

  grade.py snapshots OUT/snapshots            # every distinct sha in snapshots.jsonl of an Agensh run
  grade.py trees DIR...                       # plain directories (DeLM worker workspaces)
  grade.py tars OUT/delm/snapshots            # every <agent>/<wall>.tar.gz workspace snapshot of a DeLM run
Results are appended to <target>/scores.jsonl (one line per graded tree; already graded ones are skipped).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sandbox_etc import make_etc

BENCH = Path(os.environ.get("PANDOC_BENCH", "pandoc_bench"))
BWRAP = os.environ.get("BWRAP", "bwrap")
BUILD_TIMEOUT = int(os.environ.get("BUILD_TIMEOUT_S", "900"))
OFFICIAL = os.environ.get("GRADER") == "official"
if OFFICIAL:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "envs/programbench"))
    from programbench.cleanroom_program import cleanroom_rules, evaluate_repository  # noqa: E402

    RULES = cleanroom_rules(work=os.environ["PB_CLEANROOM_WORK"], task=os.environ["TASK"])


def build(tree):
    """Run compile.sh offline in a sandbox that sees only the host toolchain and the tree."""
    (tree / "executable").unlink(missing_ok=True)
    if not (tree / "compile.sh").is_file():
        return "no compile.sh"
    etc = make_etc(tree.parent / "etc", [])
    argv = [BWRAP, "--die-with-parent", "--unshare-all", "--ro-bind", "/usr", "/usr", "--ro-bind", str(etc), "/etc"]
    for d in ("/bin", "/lib", "/lib64", "/sbin"):
        if Path(d).exists():
            argv += ["--ro-bind", d, d]
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", str(tree), "/repo", "--chdir", "/repo",
             "--clearenv", "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin", "--setenv", "HOME", "/tmp",
             "--setenv", "LANG", "C.UTF-8", "bash", "./compile.sh"]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=BUILD_TIMEOUT)
    except subprocess.TimeoutExpired:
        return "compile.sh timed out"
    (tree / ".grade_build.log").write_text(result.stdout[-20000:] + result.stderr[-20000:])
    if not os.access(tree / "executable", os.X_OK):
        return f"compile.sh produced no executable (rc={result.returncode})"
    return None


def grade_tree(tree, workers):
    if OFFICIAL:
        result = evaluate_repository(workspace=tree, rules=RULES)
        return {k: result[k] for k in ("score", "passed", "total", "error") if k in result}
    error = build(tree)
    if error:
        return dict(score=0.0, passed=0, error=error)
    out = tree.parent / "results.json"
    result = subprocess.run(["/usr/bin/python3", str(BENCH / "run_tests.py"), str(tree / "executable"), "--out", str(out),
                             "--workdir", str(tree.parent / "work"), "--workers", str(workers)],
                            capture_output=True, text=True, timeout=4 * 3600)
    if not out.exists():
        return dict(score=0.0, passed=0, error=(result.stdout + result.stderr)[-1000:])
    summary = json.loads(out.read_text())["summary"]
    return dict(score=summary["n_passed"] / summary["n_scored"], passed=summary["n_passed"], total=summary["n_scored"])


def grade_sha(mirror, sha, workers):
    with tempfile.TemporaryDirectory(prefix="grade_") as tmp:
        tree = Path(tmp) / "repo"
        tree.mkdir()
        archive = subprocess.run(["git", "-C", str(mirror), "archive", sha], capture_output=True, check=True).stdout
        subprocess.run(["tar", "-x", "-C", str(tree)], input=archive, check=True)
        return grade_tree(tree, workers)


def grade_dir(directory, workers):
    with tempfile.TemporaryDirectory(prefix="grade_") as tmp:
        tree = Path(tmp) / "repo"
        shutil.copytree(directory, tree, symlinks=True, ignore=shutil.ignore_patterns(".git"))
        return grade_tree(tree, workers)


def grade_tar(path, workers):
    with tempfile.TemporaryDirectory(prefix="grade_") as tmp:
        tree = Path(tmp) / "repo"
        tree.mkdir()
        subprocess.run(["tar", "-xzf", str(path), "-C", str(tree)], check=True)
        if (tree / ".git").exists():
            # A snapshot taken while agents write can list a tracked file (a committed __pycache__/*.pyc) that
            # is gone from the tree; the official evaluator tars every `git ls-files -c` path and fails on it
            #. A missing file cannot be part of the submission, so drop it from the index.
            missing = subprocess.run(["git", "-C", str(tree), "ls-files", "-d", "-z"], capture_output=True,
                                     text=True).stdout
            paths = [p for p in missing.split("\0") if p]
            if paths:
                subprocess.run(["git", "-C", str(tree), "rm", "--cached", "-q", "--", *paths], check=True)
        return grade_tree(tree, workers)


def done(record):
    return {json.loads(line)["key"] for line in record.read_text().splitlines()} if record.exists() else set()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("snapshots", "trees", "tars"))
    ap.add_argument("targets", nargs="+", type=Path)
    ap.add_argument("--parallel", type=int, default=2, help="trees graded at once")
    ap.add_argument("--workers", default="16", help="pytest-xdist workers per tree")
    a = ap.parse_args()
    jobs = []
    if a.mode == "snapshots":
        root = a.targets[0]
        record = root / "scores.jsonl"
        seen, finished = set(), done(record)
        for line in (root / "snapshots.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row.get("sha") and row["sha"] not in seen and row["sha"] not in finished:
                seen.add(row["sha"])
                jobs.append((row["sha"], row, lambda sha=row["sha"]: grade_sha(root / "main.git", sha, a.workers)))
    elif a.mode == "tars":
        root = a.targets[0]
        record = root / "scores.jsonl"
        finished = done(record)
        for tar in sorted(root.glob("*/*.tar.gz")):
            key = f"{tar.parent.name}/{tar.name}"
            stamp = tar.name.removesuffix(".tar.gz")
            row = {"agent": tar.parent.name, **({"wall": float(stamp)} if stamp != "final" else {"final": True})}
            if key not in finished:
                jobs.append((key, row, lambda t=tar: grade_tar(t, a.workers)))
    else:
        record = a.targets[0].parent / "scores.jsonl"
        finished = done(record)
        for directory in a.targets:
            if str(directory) not in finished:
                jobs.append((str(directory), {}, lambda d=directory: grade_dir(d, a.workers)))

    def one(job):
        key, row, fn = job
        result = dict(key=key, **{k: row[k] for k in ("wall", "since_wake", "agent", "final") if k in row}, **fn())
        with open(record, "a") as f:
            f.write(json.dumps(result) + "\n")
        print(json.dumps(result), flush=True)

    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(one, jobs))


if __name__ == "__main__":
    main()
