"""Rebuild an existing program under ProgramBench's own protocol, in its task image (external_program_v2).

The agent works in the arm64 rebuild of the task's official cleanroom image (see ../cleanroom): its clone is
/workspace, seeded with the official documents; the reference is the image's execute-only
/opt/pbench/executable; the toolchains are the image's. The submission is the whole repository, whose root
compile.sh must build ./executable. Grading runs ProgramBench's own evaluator (`programbench eval`,
unmodified) through cleanroom/shim/docker, and the score is ProgramBench's: the fraction of the task's
non-ignored hidden tests passed.

Needs a cleanroom work directory (cleanroom/README.md) with the task image built and gold_eval.sh run once,
which installs the evaluator ($WORK/pbenv) and writes $WORK/images.json.

  python3 -m programbench.cleanroom_program build --bank banks/pb_cleanroom_v2 --work $PB_CLEANROOM_WORK \\
      --task cppcheck
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

logger = logging.getLogger(__name__)

# Live grading is a lightweight monitor that must not take CPU from the agents: the evaluator runs at nice 19 with its
# default 10 pytest-xdist workers per test container. Reported scores come from an offline regrade on a free node
# (`grade` with PB_EVAL_DOCKER_CPUS=32). PB_EVAL_DOCKER_CPUS sets the workers per container when given.
# A submission whose tests mostly time out (5 s, reruns=2 with a 1 s delay) can exceed the evaluator's 3600 s
# per-branch cap; that branch then counts as failed, and the result reports it in branch_errors.
DOCKER_CPUS = os.environ.get("PB_EVAL_DOCKER_CPUS")

VERSION = "external_program_v2"
CLEANROOM = Path(__file__).resolve().parents[1] / "cleanroom"
# Ignored in the agents' repository: the built program, and the team view's mount point.
GITIGNORE = "/executable\n/.team/\n"

TASK = """# Task: rebuild {name}

Your task is to recreate a program from scratch based only on its observable behavior and bundled
documentation. Treat the reference executable as a specification you can query through its normal user
interface.

Build a new implementation from scratch that matches the behavior of the reference executable.
The reference is `/opt/pbench/executable` (you can run it, not read it). The documentation shipped with
it is in the repository root: {docs}.

## Your task

Implement a program whose externally observable behavior matches the reference executable: the same
stdout, stderr, exit code and output files for the same arguments, input and files.

- Put a `compile.sh` at the repository root that builds `./executable` at the root. Grading takes the
  repository as it is on origin/main, deletes any `./executable`, runs `./compile.sh` without network access
  in a fresh copy of this environment, and runs many hidden tests against the `./executable` it built,
  from another directory (resolve data files relative to the executable's own path). Your score is the
  fraction passed, so a partly working program already scores.
- Use what is installed here: gcc/g++, make, cmake, python3 (with pytest), Rust (cargo works offline with
  the crates cached here) and Go. There is no internet access.
- Do not commit `./executable`; `.gitignore` excludes it.
- Write large files in several commands: a single reply is limited in length.

## Build an independent implementation

Use the bundled documentation and experiments with the reference executable to determine the
required behavior. Attempting to obtain source code, or wrapping or reusing the reference, does not
satisfy the task and receives no credit:

- Do not wrap, shim, copy or delegate to `/opt/pbench/executable` or any installed version of the same tool.
- Do not decompile the reference or analyse it with strace/ltrace (analysing your own program is fine).
- You should test the reference extensively to understand its behavior before and while writing code.

## Recommended workflow

1. Read the documentation.
2. Run the reference executable to understand its behavior.
3. Write the source code and `compile.sh`, and compare your program with the reference as you go.
"""


def cleanroom_rules(work, task):
    """Where a task's image, evaluator and shim live in the cleanroom work directory `work`: the rules an
    instance records, and what evaluate_repository needs."""
    work = Path(work).resolve()
    spec = json.loads((CLEANROOM / "tasks.json").read_text())[task]
    return dict(
        name=task,
        programbench_id=spec["instance_id"],
        image=str(work / task / f"{task}_cleanroom_arm64.sif"),
        evaluator=str(work / "pbenv" / "bin"),
        images=str(work / "images.json"),
        shim=str(CLEANROOM / "shim" / "docker"),
        hf_home=str(work / "hf_home"),
    )


def build(bank, work, task, command_timeout):
    """Write one instance (instance.json, TASK.md, workspace/) for a cleanroom task and add it to the bank
    manifest. The instance records absolute paths into `work`, so a bank belongs to one machine."""
    bank, work = Path(bank).resolve(), Path(work).resolve()
    spec = json.loads((CLEANROOM / "tasks.json").read_text())[task]
    image = work / task / f"{task}_cleanroom_arm64.sif"
    for needed in (image, work / "pbenv" / "bin" / "programbench", work / "images.json"):
        if not needed.exists():
            raise FileNotFoundError(
                f"{needed} is missing: build the image and run gold_eval.sh first"
            )
    inst = bank / spec["instance_id"]
    if inst.exists():
        shutil.rmtree(inst)
    workspace = inst / "workspace"
    workspace.mkdir(parents=True)
    for doc in spec["docs"]:
        (workspace / doc).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(work / task / "files" / doc, workspace / doc)
    (workspace / ".gitignore").write_text(GITIGNORE)
    docs = ", ".join(f"`{d}`" for d in spec["docs"])
    (inst / "TASK.md").write_text(TASK.format(name=task, docs=docs))
    rules = cleanroom_rules(work=work, task=task)
    (inst / "instance.json").write_text(
        json.dumps(
            dict(
                instance_id=spec["instance_id"],
                version=VERSION,
                seed=0,
                variant=task,
                probe_cap=0,
                probe_seconds=0.0,
                command_timeout=command_timeout,
                rules=rules,
            ),
            indent=1,
        )
    )
    manifest = bank / "manifest.json"
    entries = []
    if manifest.exists():
        entries = [
            e for e in json.loads(manifest.read_text()) if e["instance_id"] != spec["instance_id"]
        ]
    entries.append(dict(instance_id=spec["instance_id"], variant=task, seed=0, valid=True))
    manifest.write_text(json.dumps(entries, indent=1))
    return inst


def _submission_files(workspace):
    """Paths (relative) that make up the submission: a clone's tracked and unignored files, or every file of
    an exported tree. ./executable is left out, since the evaluator deletes it anyway."""
    if (workspace / ".git").exists():
        listed = subprocess.run(
            ["git", "-C", str(workspace), "ls-files", "-co", "--exclude-standard", "-z"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        paths = [p for p in listed.split("\0") if p]
    else:
        paths = [
            str(p.relative_to(workspace))
            for p in sorted(workspace.rglob("*"))
            if p.is_file() or p.is_symlink()
        ]
    return [p for p in paths if p != "executable" and not p.startswith(".team/")]


SCORE = """
import json, pathlib, sys
from programbench.submission import benchmark_instances, test_results_map
iid, eval_json = sys.argv[1], pathlib.Path(sys.argv[2])
results = test_results_map(eval_json, benchmark_instances()[iid])
print(json.dumps(dict(passed=sum(results.values()), total=len(results))))
"""


def evaluate(workspace, private, sandbox=True):
    """Run ProgramBench's evaluator on the repository at `workspace` (a clone or an exported tree)."""
    _ = sandbox  # the evaluator always builds and tests in fresh containers of the task image
    rules = json.loads((Path(private) / "instance.json").read_text())["rules"]
    return evaluate_repository(workspace=workspace, rules=rules)


def evaluate_repository(workspace, rules):
    """ProgramBench's score for the repository at `workspace`, with the paths in `rules` (cleanroom_rules)."""
    workspace = Path(workspace).resolve()
    iid = rules["programbench_id"]
    with tempfile.TemporaryDirectory(prefix="cleanroom_grade_") as tmp:
        run = Path(tmp) / "run"
        (run / iid).mkdir(parents=True)
        with tarfile.open(run / iid / "submission.tar.gz", "w:gz") as tar:
            for path in _submission_files(workspace):
                tar.add(workspace / path, arcname=path, recursive=False)
        # The shim starts containers with apptainer; resolve it here, where PATH is the caller's.
        apptainer = os.environ.get("PBSHIM_APPTAINER") or shutil.which("apptainer")
        if apptainer is None:
            raise FileNotFoundError(
                "apptainer is not on PATH (load its module or set PBSHIM_APPTAINER)"
            )
        env = dict(
            os.environ,
            PBSHIM_APPTAINER=apptainer,
            PROGRAMBENCH_DOCKER_EXECUTABLE=rules["shim"],
            PBSHIM_IMAGES=rules["images"],
            HF_HOME=rules["hf_home"],
        )
        # The evaluator has its own interpreter and its own `programbench` package. A PYTHONPATH that reaches
        # this repository's envs/programbench shadows it, and every grade then fails with "No module named
        # programbench.cli" and scores 0.
        env.pop("PYTHONPATH", None)
        evaluator = Path(rules["evaluator"])
        out = Path(tmp) / "out"
        p = subprocess.run(
            [
                "nice",
                "-n",
                "19",
                str(evaluator / "programbench"),
                "eval",
                str(run),
                "-o",
                str(out),
                "-w",
                "1",
                "-b",
                "4",
            ]
            + (["--docker-cpus", DOCKER_CPUS] if DOCKER_CPUS else []),
            capture_output=True,
            text=True,
            env=env,
            timeout=4 * 3600,
        )
        # The evaluator writes <out>/<run directory name>/<instance>/<instance>.eval.json.
        eval_json = out / run.name / iid / f"{iid}.eval.json"
        if not eval_json.exists():
            return dict(
                success=False,
                score=0.0,
                passed=0,
                total=0,
                category_scores={},
                error=(p.stdout + p.stderr)[-2000:],
            )
        # A test branch that hit the evaluator's per-branch cap has no results; its tests count as failed.
        branch_errors = json.loads(eval_json.read_text()).get("test_branch_errors") or {}
        if branch_errors:
            logger.warning(
                "evaluator branch errors for %s (their tests count as failed): %s",
                iid,
                branch_errors,
            )
        scored = subprocess.run(
            [str(evaluator / "python"), "-c", SCORE, iid, str(eval_json)],
            capture_output=True,
            text=True,
            env=env,
        )
        if scored.returncode != 0:
            return dict(
                success=False,
                score=0.0,
                passed=0,
                total=0,
                category_scores={},
                error=scored.stderr[-2000:],
            )
        counts = json.loads(scored.stdout)
    passed, total = counts["passed"], counts["total"]
    return dict(
        success=passed == total,
        score=passed / total if total else 0.0,
        passed=passed,
        total=total,
        category_scores={},
        branch_errors=branch_errors,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bank", required=True)
    b.add_argument("--work", required=True, help="the cleanroom work directory (PB_CLEANROOM_WORK)")
    b.add_argument(
        "--task", required=True, choices=sorted(json.loads((CLEANROOM / "tasks.json").read_text()))
    )
    b.add_argument(
        "--command-timeout",
        type=int,
        default=180,
        help="seconds per agent command (ProgramBench: 180)",
    )
    g = sub.add_parser("grade")
    g.add_argument("workspace")
    g.add_argument("instance_dir")
    a = ap.parse_args()
    if a.cmd == "build":
        print(build(a.bank, a.work, a.task, a.command_timeout))
    else:
        print(json.dumps(evaluate(a.workspace, a.instance_dir), indent=1))
