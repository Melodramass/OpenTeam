"""Regrade finished browsecomp_v1 episodes with the official BrowseComp-Plus judge, after the run.

During a run each episode is graded by the agents' own server (task.judge, temperature 0). The official
evaluation (BrowseComp-Plus scripts_evaluation/evaluate_run.py) judges with Qwen/Qwen3-32B at temperature 0.7,
top_p 0.8, top_k 20, thinking off, at most 4096 output tokens, with the same GRADER_TEMPLATE and parse. This
script sends each episode's final ANSWER.md (from syncode/final_main.tar.gz, the main the run graded) to such a
judge behind an OpenAI-compatible endpoint, and writes comparison_official.json next to comparison.json. An
episode whose run had no valid grade (status other than completed) is marked invalid and not judged.

    python -m browsecomp_plus.regrade_official --out <arm output dir> [--out ...] --bank <bank> \\
        --judge-base-url http://127.0.0.1:8200/v1 [--progress-wandb-project <project> --wandb-entity <entity>]

With --progress-wandb-project it also logs each arm's corrected curve, correct answers against the arm wall
hours each episode recorded when it ended, as a run named `<out>/<arm> official` beside the live one.
"""

import argparse
import concurrent.futures
import io
import json
import os
import tarfile
from pathlib import Path

from syncode.episode_dirs import run_dirs
from syncode_scenarios.env_bridge.arm_progress import open_arm_run

from . import task

OFFICIAL_MODEL = "Qwen/Qwen3-32B"
OFFICIAL_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "chat_template_kwargs": {"enable_thinking": False},
}
OFFICIAL_MAX_TOKENS = 4096


def final_answer_text(episode: Path, comparison: dict) -> str | None:
    """ANSWER.md on the main the episode's run graded, or None when that main had none. The attempt is
    found by name under the episode, so a copied output directory still resolves."""
    attempt = episode / "attempts" / Path(comparison["attempt"]).name
    archives = [d / "syncode/final_main.tar.gz" for d in run_dirs(attempt)]
    archives = [p for p in archives if p.exists()]
    if not archives:
        raise FileNotFoundError(f"no syncode/final_main.tar.gz under {attempt}")
    with tarfile.open(archives[-1]) as tar:
        for name in ("./" + task.ANSWER, task.ANSWER):
            try:
                member = tar.getmember(name)
            except KeyError:
                continue
            data = tar.extractfile(member)
            if data is None:
                return None
            return io.TextIOWrapper(data, encoding="utf-8", errors="replace").read()
    return None


def regrade_episode(episode: Path, bank: Path) -> dict:
    """The official verdict for one episode, as written to comparison_official.json."""
    comparison = json.loads((episode / "comparison.json").read_text())
    row = {
        "instance": comparison["instance"],
        "arm": comparison["arm"],
        "arm_wall_hours": comparison.get("arm_wall_hours"),
        "live_success": comparison.get("success"),
        "judge_sampling": OFFICIAL_SAMPLING,
    }
    if comparison.get("status") != "completed":
        return dict(row, valid=False, success=None, reason=f"run status {comparison.get('status')}")
    text = final_answer_text(episode=episode, comparison=comparison)
    if text is None or not text.strip():
        return dict(row, valid=True, success=False, missing_answer=True)
    gold = json.loads((bank / comparison["instance"] / "answer.json").read_text())
    verdict = task.judge(question=gold["question"], response=text, correct_answer=gold["answer"])
    if verdict["correct"] is None:
        return {
            **row,
            **verdict,
            "valid": False,
            "success": None,
            "reason": "judge gave no verdict",
        }
    return {**row, **verdict, "valid": True, "success": verdict["correct"]}


def log_corrected_curves(out: Path, rows: list[dict], project: str, entity: str | None) -> None:
    """One wandb run per arm: the official correct count at each episode's recorded wall hours."""
    for arm in sorted({r["arm"] for r in rows}):
        points = sorted(
            (r for r in rows if r["arm"] == arm and r["arm_wall_hours"] is not None),
            key=lambda r: r["arm_wall_hours"],
        )
        run = open_arm_run(
            project=project, entity=entity, out=out, arm=arm, name_suffix=" official"
        )
        if run is None:
            continue
        correct = invalid = 0
        for episodes, r in enumerate(points, start=1):
            correct += r["success"] is True
            invalid += not r["valid"]
            run.log(
                {
                    "wall_h": r["arm_wall_hours"],
                    "progress/correct": correct,
                    "progress/episodes": episodes,
                    "progress/invalid": invalid,
                }
            )
        run.finish()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--out", type=Path, action="append", required=True, help="an env_bridge output directory"
    )
    ap.add_argument(
        "--bank", type=Path, required=True, help="the bank the run used (holds answer.json)"
    )
    ap.add_argument(
        "--judge-base-url", required=True, help="OpenAI-compatible /v1 URL serving the judge"
    )
    ap.add_argument("--judge-model", default=OFFICIAL_MODEL)
    ap.add_argument("--judge-api-key", default=os.environ.get("SYNCODE_JUDGE_API_KEY", ""))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument(
        "--force", action="store_true", help="regrade episodes that already have a verdict"
    )
    ap.add_argument("--progress-wandb-project", default=None)
    ap.add_argument("--wandb-entity", default=None)
    a = ap.parse_args()
    os.environ.update(
        SYNCODE_JUDGE_BASE_URL=a.judge_base_url,
        SYNCODE_JUDGE_MODEL=a.judge_model,
        SYNCODE_JUDGE_API_KEY=a.judge_api_key,
        SYNCODE_JUDGE_MAX_TOKENS=str(OFFICIAL_MAX_TOKENS),
        SYNCODE_JUDGE_EXTRA_BODY=json.dumps(OFFICIAL_SAMPLING),
    )
    bank = a.bank.resolve()
    for out in (o.resolve() for o in a.out):
        episodes = sorted(p.parent for p in out.glob("*/comparison.json"))

        def one(episode: Path) -> dict:
            target = episode / "comparison_official.json"
            if target.exists() and not a.force:
                return json.loads(target.read_text())
            row = regrade_episode(episode=episode, bank=bank)
            target.write_text(json.dumps(row, indent=2) + "\n")
            return row

        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
            rows = list(pool.map(one, episodes))
        summary = {}
        for arm in sorted({r["arm"] for r in rows}):
            mine = [r for r in rows if r["arm"] == arm]
            summary[arm] = {
                "episodes": len(mine),
                "correct_official": sum(r["success"] is True for r in mine),
                "correct_live": sum(r["live_success"] is True for r in mine),
                "invalid": sum(not r["valid"] for r in mine),
                "missing_answer": sum(bool(r.get("missing_answer")) for r in mine),
                "judge_model": a.judge_model,
            }
        (out / "official_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(out.name, json.dumps(summary, indent=2), flush=True)
        if a.progress_wandb_project:
            log_corrected_curves(
                out=out, rows=rows, project=a.progress_wandb_project, entity=a.wandb_entity
            )


if __name__ == "__main__":
    main()
