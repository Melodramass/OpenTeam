"""Live episode logging to Weights & Biases: model usage, a grade for every main snapshot, the final result.

Nothing logged here reaches the agents. Snapshots are graded in background threads, so a slow grader (an
external program's whole test suite) never holds up the episode; grades are logged in snapshot order whichever
finishes first, so main/best at a snapshot only counts the snapshots before it. While the episode runs a few
threads grade (grade_workers); when it ends, the grades not yet started move to the end-of-episode pool
(drain_into), which grades them in parallel with the final grades. Every metric is plotted against
simulated time (`vt`); main snapshots also carry `wall_min` (wall minutes since the episode
started), and main/score_wt and main/best_wt repeat main/score and main/best against it. A resumed episode logs to the
same wandb run: its id comes from the run directory.
Any wandb failure is logged and dropped, so tracking can never stop an experiment.
"""

import concurrent.futures
import hashlib
import logging
import threading
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)


def _token_totals(totals: dict[str, dict[str, int]]) -> dict[str, int]:
    """The team's cumulative token counts (input includes cache reads, as the token cap counts them)."""
    return {
        "tokens/output_total": sum(u["completion_tokens"] for u in totals.values()),
        "tokens/input_total": sum(u["prompt_tokens"] for u in totals.values()),
        "tokens/replies_total": sum(u["calls"] for u in totals.values()),
    }


class EpisodeTracker:
    """One wandb run for one env_bridge episode."""

    def __init__(
        self,
        project: str,
        entity: str | None,
        name: str | None,
        group: str | None,
        run_dir: Path,
        config: dict[str, Any],
        grade_workers: int,
    ) -> None:
        import wandb

        self._lock = (
            threading.RLock()
        )  # also held while finished grades are logged, so rows go out in order
        self._grading = concurrent.futures.ThreadPoolExecutor(
            max_workers=grade_workers, thread_name_prefix="wandb-grade"
        )
        self._submitted = 0
        self._queued: dict[
            int, Callable[[], None]
        ] = {}  # submission number -> grade not yet started
        self._next = 0
        self._finished: dict[
            int, dict[str, Any] | None
        ] = {}  # submission number -> row (None: grading failed)
        self._run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            group=group,
            config=config,
            dir=str(run_dir),
            id=hashlib.sha1(str(run_dir.resolve()).encode()).hexdigest()[:16],
            resume="allow",
        )
        self._run.define_metric("vt")
        self._run.define_metric("wall_min")
        # main/ holds both axes, so its keys are named one by one: a main/* pattern would
        # take precedence over the wall-time keys (seen in the wandb UI).
        for key in (
            "main/score",
            "main/best",
            "main/snapshots",
            "main/output_total",
            "main/input_total",
            "main/replies_total",
        ):
            self._run.define_metric(key, step_metric="vt")
        for key in ("main/score_wt", "main/best_wt"):
            self._run.define_metric(key, step_metric="wall_min")
        for prefix in ("tokens/*", "team/*", "agent/*"):
            self._run.define_metric(prefix, step_metric="vt")
        self._best = 0.0
        try:  # a resumed episode keeps the best score of its earlier segments
            self._best = float(self._run.summary.get("main/best", 0.0))
        except Exception:
            logger.exception(
                "could not read main/best from the resumed wandb run; it restarts from 0"
            )

    def _log(self, values: dict[str, Any]) -> None:
        try:
            with self._lock:
                self._run.log(values)
        except Exception:
            logger.exception("wandb log failed; tracking continues without this point")

    def usage(
        self, vt: float, wall: float, agent_id: str, totals: dict[str, dict[str, int]]
    ) -> None:
        """Token use after one model reply: the agent's and the team's cumulative counts."""
        mine = totals[agent_id]
        self._log(
            {
                "vt": vt,
                "wall_min": wall / 60,
                **_token_totals(totals),
                f"agent/{agent_id}/output_tokens": mine["completion_tokens"],
                f"agent/{agent_id}/replies": mine["calls"],
            }
        )

    def snapshot(
        self,
        vt: float,
        wall: float,
        index: int,
        path: Path,
        grade: Callable[[str], float],
        team: dict[str, int],
        totals: dict[str, dict[str, int]],
    ) -> None:
        """Grade a snapshot of main in the background, then log its score at the snapshot's simulated time,
        with the token totals at that moment so the score can also be plotted against tokens."""
        tokens = _token_totals(totals)
        with self._lock:
            number = self._submitted
            self._submitted += 1

        def run() -> None:
            row = None
            try:
                score = grade(str(path))
                row = {
                    "vt": vt,
                    "wall_min": wall / 60,
                    "main/score": score,
                    "main/score_wt": score,
                    "main/snapshots": index,
                    **{f"main/{key.split('/')[1]}": count for key, count in tokens.items()},
                    **{f"team/{kind}": count for kind, count in team.items()},
                }
            except Exception:
                logger.exception("grading snapshot %s for wandb failed", path)
            self._release(number=number, row=row)

        with self._lock:
            self._queued[number] = run
        self._grading.submit(self._claim, number)

    def _claim(self, number: int) -> None:
        """Run a queued grade, unless drain_into already handed it to the end-of-episode pool."""
        with self._lock:
            job = self._queued.pop(number, None)
        if job is not None:
            job()

    def drain_into(self, pool: concurrent.futures.Executor) -> int:
        """Submit every snapshot grade that has not started to `pool`; returns how many moved. Grades already
        running finish on the tracker's own threads."""
        with self._lock:
            jobs = [self._queued.pop(number) for number in sorted(self._queued)]
        for job in jobs:
            pool.submit(job)
        return len(jobs)

    def _release(self, number: int, row: dict[str, Any] | None) -> None:
        """Hold a finished grade until every earlier snapshot's grade has been logged, then log what is ready.
        Numbers are the tracker's own, so a snapshot index the scenario skipped or repeated cannot stall it.
        """
        with self._lock:
            self._finished[number] = row
            while self._next in self._finished:
                ready = self._finished.pop(self._next)
                self._next += 1
                if ready is None:
                    continue
                self._best = max(self._best, ready["main/score"])
                self._log(dict(ready, **{"main/best": self._best, "main/best_wt": self._best}))

    def finish(self, result: dict[str, Any]) -> None:
        """Wait for the snapshot grades still on the tracker's threads (call drain_into first to grade
        the rest in the end-of-episode pool), record the episode's result as run summary, close the run.
        """
        self._grading.shutdown(wait=True)
        try:
            for key, value in result.items():
                self._run.summary[key] = value
            self._run.finish()
        except Exception:
            logger.exception("wandb finish failed")
