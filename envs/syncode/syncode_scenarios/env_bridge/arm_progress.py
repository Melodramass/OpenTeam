"""Arm-level progress for env_bridge runs: episodes answered correctly against the arm's wall hours.

One wandb run per arm (`<out>/<arm>`, grouped by the output directory). Whenever an episode of the arm ends,
the driver logs the arm's wall hours so far and a fresh count over every comparison.json of the arm, so a
resubmitted job continues the same curve and counts the episodes of earlier jobs. Wall hours are the
driver's running time summed over its jobs: queue waits and server startup between jobs are left out. They
are kept in arm_progress_<arm>.json under the output directory, saved every minute and whenever an episode
ends, so a job killed at its time limit loses at most a minute. Each comparison.json also records
`arm_wall_hours`, the point at which that episode counted, so the curve can be redrawn from other grades
(an official regrade) at the same places. Any wandb failure is logged and dropped.
"""

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Callable, NamedTuple

logger = logging.getLogger(__name__)


class ArmTally(NamedTuple):
    """Counts over an arm's finished episodes. `invalid` are episodes without a valid grade (status other
    than completed); they count as episodes but never as correct."""

    episodes: int
    correct: int
    invalid: int


def tally_arm(out: Path, arm: str) -> ArmTally:
    """Count the arm's episodes that have a comparison.json, and those graded correct."""
    episodes = correct = invalid = 0
    for path in sorted(out.glob(f"*__{arm}/comparison.json")):
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            logger.exception("could not read %s; it is left out of the count", path)
            continue
        episodes += 1
        if r.get("status") != "completed":
            invalid += 1
        elif r.get("success") is True:
            correct += 1
    return ArmTally(episodes=episodes, correct=correct, invalid=invalid)


def progress_row(hours: float, tally: ArmTally) -> dict[str, float]:
    """The values logged at one point of the curve."""
    return {
        "wall_h": hours,
        "progress/correct": tally.correct,
        "progress/episodes": tally.episodes,
        "progress/invalid": tally.invalid,
    }


def open_arm_run(project: str, entity: str | None, out: Path, arm: str, name_suffix: str) -> Any:
    """The arm's wandb run, resumed when it exists; None when wandb cannot start."""
    try:
        import wandb

        name = f"{out.name}/{arm}{name_suffix}"
        run = wandb.init(
            project=project,
            entity=entity,
            name=name,
            group=out.name,
            job_type="arm_progress",
            id=hashlib.sha1(f"{out.resolve()}::{arm}{name_suffix}".encode()).hexdigest()[:16],
            resume="allow",
            dir=str(out),
            config={"out": str(out), "arm": arm},
        )
        run.define_metric("wall_h")
        run.define_metric("progress/*", step_metric="wall_h")
        return run
    except Exception:
        logger.exception(
            "wandb arm-progress run for %s could not start; the arm runs without it", arm
        )
        return None


class ArmProgress:
    """The wall-hour clock of one arm and its wandb curve. `now` returns seconds on a monotonic clock."""

    def __init__(self, out: Path, arm: str, run: Any, now: Callable[[], float]) -> None:
        self._out = out
        self._arm = arm
        self._run = run
        self._now = now
        self._lock = threading.Lock()
        self._clock_path = out / f"arm_progress_{arm}.json"
        self._hours_before = 0.0
        if self._clock_path.exists():
            self._hours_before = float(json.loads(self._clock_path.read_text())["wall_hours"])
        self._started = now()
        self._stop = threading.Event()

    def save_clock(self) -> float:
        """Write the arm's wall hours so far and return them."""
        with self._lock:
            hours = self._hours_before + (self._now() - self._started) / 3600
            tmp = self._clock_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"wall_hours": hours}) + "\n")
            tmp.replace(self._clock_path)
            return hours

    def record(self) -> None:
        """Log one point: the wall hours now and the count over every finished episode of the arm."""
        hours = self.save_clock()
        if self._run is None:
            return
        row = progress_row(hours=hours, tally=tally_arm(out=self._out, arm=self._arm))
        try:
            with self._lock:
                self._run.log(row)
        except Exception:
            logger.exception("wandb arm-progress log failed; the run continues without this point")

    def start_autosave(self, interval_s: float) -> None:
        """Save the clock every `interval_s` seconds in a daemon thread until close()."""

        def loop() -> None:
            while not self._stop.wait(interval_s):
                try:
                    self.save_clock()
                except OSError:
                    logger.exception("could not save %s", self._clock_path)

        threading.Thread(target=loop, name=f"arm-progress-{self._arm}", daemon=True).start()

    def close(self) -> None:
        """Stop the autosave, save the clock a last time and finish the wandb run."""
        self._stop.set()
        self.save_clock()
        if self._run is not None:
            try:
                self._run.finish()
            except Exception:
                logger.exception("wandb arm-progress finish failed")
