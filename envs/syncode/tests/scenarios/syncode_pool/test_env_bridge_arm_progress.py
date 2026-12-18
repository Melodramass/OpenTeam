"""ArmProgress: the arm's wall-hour clock carries over resubmitted jobs, and each point counts every episode."""

import json
from pathlib import Path

from syncode_scenarios.env_bridge.arm_progress import ArmProgress, ArmTally, tally_arm


class FakeRun:
    """The part of a wandb run ArmProgress uses; records what was logged."""

    def __init__(self):
        self.rows = []
        self.finished = False

    def log(self, values):
        self.rows.append(values)

    def finish(self):
        self.finished = True


class FakeClock:
    """A monotonic clock the test advances explicitly."""

    def __init__(self, start: float):
        self.t = start

    def __call__(self) -> float:
        return self.t


def episode(out: Path, name: str, status: str, success: bool | None) -> None:
    directory = out / name
    directory.mkdir(parents=True)
    (directory / "comparison.json").write_text(json.dumps({"status": status, "success": success}))


def test_tally_counts_only_this_arm_and_never_counts_an_invalid_episode_correct(tmp_path):
    episode(out=tmp_path, name="q1__t8", status="completed", success=True)
    episode(out=tmp_path, name="q2__t8", status="completed", success=False)
    episode(out=tmp_path, name="q3__t8", status="infrastructure_error", success=True)
    episode(out=tmp_path, name="q4__t8w", status="completed", success=True)  # another arm
    (tmp_path / "q5__t8").mkdir()  # still running: no comparison.json
    assert tally_arm(out=tmp_path, arm="t8") == ArmTally(episodes=3, correct=1, invalid=1)


def test_wall_hours_continue_across_jobs_and_points_count_every_finished_episode(tmp_path):
    clock = FakeClock(start=1000.0)
    run = FakeRun()
    first = ArmProgress(out=tmp_path, arm="t1", run=run, now=clock)
    first.record()
    clock.t += 1800
    episode(out=tmp_path, name="q1__t1", status="completed", success=True)
    assert first.save_clock() == 0.5
    first.record()
    clock.t += 1800
    first.close()  # the job ends one hour in
    assert run.finished

    clock.t = 50.0  # a new job: a new process whose monotonic clock starts elsewhere
    second = ArmProgress(out=tmp_path, arm="t1", run=run, now=clock)
    clock.t += 900
    episode(out=tmp_path, name="q2__t1", status="completed", success=False)
    episode(out=tmp_path, name="q3__t1", status="completed", success=True)
    second.record()

    assert [(r["wall_h"], r["progress/correct"], r["progress/episodes"]) for r in run.rows] == [
        (0.0, 0, 0),
        (0.5, 1, 1),
        (1.25, 2, 3),
    ]
    assert json.loads((tmp_path / "arm_progress_t1.json").read_text()) == {"wall_hours": 1.25}


def test_without_wandb_the_clock_is_still_kept(tmp_path):
    clock = FakeClock(start=0.0)
    progress = ArmProgress(out=tmp_path, arm="t32", run=None, now=clock)
    clock.t += 7200
    progress.record()
    progress.close()
    assert json.loads((tmp_path / "arm_progress_t32.json").read_text()) == {"wall_hours": 2.0}
