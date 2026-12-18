"""EpisodeTracker.drain_into: unstarted snapshot grades move to the final pool, in order."""

import concurrent.futures
import sys
import threading
import types
from pathlib import Path

from syncode_scenarios.env_bridge.wandb_log import EpisodeTracker


class FakeRun:
    """The part of a wandb run the tracker uses; records what was logged."""

    def __init__(self):
        self.rows = []
        self.summary = {}

    def define_metric(self, *args, **kwargs):
        _ = args, kwargs

    def log(self, values):
        self.rows.append(values)

    def finish(self):
        pass


def tracker(monkeypatch, tmp_path: Path, run: FakeRun) -> EpisodeTracker:
    fake = types.ModuleType("wandb")
    fake.init = lambda **_: run
    monkeypatch.setitem(sys.modules, "wandb", fake)
    return EpisodeTracker(
        project="p",
        entity=None,
        name=None,
        group=None,
        run_dir=tmp_path,
        config={},
        grade_workers=1,
    )


def test_queued_snapshot_grades_move_to_the_final_pool_and_log_in_snapshot_order(
    monkeypatch, tmp_path
):
    run = FakeRun()
    t = tracker(monkeypatch=monkeypatch, tmp_path=tmp_path, run=run)
    started = threading.Event()
    release = threading.Event()
    graded_on = {}

    def grade(path):
        graded_on[path] = threading.current_thread().name
        if path == "s0":  # the one grade already running when the episode ends
            started.set()
            release.wait()
        return {"s0": 0.1, "s1": 0.3, "s2": 0.2}[path]

    for index in range(3):
        t.snapshot(
            vt=float(index),
            wall=0.0,
            index=index,
            path=Path(f"s{index}"),
            grade=grade,
            team={},
            totals={},
        )
        if index == 0:
            assert started.wait(timeout=30)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="final-grade")
    assert t.drain_into(pool) == 2
    pool.shutdown(wait=True)
    release.set()
    t.finish({"final_score": 0.3})

    assert graded_on["s0"].startswith("wandb-grade")
    assert graded_on["s1"].startswith("final-grade") and graded_on["s2"].startswith("final-grade")
    scored = [row for row in run.rows if "main/score" in row]
    assert [row["main/snapshots"] for row in scored] == [0, 1, 2]
    assert [row["main/best"] for row in scored] == [0.1, 0.3, 0.3]
    assert run.summary == {"final_score": 0.3}
