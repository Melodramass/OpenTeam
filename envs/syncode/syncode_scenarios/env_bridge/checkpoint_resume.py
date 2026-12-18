"""Reading an env_bridge episode's latest checkpoint and preparing its run directory to resume from it.

A checkpoint saved during the round matches the event log only up to its SyncodeCheckpointSaved event, and
main's snapshots taken after that describe work the resumed episode does not have. cut_run_at_checkpoint
moves both aside under names the resumed run does not read, so nothing is deleted.
"""

import json
import shutil
from pathlib import Path
from typing import NamedTuple

# Without a virtual clock the round's time limit is counted without the seconds agents spent stopped by a
# mid-round checkpoint, so the scenario ends the round itself; the runtime's own wall limit, and the
# driver's outer timeout, are set this much later. A 6 h episode with 128 agents on pandoc spent 602 s
# in checkpoints.
CHECKPOINT_PAUSE_ALLOWANCE_SECONDS = 3600.0


class CheckpointInfo(NamedTuple):
    """What a run directory's syncode/checkpoint/state.json says about where the episode can resume."""

    phase: str  # "mid": saved during the round; "end": saved when the round ended
    trigger: str | None  # how the round ended, for an "end" checkpoint
    event_id: str | None  # the SyncodeCheckpointSaved event, for a "mid" checkpoint
    wall_elapsed: float  # wall seconds the episode had used, across segments
    paused_seconds: float  # of those, wall seconds agents were stopped by mid-round checkpoints
    snapshots: int  # main snapshots taken by then


class RunCut(NamedTuple):
    """What cut_run_at_checkpoint moved aside."""

    log_tail: Path | None  # the events after the checkpoint, or None when there were none
    snapshots_moved: int


def read_checkpoint(run_dir: Path) -> CheckpointInfo | None:
    """The run directory's latest checkpoint, or None when it has none."""
    state_path = run_dir / "syncode" / "checkpoint" / "state.json"
    if not state_path.exists():
        return None
    state = json.loads(state_path.read_text())
    # Checkpoints from before mid-round saves were all saved when the round ended.
    return CheckpointInfo(
        phase=state.get("phase", "end"),
        trigger=state.get("trigger"),
        event_id=state.get("event_id"),
        wall_elapsed=float(state.get("wall_elapsed") or 0.0),
        # Absent in older checkpoints, whose time limit still counted checkpoint stops.
        paused_seconds=float(state.get("paused_seconds") or 0.0),
        snapshots=int(state["snapshots"]),
    )


def cut_run_at_checkpoint(run_dir: Path, log_path: Path, label: str) -> RunCut:
    """Cut the event log right after the mid-round checkpoint's SyncodeCheckpointSaved event, and move main's
    later snapshots aside. The cut events go to <log>.after_<label>.jsonl and the snapshots to
    snapshots_after_<label>/."""
    info = read_checkpoint(run_dir=run_dir)
    if info is None or info.phase != "mid" or info.event_id is None:
        raise ValueError(f"{run_dir} has no mid-round checkpoint to cut at")
    raw = log_path.read_bytes()
    end = None
    offset = 0
    for line in raw.splitlines(keepends=True):
        offset += len(line)
        if info.event_id.encode() in line and json.loads(line).get("event_id") == info.event_id:
            end = offset
            break
    if end is None:
        raise ValueError(f"{log_path} has no event {info.event_id}")
    tail = None
    if end < len(raw):
        tail = log_path.with_name(f"{log_path.stem}.after_{label}.jsonl")
        tail.write_bytes(raw[end:])
        log_path.write_bytes(raw[:end])
    moved = 0
    later = sorted(
        p
        for p in (run_dir / "snapshots").glob("*.tar.gz")
        if int(p.name.split("_", 1)[0]) > info.snapshots
    )
    if later:
        aside = run_dir / f"snapshots_after_{label}"
        aside.mkdir(exist_ok=True)
        for path in later:
            shutil.move(src=path, dst=aside / path.name)
            moved += 1
    return RunCut(log_tail=tail, snapshots_moved=moved)
