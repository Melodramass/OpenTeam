"""Where an episode's files sit inside a driver attempt directory.

The env_bridge scenario writes runs/env_bridge/<run>/ with env_bridge.jsonl. Episodes run before the
scenario's rename have runs/program_rebuild/<run>/ with program_rebuild.jsonl.
"""

from pathlib import Path

SCENARIO_NAMES = ("env_bridge", "program_rebuild")


def run_dirs(attempt):
    """The attempt's run directories under either scenario name, each name's in sorted order."""
    found = []
    for name in SCENARIO_NAMES:
        found.extend(p for p in sorted((Path(attempt) / "runs" / name).glob("*")) if p.is_dir())
    return found


def event_log(run_dir):
    """The run directory's event log, named after its scenario."""
    run_dir = Path(run_dir)
    return run_dir / f"{run_dir.parent.name}.jsonl"


def episode_files(episode, relative):
    """`relative` (a path or a glob under a run directory) in every attempt of a driver episode directory."""
    return [p for attempt in sorted(Path(episode).glob("attempts/*")) for d in run_dirs(attempt)
            for p in sorted(d.glob(relative))]
