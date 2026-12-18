"""`RunSummary.round_results_passed` / `round_results_total`, read from the event log.

The runs list shows a pass/fail pill from these two counts, so they must match
the `round_result_recorded` events on disk, both on the first scan and when
read back from the summary cache that scan writes.
"""

from pathlib import Path

import orjson

from glossogen.models.event import (
    RoundResultRecorded,
    RunStatus,
    SimulationEnded,
    SimulationStarted,
)
from glossogen.server.runs.discovery import build_summary

SCENARIO = "smoke"


def _write_run(tmp_path: Path, results: list[bool]) -> Path:
    """Write a finished run whose log records one round result per entry."""
    run_dir = tmp_path / SCENARIO / "1777638061"
    run_dir.mkdir(parents=True)
    events: list[bytes] = [
        SimulationStarted(
            round_number=0,
            run_id="1777638061",
            scenario_name=SCENARIO,
            scenario_description="A scenario",
            channel_ids=["link"],
            provider="anthropic",
            scenario_config={"round_count": len(results)},
        )
        .model_dump_json()
        .encode()
    ]
    for round_number, success in enumerate(results, start=1):
        events.append(
            RoundResultRecorded(
                round_number=round_number,
                success=success,
                team_id=None,
                reason="judged",
            )
            .model_dump_json()
            .encode()
        )
    events.append(
        SimulationEnded(
            round_number=len(results),
            reason=RunStatus.SCENARIO_COMPLETE,
            total_messages=0,
            total_cost_usd=0.0,
        )
        .model_dump_json()
        .encode()
    )
    (run_dir / f"{SCENARIO}.jsonl").write_bytes(b"\n".join(events) + b"\n")
    return run_dir


async def test_round_results_are_counted_on_scan_and_from_the_cache(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path=tmp_path, results=[True, False, True])

    scanned = await build_summary(
        scenario_name=SCENARIO, timestamp_dir=run_dir, evaluation_content_hash=None
    )
    assert scanned is not None
    assert (scanned.round_results_passed, scanned.round_results_total) == (2, 3)

    cache = orjson.loads((run_dir / "run_summary_cache.json").read_bytes())
    assert (cache["round_results_passed"], cache["round_results_total"]) == (2, 3)

    # Break the log so the second answer can only come from the cache.
    (run_dir / f"{SCENARIO}.jsonl").write_bytes(b"not json\n")
    cached = await build_summary(
        scenario_name=SCENARIO, timestamp_dir=run_dir, evaluation_content_hash=None
    )
    assert cached is not None
    assert (cached.round_results_passed, cached.round_results_total) == (2, 3)


async def test_a_run_with_no_round_results_counts_zero(tmp_path: Path) -> None:
    run_dir = _write_run(tmp_path=tmp_path, results=[])

    summary = await build_summary(
        scenario_name=SCENARIO, timestamp_dir=run_dir, evaluation_content_hash=None
    )
    assert summary is not None
    assert (summary.round_results_passed, summary.round_results_total) == (0, 0)
