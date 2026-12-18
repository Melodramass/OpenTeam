"""`workspace_dependency_completion`: completed cross-agent dependencies over all designated ones.

Built from `WorkspaceRoundResolved` events directly, since the shared metric run uses a scenario
that records none.
"""

from pathlib import Path

import pytest

from glossogen.scenarios.textcraft_shared_workspace.evaluation.dependency_metric import (
    WorkspaceDependencyMetric,
)
from glossogen.scenarios.textcraft_shared_workspace.events import WorkspaceRoundResolved
from glossogen.testing.metric_harness import NO_OPTIONS


def resolved(round_number: int, total: int, completed: int) -> WorkspaceRoundResolved:
    """One round's outcome with the given dependency counts."""
    return WorkspaceRoundResolved(
        round_number=round_number,
        task_id=f"task_{round_number}",
        success=completed == total,
        trigger="round_timeout",
        characters_used=0,
        actions_used={},
        transitions=0,
        failed_crafts=1,
        dependencies_total=total,
        dependencies_completed=completed,
        targets_satisfied=0,
        depot={},
    )


async def compute(events: list[WorkspaceRoundResolved], tmp_path: Path) -> list:
    """Run the metric on `events` alone."""
    return await WorkspaceDependencyMetric().compute(
        events=events,
        agent_configs=[],
        scenario=None,
        llm_provider=None,
        run_dir=tmp_path,
        options=NO_OPTIONS,
    )


async def test_it_pools_dependencies_over_rounds_including_failed_ones(tmp_path: Path) -> None:
    """A round that completed nothing still adds its dependencies to the denominator."""
    measurements = await compute(
        events=[
            resolved(round_number=1, total=4, completed=3),
            resolved(round_number=2, total=2, completed=0),
        ],
        tmp_path=tmp_path,
    )

    (measurement,) = measurements
    assert measurement.score == pytest.approx(3 / 6)
    assert [o.value for o in measurement.per_round] == pytest.approx([0.75, 0.0])


async def test_a_run_without_designated_dependencies_reports_nothing(tmp_path: Path) -> None:
    """No dependencies means no ratio, not a ratio of zero."""
    assert (
        await compute(events=[resolved(round_number=1, total=0, completed=0)], tmp_path=tmp_path)
        == []
    )
