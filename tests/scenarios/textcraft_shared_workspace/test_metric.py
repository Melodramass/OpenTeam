"""The dependency score includes failures and cannot credit invented provenance."""

from glossogen.evaluation.metric_core.metric_run_options import MetricRunOptions
from glossogen.scenarios.textcraft_shared_workspace.evaluation.dependency_metric import (
    WorkspaceDependencyMetric,
)
from glossogen.scenarios.textcraft_shared_workspace.state import DepotState
from glossogen.scenarios.textcraft_shared_workspace.tasks import generate_task
from tests.scenarios.textcraft_shared_workspace.test_workspace import build


async def test_metric_includes_zero_rounds_and_deduplicates_outcomes(tmp_path):
    scenario = build()
    scenario.world.start(scenario._tasks[0])
    for actor, command in scenario._tasks[0].witness:
        scenario.world.execute(actor, command)
    success = scenario._result(1, "solved")
    scenario.world.start(scenario._tasks[1])
    failure = scenario._result(2, "idle")
    rows = await WorkspaceDependencyMetric().compute(
        events=[success, success, failure],
        agent_configs=[],
        scenario=scenario,
        llm_provider=None,
        run_dir=tmp_path,
        options=MetricRunOptions(probe_round=None, probe_replicas=None, ontology_path=None),
    )
    assert rows[0].score == 0.5
    assert len(rows[0].per_round) == 2
    assert rows[0].per_round[1].value == 0


def test_actual_producer_matters_and_consumed_quantities_are_conserved():
    task = generate_task(42)
    state = DepotState(
        task=task,
        seats=list(task.cards),
        track_dependencies=True,
        uncraft_enabled=False,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )
    for _, command in task.witness:
        record = state.step("crafter_1", command)
        recipe = state.recipes[command]
        assert sum(n for _, _, n in record.consumed_from) == sum(recipe.inputs.values())
    assert state.solved
    assert not state.completed_dependencies  # solo execution is not team handoff
