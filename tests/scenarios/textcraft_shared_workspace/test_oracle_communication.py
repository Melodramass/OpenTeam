"""The oracle-communication knobs: the team activity feed and the list-schedule plan."""

import math
from typing import Any

import pytest
from pydantic import ValidationError

from glossogen.scenarios.textcraft_shared_workspace.oracle_plan import list_schedule
from glossogen.scenarios.textcraft_shared_workspace.state import UNCRAFT_PREFIX, DepotState
from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask, generate_task
from glossogen.testing.scenario_runtime import build_scenario
from tests.scenarios.textcraft_shared_workspace.test_depot_wait_and_frontier import (
    TWO_BY_TWO,
    wire,
)

SEATS = ["crafter_1", "crafter_2"]


def layered_task(width: int, span: int) -> WorkspaceTask:
    return generate_task(
        seed=7,
        family="layered",
        crafter_count=width,
        steps_per_agent=span,
        quantity_scale=2,
        dag_max_fan_in=2,
        dag_cross_edge_density=0.3,
        dag_raw_material_count=1,
        dag_max_raw_inputs=1,
        raw_ownership="private",
    )


def feed_depot(task: WorkspaceTask, team_feed: bool) -> DepotState:
    return DepotState(
        task=task,
        seats=SEATS,
        track_dependencies=False,
        uncraft_enabled=True,
        recipe_reveal="full",
        depot_view="full",
        team_feed=team_feed,
    )


def test_feed_names_teammate_crafts_and_not_own() -> None:
    task = layered_task(width=2, span=2)
    state = feed_depot(task=task, team_feed=True)
    _, first = task.witness[0]
    pending = state.start(agent_id="crafter_1", command=first).pending
    assert pending is not None
    teammate_view = state.observe(agent_id="crafter_2", visible=True)
    assert f"crafter_1 started: {first}" in teammate_view
    assert "crafter_1: " in teammate_view
    assert "started" not in state.observe(agent_id="crafter_1", visible=True)
    state.finish(pending=pending)
    assert f"crafter_1 finished: {first}" in state.observe(agent_id="crafter_2", visible=True)


def test_feed_names_instant_crafts_and_undos() -> None:
    task = layered_task(width=2, span=2)
    state = feed_depot(task=task, team_feed=True)
    _, first = task.witness[0]
    assert state.step(agent_id="crafter_1", command=first).accepted
    assert state.step(agent_id="crafter_1", command=UNCRAFT_PREFIX + first).accepted
    view = state.observe(agent_id="crafter_2", visible=True)
    assert f"crafter_1 crafted: {first}\ncrafter_1 undid: {first}" in view
    assert "Teammate activity" not in state.observe(agent_id="crafter_2", visible=True)


def test_no_feed_keeps_actors_hidden() -> None:
    task = layered_task(width=2, span=2)
    state = feed_depot(task=task, team_feed=False)
    _, first = task.witness[0]
    state.start(agent_id="crafter_1", command=first)
    view = state.observe(agent_id="crafter_2", visible=True)
    assert "crafter_1" not in view


def test_plan_covers_every_craft_once_in_dependency_order() -> None:
    task = layered_task(width=6, span=4)
    seats = [f"crafter_{i}" for i in range(1, 4)]
    plan = list_schedule(task=task, seats=seats)
    planned = [command for crafts in plan.values() for command in crafts]
    assert sorted(planned) == sorted(command for _, command in task.witness)
    assert max(len(crafts) for crafts in plan.values()) == 8
    # Slot by slot, every seat's next craft has its inputs in the depot.
    state = DepotState(
        task=task,
        seats=seats,
        track_dependencies=False,
        uncraft_enabled=False,
        recipe_reveal="frontier",
        depot_view="full",
        team_feed=False,
    )
    for slot in range(8):
        for seat in seats:
            assert state.step(agent_id=seat, command=plan[seat][slot]).accepted
    assert state.solved


def test_plan_reaches_the_span_bound_when_the_team_is_wide_enough() -> None:
    task = layered_task(width=6, span=4)
    plan = list_schedule(task=task, seats=[f"crafter_{i}" for i in range(1, 7)])
    assert max(len(crafts) for crafts in plan.values()) == 4
    plan = list_schedule(task=task, seats=[f"crafter_{i}" for i in range(1, 5)])
    assert max(len(crafts) for crafts in plan.values()) == math.ceil(24 / 4)


async def test_feed_reaches_observations_through_the_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(monkeypatch=monkeypatch, overrides={"team_feed": True})
    first, _ = wired.layer(index=0)
    await wired.call("crafter_1", "act", command=first)
    seen = await wired.call("crafter_2", "observe")
    assert f"Teammate activity since your last observation:\ncrafter_1 crafted: {first}" in seen
    system = wired.scenario.get_agents("test", "self-hosted")[0].system_prompt
    assert "teammate activity list" in system


def briefing(overrides: dict[str, Any], agent_id: str) -> str:
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides={**TWO_BY_TWO, **overrides},
    )
    rendered = scenario.get_injection(round_number=1, agent_id=agent_id)
    assert rendered is not None
    return rendered


def test_oracle_plan_appends_each_agents_share_to_its_briefing() -> None:
    first = briefing(overrides={"oracle_plan": True}, agent_id="crafter_1")
    second = briefing(overrides={"oracle_plan": True}, agent_id="crafter_2")
    assert "COORDINATOR PLAN" in first
    assert "YOUR CRAFTS (2):" in first
    assert "Teammates have their own lists (crafter_2: 2 crafts)." in first
    mine = first.split("YOUR CRAFTS (2):\n")[1].splitlines()[:2]
    theirs = second.split("YOUR CRAFTS (2):\n")[1].splitlines()[:2]
    assert not set(mine) & set(theirs)
    assert "(and its recipe unlocks)" not in first
    frontier = briefing(
        overrides={"oracle_plan": True, "recipe_reveal": "frontier"}, agent_id="crafter_1"
    )
    assert "(and its recipe unlocks)" in frontier


def test_no_plan_by_default_or_for_a_single_agent() -> None:
    assert "COORDINATOR PLAN" not in briefing(overrides={}, agent_id="crafter_1")
    solo = briefing(overrides={"oracle_plan": True, "pool_agent_count": 1}, agent_id="crafter_1")
    assert "COORDINATOR PLAN" not in solo


@pytest.mark.parametrize(
    "overrides",
    [
        {"oracle_plan": True, "card_view": "private", "pool_agent_count": None},
        {"team_feed": True, "interaction_protocol": "workspace_action_v2"},
        {"team_feed": True, "state_visible": False},
    ],
)
def test_oracle_knobs_reject_conditions_they_are_not_written_for(
    overrides: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        build_scenario(
            scenario_name="textcraft_shared_workspace",
            preset_name="knobs_layered_pool",
            overrides={**TWO_BY_TWO, **overrides},
        )
