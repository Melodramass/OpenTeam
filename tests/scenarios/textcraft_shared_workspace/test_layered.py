"""Layered work/span grid: exact shape, certified witness, and a pool of any size."""

import math
from typing import Any, cast

import pytest
from pydantic import ValidationError

from glossogen.scenarios.textcraft_shared_workspace.graph import analyze_task
from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.scenarios.textcraft_shared_workspace.state import DepotState
from glossogen.scenarios.textcraft_shared_workspace.tasks import WorkspaceTask, generate_task
from glossogen.testing.scenario_runtime import build_scenario


def layered(seed: int, width: int, span: int, **kwargs: Any) -> WorkspaceTask:
    return generate_task(seed, "layered", crafter_count=width, steps_per_agent=span, **kwargs)


@pytest.mark.parametrize("width", [1, 2, 5])
@pytest.mark.parametrize("span", [1, 3, 6])
@pytest.mark.parametrize("density", [0.0, 0.5, 1.0])
def test_work_span_and_width_are_exact_whatever_the_coupling(
    width: int, span: int, density: float
) -> None:
    for seed in range(10):
        task = layered(seed, width, span, dag_cross_edge_density=density, dag_max_fan_in=3)
        metrics = analyze_task(task)
        assert metrics["recipe_nodes"] == width * span
        assert metrics["recipe_dag_depth"] == span
        assert metrics["recipe_parallel_width"] == width
        assert cast(int, metrics["max_recipe_fan_in"]) <= 3


def test_zero_density_is_independent_chains_and_coupling_adds_cross_edges() -> None:
    assert all(
        not layered(seed, 4, 4, dag_cross_edge_density=0.0).dependencies for seed in range(10)
    )
    coupled = layered(0, 4, 4, dag_cross_edge_density=1.0, dag_max_fan_in=2)
    # Every non-first-layer recipe takes exactly one cross-column input.
    assert len(coupled.dependencies) == 4 * 3


@pytest.mark.parametrize("raw_count", [1, 3])
def test_private_raw_gives_each_column_its_own_raw_items(raw_count: int) -> None:
    for seed in range(10):
        task = layered(
            seed,
            4,
            3,
            dag_cross_edge_density=0.0,
            dag_raw_material_count=raw_count,
            raw_ownership="private",
        )
        first_inputs = [set(card.recipes[0].inputs) for card in task.cards.values()]
        assert all(len(inputs) == raw_count for inputs in first_inputs)
        assert len(set[str]().union(*first_inputs)) == 4 * raw_count
        assert set(task.initial_depot) == set[str]().union(*first_inputs)
        assert not task.dependencies


def test_shared_raw_is_the_default_draw() -> None:
    assert layered(7, 3, 2) == layered(7, 3, 2, raw_ownership="shared")
    with pytest.raises(ValueError):
        generate_task(7, "chain", raw_ownership="private")


def test_witness_solves_exactly_with_no_slack_and_is_deterministic() -> None:
    for seed in range(20):
        task = layered(seed, 3, 4, dag_cross_edge_density=0.5)
        assert task == layered(seed, 3, 4, dag_cross_edge_density=0.5)
        state = DepotState(
            task=task,
            seats=list(task.cards),
            track_dependencies=True,
            uncraft_enabled=False,
            recipe_reveal="full",
            depot_view="full",
            team_feed=False,
        )
        for actor, command in task.witness:
            assert state.step(actor, command).accepted
        assert state.solved
        assert state.completed_dependencies == set(task.dependencies)
        assert all(state.depot[item] == 0 for item in task.initial_depot)
        assert all(state.depot[card.target] == 1 for card in task.cards.values())


def test_slack_fraction_adds_a_rounded_up_share_of_each_raw_need() -> None:
    exact = layered(7, 4, 2, dag_raw_material_count=2)
    slack = layered(7, 4, 2, dag_raw_material_count=2, resource_slack_fraction=0.2)
    assert exact.cards == slack.cards
    for item, need in exact.initial_depot.items():
        assert slack.initial_depot[item] == need + math.ceil(0.2 * need)


def test_other_families_reject_one_card_and_fractional_slack() -> None:
    with pytest.raises(ValueError):
        generate_task(0, "chain", crafter_count=1)
    with pytest.raises(ValueError):
        generate_task(0, "chain", resource_slack_fraction=0.1)


def test_layered_pool_preset_decouples_team_size_from_the_grid() -> None:
    for agents, width in [(3, 4), (2, 1), (5, 2)]:
        scenario = build_scenario(
            "textcraft_shared_workspace",
            "knobs_layered_pool",
            {"pool_agent_count": agents, "crafter_count": width, "round_count": 1},
        )
        assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
        task = scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]
        assert len(scenario.world.seats) == agents
        assert len(task.cards) == width
        briefing = scenario.get_injection(round_number=1, agent_id=scenario.world.seats[0])
        listed = [line for line in briefing.splitlines() if line.startswith("craft ")]
        assert len(listed) == width * 3
        # The team total is actions_per_witness_step times the work.
        assert sum(scenario.world.action_allowances(task=task).values()) == 2 * width * 3


def test_knobs_reject_single_card_outside_layered_and_single_agent_broadcast() -> None:
    with pytest.raises(ValidationError):
        build_scenario("textcraft_shared_workspace", "knobs_default", {"crafter_count": 1})
    with pytest.raises(ValidationError):
        build_scenario(
            "textcraft_shared_workspace", "knobs_default", {"resource_slack_fraction": 0.2}
        )
    with pytest.raises(ValidationError):
        build_scenario(
            "textcraft_shared_workspace",
            "knobs_layered_pool",
            {"card_view": "private", "pool_agent_count": None, "crafter_count": 1},
        )
