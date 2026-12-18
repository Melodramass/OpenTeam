"""Team-wide budgets: one action pool any agent draws from, and a token pool per round."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.testing.scenario_runtime import assert_round_loop_completed, build_scenario
from glossogen.testing.scripted_agent import ScriptedTurn, ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation

INVENTED = "craft 1 nothing using 1 nowhere"
"""A command no recipe matches: it is rejected but still costs an attempt."""


def build(overrides: dict[str, Any]) -> TextcraftSharedWorkspaceScenario:
    """The layered pool preset: a 4x3 grid, three agents, two attempts per witness step."""
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides=overrides,
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def test_without_the_pool_each_agent_keeps_its_own_share():
    scenario = build(overrides={})
    scenario.world.start(scenario._tasks[0])  # pyright: ignore[reportPrivateUsage]
    assert scenario.world.allowances == {"crafter_1": 8, "crafter_2": 8, "crafter_3": 8}
    for _ in range(8):
        scenario.world.execute("crafter_1", INVENTED)
    _, observation = scenario.world.execute("crafter_1", INVENTED)
    assert observation == "No actions remaining."
    assert scenario.world.terminal_trigger is None


def test_one_agent_may_spend_the_whole_shared_pool():
    scenario = build(overrides={"shared_action_pool": True})
    world = scenario.world
    world.start(scenario._tasks[0])  # pyright: ignore[reportPrivateUsage]
    _, observation = world.execute("crafter_1", INVENTED)
    assert "Team actions remaining: 23." in observation
    for _ in range(22):
        world.execute("crafter_1", INVENTED)
    assert world.terminal_trigger is None
    world.execute("crafter_2", INVENTED)
    assert world.actions == {"crafter_1": 23, "crafter_2": 1, "crafter_3": 0}
    assert world.terminal_trigger == "actions_exhausted"
    _, observation = world.execute("crafter_3", INVENTED)
    assert observation == "Round closed."


def test_the_briefing_names_the_team_total():
    shared = build(overrides={"shared_action_pool": True})
    assert "24 attempts shared by the whole team" in shared.get_injection(1, "crafter_1")
    split = build(overrides={})
    assert "8 attempts for you." in split.get_injection(1, "crafter_1")
    private = build(overrides={"card_view": "private", "pool_agent_count": None})
    private_shared = build(
        overrides={"card_view": "private", "pool_agent_count": None, "shared_action_pool": True}
    )
    assert "6 attempts. No other" in private.get_injection(1, "crafter_1")
    assert "24 attempts shared by the whole team" in private_shared.get_injection(1, "crafter_1")


def test_the_token_pool_allows_its_exact_limit_and_ends_the_round_past_it():
    scenario = build(overrides={"team_token_limit": 1000})
    world = scenario.world
    world.start(scenario._tasks[0])  # pyright: ignore[reportPrivateUsage]
    world.record_model_usage(tokens=600)
    world.record_model_usage(tokens=400)
    assert world.terminal_trigger is None
    world.record_model_usage(tokens=1)
    assert world.terminal_trigger == "team_tokens_exhausted"
    world.start(scenario._tasks[0])  # pyright: ignore[reportPrivateUsage]
    assert world.tokens_used == 0 and world.terminal_trigger is None


def test_a_closed_round_is_not_charged():
    scenario = build(overrides={"team_token_limit": 10})
    world = scenario.world
    world.record_model_usage(tokens=100)
    assert world.tokens_used == 0


async def test_released_responses_are_charged_through_the_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(
        overrides={
            "round_count": 1,
            "crafter_count": 2,
            "steps_per_agent": 1,
            "pool_agent_count": 2,
            "dag_cross_edge_density": 0.0,
            "round_time_budget_seconds": -1,
            "team_token_limit": 1,
        }
    )
    task = scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]
    command = task.witness[0][1]
    # The first response's own prompt already exceeds the one-token pool, so its
    # craft is refused and the round ends on the token pool.
    scripts: dict[str, list[ScriptedTurn]] = {
        agent_id: [
            ToolTurn(tool_name="act", args={"command": command}),
            ToolTurn(tool_name="finish", args={}),
        ]
        for agent_id in ("crafter_1", "crafter_2")
    }
    async with asyncio.timeout(30):
        result = await run_simulation(
            scenario=scenario,
            scripts=scripts,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            phase_timed_out=never_times_out,
        )
    assert_round_loop_completed(result, 1)
    resolved = result.of_type(event_type="workspace_round_resolved")[0]
    assert not resolved["success"]
    assert resolved["trigger"] == "team_tokens_exhausted"
    assert not result.of_type(event_type="workspace_action_executed")
