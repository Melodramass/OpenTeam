"""Reversible crafting: full refunds, withdrawn dependencies, and the knob that gates it."""

import asyncio
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from glossogen.runners.communication_protocol import build_full_system_prompt
from glossogen.scenarios.textcraft_shared_workspace.scenario import TextcraftSharedWorkspaceScenario
from glossogen.scenarios.textcraft_shared_workspace.state import UNCRAFT_PREFIX, DepotState
from glossogen.scenarios.textcraft_shared_workspace.tasks import (
    Family,
    WorkspaceTask,
    generate_task,
)
from glossogen.testing.scenario_runtime import (
    assert_no_agent_crashed,
    assert_round_loop_completed,
    build_scenario,
)
from glossogen.testing.scripted_agent import ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation


def build(preset: str, overrides: dict[str, Any]) -> TextcraftSharedWorkspaceScenario:
    """A shipped preset with overrides, typed as this scenario."""
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace", preset_name=preset, overrides=overrides
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def reversible_state(task: WorkspaceTask) -> DepotState:
    """A private-card depot with uncrafting enabled."""
    return DepotState(
        task=task,
        seats=list(task.cards),
        track_dependencies=True,
        uncraft_enabled=True,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )


def first_handoff(task: WorkspaceTask, state: DepotState) -> tuple[str, str]:
    """Play the witness until a step completes a designated edge; return that step."""
    for actor, command in task.witness:
        assert state.step(actor, command).accepted
        if state.completed_dependencies:
            return actor, command
    raise AssertionError("witness completes no dependency")


def test_uncraft_removes_the_full_output_and_returns_every_input():
    task = generate_task(42, "chain")
    state = reversible_state(task=task)
    actor, command = task.witness[0]
    recipe = state.recipes[command]
    state.step(actor, command)
    other = next(seat for seat in task.cards if seat != actor)
    result = state.step(other, UNCRAFT_PREFIX + command)
    assert result.accepted
    assert +state.depot == Counter(task.initial_depot)
    assert result.delta == {**recipe.inputs, recipe.output: -recipe.count}
    assert state.version == 2
    assert result.observation.startswith(f"Uncrafted {recipe.count} {recipe.output} back into")


def test_a_completed_dependency_stays_completed_after_its_craft_is_undone():
    task = generate_task(42, "chain")
    state = reversible_state(task=task)
    actor, command = first_handoff(task=task, state=state)
    carried = set(state.completed_dependencies)
    assert state.step(actor, UNCRAFT_PREFIX + command).accepted
    assert state.completed_dependencies == carried


def test_uncraft_goes_back_one_step_to_the_intermediate_not_to_raw_material():
    task = generate_task(42, "chain")
    state = reversible_state(task=task)
    crafted: set[str] = set()
    for actor, command in task.witness:
        recipe = state.recipes[command]
        if crafted & set(recipe.inputs):
            before = dict(state.depot)
            assert state.step(actor, command).accepted
            assert state.step(actor, UNCRAFT_PREFIX + command).accepted
            # Exactly the depot before this craft: the intermediate is back, and the
            # raw material spent making it is not.
            assert {k: v for k, v in state.depot.items() if v or k in before} == before
            return
        assert state.step(actor, command).accepted
        crafted.add(recipe.output)
    raise AssertionError("witness has no craft consuming an intermediate")


@pytest.mark.parametrize("family", ["chain", "fork_join"])
def test_undoing_and_redoing_every_craft_still_solves_with_every_dependency(family: Family):
    for seed in range(20):
        task = generate_task(seed, family)
        state = reversible_state(task=task)
        for actor, command in task.witness:
            assert state.step(actor, command).accepted
            assert state.step(actor, UNCRAFT_PREFIX + command).accepted
            assert state.step(actor, command).accepted
        assert state.solved
        assert state.completed_dependencies == set(task.dependencies)
        assert all(state.depot[item] == 0 for item in task.initial_depot)


def test_uncraft_fails_without_an_earlier_craft_and_still_changes_nothing():
    task = generate_task(42, "chain")
    state = reversible_state(task=task)
    actor, command = task.witness[0]
    before = dict(state.depot)
    result = state.step(actor, UNCRAFT_PREFIX + command)
    assert not result.accepted
    assert result.observation == "Uncraft failed: not enough crafted output."
    assert dict(state.depot) == before
    assert state.version == 0


def test_uncraft_fails_once_a_downstream_craft_consumed_the_output():
    task = generate_task(42, "chain")
    state = reversible_state(task=task)
    producer_command = task.witness[0][1]
    output = state.recipes[producer_command].output
    for actor, command in task.witness[:2]:
        assert state.step(actor, command).accepted
    assert state.depot[output] < state.recipes[producer_command].count
    assert not state.step(task.witness[0][0], UNCRAFT_PREFIX + producer_command).accepted


def test_uncraft_of_an_unknown_recipe_is_an_invalid_command():
    task = generate_task(42, "chain")
    state = reversible_state(task=task)
    result = state.step(task.witness[0][0], "uncraft craft 1 fake using 1 fake")
    assert not result.accepted
    assert result.observation.startswith("Invalid command.")


def test_disabled_uncraft_is_rejected_like_any_invented_command():
    task = generate_task(42, "chain")
    state = DepotState(
        task=task,
        seats=list(task.cards),
        track_dependencies=True,
        uncraft_enabled=False,
        recipe_reveal="full",
        depot_view="full",
        team_feed=False,
    )
    actor, command = task.witness[0]
    state.step(actor, command)
    result = state.step(actor, UNCRAFT_PREFIX + command)
    assert not result.accepted
    assert result.observation.startswith("Invalid command. Use an exact crafting command")


def test_an_uncraft_attempt_costs_one_action():
    scenario = build(preset="knobs_hybrid_v3_uncraft", overrides={})
    task = scenario._tasks[0]
    scenario.world.start(task)
    actor, command = task.witness[0]
    scenario.world.execute(actor, UNCRAFT_PREFIX + command)
    assert scenario.world.actions[actor] == 1


def test_uncraft_is_written_for_the_v3_protocol_only():
    with pytest.raises(ValueError, match="uncraft_enabled"):
        build(
            preset="knobs_default",
            overrides={"interaction_protocol": "workspace_action_v2", "uncraft_enabled": True},
        )


def test_only_the_uncraft_preset_describes_uncrafting():
    for preset, described in (("knobs_hybrid_v3", False), ("knobs_hybrid_v3_uncraft", True)):
        scenario = build(preset=preset, overrides={})
        agent = scenario.get_agents("test", "self-hosted")[0]
        prompt = build_full_system_prompt(
            agent.system_prompt, agent.role_name, agent.interaction_protocol, agent.tool_names
        )
        act = next(tool for tool in scenario.get_mcp_tools() if tool.name == "act")
        assert ("uncraft " in prompt) == described
        assert ("uncraft " in act.description) == described


async def test_real_act_tool_crafts_uncrafts_and_recrafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(
        preset="knobs_hybrid_v3_uncraft",
        overrides={"round_count": 1, "max_round_duration_seconds": 20},
    )
    task = scenario._tasks[0]
    actor, command = task.witness[0]
    agents = [agent.agent_id for agent in scenario.get_agents("test", "self-hosted")]
    scripts = {agent_id: [ToolTurn(tool_name="read_notifications", args={})] for agent_id in agents}
    scripts[actor] += [
        ToolTurn(tool_name="act", args={"command": command}),
        ToolTurn(tool_name="act", args={"command": UNCRAFT_PREFIX + command}),
        ToolTurn(tool_name="act", args={"command": command}),
    ]
    for agent_id in agents:
        scripts[agent_id].append(ToolTurn(tool_name="finish", args={}))
    async with asyncio.timeout(30):
        result = await run_simulation(
            scenario=scenario,
            scripts=scripts,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            phase_timed_out=never_times_out,
        )
    assert_no_agent_crashed(result)
    assert_round_loop_completed(result, 1)
    actions = result.of_type(event_type="workspace_action_executed")
    assert [a["command"] for a in actions] == [command, UNCRAFT_PREFIX + command, command]
    assert all(a["accepted"] for a in actions)
    assert [a["version"] for a in actions] == [1, 2, 3]
    assert {k: v for k, v in actions[1]["depot"].items() if v} == task.initial_depot
    resolved = result.of_type(event_type="workspace_round_resolved")[0]
    assert resolved["actions_used"][actor] == 3
