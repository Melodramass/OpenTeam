"""Simulated API latency through the real runner, MCP tools and scenario."""

import asyncio
from pathlib import Path

import pytest

from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.testing.scenario_runtime import (
    assert_no_agent_crashed,
    assert_round_loop_completed,
    build_scenario,
)
from glossogen.testing.scripted_agent import ScriptedTurn, ToolTurn
from glossogen.testing.simulation_harness import (
    SimulationResult,
    never_times_out,
    run_simulation,
)

VIRTUAL: dict[str, object] = {
    "round_count": 1,
    "crafter_count": 2,
    "steps_per_agent": 1,
    "pool_agent_count": 2,
    "dag_cross_edge_density": 0.0,
    "round_time_budget_seconds": -1,
    "virtual_clock": True,
    "virtual_base_latency_s": 1.0,
    "virtual_output_tokens_per_second": 10.0,
}


def build(overrides: dict[str, object]) -> TextcraftSharedWorkspaceScenario:
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides={**VIRTUAL, **overrides},
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def witness_commands(scenario: TextcraftSharedWorkspaceScenario) -> list[str]:
    task = scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]
    return [command for _, command in task.witness]


async def test_effects_follow_simulated_latency_not_arrival_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(overrides={})
    commands = witness_commands(scenario=scenario)
    long_message = " ".join(f"word{index}" for index in range(300))
    # crafter_1 first writes a long message, so its craft lands late in virtual
    # time; crafter_2 crafts at once. The scripted model answers both instantly.
    scripts: dict[str, list[ScriptedTurn]] = {
        "crafter_1": [
            ToolTurn(tool_name="send", args={"text": long_message}),
            ToolTurn(tool_name="act", args={"command": commands[1]}),
            ToolTurn(tool_name="finish", args={}),
        ],
        "crafter_2": [
            ToolTurn(tool_name="act", args={"command": commands[0]}),
            ToolTurn(tool_name="finish", args={}),
        ],
    }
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

    releases = result.of_type(event_type="virtual_request_released")
    by_agent: dict[str, list[dict[str, object]]] = {}
    for release in releases:
        by_agent.setdefault(str(release["agent_id"]), []).append(release)
    for steps in by_agent.values():
        for earlier, later in zip(steps, steps[1:], strict=False):
            # A request starts once the previous step ran, or later if the agent parked.
            assert float(str(later["started_at_s"])) >= float(str(earlier["completed_at_s"]))
    send, act = by_agent["crafter_1"][:2]
    message_sent_at = send["completed_at_s"]
    assert send["started_at_s"] == 0.0
    assert isinstance(message_sent_at, float) and message_sent_at > 20.0
    # The craft request followed the send within one cycle, with no gap.
    assert act["started_at_s"] == message_sent_at

    actions = result.of_type(event_type="workspace_action_executed")
    assert [action["agent_id"] for action in actions] == ["crafter_2", "crafter_1"]
    times = [action["virtual_time_s"] for action in actions]
    assert times == sorted(times)
    assert times[0] < message_sent_at < times[1]

    resolved = result.of_type(event_type="workspace_round_resolved")[0]
    assert resolved["success"]
    assert resolved["virtual_elapsed_seconds"] == times[1]


async def test_virtual_round_limit_ends_the_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(overrides={"virtual_round_seconds": 5.0})
    commands = witness_commands(scenario=scenario)
    long_message = " ".join(f"word{index}" for index in range(300))
    scripts: dict[str, list[ScriptedTurn]] = {
        "crafter_1": [
            ToolTurn(tool_name="send", args={"text": long_message}),
            ToolTurn(tool_name="act", args={"command": commands[1]}),
            ToolTurn(tool_name="finish", args={}),
        ],
        "crafter_2": [
            ToolTurn(tool_name="act", args={"command": commands[0]}),
            ToolTurn(tool_name="finish", args={}),
        ],
    }
    async with asyncio.timeout(30):
        result = await run_simulation(
            scenario=scenario,
            scripts=scripts,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            phase_timed_out=never_times_out,
        )
    assert not result.of_type(event_type="agent_run_cycle_failed")
    # crafter_1's send would complete at 31.3s, after the round and the run had
    # ended; the clock releases it at shutdown and its calls are refused.
    assert [tool for tool, _ in result.failed_tool_calls()] == ["send", "act"]
    assert_round_loop_completed(result, 1)
    resolved = result.of_type(event_type="workspace_round_resolved")[0]
    assert not resolved["success"]
    assert resolved["trigger"] == "virtual_round_timeout"
    assert resolved["virtual_elapsed_seconds"] == 5.0
    actions = result.of_type(event_type="workspace_action_executed")
    assert [action["agent_id"] for action in actions] == ["crafter_2"]


def test_virtual_clock_knobs_are_v3_only() -> None:
    with pytest.raises(ValueError):
        build(overrides={"interaction_protocol": "workspace_action_v2"})
    with pytest.raises(ValueError):
        build(overrides={"virtual_clock": False, "virtual_round_seconds": 5.0})


async def run_crafts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: bool
) -> SimulationResult:
    """Two independent 20 s crafts, by two agents or both by one."""
    overrides: dict[str, object] = {"craft_duration_s": 20.0}
    if not split:
        overrides.update(pool_agent_count=1, comms_enabled=False)
    scenario = build(overrides=overrides)
    first, second = witness_commands(scenario=scenario)
    scripts: dict[str, list[ScriptedTurn]] = {
        "crafter_1": [
            ToolTurn(tool_name="act", args={"command": first}),
            ToolTurn(tool_name="act", args={"command": second}),
            ToolTurn(tool_name="finish", args={}),
        ]
    }
    if split:
        scripts = {
            "crafter_1": [
                ToolTurn(tool_name="act", args={"command": first}),
                ToolTurn(tool_name="finish", args={}),
            ],
            "crafter_2": [
                ToolTurn(tool_name="act", args={"command": second}),
                ToolTurn(tool_name="finish", args={}),
            ],
        }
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
    return result


@pytest.mark.parametrize("split", [True, False])
async def test_timed_crafts_overlap_across_agents_and_queue_within_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, split: bool
) -> None:
    result = await run_crafts(tmp_path=tmp_path, monkeypatch=monkeypatch, split=split)
    starts = result.of_type(event_type="workspace_action_executed")
    landings = result.of_type(event_type="workspace_craft_completed")
    assert len(starts) == len(landings) == 2
    # A start takes the inputs and adds nothing; the landing adds the output.
    assert all(count < 0 for start in starts for count in start["delta"].values())
    assert all(count > 0 for landing in landings for count in landing["delta"].values())
    assert all(landing["virtual_time_s"] - landing["started_at_s"] == 20.0 for landing in landings)
    resolved = result.of_type(event_type="workspace_round_resolved")[0]
    assert resolved["success"]
    makespan = resolved["virtual_elapsed_seconds"]
    assert makespan == max(landing["virtual_time_s"] for landing in landings)
    if split:
        assert 20.0 < makespan < 25.0
    else:
        assert makespan > 40.0


def test_craft_duration_needs_the_virtual_clock() -> None:
    with pytest.raises(ValueError):
        build(overrides={"virtual_clock": False, "craft_duration_s": 10.0})
