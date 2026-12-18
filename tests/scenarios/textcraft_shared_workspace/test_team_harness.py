"""The team harness in TextCraft: bash in a private clone, board / know records, team updates."""

import asyncio
import json
from pathlib import Path

import pytest

from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.testing.scenario_runtime import assert_no_agent_crashed, build_scenario
from glossogen.testing.scripted_agent import ScriptedTurn, ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation

HARNESS: dict[str, object] = {
    "round_count": 1,
    "crafter_count": 2,
    "steps_per_agent": 1,
    "pool_agent_count": 2,
    "dag_cross_edge_density": 0.0,
    "round_time_budget_seconds": -1,
    "virtual_clock": True,
    "team_harness": True,
    "skill_mode": "off",
}


def build(overrides: dict[str, object]) -> TextcraftSharedWorkspaceScenario:
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides={**HARNESS, **overrides},
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def test_prompt_and_tools_follow_the_channels() -> None:
    team = build(overrides={})
    prompt = team.get_agents(default_model="m", default_provider="p")[0].system_prompt
    assert "board claim" in prompt and "know fact" in prompt
    assert "no automatic recipe notebook" not in prompt
    assert {"bash"} <= {tool.name for tool in team.get_mcp_tools()}
    solo = build(
        overrides={
            "pool_agent_count": 1,
            "comms_enabled": False,
            "team_channels": ["knowledge", "git"],
            "skill_mode": "progressive",
        }
    )
    solo_prompt = solo.get_agents(default_model="m", default_provider="p")[0].system_prompt
    assert "board" not in solo_prompt
    assert "load_skill" in {tool.name for tool in solo.get_mcp_tools()}


async def test_records_reach_the_teammate_through_tool_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(overrides={})
    scenario.set_run_dir(run_dir=tmp_path)
    command = scenario._tasks[0].witness[0][1]  # pyright: ignore[reportPrivateUsage]
    scripts: dict[str, list[ScriptedTurn]] = {
        "crafter_1": [
            ToolTurn(
                tool_name="bash",
                args={
                    "command": 'board claim first "craft the first step"; '
                    'know fact recipe "inputs are listed" --evidence "briefing"'
                },
            ),
            ToolTurn(tool_name="act", args={"command": command}),
            ToolTurn(tool_name="finish", args={}),
        ],
        "crafter_2": [
            ToolTurn(tool_name="observe", args={}),
            ToolTurn(
                tool_name="bash",
                args={"command": "board claim first mine; echo rc=$?; touch /workspace/.team/x"},
            ),
            ToolTurn(tool_name="finish", args={}),
        ],
    }
    async with asyncio.timeout(60):
        result = await run_simulation(
            scenario=scenario,
            scripts=scripts,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            phase_timed_out=never_times_out,
        )
    assert_no_agent_crashed(result)
    seen = "\n".join(
        str(e.get("result", ""))
        for e in result.of_type(event_type="tool_result_received")
        if e.get("agent_id") == "crafter_2"
    )
    assert "held by crafter_1" in seen
    assert "Read-only file system" in seen
    records = [
        json.loads(line) for line in (tmp_path / "team_log_round_1.jsonl").read_text().splitlines()
    ]
    assert [r["kind"] for r in records] == ["claim", "fact"]


async def test_attach_mode_runs_the_command_and_shows_the_skill(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(overrides={"skill_mode": "attach"})
    scenario.set_run_dir(run_dir=tmp_path)
    scripts: dict[str, list[ScriptedTurn]] = {
        "crafter_1": [
            ToolTurn(
                tool_name="bash", args={"command": 'board claim first "craft the first step"'}
            ),
            ToolTurn(tool_name="finish", args={}),
        ],
        "crafter_2": [ToolTurn(tool_name="finish", args={})],
    }
    async with asyncio.timeout(60):
        result = await run_simulation(
            scenario=scenario,
            scripts=scripts,
            tmp_path=tmp_path,
            monkeypatch=monkeypatch,
            phase_timed_out=never_times_out,
        )
    assert_no_agent_crashed(result)
    seen = "\n".join(
        str(e.get("result", ""))
        for e in result.of_type(event_type="tool_result_received")
        if e.get("agent_id") == "crafter_1"
    )
    assert "claimed first" in seen
    assert "SKILL board:" in seen
    assert "action_executed" not in seen
