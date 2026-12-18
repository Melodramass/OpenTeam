"""Pool conditions without messaging, and pool agents dealt only part of the recipes."""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from glossogen.runners.communication_protocol import (
    build_full_system_prompt,
    interaction_prompts,
    render_implicit_wake_prompt,
)
from glossogen.scenarios.textcraft_shared_workspace.knobs import SharedWorkspaceKnobs
from glossogen.scenarios.textcraft_shared_workspace.recipe_dealing import deal_recipes
from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.testing.scenario_runtime import assert_round_loop_completed, build_scenario
from glossogen.testing.scripted_agent import ScriptedTurn, ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation

CHANNEL_TOOLS = {"send_message", "read_channel", "list_channels", "get_channel_members"}


def build(overrides: dict[str, Any]) -> TextcraftSharedWorkspaceScenario:
    """The layered v3 pool preset (a 4x3 grid, three agents) with overrides."""
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_layered_pool",
        overrides=overrides,
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def everything_an_agent_reads(scenario: TextcraftSharedWorkspaceScenario) -> str:
    """Every prompt and tool description the first agent is given, joined."""
    agent = scenario.get_agents(default_model="test", default_provider="self-hosted")[0]
    parts = [
        build_full_system_prompt(
            base_prompt=agent.system_prompt,
            role_name=agent.role_name,
            interaction_protocol=agent.interaction_protocol,
            tool_names=agent.tool_names,
        ),
        *interaction_prompts(
            interaction_protocol=agent.interaction_protocol, tool_names=agent.tool_names
        ),
        render_implicit_wake_prompt(package_json="{}", tool_names=agent.tool_names),
        scenario.get_injection(round_number=1, agent_id=agent.agent_id),
        *(tool.description for tool in scenario.get_mcp_tools()),
    ]
    return "\n".join(parts)


def test_without_messaging_no_agent_is_offered_a_way_to_message():
    scenario = build(overrides={"comms_enabled": False})
    for agent in scenario.get_agents(default_model="test", default_provider="self-hosted"):
        assert set(agent.tool_names) == {"act", "observe", "wait", "finish"}
    assert scenario.get_hidden_base_tool_names() == CHANNEL_TOOLS
    assert {tool.name for tool in scenario.get_mcp_tools()} == {"act", "observe", "wait", "finish"}
    text = everything_an_agent_reads(scenario=scenario).lower()
    for word in ("send", "message", "channel", "broadcast", "communicat"):
        assert word not in text


def test_without_messaging_observations_carry_no_message_section():
    scenario = build(overrides={"comms_enabled": False})
    delivery = scenario._public_inbox(agent="crafter_1")  # pyright: ignore[reportPrivateUsage]
    assert delivery.rendered == ""


def test_with_messaging_the_channel_tools_stay():
    scenario = build(overrides={})
    assert scenario.get_hidden_base_tool_names() == frozenset()
    agent = scenario.get_agents(default_model="test", default_provider="self-hosted")[0]
    assert {"send", "wait_for_message"} <= set(agent.tool_names)
    assert "send(text" in everything_an_agent_reads(scenario=scenario)


@pytest.mark.parametrize("holders", [1, 2, 3])
def test_every_recipe_is_dealt_to_that_many_agents_in_even_hands(holders: int):
    scenario = build(overrides={})
    task = scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]
    seats = ["crafter_1", "crafter_2", "crafter_3"]
    hands = deal_recipes(task=task, seats=seats, holders=holders)
    commands = sorted(recipe.command for card in task.cards.values() for recipe in card.recipes)
    for command in commands:
        assert sum(command in hand for hand in hands.values()) == holders
    sizes = [len(hand) for hand in hands.values()]
    assert max(sizes) - min(sizes) <= 1
    assert all(hand == sorted(hand) for hand in hands.values())
    assert deal_recipes(task=task, seats=seats, holders=holders) == hands


def test_a_split_briefing_shows_all_targets_but_only_the_agents_own_recipes():
    full = build(overrides={})
    split = build(overrides={"recipe_holders": 1})
    task = split._tasks[0]  # pyright: ignore[reportPrivateUsage]
    hands = deal_recipes(task=task, seats=split.world.seats, holders=1)
    total = sum(len(hand) for hand in hands.values())
    full_briefing = full.get_injection(round_number=1, agent_id="crafter_1")
    for seat, hand in hands.items():
        briefing = split.get_injection(round_number=1, agent_id=seat)
        assert f"YOUR RECIPES ({len(hand)} of {total})" in briefing
        listed = [line for line in briefing.splitlines() if line.startswith("craft ")]
        assert listed == hand
        targets = briefing.split("TARGETS")[1].splitlines()[1]
        assert targets == full_briefing.split("TARGETS")[1].splitlines()[1]
    agent = split.get_agents(default_model="test", default_provider="self-hosted")[0]
    assert "only its own share of the recipes" in agent.system_prompt
    assert "Any crafter may run any recipe whose exact command it has." in agent.system_prompt


def test_unsplit_pools_render_as_before():
    scenario = build(overrides={})
    briefing = scenario.get_injection(round_number=1, agent_id="crafter_1")
    assert "ALL RECIPES" in briefing
    assert "YOUR RECIPES" not in briefing


@pytest.mark.parametrize(
    "overrides",
    [
        {"recipe_holders": 4},
        {"card_view": "private", "pool_agent_count": None, "recipe_holders": 1},
    ],
)
def test_recipe_holders_needs_a_pool_at_least_that_large(overrides: dict[str, Any]):
    base = build(overrides={}).get_knobs().model_dump()
    with pytest.raises(ValidationError):
        SharedWorkspaceKnobs.model_validate({**base, **overrides})


async def test_a_silent_split_team_crafts_from_its_own_hands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without messaging and with one holder per recipe, each agent runs only what it was dealt."""
    scenario = build(
        overrides={
            "round_count": 1,
            "crafter_count": 2,
            "steps_per_agent": 1,
            "pool_agent_count": 2,
            "dag_cross_edge_density": 0.0,
            "round_time_budget_seconds": -1,
            "comms_enabled": False,
            "recipe_holders": 1,
        }
    )
    task = scenario._tasks[0]  # pyright: ignore[reportPrivateUsage]
    hands = deal_recipes(task=task, seats=scenario.world.seats, holders=1)
    scripts: dict[str, list[ScriptedTurn]] = {
        agent_id: [
            *(ToolTurn(tool_name="act", args={"command": command}) for command in hand),
            ToolTurn(tool_name="finish", args={}),
        ]
        for agent_id, hand in hands.items()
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
    assert resolved["success"]
    dealt = result.of_type(event_type="workspace_recipes_dealt")[0]
    assert dealt["holders"] == 1 and dealt["hands"] == hands
    for action in result.of_type(event_type="workspace_action_executed"):
        assert action["command"] in hands[action["agent_id"]]
        assert "message" not in action["observation"].lower()
