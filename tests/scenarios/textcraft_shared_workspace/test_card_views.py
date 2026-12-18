"""Private cards against a public pool: what each briefing shows and how budgets split."""

import asyncio
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from glossogen.scenarios.textcraft_shared_workspace.scenario import (
    TextcraftSharedWorkspaceScenario,
)
from glossogen.testing.scenario_runtime import (
    assert_no_agent_crashed,
    assert_round_loop_completed,
    build_scenario,
)
from glossogen.testing.scripted_agent import SayTurn, ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation

POOL: dict[str, object] = {"card_view": "pool"}
SOLO: dict[str, object] = {
    "card_view": "pool",
    "pool_agent_count": 1,
    "comms_enabled": False,
    "round_time_budget_seconds": 0,
}


def build(overrides: dict[str, object]) -> TextcraftSharedWorkspaceScenario:
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_hybrid_v3",
        overrides={"round_count": 2, **overrides},
    )
    assert isinstance(scenario, TextcraftSharedWorkspaceScenario)
    return scenario


def agent_ids(scenario: TextcraftSharedWorkspaceScenario) -> list[str]:
    return [
        agent.agent_id for agent in scenario.get_agents(default_model="m", default_provider="x")
    ]


def test_every_pool_agent_gets_the_same_unassigned_briefing():
    scenario = build(overrides=POOL)
    task = scenario._tasks[0]
    briefings = {
        agent_id: scenario.get_injection(round_number=1, agent_id=agent_id)
        for agent_id in agent_ids(scenario)
    }
    assert len(set(briefings.values())) == 1
    briefing = next(iter(briefings.values()))
    commands = [recipe.command for card in task.cards.values() for recipe in card.recipes]
    assert all(card.target in briefing for card in task.cards.values())
    assert all(command in briefing for command in commands)
    # Sorted, not grouped by card, so the listing does not suggest a division of work.
    listed = [line for line in briefing.splitlines() if line.startswith("craft ")]
    assert listed == sorted(commands)
    assert "YOUR COMPLETE LOCAL RECIPES" not in briefing
    assert "Crafter" not in briefing
    system = scenario.get_agents(default_model="m", default_provider="x")[0].system_prompt
    assert "No target\nor recipe is assigned to anyone" in system
    assert "private targets" not in system


def test_a_single_agent_is_a_pool_of_one_with_the_team_budget():
    scenario = build(overrides=SOLO)
    assert agent_ids(scenario) == ["crafter_1"]
    task = scenario._tasks[0]
    briefing = scenario.get_injection(round_number=1, agent_id="crafter_1")
    assert "You are the only crafter." in briefing
    assert f"{40 * len(task.cards)} attempts for you." in briefing
    system = scenario.get_agents(default_model="m", default_provider="x")[0].system_prompt
    assert "You are the only crafter" in system
    assert "other agents also need" not in system


@pytest.mark.parametrize("agent_count", [1, 2, 5, 7])
def test_a_pool_can_have_any_number_of_agents_sharing_the_team_budget(agent_count: int):
    overrides: dict[str, object] = {**POOL, "pool_agent_count": agent_count}
    if agent_count == 1:
        overrides = {**SOLO}
    scenario = build(overrides=overrides)
    assert agent_ids(scenario) == [f"crafter_{i + 1}" for i in range(agent_count)]
    task = scenario._tasks[0]
    scenario.world.start(task)
    allowances = scenario.world.allowances
    assert sum(allowances.values()) == 40 * len(task.cards)
    assert max(allowances.values()) - min(allowances.values()) <= 1
    for agent_id, allowance in allowances.items():
        briefing = scenario.get_injection(round_number=1, agent_id=agent_id)
        assert f"{allowance} attempts for you." in briefing


def test_pool_crafts_complete_no_designated_dependency():
    """The dependency edges name cards; pool agents are not cards."""
    scenario = build(overrides=POOL)
    task = scenario._tasks[0]
    scenario.world.start(task)
    for index, (_, command) in enumerate(task.witness):
        seat = scenario.world.seats[index % len(scenario.world.seats)]
        record, _ = scenario.world.execute(agent=seat, command=command)
        assert record is not None and record.accepted
    state = scenario.world.state
    assert state is not None and state.solved
    assert state.completed_dependencies == set()
    scenario.world.closed = True
    resolved = scenario._result(round_number=1, trigger="test")
    assert resolved.dependencies_total == 0


def test_actions_per_witness_step_sets_budgets_from_the_task():
    private = build(overrides={"actions_per_witness_step": 1.5})
    for task in private._tasks:
        per_card = math.ceil(1.5 * len(task.witness) / len(task.cards))
        private.world.start(task)
        assert private.world.allowances == dict.fromkeys(task.cards, per_card)
    solo = build(overrides={**SOLO, "actions_per_witness_step": 1.5})
    task = solo._tasks[0]
    solo.world.start(task)
    per_card = math.ceil(1.5 * len(task.witness) / len(task.cards))
    assert solo.world.allowances == {"crafter_1": per_card * len(task.cards)}


@pytest.mark.parametrize(
    "overrides",
    [
        {"pool_agent_count": 2},
        {"card_view": "pool", "pool_agent_count": 1},
        {**POOL, "prompt_variant": "mechanics_v1"},
        {**POOL, "prompt_variant": "inference_v2"},
    ],
)
def test_meaningless_combinations_are_refused(overrides: dict[str, object]):
    with pytest.raises(ValidationError):
        build(overrides=overrides)


def test_private_cards_show_nothing_of_the_others():
    scenario = build(overrides={})
    task = scenario._tasks[0]
    briefing = scenario.get_injection(round_number=1, agent_id="crafter_1")
    assert "No other agent's card is included here." in briefing
    for card_id, card in task.cards.items():
        if card_id != "crafter_1":
            assert not any(recipe.command in briefing for recipe in card.recipes)


async def test_a_single_agent_solves_the_task_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(overrides={**SOLO, "round_count": 1, "max_round_duration_seconds": 20})
    witness = [
        ToolTurn(tool_name="act", args={"command": command})
        for _, command in scenario._tasks[0].witness
    ]
    scripts = {
        "crafter_1": [
            ToolTurn(tool_name="read_notifications", args={}),
            *witness,
            SayTurn(text="done"),
        ]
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
    resolved = result.of_type(event_type="workspace_round_resolved")[0]
    assert resolved["success"]
    assert resolved["trigger"] == "all_private_targets_satisfied"
    assert resolved["actions_used"] == {"crafter_1": len(witness)}
