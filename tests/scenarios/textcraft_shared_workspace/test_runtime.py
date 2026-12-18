"""Real MCP and clock integration, with only model decisions scripted."""

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from glossogen.models.message import SimulationMessage
from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.testing.scenario_runtime import (
    assert_no_agent_crashed,
    assert_round_loop_completed,
    run_rounds,
)
from glossogen.testing.scripted_agent import SayTurn, ToolTurn
from glossogen.testing.simulation_harness import never_times_out, run_simulation
from tests.scenarios.textcraft_shared_workspace.test_workspace import build


async def test_two_round_lifecycle_and_ground_truth(tmp_path, monkeypatch):
    async with asyncio.timeout(30):
        result = await run_rounds(
            "textcraft_shared_workspace",
            "knobs_default",
            2,
            {"interaction_protocol": "workspace_action_v1"},
            tmp_path,
            monkeypatch,
        )
    assert_round_loop_completed(result, 2)
    assert_no_agent_crashed(result)
    assert len(result.of_type(event_type="workspace_task_started")) == 2
    assert len(result.of_type(event_type="workspace_round_resolved")) == 2


async def test_real_act_tool_and_collective_goal_verdict(tmp_path, monkeypatch):
    scenario = build(round_count=1, max_round_duration_seconds=20)
    # A centralized scripted witness validates executability, not decentralized
    # reasoning: any informed actor can execute a valid recipe, as in TextCraft.
    turns = [
        ToolTurn(tool_name="act", args={"command": command})
        for _, command in scenario._tasks[0].witness
    ]
    scripts = {
        "crafter_1": [*turns, SayTurn(text="done")],
        "crafter_2": [SayTurn(text="idle")],
        "crafter_3": [SayTurn(text="idle")],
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
    resolved = result.of_type(event_type="workspace_round_resolved")
    assert resolved[0]["success"]
    actions = result.of_type(event_type="workspace_action_executed")
    assert [a["version"] for a in actions] == list(range(1, 7))
    assert all("Depot now" in a["observation"] for a in actions)


async def test_public_question_wakes_listen_and_bodies_reach_context(tmp_path, monkeypatch):
    scenario = build(round_count=1, max_round_duration_seconds=20)
    witness = [
        ToolTurn(tool_name="act", args={"command": command})
        for _, command in scenario._tasks[0].witness
    ]
    scripts = {
        "crafter_1": [
            ToolTurn(tool_name="read_notifications", args={}),
            ToolTurn(
                tool_name="send_message",
                args={
                    "channel_id": "workspace",
                    "text": "Who can produce r456?",
                    "force": False,
                },
            ),
            ToolTurn(tool_name="listen", args={}),
            *witness,
            SayTurn(text="done"),
        ],
        "crafter_2": [
            ToolTurn(tool_name="read_notifications", args={}),
            ToolTurn(tool_name="listen", args={}),
            ToolTurn(
                tool_name="send_message",
                args={
                    "channel_id": "workspace",
                    "text": "I can produce r456; proceed when it appears.",
                    "force": False,
                },
            ),
            SayTurn(text="done"),
        ],
        "crafter_3": [
            ToolTurn(tool_name="read_notifications", args={}),
            SayTurn(text="done"),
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
    listens = [
        event
        for event in result.of_type(event_type="tool_result_received")
        if event["tool_name"] == "listen"
    ]
    assert any("Who can produce r456?" in str(event["result"]) for event in listens)
    assert any("I can produce r456" in str(event["result"]) for event in listens)
    deliveries = result.of_type(event_type="workspace_message_context_delivered")
    assert {event["agent_id"] for event in deliveries} == {"crafter_1", "crafter_2"}
    assert all(event["delivery_carrier"] == "listen" for event in deliveries)
    assert result.of_type(event_type="workspace_round_resolved")[0]["success"]


async def test_concurrent_tool_calls_commit_and_log_in_order():
    scenario = build(actions_per_agent=40)
    task = scenario._tasks[0]
    scenario.world.start(task)
    actor, command = task.witness[0]
    recipe = scenario.world.state.recipes[command]
    raw, cost = next(iter(recipe.inputs.items()))
    available = task.initial_depot[raw]
    logger = SimpleNamespace(log=AsyncMock())
    scenario._runtime = SimpleNamespace(
        current_round=1,
        event_logger=logger,
        drain_unread_channel_messages=lambda **_: [],
    )
    tool = scenario.get_mcp_tools()[0]
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))

    async def execute():
        token = calling_agent_id.set(actor)
        try:
            return await tool.executor(ctx=ctx, command=command)
        finally:
            calling_agent_id.reset(token)

    observations = await asyncio.gather(*(execute() for _ in range(20)))
    assert sum(text.startswith("Crafted") for text in observations) == available // cost
    assert scenario.world.state.depot[raw] == available % cost
    events = [call.kwargs["event"] for call in logger.log.await_args_list]
    changed = [e.version for e in events if e.delta]
    assert changed == list(range(1, 1 + available // cost))
    assert len(events) == 20


async def test_listen_delivers_public_reply_once_and_costs_one_action():
    scenario = build(actions_per_agent=4)
    scenario.world.start(scenario._tasks[0])
    actor = "crafter_1"
    inbox = [
        SimulationMessage(
            message_id="reply-1",
            channel_id="workspace",
            sender_agent_id="crafter_2",
            sender_display_name="crafter_2",
            text="I produced two r456; you may use one.",
            timestamp=datetime.now(tz=UTC),
            round_number=1,
        )
    ]
    logger = SimpleNamespace(log=AsyncMock())

    def drain_unread_channel_messages(**_):
        delivered = list(inbox)
        inbox.clear()
        return delivered

    async def wait_for_unread_channel_messages(**_):
        return None

    scenario._runtime = SimpleNamespace(
        current_round=1,
        event_logger=logger,
        drain_unread_channel_messages=drain_unread_channel_messages,
        wait_for_unread_channel_messages=wait_for_unread_channel_messages,
    )
    listen = next(tool for tool in scenario.get_mcp_tools() if tool.name == "listen")
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))
    token = calling_agent_id.set(actor)
    try:
        observation = await listen.executor(ctx=ctx)
    finally:
        calling_agent_id.reset(token)

    assert "Listen completed: new public message." in observation
    assert "[round 1; crafter_2 via workspace] I produced two r456; you may use one." in observation
    assert "Depot now" in observation
    assert "Actions remaining: 3" in observation
    assert scenario.world.actions[actor] == 1
    events = [call.kwargs["event"] for call in logger.log.await_args_list]
    assert [event.event_type for event in events] == [
        "workspace_action_executed",
        "workspace_message_context_delivered",
    ]
    assert events[1].message_ids == ["reply-1"]

    act = next(tool for tool in scenario.get_mcp_tools() if tool.name == "act")
    token = calling_agent_id.set(actor)
    try:
        second = await act.executor(ctx=ctx, command="depot")
    finally:
        calling_agent_id.reset(token)
    assert "NEW PUBLIC MESSAGES\nnone" in second
    assert "reply-1" not in second


async def test_act_delivers_unread_public_bodies_without_a_channel_poll():
    scenario = build(actions_per_agent=3)
    scenario.world.start(scenario._tasks[0])
    actor = "crafter_1"
    inbox = [
        SimulationMessage(
            message_id="update-1",
            channel_id="workspace",
            sender_agent_id="crafter_3",
            sender_display_name="crafter_3",
            text="The shared precursor is ready.",
            timestamp=datetime.now(tz=UTC),
            round_number=1,
        )
    ]
    logger = SimpleNamespace(log=AsyncMock())

    def drain_unread_channel_messages(**_):
        delivered = list(inbox)
        inbox.clear()
        return delivered

    scenario._runtime = SimpleNamespace(
        current_round=1,
        event_logger=logger,
        drain_unread_channel_messages=drain_unread_channel_messages,
    )
    act = next(tool for tool in scenario.get_mcp_tools() if tool.name == "act")
    ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))
    token = calling_agent_id.set(actor)
    try:
        observation = await act.executor(ctx=ctx, command="depot")
        repeated = await act.executor(ctx=ctx, command="depot")
    finally:
        calling_agent_id.reset(token)

    assert "[round 1; crafter_3 via workspace] The shared precursor is ready." in observation
    assert "NEW PUBLIC MESSAGES\nnone" in repeated
    deliveries = [
        call.kwargs["event"]
        for call in logger.log.await_args_list
        if call.kwargs["event"].event_type == "workspace_message_context_delivered"
    ]
    assert len(deliveries) == 1
    assert deliveries[0].delivery_carrier == "act"
    assert deliveries[0].message_ids == ["update-1"]


def _imported_inputs(scenario, agent_id):
    """Items an agent's witness steps consume that only another agent produces."""
    task = scenario._tasks[0]
    produced = set(task.initial_depot)
    imported = []
    for actor, command in task.witness:
        if actor != agent_id:
            continue
        recipe = scenario.world.state.recipes[command] if scenario.world.state else None
        if recipe is None:
            recipe = next(
                r for card in task.cards.values() for r in card.recipes if r.command == command
            )
        for item in recipe.inputs:
            if item not in produced and item not in imported:
                imported.append(item)
        produced.add(recipe.output)
    return imported


async def test_v3_agents_park_on_conditions_and_wake_with_context(tmp_path, monkeypatch):
    """Explicit and implicit waits, receipts with context, and a done wake for parked agents."""
    scenario = build(
        round_count=1,
        max_round_duration_seconds=20,
        interaction_protocol="workspace_action_v3",
    )
    task = scenario._tasks[0]
    own_steps = {
        agent_id: [
            ToolTurn(tool_name="act", args={"command": command})
            for actor, command in task.witness
            if actor == agent_id
        ]
        for agent_id in task.cards
    }
    scripts = {}
    for agent_id in task.cards:
        turns = [ToolTurn(tool_name="read_notifications", args={})]
        imported = _imported_inputs(scenario, agent_id)
        if agent_id == "crafter_1":
            # Pseudo commands are refused for free, and observe is free.
            turns.append(ToolTurn(tool_name="act", args={"command": "depot"}))
            turns.append(ToolTurn(tool_name="observe", args={}))
        if agent_id == "crafter_3":
            turns.append(ToolTurn(tool_name="send", args={"text": "Starting; ping me if blocked."}))
        if imported:
            turns.append(
                ToolTurn(
                    tool_name="wait",
                    args={"until": {"depot_at_least": {imported[0]: 1}}, "deadline_s": None},
                )
            )
        turns.extend(own_steps[agent_id])
        turns.append(SayTurn(text="my part is done"))
        scripts[agent_id] = turns
    async with asyncio.timeout(60):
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
    assert resolved["success"], resolved
    # A rejected pseudo command costs nothing; observe costs nothing.
    assert resolved["actions_used"]["crafter_1"] == len(own_steps["crafter_1"])
    depot_result = next(
        e["result"]
        for e in result.of_type(event_type="tool_result_received")
        if e["tool_name"] == "act" and e["arguments"].get("command") == "depot"
    )
    assert "observe()" in depot_result
    observe_result = next(
        e["result"]
        for e in result.of_type(event_type="tool_result_received")
        if e["tool_name"] == "observe"
    )
    assert "Depot now" in observe_result

    registered = result.of_type(event_type="wait_registered")
    resumed = result.of_type(event_type="agent_resumed")
    explicit = [e for e in registered if not e["implicit"]]
    assert {e["agent_id"] for e in explicit} == {
        agent_id for agent_id in task.cards if _imported_inputs(scenario, agent_id)
    }
    assert all("depot_at_least" in e["until"] for e in explicit)
    assert len(resumed) == len(registered)
    by_wait = {e["wait_id"]: e for e in resumed}
    for e in explicit:
        wake = by_wait[e["wait_id"]]
        assert "workspace_condition" in wake["wake_reasons"]
        assert "Depot now" in wake["wake_package"]["workspace"]
    # Every agent ended in text, was parked implicitly, and was woken by done.
    implicit = [e for e in registered if e["implicit"]]
    assert {e["agent_id"] for e in implicit} == set(task.cards)
    final = [by_wait[e["wait_id"]] for e in implicit]
    assert all(w["terminated"] and "lifecycle" in w["wake_reasons"] for w in final)
    assert all("done" in w["lifecycle_types"] for w in final)

    # The v3 send receipt carries the workspace and is charged.
    send_results = [
        e for e in result.of_type(event_type="tool_result_received") if e["tool_name"] == "send"
    ]
    assert len(send_results) == 1
    receipt = send_results[0]["result"]
    assert '"status": "sent"' in receipt and "Depot now" in receipt
    assert resolved["characters_used"] == len("Starting; ping me if blocked.")
    # The message reached both other agents through some tool result.
    deliveries = result.of_type(event_type="workspace_message_context_delivered")
    delivered_to = {e["agent_id"] for e in deliveries}
    assert delivered_to == {"crafter_1", "crafter_2"}
    assert {e["delivery_carrier"] for e in deliveries} <= {"act", "observe", "send", "wake"}

    # One usage record per model request: every scripted turn was one request.
    completed = result.of_type(event_type="model_request_completed")
    assert len(completed) == sum(len(turns) for turns in scripts.values())
    assert all(e["cycle"] >= 1 and e["request_index"] >= 1 for e in completed)
    # No parked agent polled: read_notifications only at startup.
    polls = result.tool_calls(tool_name="read_notifications")
    assert len(polls) == len(task.cards)


async def test_v3_round_ends_when_every_agent_waits_without_a_deadline(tmp_path, monkeypatch):
    """Nobody can act or speak once all are parked, so the round ends without its timeout."""
    scenario = build(
        round_count=1,
        max_round_duration_seconds=20,
        interaction_protocol="workspace_action_v3",
    )
    scripts = {
        agent_id: [
            ToolTurn(tool_name="read_notifications", args={}),
            ToolTurn(
                tool_name="wait",
                args={"until": {"any_new_public_message": True}, "deadline_s": None},
            ),
        ]
        for agent_id in scenario._tasks[0].cards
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
    assert resolved["trigger"] == "all_agents_waiting"
    assert not resolved["success"]
    # The parked agents were woken by the run's end, not by a deadline.
    resumed = result.of_type(event_type="agent_resumed")
    assert all("deadline" not in event["wake_reasons"] for event in resumed)


@pytest.mark.parametrize("round_count", [1, 2])
async def test_finish_is_a_round_claim_and_next_round_still_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, round_count: int
) -> None:
    scenario = build(round_count=round_count, interaction_protocol="workspace_action_v3")
    scripts = {
        agent_id: [ToolTurn(tool_name="read_notifications", args={})]
        + [ToolTurn(tool_name="finish", args={}) for _ in range(round_count)]
        for agent_id in [agent.agent_id for agent in scenario.get_agents("test", "self-hosted")]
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
    assert_round_loop_completed(result, round_count)
    outcomes = result.of_type(event_type="workspace_round_resolved")
    assert len(outcomes) == round_count
    assert all(e["trigger"] == "all_agents_finished" and not e["success"] for e in outcomes)


async def test_wait_for_message_tool_suspends_and_finishes_round(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario = build(round_count=1, interaction_protocol="workspace_action_v3")
    scripts = {
        agent_id: [
            ToolTurn(tool_name="read_notifications", args={}),
            ToolTurn(tool_name="wait_for_message", args={}),
        ]
        for agent_id in [agent.agent_id for agent in scenario.get_agents("test", "self-hosted")]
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
    assert (
        result.of_type(event_type="workspace_round_resolved")[0]["trigger"] == "all_agents_waiting"
    )
