"""A send_message result never marks a public message read without delivering it.

The read position is one count per channel, so a successful send that moves it
past the sender's own message also passes every message the sender had not
seen. These tests drive the real tool against a real runtime, calling the tool
functions directly so the order of sends is the test's, not the scheduler's.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest

from glossogen.llm.token_counter import TokenCounter
from glossogen.runtime.activity_notification import DoneNotification
from glossogen.runtime.agent_session import AgentSession
from glossogen.runtime.mcp_tools import register_tools
from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.runtime.scenario_world import WorldContext
from glossogen.runtime.simulation_state import SimulationRuntime
from glossogen.testing.scenario_runtime import build_scenario


class RecordingMcp:
    """Collects tool functions the way FastMCP registers them."""

    def __init__(self) -> None:
        self.tools: dict[str, Any] = {}

    def tool(self, name: str, description: str) -> Any:
        _ = description

        def register(fn: Any) -> Any:
            self.tools[name] = fn
            return fn

        return register


class RecordingLogger:
    """Keeps logged events in memory."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    async def log(self, event: Any) -> None:
        self.events.append(event)


class WordCounter(TokenCounter):
    """Counts words, so no provider is contacted."""

    async def _count_impl(self, text: str) -> int:
        return len(text.split())


class Wired:
    """A started round of the workspace scenario with its MCP tools registered."""

    def __init__(
        self, tools: dict[str, Any], logger: RecordingLogger, runtime: SimulationRuntime
    ) -> None:
        self.tools = tools
        self.logger = logger
        self.runtime = runtime

    async def call(self, agent_id: str, tool_name: str, **arguments: Any) -> Any:
        token = calling_agent_id.set(agent_id)
        try:
            ctx = SimpleNamespace(request_context=SimpleNamespace(request=None))
            return await self.tools[tool_name](ctx=ctx, **arguments)
        finally:
            calling_agent_id.reset(token)

    def deliveries(self, agent_id: str) -> list[Any]:
        return [
            event
            for event in self.logger.events
            if event.event_type == "workspace_message_context_delivered"
            and event.agent_id == agent_id
        ]


def local_token_counter(provider: str, model: str) -> TokenCounter:
    """Stand in for the provider-backed counter."""
    _ = provider, model
    return WordCounter()


async def wire(protocol: str, monkeypatch: pytest.MonkeyPatch) -> Wired:
    monkeypatch.setattr(
        "glossogen.runtime.simulation_state.create_token_counter",
        local_token_counter,
    )
    scenario = build_scenario(
        scenario_name="textcraft_shared_workspace",
        preset_name="knobs_default",
        overrides={"round_count": 1, "interaction_protocol": protocol},
    )
    agents = scenario.get_agents("test", "self-hosted")
    sessions = {agent.agent_id: AgentSession(agent_id=agent.agent_id) for agent in agents}
    logger = RecordingLogger()
    world_context = WorldContext(
        agent_sessions=sessions,
        event_logger=logger,  # type: ignore[arg-type]
    )
    runtime = SimulationRuntime(
        scenario=scenario,
        channels=scenario.get_channels(),
        event_logger=logger,  # type: ignore[arg-type]
        agent_sessions=sessions,
        agent_tool_allowlists={agent.agent_id: frozenset(agent.tool_names) for agent in agents},
        world_context=world_context,
        agent_configs=agents,
        simulation_start_time=datetime.now(tz=UTC),
    )
    scenario.bind_runtime(runtime=runtime)
    await scenario.on_round_advanced(round_number=1)
    mcp = RecordingMcp()
    register_tools(mcp=mcp, runtime=runtime)  # type: ignore[arg-type]
    return Wired(tools=mcp.tools, logger=logger, runtime=runtime)


async def test_a_forced_v2_send_returns_the_messages_it_marks_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(protocol="workspace_action_v2", monkeypatch=monkeypatch)
    await wired.call(
        "crafter_2", "send_message", channel_id="workspace", text="I need r1", force=False
    )

    result = await wired.call(
        "crafter_1", "send_message", channel_id="workspace", text="Making r2", force=True
    )

    assert result["status"] == "sent"
    assert [message["text"] for message in result["new_messages"]] == ["I need r1"]
    deliveries = wired.deliveries(agent_id="crafter_1")
    assert [event.delivery_carrier for event in deliveries] == ["send_forced"]
    assert len(deliveries[0].message_ids) == 1
    # Delivered once: the next action carries no public messages.
    observation = await wired.call("crafter_1", "act", command="depot")
    assert "NEW PUBLIC MESSAGES\nnone" in observation


async def test_a_forced_send_with_nothing_unseen_returns_no_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(protocol="workspace_action_v2", monkeypatch=monkeypatch)
    result = await wired.call(
        "crafter_1", "send_message", channel_id="workspace", text="Making r2", force=True
    )
    assert result["status"] == "sent"
    assert result["new_messages"] == []
    assert wired.deliveries(agent_id="crafter_1") == []


async def test_a_conflict_records_the_messages_it_returned(monkeypatch: pytest.MonkeyPatch) -> None:
    wired = await wire(protocol="workspace_action_v2", monkeypatch=monkeypatch)
    await wired.call(
        "crafter_2", "send_message", channel_id="workspace", text="I need r1", force=False
    )

    result = await wired.call(
        "crafter_1", "send_message", channel_id="workspace", text="Making r2", force=False
    )

    assert result["status"] == "conflict"
    deliveries = wired.deliveries(agent_id="crafter_1")
    assert [event.delivery_carrier for event in deliveries] == ["send_conflict"]


async def test_notification_driven_agents_keep_the_original_forced_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Protocol v1 learns of messages from notifications, so its send result is unchanged."""
    wired = await wire(protocol="workspace_action_v1", monkeypatch=monkeypatch)
    await wired.call(
        "crafter_2", "send_message", channel_id="workspace", text="I need r1", force=False
    )
    result = await wired.call(
        "crafter_1", "send_message", channel_id="workspace", text="Making r2", force=True
    )
    assert result["status"] == "sent"
    assert result["new_messages"] == []
    assert wired.deliveries(agent_id="crafter_1") == []


async def test_directed_messages_are_private_replyable_and_delivered_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(protocol="workspace_action_v3", monkeypatch=monkeypatch)
    sent = await wired.call("crafter_1", "send", text="Please make A", to=["crafter_2"])
    assert "Queued" in sent["detail"] and "agreed" in sent["detail"]
    hidden = await wired.call("crafter_3", "observe")
    assert "Please make A" not in hidden
    history = await wired.call("crafter_3", "read_channel", channel_id="workspace", last_n=100)
    assert history["messages"] == []
    with pytest.raises(ValueError, match="visible"):
        await wired.call("crafter_3", "send", text="guess", reply_to=sent["message_id"])
    delivered = await wired.call("crafter_2", "observe")
    assert sent["message_id"] in delivered and "Please make A" in delivered
    assert "Please make A" not in await wired.call("crafter_2", "observe")
    reply = await wired.call(
        "crafter_2", "send", text="Agreed", to=["crafter_1"], reply_to=sent["message_id"]
    )
    incoming = await wired.call("crafter_1", "observe")
    assert f"reply_to={sent['message_id']}" in incoming
    assert reply["message_id"] in incoming
    history = await wired.call("crafter_2", "read_channel", channel_id="workspace", last_n=100)
    assert history["messages"][0]["message_id"] == sent["message_id"]
    assert history["messages"][1]["reply_to"] == sent["message_id"]
    assert wired.deliveries("crafter_3") == []
    assert any(e.delivery_carrier == "read_channel" for e in wired.deliveries("crafter_2"))


async def test_resource_wait_defaults_to_messages_but_only_for_recipients(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(protocol="workspace_action_v3", monkeypatch=monkeypatch)
    runtime = wired.runtime
    waits = {}
    for agent_id in ["crafter_2", "crafter_3"]:
        waits[agent_id] = runtime.wait_registry.register(
            agent_id=agent_id,
            round_id=runtime.current_round,
            condition=runtime.scenario.parse_wait_until(
                agent_id, {"depot_at_least": {"missing": 1}}
            ),
            deadline_s=None,
            implicit=False,
        )
    await wired.call("crafter_1", "send", text="Change the plan", to=["crafter_2"])
    assert waits["crafter_2"].resumed
    assert not waits["crafter_3"].resumed
    # Registering after publication must also find a queued directed message.
    runtime.wait_registry.cancel(agent_id="crafter_2")
    queued = runtime.wait_registry.register(
        agent_id="crafter_2",
        round_id=runtime.current_round,
        condition=runtime.scenario.parse_wait_until("crafter_2", {}),
        deadline_s=None,
        implicit=False,
    )
    assert queued.resumed
    await wired.call("crafter_1", "send", text="Everyone reconsider")
    assert waits["crafter_3"].resumed
    for agent_id in waits:
        runtime.wait_registry.cancel(agent_id=agent_id)


@pytest.mark.parametrize("to", [[], ["missing"], ["crafter_1"]])
async def test_invalid_recipient_does_not_publish_or_charge(
    monkeypatch: pytest.MonkeyPatch, to: list[str]
) -> None:
    wired = await wire(protocol="workspace_action_v3", monkeypatch=monkeypatch)
    with pytest.raises(ValueError, match="teammate"):
        await wired.call("crafter_1", "send", text="Hello", to=to)
    assert wired.runtime.channel_router.get_history("workspace") == []


@pytest.mark.parametrize(
    ("protocol", "tool_name", "arguments"),
    [
        ("workspace_action_v3", "send", {}),
        ("workspace_action_v2", "send_message", {"channel_id": "workspace", "force": True}),
    ],
)
@pytest.mark.parametrize("text", ["", "  \n\t"])
async def test_an_empty_message_is_refused_and_not_posted(
    monkeypatch: pytest.MonkeyPatch,
    protocol: str,
    tool_name: str,
    arguments: dict[str, Any],
    text: str,
) -> None:
    wired = await wire(protocol=protocol, monkeypatch=monkeypatch)
    with pytest.raises(ValueError, match="text is empty"):
        await wired.call("crafter_1", tool_name, text=text, **arguments)
    assert wired.runtime.channel_router.get_history("workspace") == []


@pytest.mark.parametrize(
    ("reason", "says"),
    [
        ("scenario_complete", r"The episode has ended \(scenario_complete\)"),
        ("agent_swap", "is being swapped out"),
    ],
)
async def test_a_call_after_done_says_whether_the_episode_ended_or_the_seat_was_swapped(
    monkeypatch: pytest.MonkeyPatch, reason: str, says: str
) -> None:
    wired = await wire(protocol="workspace_action_v3", monkeypatch=monkeypatch)
    session = wired.runtime.resolve_session(agent_id="crafter_1")
    session.push_notification(notification=DoneNotification(reason=reason))
    with pytest.raises(ValueError, match=says):
        await wired.call("crafter_1", "send", text="late news")
    assert wired.runtime.channel_router.get_history("workspace") == []


async def test_explicit_message_opt_out_and_finish_do_not_wake_on_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = await wire(protocol="workspace_action_v3", monkeypatch=monkeypatch)
    runtime = wired.runtime
    waits = []
    for agent_id, until in [
        ("crafter_2", {"any_new_public_message": False}),
        ("crafter_3", {"finished": True}),
    ]:
        condition = runtime.scenario.parse_wait_until(agent_id, until)
        waits.append(
            runtime.wait_registry.register(
                agent_id=agent_id,
                round_id=runtime.current_round,
                condition=condition,
                deadline_s=None,
                implicit=False,
            )
        )
    await wired.call("crafter_1", "send", text="Hello")
    assert all(not wait.resumed for wait in waits)
    for agent_id in ["crafter_2", "crafter_3"]:
        runtime.wait_registry.cancel(agent_id=agent_id)
