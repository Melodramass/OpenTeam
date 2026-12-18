"""Self-hosted ``compact`` mode: the agent's notes replace its older history at the trim threshold.

The histories mirror a workspace agent: a lifecycle poll that delivered its task
card, then act steps whose results are long. The last response reports server
usage, which is what both modes price the history from.
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage, RunUsage

from glossogen.message_history_builder import build_message_history
from glossogen.models.compaction_config import CompactionConfig
from glossogen.models.event import (
    AgentRegistered,
    ContextSummarized,
    LLMResponseReceived,
    SimulationStarted,
    ToolCallInvoked,
    ToolResultReceived,
)
from glossogen.models.event_base import EventBase, TokenUsage
from glossogen.models.tool_definition import ToolCallRequest
from glossogen.runners.communication_protocol import (
    interaction_prompts,
    render_context_summary_request,
)
from glossogen.runners.context_budget_processor import (
    TRIMMED_TOOL_RESULT,
    ContextBudgetTrimmer,
)
from glossogen.runners.context_summary_compaction import (
    SUMMARY_MAX_TOKENS,
    ContextCompactor,
    compacted_history,
    request_context_summary,
    summary_request_history,
)
from glossogen.runners.pydantic_ai_model_factory import self_hosted_summary_settings
from glossogen.runners.pydantic_ai_runner import (
    _compact_history,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _run_agent_call,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _RunCheckpoint,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _StreamingState,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runtime.virtual_clock import VirtualClock, VirtualClockConfig

CARD = json.dumps({"type": "new_info", "text": "YOUR PRIVATE TASK: retain r956917"})
DEPOT = "Depot v3: " + ", ".join(f"r{n:06d}={n % 7}" for n in range(60))
TEAM_TABLE = ["crafter_1: owns parser.hs, pushed 3 commits", "crafter_2: owns writer.hs"]
NOTES = "Done: parser on main. Working on writer.hs in branch w1. crafter_2 owes me a review."
THRESHOLD = 20_000


def workspace_history(act_calls: int, reported_input_tokens: int) -> list[ModelMessage]:
    """A card delivery, then ``act_calls`` act steps; ends in the request answering the last one.

    The fifth act result also carries a team table.
    """
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart("rules"), UserPromptPart("start")]),
        ModelResponse(parts=[ToolCallPart("read_notifications", {}, "card")]),
        ModelRequest(parts=[ToolReturnPart("read_notifications", CARD, "card")]),
    ]
    for index in range(act_calls):
        call_id = f"act{index}"
        result: str = DEPOT
        if index == 4:
            result = json.dumps({"output": DEPOT, "team_table": TEAM_TABLE})
        messages.append(ModelResponse(parts=[ToolCallPart("act", {"command": "depot"}, call_id)]))
        messages.append(ModelRequest(parts=[ToolReturnPart("act", result, call_id)]))
    last = messages[-2]
    assert isinstance(last, ModelResponse)
    last.usage = RequestUsage(input_tokens=reported_input_tokens, output_tokens=200)
    return messages


def assert_pairing_and_alternation(messages: list[ModelMessage]) -> None:
    """Every tool return answers a call in the response just before it; kinds alternate after 0."""
    for index, message in enumerate(messages):
        if index > 0:
            assert type(message) is not type(messages[index - 1])
        if not isinstance(message, ModelRequest):
            continue
        returns = [part for part in message.parts if isinstance(part, ToolReturnPart)]
        if not returns:
            continue
        previous = messages[index - 1]
        assert isinstance(previous, ModelResponse)
        calls = {part.tool_call_id for part in previous.parts if isinstance(part, ToolCallPart)}
        assert {part.tool_call_id for part in returns} <= calls


def prompt_texts(message: ModelMessage) -> list[str]:
    """The text of each system and user prompt part of a request."""
    assert isinstance(message, ModelRequest)
    texts: list[str] = []
    for part in message.parts:
        assert isinstance(part, (SystemPromptPart, UserPromptPart))
        texts.append(str(part.content))
    return texts


async def ungated(_response: ModelResponse) -> None:
    """A gate that releases every response at once."""


def test_the_default_mode_is_trim_compact():
    assert CompactionConfig().mode == "trim_compact"
    assert CompactionConfig(mode="compact").mode == "compact"


@pytest.mark.parametrize("reported", [4_000, 19_000, 21_000, 60_000])
def test_compact_is_due_exactly_where_trim_would_trim(reported: int):
    """Both modes act at the same estimate, so they are compared at the same budget."""
    messages = workspace_history(act_calls=30, reported_input_tokens=reported)
    trimmer = ContextBudgetTrimmer(
        agent_id="crafter_1",
        token_threshold=THRESHOLD,
        token_target=THRESHOLD * 2 // 3,
        thinking_kept=1,
        thinking_in_requests=True,
    )
    compactor = ContextCompactor(
        agent_id="crafter_1", token_threshold=THRESHOLD, thinking_in_requests=True
    )
    trimmed = trimmer.trim(messages)
    assert compactor.compaction_due(messages=messages) == (trimmed is not messages)


def test_a_context_overflow_makes_the_next_check_due():
    messages = workspace_history(act_calls=30, reported_input_tokens=4_000)
    compactor = ContextCompactor(
        agent_id="crafter_1", token_threshold=THRESHOLD, thinking_in_requests=True
    )
    assert not compactor.compaction_due(messages=messages)
    compactor.note_context_overflow(input_tokens=60_000)
    assert compactor.compaction_due(messages=messages)
    assert not compactor.compaction_due(messages=messages), "the rejection is consumed"


def test_a_history_with_nothing_before_its_last_step_is_not_due():
    messages = workspace_history(act_calls=0, reported_input_tokens=60_000)
    compactor = ContextCompactor(
        agent_id="crafter_1", token_threshold=THRESHOLD, thinking_in_requests=True
    )
    assert not compactor.compaction_due(messages=messages)


def test_the_compacted_history_is_the_opening_with_notes_then_the_last_step():
    messages = workspace_history(act_calls=30, reported_input_tokens=60_000)
    compaction = compacted_history(messages=messages, summary=NOTES, simulated_time_s=1234.4)
    result = compaction.messages
    opening = result[0]
    assert isinstance(opening, ModelRequest)
    assert [type(part) for part in opening.parts] == [
        SystemPromptPart,
        UserPromptPart,
        UserPromptPart,
    ]
    texts = prompt_texts(message=opening)
    assert texts[:2] == ["rules", "start"]
    notes = texts[2]
    assert notes.startswith(
        "[Your notes from before older history was dropped at simulated time 1234 s]"
    )
    assert NOTES in notes
    assert "YOUR PRIVATE TASK: retain r956917" in notes, "the latest briefing is kept"
    assert all(line in notes for line in TEAM_TABLE), "the latest team table is kept"
    assert compaction.briefing is not None and "r956917" in compaction.briefing
    assert compaction.team_table == TEAM_TABLE
    # Only the last step follows: the latest response without reasoning, then the pending request.
    assert len(result) == 3
    kept, pending = result[1], result[2]
    original = messages[-2]
    assert isinstance(kept, ModelResponse) and isinstance(original, ModelResponse)
    assert not any(isinstance(part, ThinkingPart) for part in kept.parts)
    assert [p for p in kept.parts if not isinstance(p, ThinkingPart)] == [
        p for p in original.parts if not isinstance(p, ThinkingPart)
    ]
    assert pending is messages[-1]
    assert compaction.dropped_message_count == len(messages) - len(result)
    assert_pairing_and_alternation(messages=result)
    # Nothing is trimmed: kept results are whole.
    assert all(
        TRIMMED_TOOL_RESULT not in str(part.content)
        for message in result
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    )


def test_a_second_compaction_replaces_the_first_notes():
    messages = workspace_history(act_calls=30, reported_input_tokens=60_000)
    once = compacted_history(messages=messages, summary="first notes", simulated_time_s=10.0)
    grown = [*once.messages]
    for index in range(10):
        grown.append(ModelResponse(parts=[ToolCallPart("act", {"command": "x"}, f"more{index}")]))
        grown.append(ModelRequest(parts=[ToolReturnPart("act", DEPOT, f"more{index}")]))
    twice = compacted_history(messages=grown, summary="second notes", simulated_time_s=20.0)
    opening = twice.messages[0]
    assert isinstance(opening, ModelRequest)
    text = "\n".join(prompt_texts(message=opening))
    assert "second notes" in text and "first notes" not in text
    assert len(opening.parts) == 3
    assert "r956917" in text, "the briefing the first notes carried is kept"
    assert TEAM_TABLE[0] in text, "so is the team table"
    assert twice.team_table == TEAM_TABLE
    assert_pairing_and_alternation(messages=twice.messages)


def act_agent(respond: object) -> tuple[Agent[None, str], list[str]]:
    """An agent whose ``act`` tool records each command it runs."""
    agent: Agent[None, str] = Agent(FunctionModel(respond), output_type=str)  # type: ignore[arg-type]
    ran: list[str] = []

    def act(command: str) -> str:
        ran.append(command)
        return DEPOT

    agent.tool_plain(act)
    return agent, ran


@pytest.mark.parametrize("compact", [False, True])
async def test_compact_mode_ends_the_cycle_before_a_request_over_the_threshold(compact: bool):
    requests: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = info
        requests.append(messages)
        step = len(requests)
        if step < 25:
            return ModelResponse(
                parts=[ToolCallPart("act", {"command": f"step{step}"}, f"c{step}")],
                usage=RequestUsage(input_tokens=step * 1_000, output_tokens=50),
            )
        return ModelResponse(parts=[TextPart("finished")])

    agent, ran = act_agent(respond=respond)
    compactor = None
    if compact:
        compactor = ContextCompactor(
            agent_id="crafter_1", token_threshold=THRESHOLD, thinking_in_requests=True
        )
    issued: list[None] = []
    outcome = await _run_agent_call(
        agent=agent,
        checkpoint=_RunCheckpoint(messages=None, prompt="start"),
        event_stream_handler=drain,
        max_tokens=100,
        record_usage=lambda _usage: None,
        non_streaming_model_requests=True,
        state=_StreamingState(),
        flush_inter_call_response=lambda: None,
        stop_on_done=False,
        intercept_wait=False,
        on_model_response=lambda _response: None,
        before_model_request=lambda: issued.append(None),
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=compactor,
    )
    if not compact:
        assert outcome.kind == "completed"
        assert len(requests) == 25
        return
    assert outcome.kind == "compaction_due"
    # The reply reporting 20,000 input and 50 output tokens is the first over the threshold; its
    # tools run, and the request that would carry their results is never issued.
    assert len(requests) == 20 and len(issued) == 20
    assert ran[-1] == "step20"
    history = outcome.history
    assert history is not None
    pending = history[-1]
    assert isinstance(pending, ModelRequest)
    assert [part.tool_call_id for part in pending.parts if isinstance(part, ToolReturnPart)] == [
        "c20"
    ]


async def drain(_ctx: object, events: object) -> None:
    async for _event in events:  # type: ignore[attr-defined]
        pass


async def test_the_summary_request_has_a_small_cap_no_thinking_and_runs_no_tool(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv(
        "SELF_HOSTED_EXTRA_BODY",
        json.dumps({"chat_template_kwargs": {"enable_thinking": True, "x": 1}, "top_k": 20}),
    )
    seen: list[AgentInfo] = []
    sent: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info)
        sent.append(messages)
        return ModelResponse(
            parts=[TextPart(NOTES), ToolCallPart("act", {"command": "rm -rf"}, "late")],
            usage=RequestUsage(input_tokens=190_000, output_tokens=300),
        )

    agent, ran = act_agent(respond=respond)
    history = workspace_history(act_calls=30, reported_input_tokens=60_000)
    calls: list[str] = []
    usage: list[RunUsage] = []

    async def gate(_response: ModelResponse) -> None:
        calls.append("gate")

    response = await request_context_summary(
        agent=agent,
        history=summary_request_history(
            messages=history,
            instruction=render_context_summary_request(max_tokens=SUMMARY_MAX_TOKENS),
        ),
        model_settings=self_hosted_summary_settings(max_tokens=SUMMARY_MAX_TOKENS),
        record_usage=usage.append,
        before_model_request=lambda: calls.append("begin"),
        on_model_response=lambda _response: calls.append("response"),
        gate_model_response=gate,
    )
    assert len(seen) == 1
    settings = seen[0].model_settings
    assert settings is not None
    assert settings.get("max_tokens") == SUMMARY_MAX_TOKENS
    assert settings.get("extra_body") == {
        "chat_template_kwargs": {"enable_thinking": False, "x": 1},
        "top_k": 20,
    }
    assert [tool.name for tool in seen[0].function_tools] == ["act"], "same tools, same prefix"
    last = sent[0][-1]
    assert isinstance(last, ModelRequest)
    assert isinstance(last.parts[0], ToolReturnPart), "the pending results go with it"
    instruction = last.parts[-1]
    assert isinstance(instruction, UserPromptPart)
    assert "older history is about to be dropped" in str(instruction.content)
    assert str(SUMMARY_MAX_TOKENS) in str(instruction.content)
    assert ran == [], "a tool call in the summary reply never runs"
    assert calls == ["begin", "response", "gate"]
    assert len(usage) == 1
    assert usage[0].input_tokens == 190_000 and usage[0].output_tokens == 300
    assert usage[0].requests == 1
    assert response.usage.output_tokens == 300


class RecordingLogger:
    """Collects logged events in order."""

    def __init__(self) -> None:
        self.events: list[EventBase] = []

    async def log(self, event: EventBase) -> None:
        self.events.append(event)


async def test_the_summary_costs_virtual_time_and_is_logged_with_its_notes():
    """The summary reply is held by the clock like any reply and the event records when."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = messages, info
        return ModelResponse(
            parts=[TextPart(NOTES)],
            usage=RequestUsage(input_tokens=190_000, cache_read_tokens=189_000, output_tokens=50),
        )

    agent, _ran = act_agent(respond=respond)
    clock = VirtualClock(
        config=VirtualClockConfig(
            base_latency_s=1.0,
            output_tokens_per_second=10.0,
            input_tokens_per_second=None,
            per_agent_time=False,
            start_stagger_s=0.0,
        ),
        agent_ids=["crafter_1"],
    )
    runtime = SimpleNamespace(
        virtual_clock=clock,
        current_round=1,
        simulation_start_time=datetime.now(tz=UTC) - timedelta(hours=1),
    )
    released: list[float] = []

    async def gate(response: ModelResponse) -> None:
        timing = await clock.complete_inference(
            agent_id="crafter_1",
            output_tokens=response.usage.output_tokens,
            uncached_input_tokens=response.usage.input_tokens - response.usage.cache_read_tokens,
        )
        released.append(timing.completed_at)

    event_logger = RecordingLogger()
    state = _StreamingState()
    history = workspace_history(act_calls=30, reported_input_tokens=60_000)
    usage: list[RunUsage] = []
    outcome = await _compact_history(
        agent=agent,
        agent_id="crafter_1",
        history=history,
        runtime=runtime,  # type: ignore[arg-type]
        event_logger=event_logger,  # type: ignore[arg-type]
        state=state,
        record_usage=usage.append,
        before_model_request=lambda: clock.begin_inference(agent_id="crafter_1"),
        on_model_response=lambda _response: None,
        gate_model_response=gate,
        trimmer=None,
        provider="self-hosted",
    )
    await asyncio.gather(*state.background_tasks)
    # One second of overhead plus 50 output tokens at ten a second.
    assert released == [6.0] and clock.time() == 6.0
    assert usage[0].output_tokens == 50
    assert outcome.kind == "compacted"
    assert outcome.history is not None and outcome.history[-1] is history[-1]
    [event] = event_logger.events
    assert isinstance(event, ContextSummarized)
    assert event.summary_text == NOTES
    assert event.simulated_time_s == 6.0
    assert event.team_table == TEAM_TABLE
    assert event.briefing is not None and "r956917" in event.briefing
    assert event.usage.output_tokens == 50 and event.usage.cache_read_input_tokens == 189_000
    assert event.dropped_message_count == len(history) - len(outcome.history)
    opening = outcome.history[0]
    assert isinstance(opening, ModelRequest)
    assert "simulated time 6 s" in prompt_texts(message=opening)[-1]


async def test_a_reply_without_notes_fails_the_summary_request():
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = messages, info
        return ModelResponse(parts=[ToolCallPart("act", {"command": "x"}, "only")])

    agent, ran = act_agent(respond=respond)
    runtime = SimpleNamespace(
        virtual_clock=None, current_round=1, simulation_start_time=datetime.now(tz=UTC)
    )
    with pytest.raises(Exception, match="no text"):
        await _compact_history(
            agent=agent,
            agent_id="crafter_1",
            history=workspace_history(act_calls=30, reported_input_tokens=60_000),
            runtime=runtime,  # type: ignore[arg-type]
            event_logger=RecordingLogger(),  # type: ignore[arg-type]
            state=_StreamingState(),
            record_usage=lambda _usage: None,
            before_model_request=lambda: None,
            on_model_response=lambda _response: None,
            gate_model_response=ungated,
            trimmer=None,
            provider="self-hosted",
        )
    assert ran == []


START = datetime(2026, 1, 1, tzinfo=UTC)


def at(seconds: int) -> datetime:
    return START + timedelta(seconds=seconds)


def act_step(call_id: str, seconds: int, round_number: int) -> list[EventBase]:
    """One logged act step: the response, the call and its result."""
    return [
        ToolCallInvoked(
            agent_id="crafter_1",
            call_id=call_id,
            tool_name="act",
            arguments={"command": call_id},
            round_number=round_number,
            timestamp=at(seconds),
        ),
        ToolResultReceived(
            agent_id="crafter_1",
            tool_name="act",
            call_id=call_id,
            arguments={"command": call_id},
            result=f"result of {call_id}",
            round_number=round_number,
            timestamp=at(seconds + 1),
        ),
        LLMResponseReceived(
            agent_id="crafter_1",
            text=None,
            tool_calls=[
                ToolCallRequest(tool_name="act", arguments={"command": call_id}, call_id=call_id)
            ],
            stop_reason="tool_use",
            usage=TokenUsage(
                input_tokens=0,
                output_tokens=0,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            round_number=round_number,
            timestamp=at(seconds + 2),
        ),
    ]


def summarized_log(summary_round: int) -> list[EventBase]:
    """Two act steps, a summary, then two more act steps."""
    return [
        SimulationStarted(
            run_id="env_bridge/test",
            scenario_name="env_bridge",
            scenario_description="test",
            channel_ids=["workspace"],
            provider="self-hosted",
            round_number=0,
            timestamp=START,
        ),
        AgentRegistered(
            agent_id="crafter_1",
            role_name="Crafter 1",
            system_prompt="base",
            channel_ids=["workspace"],
            tool_names=["act"],
            model="test",
            provider="self-hosted",
            max_tokens=100,
            round_number=0,
            interaction_protocol="workspace_action_v3",
            timestamp=START,
        ),
        *act_step(call_id="before1", seconds=10, round_number=1),
        *act_step(call_id="before2", seconds=20, round_number=1),
        ContextSummarized(
            agent_id="crafter_1",
            summary_text=NOTES,
            briefing=CARD,
            team_table=TEAM_TABLE,
            simulated_time_s=1500.0,
            dropped_message_count=3,
            usage=TokenUsage(
                input_tokens=190_000,
                output_tokens=300,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            ),
            round_number=summary_round,
            timestamp=at(30),
        ),
        *act_step(call_id="after1", seconds=40, round_number=summary_round),
        *act_step(call_id="after2", seconds=50, round_number=summary_round),
    ]


def rebuild(events: list[EventBase], cutoff_round: int | None) -> list[ModelMessage]:
    return build_message_history(
        events=events,
        agent_id="crafter_1",
        system_prompt="full system prompt",
        target_timestamp=events[-1].timestamp,
        cutoff_round=cutoff_round,
        tool_calls_only=False,
        channel_visibility={},
        filter_below_round=None,
        split_parallel_tool_calls=True,
    )


def call_ids(messages: list[ModelMessage]) -> list[str]:
    return [
        part.tool_call_id
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def test_a_resumed_history_starts_from_the_latest_summary():
    messages = rebuild(events=summarized_log(summary_round=1), cutoff_round=None)
    opening = messages[0]
    assert isinstance(opening, ModelRequest)
    initial, _continue = interaction_prompts(
        interaction_protocol="workspace_action_v3", tool_names=["act"]
    )
    texts = prompt_texts(message=opening)
    assert texts[:2] == ["full system prompt", initial]
    notes = texts[2]
    assert notes.startswith("[Your notes from before older history was dropped")
    assert NOTES in notes and "r956917" in notes and TEAM_TABLE[0] in notes
    assert call_ids(messages) == ["after1", "after2"]
    # A compaction after the resume carries the briefing and team table on.
    again = compacted_history(messages=messages, summary="later notes", simulated_time_s=2000.0)
    assert again.briefing == CARD and again.team_table == TEAM_TABLE
    assert_pairing_and_alternation(messages=messages)


def test_a_summary_past_the_cutoff_is_ignored():
    messages = rebuild(events=summarized_log(summary_round=2), cutoff_round=2)
    assert call_ids(messages) == ["before1", "before2"]
    assert len(messages[0].parts) == 2


def test_a_summary_with_nothing_after_it_rebuilds_to_the_opening_with_notes():
    events = summarized_log(summary_round=1)[:-6]
    messages = rebuild(events=events, cutoff_round=None)
    assert len(messages) == 1
    assert NOTES in prompt_texts(message=messages[0])[2]
