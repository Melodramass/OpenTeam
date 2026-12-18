"""Self-hosted ``trim_notes`` mode: at the trim threshold the agent writes notes, then trims.

The notes go after the first prompt (replacing earlier notes); tool calls and results stay
verbatim until the trim, which drops old reasoning first, shortens what it must.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from glossogen.models.compaction_config import CompactionConfig
from glossogen.runners.context_budget_processor import ContextBudgetTrimmer
from glossogen.runners.context_summary_compaction import noted_history
from glossogen.runners.pydantic_ai_runner import (
    _compact_history,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _StreamingState,  # pyright: ignore[reportPrivateUsage]
)
from tests.unit.test_context_summary_compaction import (
    NOTES,
    THRESHOLD,
    assert_pairing_and_alternation,
    prompt_texts,
    ungated,
    workspace_history,
)

LOOP = "Let me check the board again. " * 200


def thinking_history(act_calls: int, reported_input_tokens: int) -> list[ModelMessage]:
    """``workspace_history`` whose act responses also carry long reasoning."""
    messages = workspace_history(act_calls=act_calls, reported_input_tokens=reported_input_tokens)
    for message in messages:
        if isinstance(message, ModelResponse) and any(
            isinstance(part, ToolCallPart) and part.tool_name == "act" for part in message.parts
        ):
            message.parts = [ThinkingPart(LOOP), *message.parts]
    return messages


def trimmer() -> ContextBudgetTrimmer:
    return ContextBudgetTrimmer(
        agent_id="crafter_1",
        token_threshold=THRESHOLD,
        token_target=THRESHOLD * 2 // 3,
        thinking_kept=4,
        thinking_in_requests=True,
    )


class RecordingLogger:
    def __init__(self) -> None:
        self.events: list[object] = []

    async def log(self, event: object) -> None:
        self.events.append(event)


def test_trim_notes_is_a_mode():
    assert CompactionConfig(enabled=True, mode="trim_notes").mode == "trim_notes"


def test_the_notes_go_after_the_first_prompt_and_the_rest_stays():
    messages = workspace_history(act_calls=10, reported_input_tokens=10_000)
    noted = noted_history(messages=messages, summary=NOTES, simulated_time_s=12.0)
    texts = prompt_texts(message=noted[0])
    assert texts[:2] == ["rules", "start"]
    assert NOTES in texts[2] and "simulated time 12 s" in texts[2]
    assert noted[1:] == messages[1:]


def test_later_notes_replace_earlier_ones():
    messages = workspace_history(act_calls=10, reported_input_tokens=10_000)
    once = noted_history(messages=messages, summary="first notes", simulated_time_s=1.0)
    twice = noted_history(messages=once, summary="second notes", simulated_time_s=2.0)
    text = "\n".join(prompt_texts(message=twice[0]))
    assert "second notes" in text and "first notes" not in text
    assert len(twice[0].parts) == 3


def test_a_forced_trim_cuts_a_history_under_the_threshold():
    messages = thinking_history(act_calls=12, reported_input_tokens=THRESHOLD // 2)
    assert trimmer().trim(messages=messages) is messages
    forced = trimmer().trim_now(messages=messages)
    kept = [
        message
        for message in forced
        if isinstance(message, ModelResponse)
        and any(isinstance(part, ThinkingPart) for part in message.parts)
    ]
    assert len(kept) == 4


async def test_trim_notes_writes_notes_then_trims_and_keeps_the_calls():
    sent: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = info
        sent.append(messages)
        return ModelResponse(parts=[TextPart(NOTES)], usage=RequestUsage(output_tokens=40))

    agent: Agent[None, str] = Agent(FunctionModel(respond), output_type=str)
    history = thinking_history(act_calls=30, reported_input_tokens=THRESHOLD + 5_000)
    event_logger = RecordingLogger()
    state = _StreamingState()
    runtime = SimpleNamespace(
        virtual_clock=None,
        current_round=1,
        simulation_start_time=datetime.now(tz=UTC) - timedelta(seconds=30),
    )
    outcome = await _compact_history(
        agent=agent,
        agent_id="crafter_1",
        history=history,
        runtime=runtime,  # type: ignore[arg-type]
        event_logger=event_logger,  # type: ignore[arg-type]
        state=state,
        record_usage=lambda _usage: None,
        before_model_request=lambda: None,
        on_model_response=lambda _response: None,
        gate_model_response=ungated,
        trimmer=trimmer(),
        provider="self-hosted",
    )
    await asyncio.gather(*state.background_tasks)
    # The notes request asks about a trim, not about dropping the older history.
    [request] = sent
    pending = request[-1]
    assert isinstance(pending, ModelRequest)
    instruction = pending.parts[-1]
    assert isinstance(instruction, UserPromptPart)
    assert "about to be trimmed" in str(instruction.content)
    assert outcome.kind == "compacted"
    result = outcome.history
    assert result is not None
    assert NOTES in prompt_texts(message=result[0])[-1]
    # Every call is still there, with its result; old reasoning is gone.
    calls = [
        part.tool_call_id
        for message in result
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert calls == ["card", *[f"act{index}" for index in range(30)]]
    thinking = [
        message
        for message in result
        if isinstance(message, ModelResponse)
        and any(isinstance(part, ThinkingPart) for part in message.parts)
    ]
    assert len(thinking) == 4
    assert_pairing_and_alternation(messages=result)
    # A resume rebuilds the history whole, so no ContextSummarized is logged.
    assert event_logger.events == []
