"""Self-hosted ``trim_compact`` mode: trim as ``trim`` does, compact once trimming cannot keep up.

A history of many short steps keeps text the trim never shortens, so past some length every
batch leaves it over the threshold. ``trim_compact`` then has the agent write notes and restarts
its history from them, as ``compact`` does, instead of sending requests the server rejects.
"""

from pydantic_ai import Agent
from pydantic_ai.capabilities import ProcessHistory
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from glossogen.models.compaction_config import CompactionConfig
from glossogen.runners.context_budget_processor import ContextBudgetTrimmer
from glossogen.runners.context_summary_compaction import TrimFallbackCompactor
from glossogen.runners.pydantic_ai_runner import (
    _run_agent_call,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _RunCheckpoint,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _StreamingState,  # pyright: ignore[reportPrivateUsage]
)
from tests.unit.test_context_summary_compaction import (
    THRESHOLD,
    drain,
    ungated,
    workspace_history,
)

# Visible text the trim keeps whole: it shortens reasoning, tool results and tool-call arguments.
REMARK = "The check passed; moving on to the next rule. " * 80


def trimmer() -> ContextBudgetTrimmer:
    return ContextBudgetTrimmer(
        agent_id="crafter_1",
        token_threshold=THRESHOLD,
        token_target=THRESHOLD * 2 // 3,
        thinking_kept=4,
        thinking_in_requests=True,
    )


def remark_history(steps: int, reported_input_tokens: int) -> list[ModelMessage]:
    """``steps`` short act steps whose responses carry long visible text, then a pending request."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart("rules"), UserPromptPart("start")]),
    ]
    for index in range(steps):
        call_id = f"act{index}"
        messages.append(
            ModelResponse(
                parts=[TextPart(REMARK), ToolCallPart("act", {"command": "check"}, call_id)]
            )
        )
        messages.append(ModelRequest(parts=[ToolReturnPart("act", "ok", call_id)]))
    last = messages[-2]
    assert isinstance(last, ModelResponse)
    last.usage = RequestUsage(input_tokens=reported_input_tokens, output_tokens=200)
    return messages


def test_trim_compact_is_a_mode():
    assert CompactionConfig(enabled=True, mode="trim_compact").mode == "trim_compact"


def test_a_trim_that_reaches_its_target_is_not_exhausted():
    budget = trimmer()
    budget.trim(messages=workspace_history(act_calls=30, reported_input_tokens=THRESHOLD + 5_000))
    assert not budget.exhausted


def test_a_trim_that_cannot_get_under_the_threshold_is_exhausted():
    budget = trimmer()
    budget.trim(messages=remark_history(steps=30, reported_input_tokens=THRESHOLD + 5_000))
    assert budget.exhausted
    budget.clear_exhausted()
    assert not budget.exhausted


def test_the_fallback_is_due_after_an_exhausted_trim_or_a_rejection_and_resets_on_compaction():
    budget = trimmer()
    fallback = TrimFallbackCompactor(agent_id="crafter_1", trimmer=budget)
    long_history = remark_history(steps=30, reported_input_tokens=THRESHOLD + 5_000)
    assert not fallback.compaction_due(messages=long_history)
    budget.trim(messages=long_history)
    assert fallback.compaction_due(messages=long_history)
    fallback.compacted()
    assert not budget.exhausted
    assert not fallback.compaction_due(messages=long_history)
    fallback.note_context_overflow(input_tokens=THRESHOLD * 3)
    assert fallback.compaction_due(messages=long_history)
    fallback.compacted()
    assert not fallback.compaction_due(messages=long_history)


def test_the_fallback_waits_when_there_is_nothing_before_the_last_step():
    budget = trimmer()
    fallback = TrimFallbackCompactor(agent_id="crafter_1", trimmer=budget)
    fallback.note_context_overflow(input_tokens=None)
    assert not fallback.compaction_due(messages=remark_history(steps=1, reported_input_tokens=100))


async def test_trim_compact_ends_the_cycle_after_the_first_request_the_trim_could_not_shrink():
    requests: list[list[ModelMessage]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        _ = info
        requests.append(messages)
        step = len(requests)
        if step < 40:
            return ModelResponse(
                parts=[
                    TextPart(REMARK),
                    ToolCallPart("act", {"command": f"step{step}"}, f"c{step}"),
                ],
                usage=RequestUsage(input_tokens=step * 1_000, output_tokens=50),
            )
        return ModelResponse(parts=[TextPart("finished")])

    budget = trimmer()
    fallback = TrimFallbackCompactor(agent_id="crafter_1", trimmer=budget)
    agent: Agent[None, str] = Agent(
        FunctionModel(respond), output_type=str, capabilities=[ProcessHistory(budget.trim)]
    )
    ran: list[str] = []

    def act(command: str) -> str:
        ran.append(command)
        return "ok"

    agent.tool_plain(act)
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
        before_model_request=lambda: None,
        gate_model_response=ungated,
        report_stream_progress=lambda _output_tokens: None,
        compactor=fallback,
    )
    assert outcome.kind == "compaction_due"
    assert budget.exhausted
    # The reply to request 20 reports 20,050 tokens, the first estimate over the threshold. The trim
    # runs on request 21, cannot shrink the remarks, and request 21 still goes out; request 22,
    # which would carry the result of step 21, waits for notes.
    sent = len(requests)
    assert sent == 21
    assert ran[-1] == f"step{sent}"
    history = outcome.history
    assert history is not None
    pending = history[-1]
    assert isinstance(pending, ModelRequest)
    assert [part.tool_call_id for part in pending.parts if isinstance(part, ToolReturnPart)] == [
        f"c{sent}"
    ]
