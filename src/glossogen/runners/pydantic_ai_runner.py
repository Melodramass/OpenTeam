"""Pydantic AI agent runner using the pydantic-ai framework.

Launches a Pydantic AI agent that connects to the simulation runtime's
MCP server and participates autonomously in the scenario. Uses
``agent.run()`` with an ``event_stream_handler`` for accumulating
reasoning text and detecting tool call results.
"""

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Any, Literal, cast

from langfuse import propagate_attributes
from pydantic_ai import Agent, _agent_graph
from pydantic_ai.agent import AgentRunResult as PydanticAIAgentRunResult
from pydantic_ai.agent.abstract import EventStreamHandler
from pydantic_ai.capabilities import AgentCapability, ProcessHistory
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import (
    AgentStreamEvent,
    CompactionPart,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ThinkingPart,
    ThinkingPartDelta,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.anthropic import AnthropicCompaction
from pydantic_ai.models.openai import OpenAICompaction
from pydantic_ai.result import AgentStream
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import RunContext
from pydantic_ai.usage import RequestUsage, RunUsage, UsageLimits
from pydantic_graph import End
from tenacity import RetryCallState, retry, retry_if_exception, stop_after_attempt

from glossogen.elapsed_time import elapsed_seconds_since_start
from glossogen.event_bus import EventBus
from glossogen.event_logger import EventLogger
from glossogen.message_history_builder import HANDED_OFF_RESULT
from glossogen.models.agent_config import AgentConfig
from glossogen.models.event import (
    AgentResumed,
    AgentRunCycleFailed,
    ContextCompacted,
    ContextSummarized,
    InjectionDelivered,
    LLMResponseReceived,
    ModelRequestCompleted,
    ToolCallInvoked,
    ToolResultReceived,
    VirtualRequestReleased,
    WaitRegistered,
)
from glossogen.models.event_base import TokenUsage
from glossogen.models.interaction_protocol import (
    is_workspace_action_protocol,
    suspends_on_wait,
)
from glossogen.models.tool_definition import ToolCallRequest
from glossogen.runners.agent_run_result import AgentRunResult
from glossogen.runners.agent_runner_base import AgentRunner
from glossogen.runners.communication_protocol import (
    COMPACTION_INSTRUCTIONS,
    build_full_system_prompt,
    harness_observation,
    interaction_prompts,
    render_context_notes_request,
    render_context_summary_request,
    render_implicit_wake_prompt,
)
from glossogen.runners.context_budget_processor import ContextBudgetTrimmer, SlidingWindowTruncator
from glossogen.runners.context_summary_compaction import (
    SUMMARY_MAX_TOKENS,
    ContextCompactor,
    TrimFallbackCompactor,
    compacted_history,
    noted_history,
    request_context_summary,
    summary_request_history,
    summary_text,
)
from glossogen.runners.history_cleanup_processor import clean_history, clean_history_append_only
from glossogen.runners.pydantic_ai_model_factory import (
    build_pydantic_ai_model,
    default_pydantic_ai_settings,
    self_hosted_streaming_enabled,
    summary_settings,
    self_hosted_text_turn_retries,
)
from glossogen.runners.wait_suspension import (
    MIXED_WAIT_ERROR,
    FinishArguments,
    WakePackage,
    build_wake_package,
    contains_wait_call,
    drain_lifecycle,
    error_return_request,
    package_json,
    parse_wait_arguments,
    tool_calls_of,
    wake_return_request,
)
from glossogen.runtime.activity_notification import NewInfoNotification
from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.runtime.simulation_state import SimulationRuntime
from glossogen.runtime.wait_registry import WaitCondition
from glossogen.server.runs.streaming_event import AgentCostUpdated
from glossogen.telemetry_round_processor import current_round_source
from glossogen.token_pricing import find_pricing

logger = logging.getLogger(__name__)

AGENT_RUN_RETRY_ATTEMPTS = 3
# Seconds the MCP client waits for a tool result (pydantic-ai's default is 300, at both the MCP session
# and the HTTP read). Under a simulated clock a command's result is held until simulated time reaches
# its end, which waits on teammates' in-flight replies, and long thinking replies can take longer than
# 300 wall seconds. A client that gives up leaves the server-side call holding the clock and the team
# stalls, so the client waits far longer; scenario tools keep their own server-side limits
# (scenario_tool_timeout_s) and the round's wall cap still ends a run.
MCP_READ_TIMEOUT_SECONDS = 6 * 3600
MCP_INIT_TIMEOUT_SECONDS = 120
OUTPUT_LIMIT_NOTE = (
    "Your previous reply reached the output token limit before it produced a tool call, "
    "so nothing was executed and that reasoning is lost. Keep this reply short: write down "
    "what you have concluded so far, or take one concrete step now."
)
# Characters of a cut-off reply's reasoning carried into the next request, from its end.
OUTPUT_LIMIT_TAIL_CHARACTERS = 8000
# A request the server rejects as longer than its context is retried after the history
# trimmer has cut a batch. After this many rejections with no reply between them, trimming
# cannot bring the history under the server's limit and the agent stops.
CONTEXT_OVERFLOW_RETRIES = 3
# vLLM and SGLang name the input's token count when they reject a request as too long:
# "... 231057 tokens from the input messages and 32768 tokens for the completion" (SGLang,
# recent vLLM) or "... (115000 in the messages, 32000 in the completion)" (older vLLM).
# Anthropic: "prompt is too long: 1052000 tokens > 1000000 maximum".
_CONTEXT_OVERFLOW_INPUT_PATTERNS = (
    re.compile(r"(\d+) tokens from the input messages"),
    re.compile(r"\((\d+) in the messages"),
    re.compile(r"prompt is too long: (\d+) tokens"),
)
_CONTEXT_OVERFLOW_MARKERS = ("context length", "prompt is too long")


def _is_output_limit_failure(exc: BaseException) -> bool:
    """Whether a model request failed because the reply hit max_tokens before any usable output."""
    return isinstance(exc, UnexpectedModelBehavior) and "token limit" in str(exc)


def _is_context_overflow(exc: BaseException) -> bool:
    """Whether the server rejected a request because input plus max_tokens exceeds its context."""
    if not isinstance(exc, ModelHTTPError):
        return False
    body = str(exc.body)
    return exc.status_code == 400 and any(marker in body for marker in _CONTEXT_OVERFLOW_MARKERS)


def _context_overflow_input_tokens(exc: BaseException) -> int | None:
    """The input token count a context-length rejection names, or None when it names none."""
    if not isinstance(exc, ModelHTTPError):
        return None
    for pattern in _CONTEXT_OVERFLOW_INPUT_PATTERNS:
        match = pattern.search(str(exc.body))
        if match is not None:
            return int(match.group(1))
    return None


_FAILED_TOOL_CALL_MARKERS = (
    "<parameter",
    "</parameter",
    "<invoke",
    "</invoke",
    "DSML",
    "<tool_call",
    "</tool_call",
    "<tool_result",
    '"parameters": {',
    '"name": "bash"',
)
_BARE_COMMAND = re.compile(
    r"^\s*(cd|ls|cat|git|python3?|grep|sed|awk|find|head|tail|echo|mkdir|rm|cp|mv|make|cargo|lake|"
    r"bash|sh|\./)\b"
)


def _looks_like_failed_tool_call(reply: str) -> bool:
    """Whether a reply without a tool call reads as one the server could not parse.

    Empty text, tool-call markup (parameter or invoke tags, DSML, a tool schema echoed back), or a
    single line holding a bare shell command. Prose, such as a summary of finished work, is not.
    """
    text = reply.strip()
    if not text:
        return True
    if any(marker in text for marker in _FAILED_TOOL_CALL_MARKERS):
        return True
    return "\n" not in text and len(text) < 400 and _BARE_COMMAND.match(text) is not None


def _output_limit_note(response: ModelResponse | None) -> str:
    """The note added after a reply hit max_tokens, quoting the end of the reasoning it cut off.

    Starting over from scratch tends to run into the limit again, so the agent sees where its
    reasoning stopped and is asked to state its conclusions and act.
    """
    reasoning = ""
    if response is not None:
        reasoning = "\n".join(
            part.content for part in response.parts if isinstance(part, ThinkingPart)
        ).strip()
    if not reasoning:
        return OUTPUT_LIMIT_NOTE
    tail = reasoning[-OUTPUT_LIMIT_TAIL_CHARACTERS:]
    return (
        "Your previous reply reached the output token limit before it produced a tool call, so nothing "
        "was executed. Its reasoning ended with:\n<cut_off_reasoning>\n"
        f"{tail}\n</cut_off_reasoning>\n"
        "Do not start that reasoning over. Write down in a few lines what you have concluded so far, "
        "then take one concrete step now."
    )


def _log_agent_run_retry(retry_state: RetryCallState) -> None:
    """Log each failed agent.run() attempt before tenacity retries."""
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    logger.warning(
        "agent.run() attempt %d/%d failed with %s, retrying",
        retry_state.attempt_number,
        AGENT_RUN_RETRY_ATTEMPTS,
        type(exc).__name__ if exc else "unknown",
    )


def _log_task_exception(task: asyncio.Task[None]) -> None:
    """Log exceptions from fire-and-forget event logging tasks."""
    if not task.cancelled() and task.exception() is not None:
        logger.error("Background log task failed", exc_info=task.exception())


def _serialize_tool_result(content: object) -> str:
    """Serialize a tool result to a string, using JSON for dicts and lists."""
    if isinstance(content, (dict, list)):
        try:
            return json.dumps(content)  # pyright: ignore[reportUnknownArgumentType]
        except (TypeError, ValueError):
            logger.exception("Failed to JSON-serialize tool result, falling back to str()")
    return str(content)  # pyright: ignore[reportUnknownArgumentType]


class _StreamingState:
    """Mutable state shared between the event handler and the outer run loop.

    Tracks accumulated reasoning text, pending tool calls, and the
    ``got_done`` flag that signals the agent should stop looping.
    """

    def __init__(self) -> None:
        self.got_done = False
        self.pending_tool_calls: dict[str, ToolCallRequest] = {}
        self.accumulated_thinking = ""
        self.accumulated_text = ""
        self.accumulated_tool_calls: list[ToolCallRequest] = []
        self.accumulated_compaction = ""
        self.compaction_occurred = False
        self.compaction_has_details = False
        self.compaction_provider_name = "unknown"
        self.compaction_round = 0
        self.background_tasks: list[asyncio.Task[None]] = []

    def spawn_log_task(self, coro: object) -> None:
        """Create a fire-and-forget logging task and track it for later cleanup."""
        task: asyncio.Task[None] = asyncio.get_running_loop().create_task(coro)  # type: ignore[arg-type]
        task.add_done_callback(_log_task_exception)
        self.background_tasks.append(task)


@dataclass(frozen=True)
class _CycleOutcome:
    """How one ``agent.run`` cycle ended.

    ``completed`` is the ordinary end: the model answered with text. ``done`` is a
    termination delivered by a tool. ``suspended`` and ``rejected`` are the two
    ways a ``workspace_action_v3`` ``wait`` call is intercepted before any tool
    runs: alone, the agent is parked; with siblings, every call is refused. Both
    carry the history ending in that response and its tool calls.

    In ``compact`` mode, ``compaction_due`` ends a cycle before a model request
    whose history is over the budget, carrying that history with the pending
    request at its end, and ``compacted`` is the summary request's cycle,
    carrying the history restarted from the agent's notes.
    """

    kind: Literal["completed", "done", "suspended", "rejected", "compaction_due", "compacted"]
    result: PydanticAIAgentRunResult[str] | None
    history: list[ModelMessage] | None
    tool_calls: list[ToolCallPart]


class _RunCheckpoint:
    """The latest point an agent run can resume from after a failed model request.

    A cycle can span a whole round of tool calls, so a retry that restarted from
    the cycle's input would discard every step taken since. Before each model
    request the runner records the history ending in that pending request, with
    no prompt. pydantic-ai re-sends a trailing ``ModelRequest`` when it is given
    no user prompt, so a retry resumes at the request that failed.
    """

    def __init__(self, messages: list[ModelMessage] | None, prompt: str | None) -> None:
        self.messages = messages
        self.prompt = prompt

    def save_pending_request(self, history: list[ModelMessage], request: ModelRequest) -> None:
        """Record ``history`` plus the request about to be sent as the resume point."""
        self.messages = [*history, request]
        self.prompt = None

    def add_note_to_pending_request(self, note: str) -> bool:
        """Append ``note`` to the pending request so the retry sends a different input.

        Returns False when no request is pending.
        """
        if not self.messages or not isinstance(self.messages[-1], ModelRequest):
            return False
        last = self.messages[-1]
        noted = replace(last, parts=[*last.parts, UserPromptPart(content=note)])
        self.messages = [*self.messages[:-1], noted]
        return True


async def _events_reporting_progress(
    *,
    stream: AgentStream[None, str],
    report_stream_progress: Callable[[int], None],
) -> AsyncIterator[AgentStreamEvent]:
    """Yield a model request's stream events, reporting its output tokens so far after each."""
    async for event in stream:
        yield event
        report_stream_progress(stream.response.usage.output_tokens)


@retry(
    stop=stop_after_attempt(AGENT_RUN_RETRY_ATTEMPTS),
    # Resending the identical request after an output-limit failure or a context-length rejection
    # reproduces it; the cycle loop retries instead, with a note added to the request or the history
    # trimmed.
    retry=retry_if_exception(
        lambda exc: not _is_output_limit_failure(exc) and not _is_context_overflow(exc)
    ),
    reraise=True,
    before_sleep=_log_agent_run_retry,
)
async def _run_agent_call(
    *,
    agent: Agent[None, str],
    checkpoint: _RunCheckpoint,
    event_stream_handler: EventStreamHandler[None],
    max_tokens: int,
    record_usage: Callable[[RunUsage], None],
    non_streaming_model_requests: bool,
    state: _StreamingState,
    flush_inter_call_response: Callable[[], None],
    stop_on_done: bool,
    intercept_wait: bool,
    on_model_response: Callable[[ModelResponse], None],
    before_model_request: Callable[[], None],
    gate_model_response: Callable[[ModelResponse], Awaitable[None]],
    report_stream_progress: Callable[[int], None],
    compactor: ContextCompactor | TrimFallbackCompactor | None,
) -> _CycleOutcome:
    """Drive ``agent.iter`` so cumulative usage is captured even on cancellation.

    The supplied ``record_usage`` callback is invoked exactly once per call,
    on success, error, or cancellation, with the cumulative ``RunUsage`` for
    that attempt. This lets the caller flush a usage event for cycles that
    never reach a clean completion (e.g. when the supervisor cancels the
    agent task at scenario end).

    When ``non_streaming_model_requests`` is true, model-request nodes bypass
    pydantic-ai's streaming path and use the non-streaming ``model.request()``.
    This works around https://github.com/vllm-project/vllm/issues/31871, where
    vLLM's hermes tool parser leaks raw ``<tool_call>`` XML into the content
    field instead of populating ``tool_calls`` whenever ``stream=True``.
    Tool-execution nodes still stream so ``FunctionToolCallEvent`` /
    ``FunctionToolResultEvent`` continue to drive logging; text and thinking
    parts are accumulated directly from ``model_response.parts``.

    Each attempt starts from ``checkpoint`` and advances it before every model
    request, so a tenacity retry resumes at the failed request instead of
    replaying the cycle from its first prompt.

    ``on_model_response`` is called once per model response with that response,
    which carries the request's own usage. With ``intercept_wait`` set, a
    response calling the ``wait`` tool ends the cycle before any of its tools
    run: alone as ``suspended``, with siblings as ``rejected``.

    ``before_model_request`` runs as each model request is issued, and
    ``gate_model_response`` is awaited after ``on_model_response`` and before
    anything the response asked for runs. A virtual clock uses the pair to
    order responses by simulated latency; without one both return at once.
    ``report_stream_progress`` receives a streamed model request's output tokens
    so far after each streamed event, so the clock can bound it while it runs.

    With a ``compactor``, a model request whose history it finds due ends the
    cycle as ``compaction_due`` before the request is issued, unless a tool has
    already delivered termination.
    """
    async with agent.iter(
        user_prompt=checkpoint.prompt,
        message_history=checkpoint.messages,
        usage_limits=UsageLimits(request_limit=None),
        model_settings=ModelSettings(max_tokens=max_tokens),
    ) as agent_run:
        try:
            node = agent_run.next_node
            last_seen_response: ModelResponse | None = None
            while not isinstance(node, End):
                if Agent.is_call_tools_node(node) and node.model_response is not last_seen_response:
                    last_seen_response = node.model_response
                    on_model_response(node.model_response)
                    await gate_model_response(node.model_response)
                    if intercept_wait and contains_wait_call(node.model_response):
                        calls = tool_calls_of(node.model_response)
                        kind: Literal["suspended", "rejected"] = "suspended"
                        if len(calls) != 1:
                            kind = "rejected"
                        return _CycleOutcome(
                            kind=kind,
                            result=None,
                            history=agent_run.all_messages(),
                            tool_calls=calls,
                        )
                if Agent.is_model_request_node(node):
                    if compactor is not None and not state.got_done:
                        pending = [*agent_run.all_messages(), node.request]
                        if compactor.compaction_due(messages=pending):
                            return _CycleOutcome(
                                kind="compaction_due", result=None, history=pending, tool_calls=[]
                            )
                    before_model_request()
                    checkpoint.save_pending_request(
                        history=agent_run.all_messages(),
                        request=node.request,
                    )
                if Agent.is_model_request_node(node) and non_streaming_model_requests:
                    if state.accumulated_tool_calls:
                        flush_inter_call_response()
                    next_node = await agent_run.next(node)
                    if Agent.is_call_tools_node(next_node):
                        for part in next_node.model_response.parts:
                            if isinstance(part, TextPart):
                                state.accumulated_text += part.content
                            elif isinstance(part, ThinkingPart) and part.content:
                                state.accumulated_thinking += part.content
                    node = next_node
                    continue
                if Agent.is_model_request_node(node) or Agent.is_call_tools_node(node):
                    run_ctx = _agent_graph.build_run_context(agent_run.ctx)
                    async with node.stream(agent_run.ctx) as stream:
                        if Agent.is_model_request_node(node):
                            await event_stream_handler(
                                run_ctx,
                                _events_reporting_progress(
                                    stream=stream, report_stream_progress=report_stream_progress
                                ),
                            )
                        else:
                            await event_stream_handler(run_ctx, stream)
                    if stop_on_done and state.got_done:
                        # A tool has delivered termination. Do not ask the model
                        # for another response just to persuade it to stop.
                        return _CycleOutcome(kind="done", result=None, history=None, tool_calls=[])
                node = await agent_run.next(node)
            assert agent_run.result is not None
            return _CycleOutcome(
                kind="completed", result=agent_run.result, history=None, tool_calls=[]
            )
        finally:
            record_usage(agent_run.usage)


async def _compact_history(
    *,
    agent: Agent[None, str],
    agent_id: str,
    history: list[ModelMessage],
    runtime: SimulationRuntime,
    event_logger: EventLogger,
    state: _StreamingState,
    record_usage: Callable[[RunUsage], None],
    before_model_request: Callable[[], None],
    on_model_response: Callable[[ModelResponse], None],
    gate_model_response: Callable[[ModelResponse], Awaitable[None]],
    trimmer: ContextBudgetTrimmer | None,
    provider: str,
) -> _CycleOutcome:
    """Have the agent write notes on ``history`` and restart its history from them.

    With a ``trimmer`` (``trim_notes``) the notes go after the first prompt, replacing earlier
    notes, the rest of ``history`` stays, and the trimmer then trims it a batch, as ``trim`` does.
    No ``ContextSummarized`` is logged then: a resume rebuilds the history whole and trims it.

    ``history`` ends in the request that was pending when the cycle ended as
    ``compaction_due``; the restarted history ends in it too, so the next cycle
    sends it. The summary request goes through the same callbacks as every model
    request. Its notes are logged as a ``ContextSummarized`` at the simulated time
    the reply was released.
    """
    if trimmer is not None:
        instruction = render_context_notes_request(max_tokens=SUMMARY_MAX_TOKENS)
    else:
        instruction = render_context_summary_request(max_tokens=SUMMARY_MAX_TOKENS)
    response = await request_context_summary(
        agent=agent,
        history=summary_request_history(messages=history, instruction=instruction),
        model_settings=summary_settings(provider=provider, max_tokens=SUMMARY_MAX_TOKENS),
        record_usage=record_usage,
        before_model_request=before_model_request,
        on_model_response=on_model_response,
        gate_model_response=gate_model_response,
    )
    summary = summary_text(response=response)
    if runtime.virtual_clock is not None:
        simulated_time_s = runtime.virtual_clock.time()
    else:
        simulated_time_s = elapsed_seconds_since_start(
            when=datetime.now(tz=UTC), start=runtime.simulation_start_time
        )
    if trimmer is not None:
        noted = noted_history(messages=history, summary=summary, simulated_time_s=simulated_time_s)
        trimmed = trimmer.trim_now(messages=clean_history(messages=noted))
        logger.info(
            "Agent %s wrote %d characters of notes (%d output tokens) before its trim:\n%s",
            agent_id,
            len(summary),
            response.usage.output_tokens,
            summary,
        )
        return _CycleOutcome(kind="compacted", result=None, history=trimmed, tool_calls=[])
    compaction = compacted_history(
        messages=history, summary=summary, simulated_time_s=simulated_time_s
    )
    usage = response.usage
    state.spawn_log_task(
        event_logger.log(
            event=ContextSummarized(
                agent_id=agent_id,
                round_number=runtime.current_round,
                summary_text=summary,
                briefing=compaction.briefing,
                team_table=compaction.team_table,
                simulated_time_s=simulated_time_s,
                dropped_message_count=compaction.dropped_message_count,
                usage=TokenUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_input_tokens=usage.cache_read_tokens,
                    cache_creation_input_tokens=usage.cache_write_tokens,
                ),
            )
        )
    )
    logger.info(
        "Agent %s wrote %d characters of notes (%d output tokens); %d older messages dropped",
        agent_id,
        len(summary),
        usage.output_tokens,
        compaction.dropped_message_count,
    )
    return _CycleOutcome(kind="compacted", result=None, history=compaction.messages, tool_calls=[])


class PydanticAIRunner(AgentRunner):
    """Runs a single Pydantic AI agent as an autonomous participant.

    Uses ``agent.run()`` with ``event_stream_handler`` so the agent
    executes all tool calls to completion while accumulating reasoning
    text and tool results for JSONL logging.
    """

    def __init__(
        self,
        max_turns: int,
        event_bus: EventBus,
        run_id: str,
        scenario_name: str,
        telemetry_enabled: bool,
    ) -> None:
        self._max_turns = max_turns
        self._event_bus = event_bus
        self._run_id = run_id
        self._scenario_name = scenario_name
        self._telemetry_enabled = telemetry_enabled

    def _agent_trace_context(self, agent_config: AgentConfig) -> AbstractContextManager[Any]:
        """Return a Langfuse attribute-propagation context for this agent's spans.

        Groups every agent in the simulation under one Langfuse session
        (``session_id`` = run id) and tags each span with the agent's identity.
        Returns a no-op context when telemetry is disabled so the run path adds
        no overhead.
        """
        if not self._telemetry_enabled:
            return nullcontext()
        return propagate_attributes(
            session_id=self._run_id,
            metadata={
                "agent_id": agent_config.agent_id,
                "role_name": agent_config.role_name,
                "model": agent_config.model,
                "provider": agent_config.provider,
                "scenario": self._scenario_name,
            },
            tags=[self._scenario_name, agent_config.provider, agent_config.model, "glossogen"],
        )

    async def start(
        self,
        agent_config: AgentConfig,
        mcp_server_url: str,
        mcp_server_object: Any,
        runtime: SimulationRuntime,
        cost_tracker: dict[str, float],
    ) -> AgentRunResult:
        """Launch a Pydantic AI agent that loops until it receives a done notification."""
        event_logger = runtime.event_logger
        agent_id = agent_config.agent_id
        provider = agent_config.provider
        if self._telemetry_enabled:
            # Round is global across agents; every runner points the telemetry
            # round source at the same live runtime value. The span processor
            # reads it when each generation span opens.
            current_round_source.set_provider(provider=lambda: runtime.current_round)
        logger.info(
            "Starting Pydantic AI agent %s (%s) max_turns=%d provider=%s model=%s",
            agent_id,
            agent_config.role_name,
            self._max_turns,
            provider,
            agent_config.model,
        )

        mcp_url = f"{mcp_server_url}?agent_id={agent_id}"
        # A run leaves this None and the toolset connects over Streamable HTTP.
        # A caller dispatching in-process passes the server object, and the
        # toolset talks to it in memory. Either way the same protocol, tools and
        # authorization guard run.
        calling_agent_id.set(agent_id)
        if mcp_server_object is None:
            # pydantic-ai's 5 s handshake default is too short when ten agents connect at
            # once to a server slowed by network-filesystem I/O, and a failed handshake ends
            # the agent.
            mcp_toolset = MCPToolset(
                mcp_url,
                read_timeout=MCP_READ_TIMEOUT_SECONDS,
                init_timeout=MCP_INIT_TIMEOUT_SECONDS,
            )
        else:
            mcp_toolset = MCPToolset(mcp_server_object, read_timeout=MCP_READ_TIMEOUT_SECONDS)

        full_system_prompt = build_full_system_prompt(
            base_prompt=agent_config.system_prompt,
            role_name=agent_config.role_name,
            interaction_protocol=agent_config.interaction_protocol,
            tool_names=agent_config.tool_names,
        )
        initial_prompt, continue_prompt = interaction_prompts(
            interaction_protocol=agent_config.interaction_protocol,
            tool_names=agent_config.tool_names,
        )
        stop_on_done = is_workspace_action_protocol(agent_config.interaction_protocol)

        # Anthropic signs reasoning over the history before it, so its cleanup only appends.
        cleanup = clean_history_append_only if provider == "anthropic" else clean_history
        capabilities: list[AgentCapability[None]] = [ProcessHistory(cleanup)]
        trimmer: ContextBudgetTrimmer | SlidingWindowTruncator | None = None
        compactor: ContextCompactor | TrimFallbackCompactor | None = None
        # trim_notes: the trimmer that runs right after the notes.
        notes_trimmer: ContextBudgetTrimmer | None = None
        # Anthropic with provider_native off manages its history locally, as self-hosted does.
        # pydantic-ai sends Anthropic reasoning back whatever send_back_thinking says, and each
        # block is signed over the conversation before it, so a trim batch drops all of it.
        local_anthropic = provider == "anthropic" and not agent_config.compaction.provider_native
        local_history = provider == "self-hosted" or local_anthropic
        thinking_in_requests = agent_config.send_back_thinking or local_anthropic
        if agent_config.compaction.enabled:
            if local_anthropic and agent_config.compaction.mode == "truncate":
                raise ValueError("compaction mode truncate is not supported for Anthropic agents")
            if provider == "anthropic" and not local_anthropic:
                capabilities.append(
                    AnthropicCompaction(
                        token_threshold=agent_config.compaction.token_threshold,
                        instructions=COMPACTION_INSTRUCTIONS,
                    )
                )
            elif provider == "openai":
                capabilities.append(
                    OpenAICompaction(
                        token_threshold=agent_config.compaction.token_threshold,
                    )
                )
            elif local_history and agent_config.compaction.mode == "trim_notes":
                # Notes first (the compactor's check ends the cycle), then the trim in
                # _compact_history. The trimmer is not a history processor here: one would
                # trim the notes request itself, so the notes would be written without the
                # reasoning they are meant to keep. A context-length rejection makes the
                # compactor's next check due, which writes notes and trims.
                compactor = ContextCompactor(
                    agent_id=agent_id,
                    token_threshold=agent_config.compaction.token_threshold,
                    thinking_in_requests=thinking_in_requests,
                )
                notes_trimmer = ContextBudgetTrimmer(
                    agent_id=agent_id,
                    token_threshold=agent_config.compaction.token_threshold,
                    token_target=agent_config.compaction.trim_target(),
                    thinking_kept=agent_config.compaction.thinking_kept,
                    thinking_in_requests=thinking_in_requests,
                    signed_thinking=local_anthropic,
                )
                trimmer = notes_trimmer
            elif local_history and agent_config.compaction.mode == "trim_compact":
                # The trim as in trim mode; the compactor's check ends the cycle for notes once a
                # batch leaves the history over the threshold or the server rejects a request.
                fallback_trimmer = ContextBudgetTrimmer(
                    agent_id=agent_id,
                    token_threshold=agent_config.compaction.token_threshold,
                    token_target=agent_config.compaction.trim_target(),
                    thinking_kept=agent_config.compaction.thinking_kept,
                    thinking_in_requests=thinking_in_requests,
                    signed_thinking=local_anthropic,
                )
                capabilities.append(ProcessHistory(fallback_trimmer.trim))
                compactor = TrimFallbackCompactor(agent_id=agent_id, trimmer=fallback_trimmer)
                trimmer = fallback_trimmer
            elif local_history and agent_config.compaction.mode == "compact":
                compactor = ContextCompactor(
                    agent_id=agent_id,
                    token_threshold=agent_config.compaction.token_threshold,
                    thinking_in_requests=thinking_in_requests,
                )
            elif local_history and agent_config.compaction.mode == "truncate":
                trimmer = SlidingWindowTruncator(
                    agent_id=agent_id,
                    token_threshold=agent_config.compaction.token_threshold,
                    token_target=agent_config.compaction.trim_target(),
                    thinking_in_requests=thinking_in_requests,
                )
                capabilities.append(ProcessHistory(trimmer.trim))
            elif local_history:
                trimmer = ContextBudgetTrimmer(
                    agent_id=agent_id,
                    token_threshold=agent_config.compaction.token_threshold,
                    token_target=agent_config.compaction.trim_target(),
                    thinking_kept=agent_config.compaction.thinking_kept,
                    thinking_in_requests=thinking_in_requests,
                    signed_thinking=local_anthropic,
                )
                capabilities.append(ProcessHistory(trimmer.trim))

        intercept_wait = suspends_on_wait(agent_config.interaction_protocol)
        agent: Agent[None, str] = Agent(
            model=build_pydantic_ai_model(
                model=agent_config.model,
                provider=provider,
                send_back_thinking=agent_config.send_back_thinking,
            ),
            deps_type=type(None),
            system_prompt=full_system_prompt,
            toolsets=[mcp_toolset],
            model_settings=default_pydantic_ai_settings(provider=provider),
            capabilities=capabilities,
        )

        # vLLM's hermes tool parser drops <tool_call> XML on the floor when
        # streaming (https://github.com/vllm-project/vllm/issues/31871), so the
        # self-hosted path runs model requests in non-streaming mode.
        non_streaming_model_requests = (
            provider == "self-hosted" and not self_hosted_streaming_enabled()
        )

        message_history: list[ModelMessage] | None = agent_config.initial_message_history
        total_input_tokens = 0
        total_output_tokens = 0
        total_cache_read_tokens = 0
        total_cache_write_tokens = 0
        total_turns = 0
        # Context-length rejections since the last reply; they do not count as turns.
        context_overflows = 0
        # Replies without a tool call resent for one pending request, keyed by its history length.
        text_turn_retries = 0
        text_turn_retry_at: int | None = None
        max_text_turn_retries = self_hosted_text_turn_retries()
        # Set when a cycle ended as compaction_due: the next cycle is the summary request, over
        # the checkpoint's history. A failed summary request leaves it set, so it is retried.
        summary_due = False
        cumulative_cost = 0.0
        checkpoint: _RunCheckpoint
        if message_history is not None:
            checkpoint = _RunCheckpoint(messages=message_history, prompt=continue_prompt)
        else:
            checkpoint = _RunCheckpoint(messages=None, prompt=initial_prompt)
        left = agent_config.resume_seat_leaving_call
        if left is not None:
            # The seat was parked by finish() when the log ended. On resume it gets the new agent
            # finish() brings, if the scenario still has one for the seat; otherwise it parks again.
            note = str(left.args_as_dict().get("note") or "")
            if await runtime.scenario.hand_off_seat(agent_id=agent_id, note=note) is None:
                await event_logger.log(
                    event=ToolResultReceived(
                        agent_id=agent_id,
                        tool_name=left.tool_name,
                        call_id=left.tool_call_id,
                        arguments=left.args_as_dict(),
                        result=HANDED_OFF_RESULT,
                        round_number=runtime.current_round,
                    )
                )
                await self._deliver_injection_again(
                    agent_id=agent_id, runtime=runtime, event_logger=event_logger
                )
                logger.info("Agent %s had left its seat; a new agent takes it on resume", agent_id)
                checkpoint = _RunCheckpoint(messages=None, prompt=initial_prompt)
            else:
                checkpoint, terminated = await self._park_resumed_seat(
                    agent_id=agent_id,
                    runtime=runtime,
                    call=left,
                    history=message_history or [],
                    event_logger=event_logger,
                )
                if terminated:
                    logger.info("Agent %s run ended while parked after resume", agent_id)
                    return AgentRunResult(agent_id=agent_id, total_cost_usd=0.0, total_turns=0)
        bus = self._event_bus
        all_background_tasks: list[asyncio.Task[None]] = []
        cycle_pricing = find_pricing(model=agent_config.model)
        last_recorded_usage: RunUsage = RunUsage()

        try:
            async with mcp_toolset:
                while total_turns < self._max_turns:
                    state = _StreamingState()
                    captured_state = state

                    async def _handle_events(
                        _ctx: RunContext[None],  # pyright: ignore[reportUnusedParameter]
                        event_stream: AsyncIterable[AgentStreamEvent],
                    ) -> None:
                        """Consume streaming events from a single agent.run() cycle.

                        Accumulates reasoning text and tool call results for
                        JSONL logging, and detects the done signal.
                        """
                        async for event in event_stream:
                            self._process_stream_event(
                                agent_id=agent_id,
                                event=event,
                                state=captured_state,
                                event_logger=event_logger,
                                round_number=runtime.current_round,
                            )

                    last_recorded_usage = RunUsage()

                    def _record_usage(snapshot: RunUsage) -> None:
                        """Capture the per-cycle cumulative usage into the outer scope.

                        Called from ``_run_agent_call``'s finally block so cancellation
                        and errors still surface the partial usage that was accrued
                        before termination.
                        """
                        nonlocal last_recorded_usage
                        last_recorded_usage = snapshot

                    logger.debug(
                        "Agent %s starting cycle %d with prompt: %.100s",
                        agent_id,
                        total_turns + 1,
                        checkpoint.prompt,
                    )

                    def _flush_inter_call_response() -> None:
                        """Close out a prior tool_use response when the next model request begins.

                        Mirrors the streaming-mode behavior in
                        ``_process_stream_event`` where a fresh
                        ``PartStartEvent`` for a ``TextPart``/``ThinkingPart``
                        flushes the previously-accumulated tool calls.
                        """
                        self._flush_response_block(
                            agent_id=agent_id,
                            state=captured_state,
                            event_logger=event_logger,
                            stop_reason="tool_use",
                            round_number=runtime.current_round,
                        )

                    cycle_number = total_turns + 1
                    request_count = 0
                    last_response: ModelResponse | None = None

                    def _record_model_response(response: ModelResponse) -> None:
                        """Log one request's own usage as it completes."""
                        nonlocal request_count, last_response, context_overflows
                        request_count += 1
                        last_response = response
                        context_overflows = 0
                        captured_state.spawn_log_task(
                            event_logger.log(
                                event=ModelRequestCompleted(
                                    agent_id=agent_id,
                                    round_number=runtime.current_round,
                                    cycle=cycle_number,
                                    request_index=request_count,
                                    input_tokens=response.usage.input_tokens,
                                    output_tokens=response.usage.output_tokens,
                                    cache_read_input_tokens=response.usage.cache_read_tokens,
                                    cache_creation_input_tokens=response.usage.cache_write_tokens,
                                )
                            )
                        )

                    virtual_clock = runtime.virtual_clock

                    def _report_stream_progress(output_tokens: int) -> None:
                        if virtual_clock is not None:
                            virtual_clock.report_progress(
                                agent_id=agent_id, output_tokens=output_tokens
                            )

                    def _begin_model_request() -> None:
                        if virtual_clock is not None:
                            virtual_clock.begin_inference(agent_id=agent_id)

                    async def _gate_model_response(response: ModelResponse) -> None:
                        """Hold the response until virtual time reaches its simulated end.

                        The scenario then sees the response's usage, before its tools run.
                        """
                        usage = response.usage
                        if virtual_clock is not None:
                            await _wait_for_virtual_turn(usage=usage)
                        runtime.scenario.on_model_usage(
                            agent_id=agent_id,
                            input_tokens=usage.input_tokens,
                            output_tokens=usage.output_tokens,
                        )

                    async def _wait_for_virtual_turn(usage: RequestUsage) -> None:
                        """Wait for the virtual clock to release this response and log when."""
                        assert virtual_clock is not None
                        uncached_input_tokens = max(0, usage.input_tokens - usage.cache_read_tokens)
                        timing = await virtual_clock.complete_inference(
                            agent_id=agent_id,
                            output_tokens=usage.output_tokens,
                            uncached_input_tokens=uncached_input_tokens,
                        )
                        captured_state.spawn_log_task(
                            event_logger.log(
                                event=VirtualRequestReleased(
                                    agent_id=agent_id,
                                    round_number=runtime.current_round,
                                    cycle=cycle_number,
                                    request_index=request_count,
                                    started_at_s=timing.started_at,
                                    completed_at_s=timing.completed_at,
                                    output_tokens=usage.output_tokens,
                                    uncached_input_tokens=uncached_input_tokens,
                                )
                            )
                        )

                    cycle_succeeded = False
                    overflowed = False
                    overflowed_unmanaged = False
                    outcome: _CycleOutcome | None = None
                    try:
                        with self._agent_trace_context(agent_config=agent_config):
                            if summary_due:
                                assert checkpoint.messages is not None
                                outcome = await _compact_history(
                                    agent=agent,
                                    agent_id=agent_id,
                                    history=checkpoint.messages,
                                    runtime=runtime,
                                    event_logger=event_logger,
                                    state=captured_state,
                                    record_usage=_record_usage,
                                    before_model_request=_begin_model_request,
                                    on_model_response=_record_model_response,
                                    gate_model_response=_gate_model_response,
                                    trimmer=notes_trimmer,
                                    provider=provider,
                                )
                            else:
                                outcome = await _run_agent_call(
                                    agent=agent,
                                    checkpoint=checkpoint,
                                    event_stream_handler=_handle_events,
                                    max_tokens=agent_config.max_tokens,
                                    record_usage=_record_usage,
                                    non_streaming_model_requests=non_streaming_model_requests,
                                    state=captured_state,
                                    flush_inter_call_response=_flush_inter_call_response,
                                    stop_on_done=stop_on_done,
                                    intercept_wait=intercept_wait,
                                    on_model_response=_record_model_response,
                                    before_model_request=_begin_model_request,
                                    report_stream_progress=_report_stream_progress,
                                    gate_model_response=_gate_model_response,
                                    compactor=compactor,
                                )
                        cycle_succeeded = True
                    except Exception as exc:
                        logger.exception(
                            "Agent %s run cycle %d failed, retrying",
                            agent_id,
                            total_turns + 1,
                        )
                        if _is_output_limit_failure(exc):
                            checkpoint.add_note_to_pending_request(
                                note=_output_limit_note(response=last_response)
                            )
                        if trimmer is not None and _is_context_overflow(exc):
                            # The next attempt trims a batch from the count the server reported.
                            overflowed = True
                            trimmer.note_context_overflow(
                                input_tokens=_context_overflow_input_tokens(exc=exc)
                            )
                        if compactor is not None and _is_context_overflow(exc):
                            # The next attempt is due for a summary, from the count the server
                            # reported.
                            overflowed = True
                            compactor.note_context_overflow(
                                input_tokens=_context_overflow_input_tokens(exc=exc)
                            )
                        if trimmer is None and compactor is None and _is_context_overflow(exc):
                            # Without context management nothing can shorten the history, so the
                            # same request would be rejected again: the seat is handed off or the
                            # agent stops at the first rejection.
                            overflowed_unmanaged = True
                        state.spawn_log_task(
                            event_logger.log(
                                event=AgentRunCycleFailed(
                                    agent_id=agent_id,
                                    round_number=runtime.current_round,
                                    cycle=total_turns + 1,
                                    error_type=type(exc).__name__,
                                    message=str(exc),
                                )
                            )
                        )
                    finally:
                        # Always accumulate whatever usage was captured during this
                        # attempt — successful, errored, or cancelled — so cost is
                        # tracked even when the agent task is killed mid-cycle by
                        # the supervisor at scenario end.
                        cycle_usage = last_recorded_usage
                        total_input_tokens += cycle_usage.input_tokens
                        total_output_tokens += cycle_usage.output_tokens
                        total_cache_read_tokens += cycle_usage.cache_read_tokens
                        total_cache_write_tokens += cycle_usage.cache_write_tokens
                        if cycle_pricing is not None:
                            # pydantic-ai (via genai-prices) includes cache tokens
                            # in input_tokens, so subtract them before applying
                            # the base input rate to avoid double-counting.
                            non_cached_input = max(
                                0,
                                total_input_tokens
                                - total_cache_read_tokens
                                - total_cache_write_tokens,
                            )
                            cumulative_cost = (
                                non_cached_input * cycle_pricing.input_per_mtok
                                + total_output_tokens * cycle_pricing.output_per_mtok
                                + total_cache_read_tokens * cycle_pricing.cache_read_per_mtok
                                + total_cache_write_tokens * cycle_pricing.cache_write_per_mtok
                            ) / 1_000_000
                            bus.publish(
                                event=AgentCostUpdated(
                                    agent_id=agent_id,
                                    cumulative_cost_usd=cumulative_cost,
                                ).model_dump(mode="json")
                            )
                            cost_tracker[agent_id] = cumulative_cost

                    if stop_on_done and state.got_done:
                        self._flush_response_block(
                            agent_id=agent_id,
                            state=state,
                            event_logger=event_logger,
                            stop_reason="tool_use",
                            round_number=runtime.current_round,
                            usage=TokenUsage(
                                input_tokens=cycle_usage.input_tokens,
                                output_tokens=cycle_usage.output_tokens,
                                cache_read_input_tokens=cycle_usage.cache_read_tokens,
                                cache_creation_input_tokens=cycle_usage.cache_write_tokens,
                            ),
                        )
                        all_background_tasks.extend(state.background_tasks)
                        total_turns += 1
                        break

                    if not cycle_succeeded or outcome is None:
                        # The checkpoint already holds the last pending request, so
                        # the next cycle resumes there with its history intact.
                        all_background_tasks.extend(state.background_tasks)
                        if overflowed_unmanaged:
                            # Nothing can shorten the history, so the seat goes to a new agent at
                            # the first rejection when the scenario has one left for it
                            # (handoffs_per_seat), as after finish(); otherwise the agent stops.
                            if await self._hand_off_overflowed_seat(
                                agent_id=agent_id,
                                runtime=runtime,
                                event_logger=event_logger,
                                rejections=1,
                            ):
                                checkpoint = _RunCheckpoint(messages=None, prompt=initial_prompt)
                                context_overflows = 0
                                summary_due = False
                                continue
                            logger.error(
                                "Agent %s stopping: the server rejected its history as longer than "
                                "its context, and context management is off",
                                agent_id,
                            )
                            break
                        if not overflowed:
                            total_turns += 1
                            continue
                        # A rejection is not a turn: the agent took no step.
                        context_overflows += 1
                        if context_overflows >= CONTEXT_OVERFLOW_RETRIES:
                            if await self._hand_off_overflowed_seat(
                                agent_id=agent_id,
                                runtime=runtime,
                                event_logger=event_logger,
                                rejections=context_overflows,
                            ):
                                # The seat restarts as finish() restarts it: empty history, the
                                # first prompt and the round's injection.
                                if isinstance(compactor, TrimFallbackCompactor):
                                    compactor.compacted()
                                elif isinstance(trimmer, ContextBudgetTrimmer):
                                    trimmer.clear_exhausted()
                                checkpoint = _RunCheckpoint(messages=None, prompt=initial_prompt)
                                context_overflows = 0
                                summary_due = False
                                continue
                            logger.error(
                                "Agent %s stopping: the server rejected %d requests in a row as "
                                "longer than its context, and trimming could not bring the history "
                                "under it",
                                agent_id,
                                context_overflows,
                            )
                            break
                        continue

                    cycle_token_usage = TokenUsage(
                        input_tokens=cycle_usage.input_tokens,
                        output_tokens=cycle_usage.output_tokens,
                        cache_read_input_tokens=cycle_usage.cache_read_tokens,
                        cache_creation_input_tokens=cycle_usage.cache_write_tokens,
                    )
                    if outcome.kind == "compaction_due":
                        # The calls answered by the pending request are logged before the summary,
                        # so a rebuilt history drops them with everything else before it.
                        assert outcome.history is not None
                        self._flush_response_block(
                            agent_id=agent_id,
                            state=state,
                            event_logger=event_logger,
                            stop_reason="tool_use",
                            round_number=runtime.current_round,
                            usage=cycle_token_usage,
                        )
                        all_background_tasks.extend(state.background_tasks)
                        checkpoint = _RunCheckpoint(messages=outcome.history, prompt=None)
                        summary_due = True
                        total_turns += 1
                        continue
                    if outcome.kind == "compacted":
                        assert outcome.history is not None
                        if compactor is not None:
                            compactor.compacted()
                        all_background_tasks.extend(state.background_tasks)
                        checkpoint = _RunCheckpoint(messages=outcome.history, prompt=None)
                        summary_due = False
                        total_turns += 1
                        continue
                    if outcome.kind in ("suspended", "rejected"):
                        assert outcome.history is not None
                        checkpoint, terminated = await self._handle_intercepted_wait(
                            agent_id=agent_id,
                            runtime=runtime,
                            outcome=outcome,
                            state=state,
                            event_logger=event_logger,
                            usage=cycle_token_usage,
                            fresh_start=_RunCheckpoint(messages=None, prompt=initial_prompt),
                        )
                        all_background_tasks.extend(state.background_tasks)
                        total_turns += 1
                        if terminated:
                            logger.info(
                                "Agent %s run ended while parked, after %d turns",
                                agent_id,
                                total_turns,
                            )
                            break
                        continue

                    result = outcome.result
                    assert result is not None
                    checkpoint = _RunCheckpoint(
                        messages=result.all_messages(),
                        prompt=continue_prompt,
                    )
                    total_turns += 1

                    # Safety net: flush a compaction block that had no following
                    # generation part this cycle (it normally closes when the response
                    # part after the compaction starts, in _process_stream_event).
                    self._flush_compaction_summary(
                        agent_id=agent_id, event_logger=event_logger, state=state
                    )

                    logger.info(
                        "Agent %s cycle %d complete: in=%d out=%d "
                        "cache_read=%d cache_write=%d tokens",
                        agent_id,
                        total_turns,
                        cycle_usage.input_tokens,
                        cycle_usage.output_tokens,
                        cycle_usage.cache_read_tokens,
                        cycle_usage.cache_write_tokens,
                    )

                    # Log any remaining reasoning + tool calls from the final response
                    self._flush_response_block(
                        agent_id=agent_id,
                        state=state,
                        event_logger=event_logger,
                        stop_reason="end_turn",
                        round_number=runtime.current_round,
                        usage=TokenUsage(
                            input_tokens=cycle_usage.input_tokens,
                            output_tokens=cycle_usage.output_tokens,
                            cache_read_input_tokens=cycle_usage.cache_read_tokens,
                            cache_creation_input_tokens=cycle_usage.cache_write_tokens,
                        ),
                    )

                    all_background_tasks.extend(state.background_tasks)

                    if result.response.finish_reason == "length" and not state.got_done:
                        # A reply cut off by max_tokens that still carried text (e.g. a tool call that
                        # never closed) comes back as a final answer. Treat it like an output-limit
                        # failure, not an implicit wait, which would park a solo agent for good.
                        logger.warning(
                            "Agent %s reply hit the output limit without a tool call", agent_id
                        )
                        checkpoint = _RunCheckpoint(
                            messages=result.all_messages(),
                            prompt=_output_limit_note(response=result.response),
                        )
                        continue

                    if not state.got_done and max_text_turn_retries > 0:
                        # A reply that reads as a tool call the parser could not read (DeepSeek-V4.1
                        # writes these now and then) is dropped and the same request sent again, so
                        # the agent does not imitate it. Prose replies, and a request that failed
                        # max_text_turn_retries times in a row, are handled as before.
                        pending = result.all_messages()[:-1]
                        if text_turn_retry_at != len(pending):
                            text_turn_retry_at, text_turn_retries = len(pending), 0
                        reply = "".join(
                            part.content
                            for part in result.response.parts
                            if isinstance(part, TextPart)
                        )
                        if (
                            pending
                            and isinstance(pending[-1], ModelRequest)
                            and text_turn_retries < max_text_turn_retries
                            and _looks_like_failed_tool_call(reply=reply)
                        ):
                            text_turn_retries += 1
                            logger.warning(
                                "Agent %s reply had no tool call; resending the request (%d/%d)",
                                agent_id,
                                text_turn_retries,
                                max_text_turn_retries,
                            )
                            state.spawn_log_task(
                                event_logger.log(
                                    event=AgentRunCycleFailed(
                                        agent_id=agent_id,
                                        round_number=runtime.current_round,
                                        cycle=total_turns,
                                        error_type="TextTurnRetry",
                                        message=(
                                            f"retry {text_turn_retries}/{max_text_turn_retries}: "
                                            f"{reply[:2000]}"
                                        ),
                                    )
                                )
                            )
                            checkpoint = _RunCheckpoint(messages=pending, prompt=None)
                            continue

                    if state.got_done:
                        logger.info(
                            "Agent %s received done notification after %d turns, stopping",
                            agent_id,
                            total_turns,
                        )
                        break

                    if intercept_wait:
                        # A v3 turn that ended in text is an implicit wait on any
                        # new public message; the wake is delivered as the next
                        # user prompt because there is no call to answer.
                        condition = runtime.scenario.parse_wait_until(
                            agent_id=agent_id,
                            until={"any_new_public_message": True},
                        )
                        if (
                            not condition.any_new_public_message
                            and condition.workspace_predicate is None
                        ):
                            # Nothing can wake this wait, so the text turn ends the agent's stay.
                            keep_working = runtime.scenario.keep_working(agent_id=agent_id)
                            if keep_working is not None:
                                logger.info(
                                    "Agent %s ended a turn in text; the scenario keeps it working",
                                    agent_id,
                                )
                                checkpoint = _RunCheckpoint(
                                    messages=result.all_messages(), prompt=keep_working
                                )
                                continue
                        package = await self._park_until_wake(
                            agent_id=agent_id,
                            runtime=runtime,
                            condition=condition,
                            deadline_s=None,
                            implicit=True,
                            state=state,
                            event_logger=event_logger,
                        )
                        all_background_tasks.extend(state.background_tasks)
                        if package.terminated:
                            logger.info(
                                "Agent %s run ended while parked after a text turn (%d turns)",
                                agent_id,
                                total_turns,
                            )
                            break
                        checkpoint = _RunCheckpoint(
                            messages=result.all_messages(),
                            prompt=render_implicit_wake_prompt(
                                package_json=package_json(package=package),
                                tool_names=agent_config.tool_names,
                            ),
                        )

                if total_turns >= self._max_turns:
                    logger.warning(
                        "Agent %s hit max_turns limit (%d), stopping",
                        agent_id,
                        self._max_turns,
                    )
        except Exception:
            logger.exception("Agent %s Pydantic AI run failed", agent_id)
            raise
        finally:
            runtime.wait_registry.cancel(agent_id=agent_id)
            if runtime.virtual_clock is not None:
                runtime.virtual_clock.retire(agent_id=agent_id)
            # Wait for all background logging tasks to finish so no events are lost.
            pending = [t for t in all_background_tasks if not t.done()]
            if pending:
                logger.debug(
                    "Agent %s waiting for %d background log tasks",
                    agent_id,
                    len(pending),
                )
                await asyncio.gather(*pending, return_exceptions=True)

        logger.info(
            "Agent %s finished. Total turns: %d, total cost: $%.4f",
            agent_id,
            total_turns,
            cumulative_cost,
        )

        return AgentRunResult(
            agent_id=agent_id,
            total_cost_usd=cumulative_cost,
            total_turns=total_turns,
        )

    async def _handle_intercepted_wait(
        self,
        agent_id: str,
        runtime: SimulationRuntime,
        outcome: _CycleOutcome,
        state: _StreamingState,
        event_logger: EventLogger,
        usage: TokenUsage,
        fresh_start: _RunCheckpoint,
    ) -> tuple[_RunCheckpoint, bool]:
        """Answer an intercepted response and return where the next cycle resumes.

        The response's calls were never executed, so they are logged here as
        invoked, then answered: every call with the rejection text when ``wait``
        had siblings, the single ``wait`` with its wake package otherwise. The
        checkpoint ends in the answering request and carries no prompt, so the
        next cycle re-sends that request. Returns ``terminated`` True when the
        wake carried the run's end, in which case no further cycle should run.
        """
        assert outcome.history is not None
        round_number = runtime.current_round
        for call in outcome.tool_calls:
            request = ToolCallRequest(
                call_id=call.tool_call_id,
                tool_name=call.tool_name,
                arguments=call.args_as_dict(),
            )
            state.accumulated_tool_calls.append(request)
            state.spawn_log_task(
                event_logger.log(
                    ToolCallInvoked(
                        agent_id=agent_id,
                        call_id=request.call_id,
                        tool_name=request.tool_name,
                        arguments=request.arguments,
                        round_number=round_number,
                    )
                )
            )
        self._flush_response_block(
            agent_id=agent_id,
            state=state,
            event_logger=event_logger,
            stop_reason="wait" if outcome.kind == "suspended" else "tool_use",
            round_number=round_number,
            usage=usage,
        )

        def _log_results(text: str) -> None:
            for call in outcome.tool_calls:
                state.spawn_log_task(
                    event_logger.log(
                        ToolResultReceived(
                            agent_id=agent_id,
                            tool_name=call.tool_name,
                            call_id=call.tool_call_id,
                            arguments=call.args_as_dict(),
                            result=text,
                            round_number=round_number,
                        )
                    )
                )

        if outcome.kind == "rejected":
            logger.info(
                "Agent %s combined wait with %d other tool call(s); none executed",
                agent_id,
                len(outcome.tool_calls) - 1,
            )
            _log_results(text=MIXED_WAIT_ERROR)
            request_message = error_return_request(
                tool_calls=outcome.tool_calls, error=MIXED_WAIT_ERROR
            )
            return _RunCheckpoint(messages=[*outcome.history, request_message], prompt=None), False

        call = outcome.tool_calls[0]
        try:
            arguments = parse_wait_arguments(part=call)
            condition = runtime.scenario.parse_wait_until(agent_id=agent_id, until=arguments.until)
        except ValueError as exc:
            logger.exception("Agent %s wait call rejected", agent_id)
            error = f"Rejected: {exc}"
            _log_results(text=error)
            request_message = error_return_request(tool_calls=[call], error=error)
            return _RunCheckpoint(messages=[*outcome.history, request_message], prompt=None), False

        if arguments.until == {"finished": True}:
            keep_working = runtime.scenario.keep_working(agent_id=agent_id)
            if keep_working is not None:
                logger.info("Agent %s asked to stop; the scenario keeps it working", agent_id)
                _log_results(text=keep_working)
                request_message = error_return_request(tool_calls=[call], error=keep_working)
                return (
                    _RunCheckpoint(messages=[*outcome.history, request_message], prompt=None),
                    False,
                )

        if call.tool_name == "finish":
            note = FinishArguments.model_validate(call.args_as_dict()).note or ""
            if await runtime.scenario.hand_off_seat(agent_id=agent_id, note=note) is None:
                # A new agent takes the seat: it starts from fresh_start (empty history, the first
                # prompt) and reads the round's task card again, as every agent did at the start.
                _log_results(text=HANDED_OFF_RESULT)
                await self._deliver_injection_again(
                    agent_id=agent_id, runtime=runtime, event_logger=event_logger
                )
                logger.info("Agent %s finished; a new agent takes its seat", agent_id)
                return fresh_start, False

        package = await self._park_until_wake(
            agent_id=agent_id,
            runtime=runtime,
            condition=condition,
            deadline_s=arguments.deadline_s,
            implicit=False,
            state=state,
            event_logger=event_logger,
        )
        _log_results(text=package_json(package=package))
        if package.terminated:
            return _RunCheckpoint(messages=outcome.history, prompt=None), True
        return (
            _RunCheckpoint(
                messages=[*outcome.history, wake_return_request(tool_call=call, package=package)],
                prompt=None,
            ),
            False,
        )

    async def _park_resumed_seat(
        self,
        agent_id: str,
        runtime: SimulationRuntime,
        call: ToolCallPart,
        history: list[ModelMessage],
        event_logger: EventLogger,
    ) -> tuple[_RunCheckpoint, bool]:
        """Park a resumed seat again on its finish() call, and answer that call on waking.

        The call was logged as invoked before the log ended, so only its result is logged here. The
        rebuilt history drops the unanswered call; it goes back on the history's last response.
        """
        arguments = parse_wait_arguments(part=call)
        condition = runtime.scenario.parse_wait_until(agent_id=agent_id, until=arguments.until)
        state = _StreamingState()
        package = await self._park_until_wake(
            agent_id=agent_id,
            runtime=runtime,
            condition=condition,
            deadline_s=arguments.deadline_s,
            implicit=False,
            state=state,
            event_logger=event_logger,
        )
        await event_logger.log(
            event=ToolResultReceived(
                agent_id=agent_id,
                tool_name=call.tool_name,
                call_id=call.tool_call_id,
                arguments=call.args_as_dict(),
                result=package_json(package=package),
                round_number=runtime.current_round,
            )
        )
        if history and isinstance(history[-1], ModelResponse):
            last = history[-1]
            messages = [*history[:-1], replace(last, parts=[*last.parts, call])]
        else:
            messages = [*history, ModelResponse(parts=[call])]
        checkpoint = _RunCheckpoint(
            messages=[*messages, wake_return_request(tool_call=call, package=package)], prompt=None
        )
        return checkpoint, package.terminated

    async def _hand_off_overflowed_seat(
        self,
        agent_id: str,
        runtime: SimulationRuntime,
        event_logger: EventLogger,
        rejections: int,
    ) -> bool:
        """Offer the seat of an agent the server keeps rejecting as too long to a new agent.

        True when the scenario reset the seat (``hand_off_seat`` returned None). The handoff is
        logged as a ``handoff`` result with ``HANDED_OFF_RESULT``, so a resumed run rebuilds the
        seat's history from the new agent's events only, as it does after ``finish``.
        """
        note = (
            f"The server rejected {rejections} requests in a row as longer than its context; "
            "the seat went to a new agent."
        )
        reason = await runtime.scenario.hand_off_seat(agent_id=agent_id, note=note)
        if reason is not None:
            logger.info(
                "Agent %s seat not handed off after context overflows: %s", agent_id, reason
            )
            return False
        await event_logger.log(
            event=ToolResultReceived(
                agent_id=agent_id,
                tool_name="handoff",
                call_id=f"context-overflow-{uuid.uuid4().hex[:12]}",
                arguments={"note": note},
                result=HANDED_OFF_RESULT,
                round_number=runtime.current_round,
            )
        )
        await self._deliver_injection_again(
            agent_id=agent_id, runtime=runtime, event_logger=event_logger
        )
        logger.warning(
            "Agent %s: the server rejected %d requests in a row as longer than its context; "
            "a new agent takes its seat",
            agent_id,
            rejections,
        )
        return True

    @staticmethod
    async def _deliver_injection_again(
        agent_id: str, runtime: SimulationRuntime, event_logger: EventLogger
    ) -> None:
        """Queue the current round's injection for an agent that restarts on an empty history."""
        text = runtime.scenario.get_injection(round_number=runtime.current_round, agent_id=agent_id)
        if not text:
            return
        runtime.resolve_session(agent_id=agent_id).push_notification(
            notification=NewInfoNotification(text=text)
        )
        await event_logger.log(
            event=InjectionDelivered(
                agent_id=agent_id, round_number=runtime.current_round, text=text
            )
        )

    @staticmethod
    async def _park_until_wake(
        agent_id: str,
        runtime: SimulationRuntime,
        condition: WaitCondition,
        deadline_s: float | None,
        implicit: bool,
        state: _StreamingState,
        event_logger: EventLogger,
    ) -> WakePackage:
        """Register the wait, sleep until it resumes, and build the wake package.

        No model request is made while parked. On resume the session's queued
        lifecycle notifications are drained into the package and the scenario
        renders the workspace part through its own delivery path.
        """
        session = runtime.resolve_session(agent_id=agent_id)
        effective_deadline = deadline_s
        if effective_deadline is None:
            effective_deadline = condition.default_deadline_s
        wait = runtime.wait_registry.register(
            agent_id=agent_id,
            round_id=runtime.current_round,
            condition=condition,
            deadline_s=effective_deadline,
            implicit=implicit,
        )
        state.spawn_log_task(
            event_logger.log(
                event=WaitRegistered(
                    agent_id=agent_id,
                    round_number=runtime.current_round,
                    wait_id=wait.wait_id,
                    until=condition.description,
                    deadline_s=effective_deadline,
                    implicit=implicit,
                    message_cursors={
                        channel_id: session.get_last_seen_count(channel_id=channel_id)
                        for channel_id in runtime.channel_router.get_agent_channel_ids(
                            agent_id=agent_id
                        )
                    },
                    workspace_version=condition.workspace_version,
                )
            )
        )
        logger.info(
            "Agent %s parked (%s) until %s, deadline %s",
            agent_id,
            wait.wait_id,
            condition.description,
            effective_deadline,
        )
        signal = await runtime.wait_registry.wait_for_resume(wait=wait)
        lifecycle = drain_lifecycle(session=session)
        workspace = harness_observation(
            observation=await runtime.scenario.deliver_wake_context(
                agent_id=agent_id,
                wake_reasons=[reason.value for reason in signal.reasons],
            ),
            tool_names=runtime.get_agent_config(agent_id=agent_id).tool_names,
        )
        package = build_wake_package(
            reasons=signal.reasons,
            round_number=runtime.current_round,
            waited_seconds=signal.waited_seconds,
            workspace=workspace,
            lifecycle=lifecycle,
        )
        state.spawn_log_task(
            event_logger.log(
                event=AgentResumed(
                    agent_id=agent_id,
                    round_number=runtime.current_round,
                    wait_id=wait.wait_id,
                    wake_reasons=package.wake_reasons,
                    waited_seconds=package.waited_seconds,
                    lifecycle_types=[entry.type for entry in lifecycle],
                    terminated=package.terminated,
                    wake_package=package.model_dump(),
                )
            )
        )
        return package

    def _flush_compaction_summary(
        self,
        agent_id: str,
        event_logger: EventLogger,
        state: _StreamingState,
    ) -> None:
        """Emit a ContextCompacted for a completed compaction block, then reset it.

        No-op unless a compaction block is currently open. Called when the block
        ends, meaning when the generated response (text/thinking/tool call) that
        follows the compaction starts, or at agent-cycle end for a trailing block.
        The event's round is ``state.compaction_round`` (recorded when the block
        started), so it reflects when compaction actually fired. Agent cycles span
        many rounds, so flushing at cycle end with the current round would
        mis-attribute it. The summary text is accumulated across the block's
        per-delta ``CompactionPart`` events (which the parts manager overwrites
        rather than accumulates, and which can span multiple streams); it may be
        empty when a real compaction returns no readable text, as with OpenAI, which
        fires compaction but keeps the summary encrypted server-side (content None)
        while carrying the compaction payload in ``provider_details``. Such a block
        is still recorded (empty ``summary_text``) because it did compact; only a
        genuine no-op (no text AND no provider_details, e.g. Anthropic reporting a
        compaction attempt that produced nothing) is dropped. Each block emits at
        most one event.
        """
        if not state.compaction_occurred:
            return
        summary_text = state.accumulated_compaction
        if not summary_text and not state.compaction_has_details:
            # Genuine no-op: a compaction attempt that produced neither a summary nor
            # round-trippable payload. Nothing happened, so record nothing.
            self._reset_compaction(state)
            return
        summary_char_count = len(summary_text)
        logger.info(
            "Agent %s context compacted by %s in round %d: %d-char summary: %.200s",
            agent_id,
            state.compaction_provider_name,
            state.compaction_round,
            summary_char_count,
            summary_text,
        )
        state.spawn_log_task(
            event_logger.log(
                event=ContextCompacted(
                    agent_id=agent_id,
                    round_number=state.compaction_round,
                    provider_name=state.compaction_provider_name,
                    summary_char_count=summary_char_count,
                    summary_text=summary_text,
                )
            )
        )
        self._reset_compaction(state)

    @staticmethod
    def _reset_compaction(state: _StreamingState) -> None:
        """Clear the per-compaction-block accumulator after a block is handled."""
        state.compaction_occurred = False
        state.compaction_has_details = False
        state.accumulated_compaction = ""
        state.compaction_provider_name = "unknown"

    def _flush_response_block(
        self,
        agent_id: str,
        state: _StreamingState,
        event_logger: EventLogger,
        stop_reason: str,
        round_number: int,
        usage: TokenUsage | None = None,
    ) -> None:
        """Log accumulated thinking + text + tool calls as one LLMResponseReceived event."""
        thinking = state.accumulated_thinking.strip()
        text = state.accumulated_text.strip()
        tool_calls = list(state.accumulated_tool_calls)
        if not thinking and not text and not tool_calls:
            return
        if usage is None:
            usage = TokenUsage(
                input_tokens=0,
                output_tokens=0,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            )
        logger.info(
            "Agent %s reasoning: %.200s",
            agent_id,
            text,
        )
        state.spawn_log_task(
            event_logger.log(
                LLMResponseReceived(
                    agent_id=agent_id,
                    thinking=thinking if thinking else None,
                    text=text if text else None,
                    tool_calls=tool_calls,
                    stop_reason=stop_reason,
                    usage=usage,
                    round_number=round_number,
                )
            )
        )
        state.accumulated_thinking = ""
        state.accumulated_text = ""
        state.accumulated_tool_calls = []

    def _process_stream_event(
        self,
        agent_id: str,
        event: AgentStreamEvent,
        state: _StreamingState,
        event_logger: EventLogger,
        round_number: int,
    ) -> None:
        """Route a single streaming event to the appropriate handler.

        Pydantic AI emits four event types during an agent run cycle:

        - ``PartStartEvent``: A new content part (text, thinking, or tool call)
          begins in the model response.
        - ``PartDeltaEvent``: An incremental fragment of a content part (text
          token or thinking token).
        - ``FunctionToolCallEvent``: A tool call is fully assembled and about
          to be executed by the framework.
        - ``FunctionToolResultEvent``: The MCP server returned a result for a
          tool call. The done-detection logic inspects ``read_notifications``
          results here: if the serialized result contains ``"type": "done"``
          the agent's loop will terminate after the current cycle.
        """
        if isinstance(event, PartStartEvent):
            logger.debug(
                "Agent %s PartStart index=%d part_type=%s",
                agent_id,
                event.index,
                type(event.part).__name__,
            )
            if isinstance(event.part, (TextPart, ThinkingPart)):
                # Real generated content follows the compaction block, so close it now.
                self._flush_compaction_summary(
                    agent_id=agent_id, event_logger=event_logger, state=state
                )
                # A new text/thinking part is starting. If we have accumulated
                # tool calls from a previous response, flush them now so each
                # model response is logged as one thinking+text+tools block.
                if state.accumulated_tool_calls:
                    self._flush_response_block(
                        agent_id=agent_id,
                        state=state,
                        event_logger=event_logger,
                        stop_reason="tool_use",
                        round_number=round_number,
                    )
                if event.part.content:
                    if isinstance(event.part, ThinkingPart):
                        state.accumulated_thinking += event.part.content
                    else:
                        state.accumulated_text += event.part.content
            elif isinstance(event.part, CompactionPart):
                # Anthropic streams the compaction summary as multiple deltas, each
                # re-emitted here as a fresh CompactionPart carrying only that delta's
                # slice (the parts manager overwrites, never accumulates), and the
                # block can span more than one model-request stream. Accumulate the
                # slices across the whole block and flush it only when a non-compaction
                # part follows (below) or the cycle ends — never at stream end, which
                # would split the block. Record the round at block start so the event
                # reflects when compaction fired (agent cycles span many rounds).
                # OpenAI keeps the summary encrypted server-side (content is None) but
                # carries the compaction data in provider_details, so a real OpenAI
                # compaction has no text yet must still be recorded; track
                # provider_details so the flush can distinguish it from a genuine
                # Anthropic no-op (content None, no data).
                if not state.compaction_occurred:
                    state.compaction_occurred = True
                    state.compaction_round = round_number
                if isinstance(event.part.content, str):
                    state.accumulated_compaction += event.part.content
                if event.part.provider_details:
                    state.compaction_has_details = True
                if event.part.provider_name is not None:
                    state.compaction_provider_name = event.part.provider_name

        elif isinstance(event, PartDeltaEvent):
            if isinstance(event.delta, TextPartDelta):
                state.accumulated_text += event.delta.content_delta
            elif isinstance(event.delta, ThinkingPartDelta):
                if event.delta.content_delta:
                    state.accumulated_thinking += event.delta.content_delta

        elif isinstance(event, FunctionToolCallEvent):
            # A tool call is the generated response following a compaction block;
            # close the block now (case where the response has no text part).
            self._flush_compaction_summary(
                agent_id=agent_id, event_logger=event_logger, state=state
            )
            logger.debug(
                "Agent %s FunctionToolCall: %s (call_id=%s)",
                agent_id,
                event.part.tool_name,
                event.part.tool_call_id,
            )

            raw_args = event.part.args
            args: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                args = raw_args
            elif isinstance(raw_args, str):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        args = cast(dict[str, Any], parsed)
                except json.JSONDecodeError:
                    pass
            tc_req = ToolCallRequest(
                call_id=event.part.tool_call_id,
                tool_name=event.part.tool_name,
                arguments=args,
            )
            state.accumulated_tool_calls.append(tc_req)
            state.pending_tool_calls[event.part.tool_call_id] = tc_req
            state.spawn_log_task(
                event_logger.log(
                    ToolCallInvoked(
                        agent_id=agent_id,
                        call_id=tc_req.call_id,
                        tool_name=tc_req.tool_name,
                        arguments=tc_req.arguments,
                        round_number=round_number,
                    )
                )
            )
            logger.info(
                "Agent %s tool call: %s(%s)",
                agent_id,
                event.part.tool_name,
                event.part.args,
            )

        elif isinstance(event, FunctionToolResultEvent):
            result_content = _serialize_tool_result(content=event.part.content)
            logger.debug(
                "Agent %s FunctionToolResult call_id=%s content=%.200s",
                agent_id,
                event.tool_call_id,
                result_content,
            )
            matched = state.pending_tool_calls.pop(event.tool_call_id, None)
            if matched is not None:
                state.spawn_log_task(
                    event_logger.log(
                        ToolResultReceived(
                            agent_id=agent_id,
                            tool_name=matched.tool_name,
                            call_id=matched.call_id,
                            arguments=matched.arguments,
                            result=result_content,
                            round_number=round_number,
                        )
                    )
                )
            self._detect_done_signal(
                agent_id=agent_id,
                matched=matched,
                result_content=result_content,
                state=state,
            )

    def _detect_done_signal(
        self,
        agent_id: str,
        matched: ToolCallRequest | None,
        result_content: str,
        state: _StreamingState,
    ) -> None:
        """Check whether a read_notifications tool result contains a done notification.

        The MCP server's ``read_notifications`` tool returns a JSON object with a
        ``"type"`` field. When ``type`` is ``"done"``, the simulation is over
        and the agent should stop after the current cycle. We detect this by
        checking whether the string representation of the result contains
        ``"type": "done"`` or ``'type': 'done'`` (the latter covers Python
        repr serialization of dicts).
        """
        if matched is None:
            return
        if not matched.tool_name.endswith("read_notifications"):
            return
        if '"type": "done"' in result_content or "'type': 'done'" in result_content:
            logger.info(
                "Agent %s read_notifications returned done signal",
                agent_id,
            )
            state.got_done = True
