"""Summary-based history compaction for self-hosted agents (``compaction.mode`` ``compact``,
the notes of ``trim_notes``, see ``noted_history``, and the fallback of ``trim_compact``, see
``TrimFallbackCompactor``).

The alternative to ``ContextBudgetTrimmer``, triggered by the same estimate
(``HistoryTokenEstimator``) at the same ``token_threshold``. Instead of trimming
parts of the history, the agent writes notes on its own state in one extra model
request (``request_context_summary``), and its history restarts from
``compacted_history``:

1. The first request as it was (system prompt and first prompt), with one more
   user part: the notes, the latest task briefing (``new_info`` notification) and
   the latest team table.
2. The last step only: the latest response, without its reasoning and with
   long tool-call arguments cut to their first line, and the pending request
   holding that response's tool returns.

The notes are written with the whole recent history in view, so nothing before
the last step is kept verbatim; the last step stays because its tool returns
need the calls they answer. The opening
request also records the briefing and team table in its ``metadata``, which is
not sent to the model, so a later compaction keeps them when no newer one
arrived in between.

The summary request is the agent's current history with an instruction added to
its pending request, sent with the agent's own tools and system prompt so the
server's prefix cache still covers the history. It caps output at
``SUMMARY_MAX_TOKENS`` and turns thinking off; the small cap is what leaves room
for a history near the threshold, where a normal request reserves
``agent_max_tokens``.
"""

import logging
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import NamedTuple, cast

from pydantic_ai import Agent
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits
from pydantic_graph import End

from glossogen.runners.communication_protocol import (
    render_context_notes,
    render_context_summary_notes,
)
from glossogen.runners.context_budget_processor import (
    ContextBudgetTrimmer,
    HistoryTokenEstimator,
    latest_briefing,
    latest_team_table,
    shortened_tool_call,
)
from glossogen.runners.history_cleanup_processor import clean_history

logger = logging.getLogger(__name__)

# Output cap of the summary request. Normal requests reserve agent_max_tokens of
# output; this request reserves far less, so a history near the threshold fits.
SUMMARY_MAX_TOKENS = 4096
# Keys of the opening request's metadata that record the briefing and team table its notes carry.
BRIEFING_METADATA_KEY = "compaction_briefing"
TEAM_TABLE_METADATA_KEY = "compaction_team_table"


class CompactedHistory(NamedTuple):
    """A history restarted from notes, and what its first request kept besides them."""

    messages: list[ModelMessage]
    briefing: str | None
    team_table: list[str]
    dropped_message_count: int


class ContextCompactor:
    """Says when one agent's history is due for a summary, from the trimmer's estimate."""

    def __init__(self, agent_id: str, token_threshold: int, thinking_in_requests: bool) -> None:
        self._agent_id = agent_id
        self._token_threshold = token_threshold
        self._estimator = HistoryTokenEstimator(
            token_threshold=token_threshold, thinking_in_requests=thinking_in_requests
        )

    def note_context_overflow(self, input_tokens: int | None) -> None:
        """Record a context-length rejection, so the next check is due."""
        self._estimator.note_context_overflow(input_tokens=input_tokens)

    def compaction_due(self, messages: list[ModelMessage]) -> bool:
        """Whether ``messages`` (ending in the pending request) should be summarized before sending.

        The estimate is taken on the history as the request sends it (after
        ``clean_history``), as the trimmer's is. A history with nothing before its
        last step is not due, since compacting it would drop nothing.
        """
        check = self._estimator.check(messages=clean_history(messages=messages))
        if not check.due:
            return False
        start = last_step_start(messages=messages)
        if start is None or start <= 1:
            logger.warning(
                "Agent %s history is over the context budget (~%d tokens, threshold %d) "
                "but has nothing before its last step to summarize",
                self._agent_id,
                check.estimate.tokens,
                self._token_threshold,
            )
            return False
        logger.info(
            "Agent %s history due for a summary (%s): ~%d tokens (threshold %d)",
            self._agent_id,
            check.trigger,
            check.estimate.tokens,
            self._token_threshold,
        )
        return True

    def compacted(self) -> None:
        """Called after the history was rebuilt from notes; the estimate needs no reset."""


class TrimFallbackCompactor:
    """``trim_compact``: says a history is due for notes once trimming cannot keep it under budget.

    The trimmer runs as in ``trim``. A compaction is due after a batch left the estimate over
    ``token_threshold`` (a history of many short steps keeps growing past what shortening can
    remove) or after the server rejected a request as longer than its context. The summary
    request then goes through the same trimmer, and its output cap (``SUMMARY_MAX_TOKENS``) is
    far below ``agent_max_tokens``, so it fits where the agent's next request did not.
    """

    def __init__(self, agent_id: str, trimmer: ContextBudgetTrimmer) -> None:
        self._agent_id = agent_id
        self._trimmer = trimmer
        self._overflowed = False

    def note_context_overflow(self, input_tokens: int | None) -> None:
        """Record a context-length rejection, so the next check is due."""
        _ = input_tokens
        self._overflowed = True

    def compaction_due(self, messages: list[ModelMessage]) -> bool:
        """Whether ``messages`` (ending in the pending request) are due for notes before sending."""
        if not self._trimmer.exhausted and not self._overflowed:
            return False
        start = last_step_start(messages=messages)
        if start is None or start <= 1:
            logger.warning(
                "Agent %s history cannot be trimmed under the context budget "
                "and has nothing before its last step to summarize",
                self._agent_id,
            )
            return False
        trigger = "trim left the history over the threshold"
        if self._overflowed:
            trigger = "server rejected a request as too long"
        logger.info("Agent %s history due for a summary (%s)", self._agent_id, trigger)
        return True

    def compacted(self) -> None:
        """Called after the history was rebuilt from notes; the next one waits for a new trigger."""
        self._overflowed = False
        self._trimmer.clear_exhausted()


def last_step_start(messages: list[ModelMessage]) -> int | None:
    """Index of the latest response, where the kept last step begins; None when there is none."""
    responses = [
        index for index in range(1, len(messages)) if isinstance(messages[index], ModelResponse)
    ]
    if not responses:
        return None
    return responses[-1]


def kept_last_response(response: ModelResponse) -> ModelResponse:
    """The last step's response without its reasoning, long tool-call arguments cut to a line."""
    parts: list[ModelResponsePart] = []
    for part in response.parts:
        if isinstance(part, ThinkingPart):
            continue
        if isinstance(part, ToolCallPart):
            shortened = shortened_tool_call(part=part)
            if shortened is not None:
                part = shortened
        parts.append(part)
    return replace(response, parts=parts)


def summary_request_history(messages: list[ModelMessage], instruction: str) -> list[ModelMessage]:
    """``messages`` with ``instruction`` added to the pending request that ends them."""
    pending = messages[-1]
    assert isinstance(pending, ModelRequest)
    part = UserPromptPart(content=instruction)
    return [*messages[:-1], replace(pending, parts=[*pending.parts, part])]


def noted_history(
    messages: list[ModelMessage], summary: str, simulated_time_s: float
) -> list[ModelMessage]:
    """``trim_notes``: ``messages`` with the notes after the first prompt, replacing earlier notes.

    Everything after the first request stays as it was; the trim that follows decides what is cut.
    """
    first = messages[0]
    assert isinstance(first, ModelRequest)
    system_parts = [part for part in first.parts if isinstance(part, SystemPromptPart)]
    prompts = [part for part in first.parts if isinstance(part, UserPromptPart)]
    notes = UserPromptPart(
        content=render_context_notes(summary=summary, simulated_time_s=simulated_time_s)
    )
    return [replace(first, parts=[*system_parts, *prompts[:1], notes]), *messages[1:]]


def opening_request(
    first: ModelRequest,
    summary: str,
    simulated_time_s: float,
    briefing: str | None,
    team_table: list[str],
) -> ModelRequest:
    """``first``'s system prompt and first prompt, followed by the notes block.

    A first request rebuilt by an earlier compaction carries an older notes block
    after its first prompt; only the first prompt is kept. ``briefing`` and
    ``team_table`` are also recorded in the request's metadata.
    """
    system_parts = [part for part in first.parts if isinstance(part, SystemPromptPart)]
    prompts = [part for part in first.parts if isinstance(part, UserPromptPart)]
    notes = UserPromptPart(
        content=render_context_summary_notes(
            summary=summary,
            simulated_time_s=simulated_time_s,
            briefing=briefing,
            team_table=team_table,
        )
    )
    return ModelRequest(
        parts=[*system_parts, *prompts[:1], notes],
        metadata={BRIEFING_METADATA_KEY: briefing, TEAM_TABLE_METADATA_KEY: team_table},
    )


def compacted_history(
    messages: list[ModelMessage], summary: str, simulated_time_s: float
) -> CompactedHistory:
    """The history restarted from ``summary``: the opening with the notes, then the last step."""
    start = last_step_start(messages=messages)
    assert start is not None
    first = messages[0]
    assert isinstance(first, ModelRequest)
    # A tool result anywhere after the opening is newer than what an earlier compaction carried.
    carried = first.metadata or {}
    briefing = cast(str | None, carried.get(BRIEFING_METADATA_KEY))
    briefing_part = latest_briefing(messages=messages)
    if briefing_part is not None:
        briefing = briefing_part.model_response_str()
    team_table = latest_team_table(messages=messages)
    if not team_table:
        team_table = cast(list[str], carried.get(TEAM_TABLE_METADATA_KEY, []))
    opening = opening_request(
        first=first,
        summary=summary,
        simulated_time_s=simulated_time_s,
        briefing=briefing,
        team_table=team_table,
    )
    return CompactedHistory(
        messages=[
            opening,
            kept_last_response(response=cast(ModelResponse, messages[start])),
            *messages[start + 1 :],
        ],
        briefing=briefing,
        team_table=team_table,
        dropped_message_count=start - 1,
    )


def summary_text(response: ModelResponse) -> str:
    """The text of a summary reply; a reply with none fails like any other bad response."""
    text = "\n".join(part.content for part in response.parts if isinstance(part, TextPart)).strip()
    if not text:
        raise UnexpectedModelBehavior("The context-summary reply contained no text")
    return text


async def request_context_summary(
    agent: Agent[None, str],
    history: list[ModelMessage],
    model_settings: ModelSettings,
    record_usage: Callable[[RunUsage], None],
    before_model_request: Callable[[], None],
    on_model_response: Callable[[ModelResponse], None],
    gate_model_response: Callable[[ModelResponse], Awaitable[None]],
) -> ModelResponse:
    """Send ``history`` (ending in the summary request) as one model request and return the reply.

    The callbacks are the ones every model request goes through, so the reply
    is logged, counted in usage and cost, and held by the virtual clock like any
    other. No tool the reply calls is run.
    """
    async with agent.iter(
        user_prompt=None,
        message_history=history,
        usage_limits=UsageLimits(request_limit=None),
        model_settings=model_settings,
    ) as agent_run:
        try:
            node = agent_run.next_node
            while not isinstance(node, End):
                if Agent.is_call_tools_node(node):
                    on_model_response(node.model_response)
                    await gate_model_response(node.model_response)
                    return node.model_response
                if Agent.is_model_request_node(node):
                    before_model_request()
                node = await agent_run.next(node)
            raise UnexpectedModelBehavior("The context-summary request ended without a reply")
        finally:
            record_usage(agent_run.usage)
