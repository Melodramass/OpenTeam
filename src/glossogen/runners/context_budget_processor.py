"""History trimming that keeps a self-hosted agent's input under a token budget.

Self-hosted OpenAI-compatible servers (vLLM, SGLang) have no provider-native
compaction, and a request whose input plus ``max_tokens`` exceeds the server's
context length is rejected with a 400. ``ContextBudgetTrimmer`` is wired in as a
``ProcessHistory`` capability when ``compaction.enabled`` is set for a
self-hosted agent and ``compaction.mode`` is ``trim`` or ``trim_compact``. ``HistoryTokenEstimator``
holds the estimate and is shared with ``compact`` mode
(``context_summary_compaction``), which replaces older history with notes the
agent writes instead of trimming it.

It trims in batches between two watermarks. While the estimated input stays
under ``token_threshold`` the history goes out unchanged, so each request
extends the previous one and the server's prefix cache covers all of it. Once
the estimate passes ``token_threshold``, one batch trims it down to
``token_target``. The server prefills the edited history once, and the requests
after it extend the trimmed history until it grows back to the threshold. A
batch removes, in order:

1. Reasoning (``ThinkingPart``) from every response except the latest
   ``thinking_kept``.
2. The content of tool results older than the most recent messages, oldest
   first, except lifecycle notifications (``new_info`` task cards and ``done``;
   a briefing delivered again later is kept only in its latest copy). A trimmed
   result keeps the public message bodies it delivered, which no later result
   repeats, and its team table (``team_table``) when no later result delivered
   one; a kept table is dropped once a newer one arrives.
3. Long tool-call arguments older than the most recent messages, oldest first:
   each keeps its first line (for a heredoc, the command and the file it writes)
   and a note of how much was cut. Messages the agent sent to its team are kept
   whole: its own call is the only copy of what it told the others.

Steps 2 and 3 stop once the estimate reaches ``token_target``.

The estimate is priced from the latest server-reported usage, which counts the
history as it stood when that response was generated; characters added or
removed since are priced at the ratio that usage implies. A history with no
reported usage (one rebuilt for a resume) is priced by its characters at
``UNPRICED_TOKENS_PER_CHARACTER``, so a long one is trimmed before it is sent.
When the server rejects a request for its length,
``note_context_overflow`` records the input count it reported, and the next call
trims a batch from at least that count.

Tool-call/tool-return pairing and request/response alternation are preserved,
and the transform is idempotent. pydantic-ai stores the processed history, so
trimmed content stays trimmed on later requests.
"""

import json
import logging
from dataclasses import replace
from datetime import datetime
from typing import Any, NamedTuple, cast

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
)

from glossogen.models.public_message_block import PUBLIC_MESSAGES_HEADER, public_message_block
from glossogen.runners.communication_protocol import V3_SEND_TOOL_NAME
from glossogen.runners.history_cleanup_processor import (
    drop_empty_notification_polls,
    notification_type_of,
)
from glossogen.runtime.activity_notification import NotificationType

logger = logging.getLogger(__name__)

# Tokens per character when a rejection names no input count and no response
# carries usage. Qwen tokenizers split digits individually, so opaque IDs such
# as r264889 cost about one token per character; 0.4 errs toward over-estimating.
FALLBACK_TOKENS_PER_CHARACTER = 0.4
# Tokens per character for a history no response has priced. Server usage on Qwen3.8 team-run
# histories gave about 0.31 for both reasoning and tool-call arguments; this errs slightly high.
UNPRICED_TOKENS_PER_CHARACTER = 0.33
# Bounds on the ratio calibrated from server usage. The request's token count
# also covers tool schemas, which the history's characters do not.
MIN_TOKENS_PER_CHARACTER = 0.25
MAX_TOKENS_PER_CHARACTER = 1.0
# Tool results and tool-call arguments inside this many trailing messages are
# never trimmed, so the agent keeps its latest steps verbatim.
RECENT_MESSAGES_KEPT = 12
TRIMMED_TOOL_RESULT = "[older tool result removed to fit the context window]"
KEPT_MESSAGES_NOTE = "[public messages it delivered are kept below]"
# A tool result's team table: one line per teammate, the latest copy is current.
TEAM_TABLE_KEY = "team_table"
KEPT_TABLE_NOTE = "[the latest team table it delivered is kept below]"
TEAM_TABLE_HEADER = "TEAM TABLE"
# A tool-call argument longer than this (as text) is shortened to its first
# line, cut at ARGUMENT_HEAD_CHARACTERS. A shortened argument is shorter than
# the limit, so shortening is idempotent.
LONG_ARGUMENT_CHARACTERS = 400
ARGUMENT_HEAD_CHARACTERS = 200
SHORTENED_ARGUMENT_NOTE = "removed to fit the context window"
# Stands in for a response that held only reasoning, when a batch drops all reasoning.
DROPPED_REASONING_NOTE = "[reasoning removed to fit the context window]"
# Tools whose arguments are a message to the team; their calls are never shortened.
MESSAGE_TOOL_NAMES = frozenset({V3_SEND_TOOL_NAME, "send_message"})
_PINNED_NOTIFICATION_TYPES = frozenset(
    {NotificationType.NEW_INFO.value, NotificationType.DONE.value}
)


class TokenEstimate:
    """Estimated input tokens for a history, and the ratio used to price edits."""

    def __init__(self, tokens: float, tokens_per_character: float) -> None:
        self.tokens = tokens
        self.tokens_per_character = tokens_per_character

    def subtract_characters(self, characters: int) -> None:
        """Lower the estimate by the tokens ``characters`` removed characters cost."""
        self.tokens -= characters * self.tokens_per_character


class BudgetCheck(NamedTuple):
    """A history's estimate, whether it is due for a cut, and what made it due."""

    estimate: TokenEstimate
    due: bool
    trigger: str


class _TrimStep(NamedTuple):
    """A history after one trimming step, and how many parts the step edited."""

    messages: list[ModelMessage]
    edited_parts: int


class _KeptContent(NamedTuple):
    """What a trimmed result's placeholder keeps: public message lines and team table lines."""

    messages: list[str]
    table: list[str]


class _UsageKey(NamedTuple):
    """Identifies a response with server usage across copies made by ``replace``."""

    timestamp: datetime
    input_tokens: int
    output_tokens: int


class HistoryTokenEstimator:
    """Estimates one agent's input tokens and says when they pass ``token_threshold``.

    Shared by the trimmer and by ``compact`` mode (``context_summary_compaction``),
    so both cut a history at the same estimate.
    """

    def __init__(self, token_threshold: int, thinking_in_requests: bool) -> None:
        self._token_threshold = token_threshold
        # Reasoning that is never sent back costs the request nothing, so it is
        # priced at zero and stripping it is not a way to get under budget.
        self._thinking_in_requests = thinking_in_requests
        # The latest response with server usage, and the characters of the
        # history up to and including it when it was first seen: what that usage
        # counted. Edits after it lower the current character count against this
        # one. An edit whose request then failed is not stored by pydantic-ai, so
        # the retry sees the unedited history and prices it as such.
        self._usage_key: _UsageKey | None = None
        self._usage_characters = 0
        # Set by note_context_overflow; consumed by the next check.
        self._overflow_pending = False
        self._overflow_input_tokens: int | None = None

    def note_context_overflow(self, input_tokens: int | None) -> None:
        """Record that the server rejected the last request as too long.

        ``input_tokens`` is the input count the server reported, or None when
        its error named none. The next ``check`` is due and estimates at least
        that count, whatever the usage says.
        """
        self._overflow_pending = True
        self._overflow_input_tokens = input_tokens

    def check(self, messages: list[ModelMessage]) -> BudgetCheck:
        """Estimate ``messages``; due above the threshold or after a rejection."""
        estimate = self._usage_estimate(messages=messages)
        if self._overflow_pending:
            self._overflow_pending = False
            return BudgetCheck(
                estimate=self._overflow_estimate(messages=messages, usage_estimate=estimate),
                due=True,
                trigger=f"server rejected {self._overflow_input_tokens} input tokens as too long",
            )
        if estimate is None:
            estimate = TokenEstimate(
                tokens=_message_characters(
                    messages=messages, count_thinking=self._thinking_in_requests
                )
                * UNPRICED_TOKENS_PER_CHARACTER,
                tokens_per_character=UNPRICED_TOKENS_PER_CHARACTER,
            )
        return BudgetCheck(
            estimate=estimate,
            due=estimate.tokens > self._token_threshold,
            trigger="estimate over the threshold",
        )

    def _usage_estimate(self, messages: list[ModelMessage]) -> TokenEstimate | None:
        """Estimate from the latest response with server usage, or None when no response has any."""
        count_thinking = self._thinking_in_requests
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if not isinstance(message, ModelResponse) or not _has_usage(message=message):
                continue
            key = _UsageKey(
                timestamp=message.timestamp,
                input_tokens=message.usage.input_tokens,
                output_tokens=message.usage.output_tokens,
            )
            if key != self._usage_key:
                self._usage_key = key
                self._usage_characters = _message_characters(
                    messages=messages[: index + 1], count_thinking=count_thinking
                )
            reported = message.usage.input_tokens + message.usage.output_tokens
            ratio = _tokens_per_character(tokens=reported, characters=self._usage_characters)
            characters = _message_characters(messages=messages, count_thinking=count_thinking)
            return TokenEstimate(
                tokens=reported + (characters - self._usage_characters) * ratio,
                tokens_per_character=ratio,
            )
        return None

    def _overflow_estimate(
        self, messages: list[ModelMessage], usage_estimate: TokenEstimate | None
    ) -> TokenEstimate:
        """The estimate after a rejection: at least the count the server reported.

        A rejection that named no count still means the input was over the
        server's limit, which is above the threshold.
        """
        reported = self._overflow_input_tokens
        if usage_estimate is not None:
            floor = self._token_threshold
            if reported is not None:
                floor = reported
            usage_estimate.tokens = max(usage_estimate.tokens, floor)
            return usage_estimate
        characters = _message_characters(
            messages=messages, count_thinking=self._thinking_in_requests
        )
        if reported is None:
            return TokenEstimate(
                tokens=max(characters * FALLBACK_TOKENS_PER_CHARACTER, self._token_threshold),
                tokens_per_character=FALLBACK_TOKENS_PER_CHARACTER,
            )
        return TokenEstimate(
            tokens=reported,
            tokens_per_character=_tokens_per_character(tokens=reported, characters=characters),
        )


class ContextBudgetTrimmer:
    """Trims one agent's history in batches once its estimated input exceeds ``token_threshold``."""

    def __init__(
        self,
        agent_id: str,
        token_threshold: int,
        token_target: int,
        thinking_kept: int,
        thinking_in_requests: bool,
        signed_thinking: bool = False,
    ) -> None:
        """``signed_thinking``: reasoning is signed over the conversation before it (Anthropic), so
        a batch, which edits that conversation, drops the reasoning of every response."""
        if not 0 < token_target < token_threshold:
            raise ValueError(
                f"token_target ({token_target}) must be positive and below "
                f"token_threshold ({token_threshold})"
            )
        if thinking_kept < 1:
            raise ValueError(f"thinking_kept must be at least 1, got {thinking_kept}")
        self._agent_id = agent_id
        self._token_threshold = token_threshold
        self._token_target = token_target
        self._thinking_kept = thinking_kept
        self._thinking_in_requests = thinking_in_requests
        self._signed_thinking = signed_thinking
        self._estimator = HistoryTokenEstimator(
            token_threshold=token_threshold, thinking_in_requests=thinking_in_requests
        )
        # Set when the latest batch left the estimate over the threshold; read by trim_compact.
        self._exhausted = False

    @property
    def exhausted(self) -> bool:
        """Whether the latest batch left the history over ``token_threshold``."""
        return self._exhausted

    def clear_exhausted(self) -> None:
        """Forget the latest batch's result, after the history was rebuilt from notes."""
        self._exhausted = False

    def note_context_overflow(self, input_tokens: int | None) -> None:
        """Record that the server rejected the last request as too long.

        ``input_tokens`` is the input count the server reported, or None when
        its error named none. The next ``trim`` trims a batch from at least that
        count, whatever the estimate says.
        """
        self._estimator.note_context_overflow(input_tokens=input_tokens)

    def trim(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Return ``messages`` unchanged under the threshold, otherwise trimmed to the target."""
        return self._trim(messages=messages, force=False)

    def trim_now(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Trim ``messages`` a batch whatever the estimate (``trim_notes``, after the notes)."""
        return self._trim(messages=messages, force=True)

    def _trim(self, messages: list[ModelMessage], force: bool) -> list[ModelMessage]:
        count_thinking = self._thinking_in_requests
        check = self._estimator.check(messages=messages)
        if not check.due and not force:
            return messages
        estimate = check.estimate
        before = estimate.tokens
        thinking = _TrimStep(messages=messages, edited_parts=0)
        if self._signed_thinking:
            # The batch edits the history anyway: the empty polls kept until now go too.
            without_polls = drop_empty_notification_polls(messages=messages)
            estimate.subtract_characters(
                characters=_message_characters(messages=messages, count_thinking=True)
                - _message_characters(messages=without_polls, count_thinking=True)
            )
            thinking = _strip_all_thinking(messages=without_polls, estimate=estimate)
        elif count_thinking:
            thinking = _strip_old_thinking(
                messages=messages,
                estimate=estimate,
                responses_kept=self._thinking_kept,
            )
        results = _trim_old_tool_results(
            messages=thinking.messages,
            estimate=estimate,
            token_target=self._token_target,
            count_thinking=count_thinking,
        )
        calls = _shorten_old_tool_calls(
            messages=results.messages,
            estimate=estimate,
            token_target=self._token_target,
        )
        logger.info(
            "Agent %s history trimmed (%s): ~%d -> ~%d tokens (threshold %d, target %d); "
            "reasoning dropped from %d responses, %d tool results and %d tool calls shortened",
            self._agent_id,
            check.trigger,
            before,
            estimate.tokens,
            self._token_threshold,
            self._token_target,
            thinking.edited_parts,
            results.edited_parts,
            calls.edited_parts,
        )
        self._exhausted = estimate.tokens > self._token_threshold
        if self._exhausted:
            logger.warning(
                "Agent %s history still exceeds the context budget after trimming "
                "(~%d tokens, threshold %d)",
                self._agent_id,
                estimate.tokens,
                self._token_threshold,
            )
        return calls.messages


class SlidingWindowTruncator:
    """Drops one agent's oldest turns whole once its estimated input exceeds ``token_threshold``.

    The plain baseline for ``ContextBudgetTrimmer``: same estimate, threshold and target, but it picks
    nothing. It keeps the first request (system prompt and task) and removes the oldest response together
    with the request carrying its tool results, turn after turn, until the estimate is under ``token_target``.
    The latest turn always stays.
    """

    def __init__(
        self,
        agent_id: str,
        token_threshold: int,
        token_target: int,
        thinking_in_requests: bool,
    ) -> None:
        if not 0 < token_target < token_threshold:
            raise ValueError(
                f"token_target ({token_target}) must be positive and below "
                f"token_threshold ({token_threshold})"
            )
        self._agent_id = agent_id
        self._token_threshold = token_threshold
        self._token_target = token_target
        self._thinking_in_requests = thinking_in_requests
        self._estimator = HistoryTokenEstimator(
            token_threshold=token_threshold, thinking_in_requests=thinking_in_requests
        )

    def note_context_overflow(self, input_tokens: int | None) -> None:
        """Record that the server rejected the last request as too long; the next ``trim`` cuts."""
        self._estimator.note_context_overflow(input_tokens=input_tokens)

    def trim(self, messages: list[ModelMessage]) -> list[ModelMessage]:
        """Return ``messages`` unchanged under the threshold, otherwise without their oldest turns."""
        check = self._estimator.check(messages=messages)
        if not check.due or len(messages) < 2:
            return messages
        estimate = check.estimate
        before = estimate.tokens
        head = messages[:1]
        rest = messages[1:]
        turns = 0
        while len(rest) > 2 and estimate.tokens > self._token_target:
            dropped = [rest[0]]
            rest = rest[1:]
            # The request after a dropped response carries that response's tool results.
            if isinstance(dropped[0], ModelResponse) and rest and isinstance(rest[0], ModelRequest):
                dropped.append(rest[0])
                rest = rest[1:]
            estimate.subtract_characters(
                _message_characters(messages=dropped, count_thinking=self._thinking_in_requests)
            )
            turns += 1
        logger.info(
            "Agent %s history truncated (%s): ~%d -> ~%d tokens (threshold %d, target %d); "
            "%d oldest turns dropped",
            self._agent_id,
            check.trigger,
            before,
            estimate.tokens,
            self._token_threshold,
            self._token_target,
            turns,
        )
        return head + rest


def _part_characters(part: Any, count_thinking: bool) -> int:
    """Characters a message part contributes to the rendered prompt.

    Reasoning counts only when it is sent back to the model.
    """
    if isinstance(part, ThinkingPart):
        if count_thinking:
            return len(part.content)
        return 0
    if isinstance(part, TextPart):
        return len(part.content)
    if isinstance(part, ToolCallPart):
        return len(part.args_as_json_str())
    if isinstance(part, ToolReturnPart):
        return len(part.model_response_str())
    content = getattr(part, "content", None)
    if isinstance(content, str):
        return len(content)
    return 0


def _message_characters(messages: list[ModelMessage], count_thinking: bool) -> int:
    """Total characters across every part of ``messages``."""
    return sum(
        _part_characters(part=part, count_thinking=count_thinking)
        for message in messages
        for part in message.parts
    )


def _has_usage(message: ModelMessage) -> bool:
    """True for a response carrying server-reported input tokens."""
    return isinstance(message, ModelResponse) and message.usage.input_tokens > 0


def _tokens_per_character(tokens: float, characters: int) -> float:
    """The ratio ``tokens`` over ``characters`` implies, within the calibration bounds."""
    if characters <= 0:
        return FALLBACK_TOKENS_PER_CHARACTER
    return min(max(tokens / characters, MIN_TOKENS_PER_CHARACTER), MAX_TOKENS_PER_CHARACTER)


def _strip_old_thinking(
    messages: list[ModelMessage],
    estimate: TokenEstimate,
    responses_kept: int,
) -> _TrimStep:
    """Drop reasoning from every response except the latest ``responses_kept``."""
    response_indices = [
        index for index, message in enumerate(messages) if isinstance(message, ModelResponse)
    ]
    kept_indices = set(response_indices[-responses_kept:])
    result: list[ModelMessage] = []
    stripped = 0
    for index, message in enumerate(messages):
        if not isinstance(message, ModelResponse) or index in kept_indices:
            result.append(message)
            continue
        kept = [part for part in message.parts if not isinstance(part, ThinkingPart)]
        if len(kept) == len(message.parts) or not kept:
            # Nothing to strip, or stripping would leave an empty response.
            result.append(message)
            continue
        estimate.subtract_characters(
            characters=sum(
                _part_characters(part=part, count_thinking=True)
                for part in message.parts
                if isinstance(part, ThinkingPart)
            )
        )
        result.append(replace(message, parts=kept))
        stripped += 1
    return _TrimStep(messages=result, edited_parts=stripped)


def _strip_all_thinking(messages: list[ModelMessage], estimate: TokenEstimate) -> _TrimStep:
    """Drop reasoning from every response; one left empty keeps a note in its place.

    Anthropic checks each thinking block against the conversation before it, and a batch edits
    that conversation, so no block can stay. Dropping all of them is allowed, and the requests
    after the batch extend the trimmed history, so the blocks they bring back stay valid.
    """
    result: list[ModelMessage] = []
    stripped = 0
    for message in messages:
        if not isinstance(message, ModelResponse):
            result.append(message)
            continue
        thinking = [part for part in message.parts if isinstance(part, ThinkingPart)]
        if not thinking:
            result.append(message)
            continue
        removed = sum(_part_characters(part=part, count_thinking=True) for part in thinking)
        kept: list[ModelResponsePart] = [
            part for part in message.parts if not isinstance(part, ThinkingPart)
        ]
        if not kept:
            kept = [TextPart(content=DROPPED_REASONING_NOTE)]
            removed -= len(DROPPED_REASONING_NOTE)
        estimate.subtract_characters(characters=removed)
        result.append(replace(message, parts=kept))
        stripped += 1
    return _TrimStep(messages=result, edited_parts=stripped)


def _is_pinned_tool_return(part: ToolReturnPart, superseded: set[str]) -> bool:
    """True for lifecycle notifications, which carry the agent's task card.

    A notification whose exact content is delivered again later in the history
    (a re-sent briefing) is pinned only in its latest copy.
    """
    if notification_type_of(part=part) not in _PINNED_NOTIFICATION_TYPES:
        return False
    return part.tool_call_id not in superseded


def _superseded_notification_call_ids(messages: list[ModelMessage]) -> set[str]:
    """Call ids of lifecycle notifications whose content recurs in a later tool return."""
    seen: set[str] = set()
    superseded: set[str] = set()
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in message.parts:
            if not isinstance(part, ToolReturnPart):
                continue
            if notification_type_of(part=part) not in _PINNED_NOTIFICATION_TYPES:
                continue
            key = _notification_identity(part=part)
            if key in seen:
                superseded.add(part.tool_call_id)
            seen.add(key)
    return superseded


def _notification_identity(part: ToolReturnPart) -> str:
    """The notification a return delivers, ignoring per-delivery queue counters."""
    content = part.content
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return part.model_response_str()
    if isinstance(content, dict):
        payload = {
            key: value
            for key, value in cast(dict[str, Any], content).items()
            if key not in ("pending_count", "current_round")
        }
        return json.dumps(payload, sort_keys=True, default=str)
    return part.model_response_str()


def _delivered_message_lines(content: object) -> list[str]:
    """Public message bodies a tool result delivered, rendered as text.

    Covers the rendered block that workspace results end with (including a
    string field inside a JSON result, such as a wake package's ``workspace``)
    and the ``new_messages`` list a ``send_message`` result returns.
    """
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            block = public_message_block(text=content)
            if block is None:
                return []
            return [block]
        if isinstance(parsed, (dict, list)):
            return _delivered_message_lines(content=cast(object, parsed))
        return []
    lines: list[str] = []
    if isinstance(content, dict):
        mapping = cast(dict[str, Any], content)
        new_messages = mapping.get("new_messages")
        if isinstance(new_messages, list) and new_messages:
            lines.append(PUBLIC_MESSAGES_HEADER)
            for entry in cast(list[Any], new_messages):
                if isinstance(entry, dict):
                    item = cast(dict[str, Any], entry)
                    lines.append(
                        f"[round {item.get('round')}; {item.get('sender')}] {item.get('text')}"
                    )
        for key, value in mapping.items():
            if key != "new_messages":
                lines.extend(_delivered_message_lines(content=value))
    elif isinstance(content, list):
        for value in cast(list[Any], content):
            lines.extend(_delivered_message_lines(content=value))
    return lines


def _team_table_lines(content: object) -> list[str]:
    """The team table a result delivered, or the one a trimmed result's placeholder kept."""
    if isinstance(content, str):
        if content.startswith(TRIMMED_TOOL_RESULT):
            return _kept_content(placeholder=content).table
        try:
            content = json.loads(content)
        except (json.JSONDecodeError, ValueError):
            return []
    if isinstance(content, dict):
        table = cast(dict[str, Any], content).get(TEAM_TABLE_KEY)
        if isinstance(table, list):
            return [str(line) for line in cast(list[Any], table)]
    return []


def _latest_team_table_call_id(messages: list[ModelMessage]) -> str | None:
    """Call id of the latest tool result that delivered a team table or kept one, if any did."""
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart) and _team_table_lines(content=part.content):
                return part.tool_call_id
    return None


def latest_team_table(messages: list[ModelMessage]) -> list[str]:
    """Lines of the latest team table a tool result delivered or a trimmed result kept."""
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if isinstance(part, ToolReturnPart):
                lines = _team_table_lines(content=part.content)
                if lines:
                    return lines
    return []


def latest_briefing(messages: list[ModelMessage]) -> ToolReturnPart | None:
    """The latest tool result that delivered a ``new_info`` notification (a task card), if any."""
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        for part in reversed(message.parts):
            if (
                isinstance(part, ToolReturnPart)
                and notification_type_of(part=part) == NotificationType.NEW_INFO.value
            ):
                return part
    return None


def _placeholder(messages: list[str], table: list[str]) -> str:
    """The text that replaces a trimmed result, with the message and table lines it keeps."""
    head = [TRIMMED_TOOL_RESULT]
    body = list(messages)
    if messages:
        head.append(KEPT_MESSAGES_NOTE)
    if table:
        head.append(KEPT_TABLE_NOTE)
        body.extend([TEAM_TABLE_HEADER, *table])
    return "\n".join([" ".join(head), *body])


def _kept_content(placeholder: str) -> _KeptContent:
    """The message and table lines a placeholder written by ``_placeholder`` keeps."""
    lines = placeholder.split("\n")
    if KEPT_TABLE_NOTE not in lines[0]:
        return _KeptContent(messages=lines[1:], table=[])
    header = len(lines) - 1 - lines[::-1].index(TEAM_TABLE_HEADER)
    return _KeptContent(messages=lines[1:header], table=lines[header + 1 :])


def _trimmed_content(part: ToolReturnPart, keep_table: bool) -> str:
    """The placeholder that replaces a trimmed result, keeping its public messages and, when
    ``keep_table``, its team table."""
    table: list[str] = []
    if keep_table:
        table = _team_table_lines(content=part.content)
    return _placeholder(messages=_delivered_message_lines(content=part.content), table=table)


def _is_trimmed(part: ToolReturnPart) -> bool:
    """True for a result this trimmer has already replaced."""
    return isinstance(part.content, str) and part.content.startswith(TRIMMED_TOOL_RESULT)


def _trim_old_tool_results(
    messages: list[ModelMessage],
    estimate: TokenEstimate,
    token_target: int,
    count_thinking: bool,
) -> _TrimStep:
    """Replace old tool-result content with a placeholder, oldest first, down to ``token_target``.

    Public message bodies are delivered once, inside the result that carried
    them, so the placeholder keeps them. The latest team table is kept by the
    placeholder of the result that delivered it, and a table an earlier trim
    kept goes once a later result delivers a newer one. The rest of the result
    (depot snapshots, receipts) is repeated in newer observations and is dropped.
    """
    cutoff = max(len(messages) - RECENT_MESSAGES_KEPT, 0)
    superseded = _superseded_notification_call_ids(messages=messages)
    latest_table = _latest_team_table_call_id(messages=messages)
    result = list(messages)
    trimmed = 0
    for index in range(cutoff):
        if estimate.tokens <= token_target:
            break
        message = result[index]
        if not isinstance(message, ModelRequest):
            continue
        new_parts: list[Any] = []
        changed = False
        for part in message.parts:
            if not isinstance(part, ToolReturnPart) or _is_pinned_tool_return(
                part=part, superseded=superseded
            ):
                new_parts.append(part)
                continue
            keep_table = part.tool_call_id == latest_table
            if _is_trimmed(part=part):
                kept = _kept_content(placeholder=cast(str, part.content))
                if keep_table or not kept.table:
                    new_parts.append(part)
                    continue
                replacement = _placeholder(messages=kept.messages, table=[])
            else:
                replacement = _trimmed_content(part=part, keep_table=keep_table)
            estimate.subtract_characters(
                characters=_part_characters(part=part, count_thinking=count_thinking)
                - len(replacement)
            )
            new_parts.append(replace(part, content=replacement))
            changed = True
            trimmed += 1
        if changed:
            result[index] = replace(message, parts=new_parts)
    return _TrimStep(messages=result, edited_parts=trimmed)


def _shorten_old_tool_calls(
    messages: list[ModelMessage],
    estimate: TokenEstimate,
    token_target: int,
) -> _TrimStep:
    """Shorten long arguments of old tool calls, oldest first, until under ``token_target``.

    What a call wrote is on disk and what it printed is in its result, so the
    first line is enough for the agent to know which step it took.
    """
    cutoff = max(len(messages) - RECENT_MESSAGES_KEPT, 0)
    result = list(messages)
    shortened = 0
    for index in range(cutoff):
        if estimate.tokens <= token_target:
            break
        message = result[index]
        if not isinstance(message, ModelResponse):
            continue
        new_parts: list[Any] = []
        changed = False
        for part in message.parts:
            if not isinstance(part, ToolCallPart) or part.tool_name in MESSAGE_TOOL_NAMES:
                new_parts.append(part)
                continue
            short_call = shortened_tool_call(part=part)
            if short_call is None:
                new_parts.append(part)
                continue
            estimate.subtract_characters(
                characters=len(part.args_as_json_str()) - len(short_call.args_as_json_str())
            )
            new_parts.append(short_call)
            changed = True
            shortened += 1
        if changed:
            result[index] = replace(message, parts=new_parts)
    return _TrimStep(messages=result, edited_parts=shortened)


def shortened_tool_call(part: ToolCallPart) -> ToolCallPart | None:
    """The call with each long argument cut to its first line, or None when none is long."""
    if len(part.args_as_json_str()) <= LONG_ARGUMENT_CHARACTERS:
        return None
    arguments = part.args_as_dict(raise_if_invalid=False)
    shortened = {name: _shortened_argument(value=value) for name, value in arguments.items()}
    if shortened == arguments:
        return None
    return replace(part, args=shortened)


def _shortened_argument(value: object) -> object:
    """A long argument cut to its first line plus a note of what was cut; a short one unchanged."""
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(value)
    if len(text) <= LONG_ARGUMENT_CHARACTERS:
        return value
    head = text.split("\n", 1)[0][:ARGUMENT_HEAD_CHARACTERS]
    lines = text.count("\n") + 1
    return (
        f"{head} [{len(text) - len(head):,} more characters, {lines:,} lines in all, "
        f"{SHORTENED_ARGUMENT_NOTE}]"
    )
