"""Configuration for message-history compaction.

When enabled, the agent runner attaches the provider's compaction capability
(``AnthropicCompaction`` / ``OpenAICompaction``) so the provider summarizes older
messages once an agent's input tokens exceed ``token_threshold``, capping the
context re-read on every subsequent request. Self-hosted providers have no native
compaction, so the runner manages their history locally, in one of two modes.
``trim`` (``ContextBudgetTrimmer``) cuts reasoning, old tool results and long
tool-call arguments in batches from ``token_threshold`` down to
``token_target``. ``compact`` (``context_summary_compaction``) has the agent
write notes on its state and restarts its history from the first prompt, those
notes and the most recent messages. ``trim_notes`` combines them: at the threshold the
agent writes notes, which replace any earlier notes after its first prompt, and then the
trim runs as in ``trim``, so tool calls and results stay verbatim until the trim shortens
the oldest. ``trim_compact`` trims as ``trim`` does and compacts as ``compact`` does once a
trim leaves the history over the threshold or the server rejects a request as too long.
Compaction is disabled by default; once enabled, the self-hosted mode defaults to ``trim_compact``.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class CompactionConfig(BaseModel):
    """Whether to enable provider-native history compaction and its trigger threshold.

    ``token_threshold`` is the input-token count above which the provider compacts
    older messages into a summary. Anthropic enforces a minimum of 50,000. For a
    self-hosted model, keep it below the server's max model length minus
    ``agent_max_tokens``. A self-hosted trim then cuts the estimate to
    ``token_target`` (two thirds of the threshold when unset), so the prefix the
    server caches stays stable until the history grows back, and keeps reasoning
    on the latest ``thinking_kept`` responses.

    ``mode`` picks the self-hosted behaviour at the threshold (default ``trim_compact``): ``trim``,
    ``compact``, ``trim_notes`` (notes, then the trim), ``trim_compact`` (the trim, and a
    compaction when the trim cannot get under the threshold) or ``truncate`` (drop the oldest
    turns whole, the plain baseline). All use the same estimate. ``token_target`` and
    ``thinking_kept`` apply to ``trim``, ``trim_notes`` and ``trim_compact``. Other providers
    ignore it, unless ``provider_native`` is off.

    ``provider_native`` (default on) has Anthropic and OpenAI agents compact on the provider's
    server. Off, an Anthropic agent manages its history locally in ``mode`` (except
    ``truncate``), as a self-hosted one does. A trim batch then drops the reasoning of every
    response rather than keeping the latest ``thinking_kept``: a thinking block is signed over
    the conversation before it, and the trim edits that conversation.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    provider_native: bool = True
    token_threshold: int = 50_000
    token_target: int | None = None
    thinking_kept: int = Field(default=4, ge=1)
    mode: Literal["trim", "compact", "trim_notes", "trim_compact", "truncate"] = "trim_compact"

    def trim_target(self) -> int:
        """``token_target``, or two thirds of ``token_threshold`` when it is unset."""
        if self.token_target is None:
            return self.token_threshold * 2 // 3
        return self.token_target
