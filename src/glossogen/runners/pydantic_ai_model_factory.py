"""Constructs the ``model`` and ``ModelSettings`` arguments for a pydantic-ai ``Agent``.

Centralizes the per-provider mapping (Anthropic, OpenAI, self-hosted, etc.) so
both the simulation runner and the post-simulation probe metric instantiate
agents the same way.
"""

import json
import os
import time
from typing import Any, cast

import httpx
from pydantic_ai.models.anthropic import AnthropicModelSettings
from pydantic_ai.models.openai import (
    OpenAIChatModel,
    OpenAIChatModelSettings,
    OpenAIResponsesModelSettings,
)
from pydantic_ai.profiles.openai import OpenAIModelProfile
from pydantic_ai.providers.openai import OpenAIProvider as PydanticAIOpenAIProvider
from pydantic_ai.settings import ModelSettings

from glossogen.runners.model_slots import ModelSlots, ModelSlotTransport

SELF_HOSTED_EXTRA_BODY_VAR = "SELF_HOSTED_EXTRA_BODY"
"""JSON object merged into every self-hosted chat request body, when set."""

SELF_HOSTED_STREAMING_VAR = "SELF_HOSTED_STREAMING"
"""Set to 1 to stream self-hosted model requests with per-chunk usage.

Streaming lets the runner report an in-flight request's output to the virtual
clock as it is generated. Off by default: vLLM's hermes tool parser drops tool
calls when streaming (https://github.com/vllm-project/vllm/issues/31871).
SGLang's qwen3_coder parser streams them intact.
"""


SELF_HOSTED_NO_STRICT_TOOLS_VAR = "SELF_HOSTED_NO_STRICT_TOOLS"
"""Set to 1 to send self-hosted tool definitions without ``"strict": true``.

pydantic-ai marks a tool strict when its schema allows it, and the field reaches
the model's prompt verbatim. DeepSeek-V4.1-Flash on SGLang, given a tool list
where one tool carries it, writes most tool calls as a JSON object inside the
DSML invoke tag instead of parameter tags; SGLang's deepseekv41 parser then
returns empty arguments. Without the field it writes parameter tags.
"""


SELF_HOSTED_TEXT_TURN_RETRIES_VAR = "SELF_HOSTED_TEXT_TURN_RETRIES"
"""Resend a request whose reply reads as an unparsed tool call up to this many times (default 0).

DeepSeek-V4.1-Flash on SGLang now and then writes a tool call the deepseekv41 parser cannot
read (bare parameter tags, a bare command, an echo of the tool schema). The reply then has no
tool call, stays in the history and is imitated, so the agent keeps failing. With retries such a
reply (not a prose one) is dropped and the same request is sent again; each retry is logged as an
``agent_run_cycle_failed`` event with ``error_type`` ``TextTurnRetry``.
"""


ANTHROPIC_EFFORT_VAR = "ANTHROPIC_EFFORT"
"""``output_config.effort`` of every Anthropic request (low to max); unset = the model's default."""


SELF_HOSTED_MODEL_SLOTS_VAR = "SELF_HOSTED_MODEL_SLOTS"
"""At most this many agents send self-hosted chat requests at a time; see ``model_slots``."""

SELF_HOSTED_MODEL_SLOT_QUANTUM_VAR = "SELF_HOSTED_MODEL_SLOT_QUANTUM_S"
"""Wall seconds an agent keeps its slot while others wait (with ``SELF_HOSTED_MODEL_SLOTS``)."""

_SHARED_MODEL_SLOTS: dict[tuple[int, float], ModelSlots] = {}
"""One ModelSlots per setting, shared by every agent's client in the process."""

# Matches the OpenAI client's own default: 600 s overall, 5 s to connect.
SELF_HOSTED_HTTP_TIMEOUT = httpx.Timeout(timeout=600, connect=5)


def self_hosted_model_slots() -> ModelSlots | None:
    """The process's shared slots set by ``SELF_HOSTED_MODEL_SLOTS``, or None when unset or 0."""
    raw = os.environ.get(SELF_HOSTED_MODEL_SLOTS_VAR, "").strip()
    if not raw or int(raw) <= 0:
        return None
    key = (int(raw), float(os.environ[SELF_HOSTED_MODEL_SLOT_QUANTUM_VAR]))
    if key not in _SHARED_MODEL_SLOTS:
        _SHARED_MODEL_SLOTS[key] = ModelSlots(slots=key[0], quantum_s=key[1], now=time.monotonic)
    return _SHARED_MODEL_SLOTS[key]


def self_hosted_streaming_enabled() -> bool:
    """Whether self-hosted model requests are streamed (``SELF_HOSTED_STREAMING=1``)."""
    return os.environ.get(SELF_HOSTED_STREAMING_VAR, "").strip() == "1"


def self_hosted_text_turn_retries() -> int:
    """How often a reply without a tool call is resampled (``SELF_HOSTED_TEXT_TURN_RETRIES``)."""
    raw = os.environ.get(SELF_HOSTED_TEXT_TURN_RETRIES_VAR, "").strip()
    if not raw:
        return 0
    return max(0, int(raw))


def self_hosted_strict_tools_disabled() -> bool:
    """Whether self-hosted tool definitions omit ``strict`` (``SELF_HOSTED_NO_STRICT_TOOLS=1``)."""
    return os.environ.get(SELF_HOSTED_NO_STRICT_TOOLS_VAR, "").strip() == "1"


def resolve_self_hosted_base_url(model: str) -> str:
    """Look up the OpenAI-compatible base URL for a self-hosted model.

    Reads ``SELF_HOSTED_BASE_URLS`` from the environment, expecting a JSON
    object mapping model names (as passed to the simulation) to their
    serving endpoints.
    """
    raw = os.environ["SELF_HOSTED_BASE_URLS"]
    mapping: dict[str, str] = json.loads(raw)
    if model not in mapping:
        configured = ", ".join(sorted(mapping)) or "<none>"
        raise KeyError(
            f"Self-hosted model {model!r} has no entry in SELF_HOSTED_BASE_URLS "
            f"(configured models: {configured})"
        )
    return mapping[model]


def build_pydantic_ai_model(
    model: str, provider: str, send_back_thinking: bool
) -> str | OpenAIChatModel:
    """Return the ``model`` argument for a pydantic-ai ``Agent`` constructor.

    For ``self-hosted`` providers the function returns a fully-constructed
    ``OpenAIChatModel`` pointing at the OpenAI-compatible base URL. For all
    other providers it returns the ``"<prefix>:<model>"`` string literal that
    pydantic-ai uses to look up the right backend.

    ``send_back_thinking`` only affects the self-hosted path. pydantic-ai's
    default sends a reasoning field the server returned back in later requests;
    False overrides that in the model profile so earlier reasoning is kept in
    the run's history and event log but never re-sent.

    With ``SELF_HOSTED_NO_STRICT_TOOLS=1`` the provider's default profile is kept
    and only told not to send ``strict`` on tool definitions (and, without
    ``send_back_thinking``, not to send reasoning back).
    """
    if provider == "self-hosted":
        base_url = resolve_self_hosted_base_url(model=model)
        slots = self_hosted_model_slots()
        if slots is None:
            oai_provider = PydanticAIOpenAIProvider(
                base_url=base_url,
                api_key=os.environ["SELF_HOSTED_API_KEY"],
            )
        else:
            client = httpx.AsyncClient(
                transport=ModelSlotTransport(inner=httpx.AsyncHTTPTransport(), slots=slots),
                timeout=SELF_HOSTED_HTTP_TIMEOUT,
            )
            oai_provider = PydanticAIOpenAIProvider(
                base_url=base_url,
                api_key=os.environ["SELF_HOSTED_API_KEY"],
                http_client=client,
            )
        if self_hosted_strict_tools_disabled():
            overrides = OpenAIModelProfile(openai_supports_strict_tool_definition=False)
            if not send_back_thinking:
                overrides["openai_chat_send_back_thinking_parts"] = False
            default_profile = OpenAIChatModel(model, provider=oai_provider).profile
            return OpenAIChatModel(
                model,
                provider=oai_provider,
                profile=OpenAIModelProfile(**{**default_profile, **overrides}),
            )
        if send_back_thinking:
            return OpenAIChatModel(model, provider=oai_provider)
        return OpenAIChatModel(
            model,
            provider=oai_provider,
            profile=OpenAIModelProfile(openai_chat_send_back_thinking_parts=False),
        )
    if provider == "openai":
        model_prefix = "openai-responses"
    else:
        model_prefix = provider
    return f"{model_prefix}:{model}"


def default_pydantic_ai_settings(provider: str) -> ModelSettings:
    """Return the per-provider default ``ModelSettings`` used by both the runner and probes.

    On Anthropic we enable automatic prompt caching (``anthropic_cache=True``)
    rather than the per-block ``anthropic_cache_messages``. Auto mode passes a
    top-level ``cache_control`` parameter so the server caches the longest
    matching prefix across calls, which matters when many calls share the same
    ``system + history`` prefix but vary the trailing user prompt (e.g. the
    probe metric calls the whole question bank per agent).
    """
    if provider == "anthropic":
        settings = AnthropicModelSettings(
            anthropic_cache=True,
            anthropic_cache_instructions=True,
            anthropic_cache_tool_definitions=True,
        )
        effort = os.environ.get(ANTHROPIC_EFFORT_VAR, "").strip()
        if effort:
            settings["anthropic_effort"] = cast(Any, effort)
        return settings
    if provider == "openai":
        # Reasoning models consume output tokens for both the internal reasoning
        # and the visible response; the provider default (≈4096 max_output) is
        # easy to exhaust on long structured outputs before any visible text
        # is emitted. 32k gives plenty of headroom without runaway costs.
        return OpenAIResponsesModelSettings(
            openai_reasoning_effort="high",
            openai_reasoning_summary="concise",
            max_tokens=32768,
        )
    if provider == "self-hosted":
        # OpenAI-compatible routers take routing fields beside the chat request;
        # OpenRouter's {"provider": {"order": [...], "allow_fallbacks": false}}
        # pins every request to one upstream.
        raw = os.environ.get(SELF_HOSTED_EXTRA_BODY_VAR, "").strip()
        settings = OpenAIChatModelSettings()
        if raw:
            settings["extra_body"] = json.loads(raw)
        if self_hosted_streaming_enabled():
            # Each chunk then carries the cumulative usage, which pydantic-ai
            # replaces rather than adds, so the stream's usage is the output so far.
            settings["openai_continuous_usage_stats"] = True
        return settings
    return ModelSettings()


def self_hosted_summary_settings(max_tokens: int) -> ModelSettings:
    """Self-hosted settings for a context-summary request: ``max_tokens`` and thinking off.

    Thinking is turned off through the chat template
    (``chat_template_kwargs.enable_thinking``), merged into the
    ``SELF_HOSTED_EXTRA_BODY`` body every other request sends. Run-level settings
    replace the agent's ``extra_body`` whole, so the merged body is passed in full.
    """
    settings = default_pydantic_ai_settings(provider="self-hosted")
    extra_body = cast(dict[str, Any], settings.get("extra_body", {}))
    template_kwargs = cast(dict[str, Any], extra_body.get("chat_template_kwargs", {}))
    settings["extra_body"] = {
        **extra_body,
        "chat_template_kwargs": {**template_kwargs, "enable_thinking": False},
    }
    settings["max_tokens"] = max_tokens
    return settings


ANTHROPIC_SUMMARY_THINKING_TOKENS = 32768
"""Room for reasoning in an Anthropic context-summary request, on top of the notes' own cap.

Thinking cannot be turned off on current Claude models and counts against ``max_tokens``.
"""


def summary_settings(provider: str, max_tokens: int) -> ModelSettings:
    """Settings for a context-summary request whose notes may take ``max_tokens``.

    Anthropic keeps the agent's effort, so the request reuses the cached history, and adds
    ``ANTHROPIC_SUMMARY_THINKING_TOKENS`` for the reasoning before the notes.
    """
    if provider == "anthropic":
        return ModelSettings(max_tokens=max_tokens + ANTHROPIC_SUMMARY_THINKING_TOKENS)
    return self_hosted_summary_settings(max_tokens=max_tokens)
