"""Anthropic request settings: the effort knob and the context-summary request."""

import pytest

from glossogen.runners.pydantic_ai_model_factory import (
    ANTHROPIC_EFFORT_VAR,
    ANTHROPIC_SUMMARY_THINKING_TOKENS,
    default_pydantic_ai_settings,
    summary_settings,
)


def test_effort_is_left_to_the_model_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ANTHROPIC_EFFORT_VAR, raising=False)
    assert "anthropic_effort" not in default_pydantic_ai_settings(provider="anthropic")


def test_effort_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ANTHROPIC_EFFORT_VAR, "high")
    settings = default_pydantic_ai_settings(provider="anthropic")
    assert settings.get("anthropic_effort") == "high"
    assert settings.get("anthropic_cache") is True


def test_an_anthropic_summary_leaves_room_for_reasoning() -> None:
    # Thinking cannot be turned off and counts against max_tokens.
    settings = summary_settings(provider="anthropic", max_tokens=4096)
    assert settings == {"max_tokens": 4096 + ANTHROPIC_SUMMARY_THINKING_TOKENS}


def test_a_self_hosted_summary_turns_thinking_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SELF_HOSTED_EXTRA_BODY", raising=False)
    settings = summary_settings(provider="self-hosted", max_tokens=4096)
    assert settings.get("max_tokens") == 4096
    assert settings.get("extra_body") == {"chat_template_kwargs": {"enable_thinking": False}}
