"""SELF_HOSTED_EXTRA_BODY reaches self-hosted model settings and nothing else."""

import json

import pytest

from glossogen.runners.pydantic_ai_model_factory import (
    SELF_HOSTED_EXTRA_BODY_VAR,
    default_pydantic_ai_settings,
)

PIN = {"provider": {"order": ["deepseek"], "allow_fallbacks": False}}


def test_self_hosted_settings_carry_the_extra_body(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(SELF_HOSTED_EXTRA_BODY_VAR, json.dumps(PIN))
    settings = default_pydantic_ai_settings(provider="self-hosted")
    assert settings.get("extra_body") == PIN


def test_without_the_variable_self_hosted_settings_are_empty(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(SELF_HOSTED_EXTRA_BODY_VAR, raising=False)
    assert default_pydantic_ai_settings(provider="self-hosted") == {}


def test_other_providers_ignore_the_variable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(SELF_HOSTED_EXTRA_BODY_VAR, json.dumps(PIN))
    assert "extra_body" not in default_pydantic_ai_settings(provider="anthropic")
    assert "extra_body" not in default_pydantic_ai_settings(provider="openai")
