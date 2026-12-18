"""Tests for SELF_HOSTED_NO_STRICT_TOOLS in the self-hosted pydantic-ai model factory."""

import pytest
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.tools import ToolDefinition

from glossogen.runners.pydantic_ai_model_factory import build_pydantic_ai_model

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
STRICT_TOOL = ToolDefinition(
    name="load_skill",
    description="Show one skill.",
    parameters_json_schema={
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "additionalProperties": False,
    },
    strict=True,
)


def _mapped_tool_function(*, model: OpenAIChatModel) -> dict:
    params = model.customize_request_parameters(
        ModelRequestParameters(function_tools=[STRICT_TOOL])
    )
    return model._map_tool_definition(params.function_tools[0], ModelSettings())["function"]


@pytest.fixture(autouse=True)
def _self_hosted_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELF_HOSTED_BASE_URLS", '{"' + MODEL + '": "http://127.0.0.1:1/v1"}')
    monkeypatch.setenv("SELF_HOSTED_API_KEY", "test-key")


def test_strict_is_sent_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SELF_HOSTED_NO_STRICT_TOOLS", raising=False)
    model = build_pydantic_ai_model(model=MODEL, provider="self-hosted", send_back_thinking=True)
    assert isinstance(model, OpenAIChatModel)
    assert _mapped_tool_function(model=model).get("strict") is True


def test_strict_is_omitted_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELF_HOSTED_NO_STRICT_TOOLS", "1")
    model = build_pydantic_ai_model(model=MODEL, provider="self-hosted", send_back_thinking=True)
    assert isinstance(model, OpenAIChatModel)
    assert "strict" not in _mapped_tool_function(model=model)


def test_disabling_strict_keeps_the_send_back_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SELF_HOSTED_NO_STRICT_TOOLS", "1")
    model = build_pydantic_ai_model(model=MODEL, provider="self-hosted", send_back_thinking=False)
    assert isinstance(model, OpenAIChatModel)
    assert model.profile.get("openai_chat_send_back_thinking_parts") is False
    assert "strict" not in _mapped_tool_function(model=model)
