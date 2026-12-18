"""SELF_HOSTED_TEXT_TURN_RETRIES sets how often a reply that reads as an unparsed tool call is
resampled; prose replies are not."""

import pytest

from glossogen.runners.pydantic_ai_model_factory import (
    SELF_HOSTED_TEXT_TURN_RETRIES_VAR,
    self_hosted_text_turn_retries,
)


def test_unset_means_no_retries(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(SELF_HOSTED_TEXT_TURN_RETRIES_VAR, raising=False)
    assert self_hosted_text_turn_retries() == 0


def test_the_variable_sets_the_count_and_negative_values_mean_none(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(SELF_HOSTED_TEXT_TURN_RETRIES_VAR, "3")
    assert self_hosted_text_turn_retries() == 3
    monkeypatch.setenv(SELF_HOSTED_TEXT_TURN_RETRIES_VAR, "-1")
    assert self_hosted_text_turn_retries() == 0


def test_only_replies_that_read_as_a_failed_tool_call_are_resampled():
    from glossogen.runners.pydantic_ai_runner import (
        _looks_like_failed_tool_call,  # pyright: ignore[reportPrivateUsage]
    )

    assert _looks_like_failed_tool_call(reply="")
    assert _looks_like_failed_tool_call(reply='<parameter name="bash">ls -la</parameter> </invoke>')
    assert _looks_like_failed_tool_call(
        reply='bash <tool_result>{"name": "bash", "description": "Run"'
    )
    assert _looks_like_failed_tool_call(reply="git pull --rebase origin main")
    assert not _looks_like_failed_tool_call(
        reply="All my work is pushed and verified on origin/main (61a7b4d): 21/21 cases pass."
    )
    assert not _looks_like_failed_tool_call(reply="cat is not the issue here.\nThe writer is done.")
