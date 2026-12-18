"""Context-length rejections are recognized, with the input count the server names.

The runner retries such a request after a trim instead of resending it unchanged,
and does not count it as a turn.
"""

from pydantic_ai.exceptions import ModelHTTPError

from glossogen.runners.pydantic_ai_runner import (
    _context_overflow_input_tokens,  # pyright: ignore[reportPrivateUsage]
)
from glossogen.runners.pydantic_ai_runner import (
    _is_context_overflow,  # pyright: ignore[reportPrivateUsage]
)

SGLANG_BODY = {
    "object": "error",
    "message": (
        "Requested token count exceeds the model's maximum context length of 262144 tokens. "
        "You requested a total of 263825 tokens: 231057 tokens from the input messages and "
        "32768 tokens for the completion. Please reduce the number of tokens in the input "
        "messages or the completion to fit within the limit."
    ),
}
OLD_VLLM_BODY = {
    "message": (
        "This model's maximum context length is 131072 tokens. However, you requested 147000 "
        "tokens (115000 in the messages, 32000 in the completion)."
    )
}


ANTHROPIC_BODY = {
    "type": "error",
    "error": {
        "type": "invalid_request_error",
        "message": "prompt is too long: 1052000 tokens > 1000000 maximum",
    },
}


def rejection(body: object) -> ModelHTTPError:
    return ModelHTTPError(status_code=400, model_name="Qwen/Qwen3.8-27B", body=body)


def test_an_sglang_rejection_names_its_input_count() -> None:
    exc = rejection(body=SGLANG_BODY)
    assert _is_context_overflow(exc)
    assert _context_overflow_input_tokens(exc=exc) == 231057


def test_an_older_vllm_rejection_names_its_input_count() -> None:
    exc = rejection(body=OLD_VLLM_BODY)
    assert _is_context_overflow(exc)
    assert _context_overflow_input_tokens(exc=exc) == 115000


def test_an_anthropic_rejection_names_its_input_count() -> None:
    exc = rejection(body=ANTHROPIC_BODY)
    assert _is_context_overflow(exc)
    assert _context_overflow_input_tokens(exc=exc) == 1052000


def test_other_failures_are_not_context_overflows() -> None:
    assert not _is_context_overflow(rejection(body={"message": "tool_choice is invalid"}))
    assert not _is_context_overflow(ValueError("maximum context length"))
    assert _context_overflow_input_tokens(exc=rejection(body={"message": "context length"})) is None
