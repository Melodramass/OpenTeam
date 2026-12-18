"""The note sent after a reply hit max_tokens quotes the end of the reasoning it cut off.

A retry that starts over from scratch tends to reason its way into the limit again, so the
next request carries the tail of the cut-off reasoning and asks for conclusions and one step.
"""

from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart

from glossogen.runners.pydantic_ai_runner import (
    OUTPUT_LIMIT_NOTE,
    OUTPUT_LIMIT_TAIL_CHARACTERS,
    _output_limit_note,
)


def test_the_note_quotes_the_end_of_the_cut_off_reasoning() -> None:
    reasoning = (
        "start of a long derivation "
        + "x" * OUTPUT_LIMIT_TAIL_CHARACTERS
        + " so the rule is: sort -u"
    )
    note = _output_limit_note(response=ModelResponse(parts=[ThinkingPart(content=reasoning)]))
    assert "so the rule is: sort -u" in note
    assert "start of a long derivation" not in note
    assert "Do not start that reasoning over" in note


def test_without_reasoning_the_plain_note_is_sent() -> None:
    assert _output_limit_note(response=None) == OUTPUT_LIMIT_NOTE
    assert (
        _output_limit_note(response=ModelResponse(parts=[TextPart(content="")]))
        == OUTPUT_LIMIT_NOTE
    )
