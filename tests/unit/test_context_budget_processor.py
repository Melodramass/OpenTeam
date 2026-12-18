"""Self-hosted history trimming: what is dropped first, what is never dropped, and when.

The history below mirrors a workspace agent: one lifecycle poll that delivered
the private card, then many act calls, each preceded by long reasoning. The
last response reports server usage, which is what the budget is priced from.
The trimmers here keep reasoning on the latest response only, unless a test
says otherwise.
"""

import json

from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    TextPart,
    ThinkingPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.usage import RequestUsage

from glossogen.runners.history_cleanup_processor import clean_history, clean_history_append_only
from glossogen.runners.context_budget_processor import (
    DROPPED_REASONING_NOTE,
    RECENT_MESSAGES_KEPT,
    SHORTENED_ARGUMENT_NOTE,
    TRIMMED_TOOL_RESULT,
    UNPRICED_TOKENS_PER_CHARACTER,
    ContextBudgetTrimmer,
    SlidingWindowTruncator,
    _message_characters,  # pyright: ignore[reportPrivateUsage]
)

CARD = json.dumps({"type": "new_info", "text": "YOUR PRIVATE TASK: retain r956917"})
DEPOT = "Depot v3: " + ", ".join(f"r{n:06d}={n % 7}" for n in range(60))
REASONING = "Okay, let me recap the current situation. " * 40


def workspace_history(act_calls: int, reported_input_tokens: int) -> list[ModelMessage]:
    """A card delivery followed by ``act_calls`` reasoning + act steps."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart("rules"), UserPromptPart("start")]),
        ModelResponse(parts=[ToolCallPart("read_notifications", {}, "card")]),
        ModelRequest(parts=[ToolReturnPart("read_notifications", CARD, "card")]),
    ]
    for index in range(act_calls):
        call_id = f"act{index}"
        messages.append(
            ModelResponse(
                parts=[
                    ThinkingPart(REASONING),
                    ToolCallPart("act", {"command": "depot"}, call_id),
                ]
            )
        )
        messages.append(ModelRequest(parts=[ToolReturnPart("act", DEPOT, call_id)]))
    last = messages[-2]
    assert isinstance(last, ModelResponse)
    last.usage = RequestUsage(input_tokens=reported_input_tokens, output_tokens=200)
    return messages


THRESHOLD = 20_000
TARGET = 13_000


def make_trimmer(thinking_in_requests: bool, thinking_kept: int) -> ContextBudgetTrimmer:
    return ContextBudgetTrimmer(
        agent_id="crafter_3",
        token_threshold=THRESHOLD,
        token_target=TARGET,
        thinking_kept=thinking_kept,
        thinking_in_requests=thinking_in_requests,
    )


def thinking_count(messages: list[ModelMessage]) -> int:
    return sum(
        isinstance(part, ThinkingPart)
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
    )


def tool_returns(messages: list[ModelMessage]) -> list[ToolReturnPart]:
    return [
        part
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]


def test_history_under_budget_is_returned_unchanged():
    messages = workspace_history(act_calls=5, reported_input_tokens=4_000)
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    assert trimmer.trim(messages) is messages


def test_old_reasoning_goes_first_and_the_latest_is_kept():
    messages = workspace_history(act_calls=20, reported_input_tokens=21_000)
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    assert thinking_count(messages) == 20
    assert thinking_count(trimmed) == 1
    assert isinstance(trimmed[-2], ModelResponse)
    assert isinstance(trimmed[-2].parts[0], ThinkingPart)
    # Removing reasoning was enough, so no observation was touched.
    assert all(part.content != TRIMMED_TOOL_RESULT for part in tool_returns(trimmed))


def test_old_tool_results_are_trimmed_but_the_card_and_recent_steps_survive():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    returns = tool_returns(trimmed)
    assert returns[0].content == CARD
    assert any(part.content == TRIMMED_TOOL_RESULT for part in returns)
    recent = trimmed[-RECENT_MESSAGES_KEPT:]
    assert all(part.content == DEPOT for part in tool_returns(recent))
    # Every tool call still has its return, in the same order.
    calls = [
        part.tool_call_id
        for message in trimmed
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert calls == [part.tool_call_id for part in returns]
    assert len(trimmed) == len(messages)


def test_trimming_is_idempotent():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    once = trimmer.trim(messages)
    twice = trimmer.trim(once)
    assert [m.parts for m in twice] == [m.parts for m in once]


def test_a_response_holding_only_reasoning_is_not_emptied():
    messages = workspace_history(act_calls=20, reported_input_tokens=21_000)
    messages.insert(3, ModelResponse(parts=[ThinkingPart(REASONING)]))
    messages.insert(4, ModelRequest(parts=[UserPromptPart("continue")]))
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    assert all(message.parts for message in trimmed)
    assert trimmed[3].parts == [ThinkingPart(REASONING)]


def make_signed_trimmer() -> ContextBudgetTrimmer:
    return ContextBudgetTrimmer(
        agent_id="crafter_3",
        token_threshold=THRESHOLD,
        token_target=TARGET,
        thinking_kept=4,
        thinking_in_requests=True,
        signed_thinking=True,
    )


def test_signed_reasoning_is_dropped_from_every_response_at_a_trim():
    # Anthropic signs each thinking block over the conversation before it, and the batch edits
    # that conversation, so the latest blocks cannot be kept either.
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    trimmed = make_signed_trimmer().trim(messages)
    assert thinking_count(messages) == 30
    assert thinking_count(trimmed) == 0
    assert any(part.content == TRIMMED_TOOL_RESULT for part in tool_returns(trimmed))
    assert len(trimmed) == len(messages)


def test_signed_reasoning_under_the_threshold_is_left_alone():
    messages = workspace_history(act_calls=5, reported_input_tokens=4_000)
    assert make_signed_trimmer().trim(messages) is messages


def test_a_response_holding_only_signed_reasoning_keeps_a_note():
    messages = workspace_history(act_calls=20, reported_input_tokens=21_000)
    messages.insert(3, ModelResponse(parts=[ThinkingPart(REASONING, signature="sig")]))
    messages.insert(4, ModelRequest(parts=[UserPromptPart("continue")]))
    trimmed = make_signed_trimmer().trim(messages)
    assert trimmed[3].parts == [TextPart(DROPPED_REASONING_NOTE)]
    assert thinking_count(trimmed) == 0


def test_requests_after_a_signed_trim_extend_the_trimmed_history():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    trimmer = make_signed_trimmer()
    trimmed = trimmer.trim(messages)
    reply = ModelResponse(
        parts=[ThinkingPart("next", signature="sig"), ToolCallPart("act", {}, "next")],
        usage=RequestUsage(input_tokens=TARGET, output_tokens=100),
    )
    extended = [*trimmed, reply, ModelRequest(parts=[ToolReturnPart("act", "ok", "next")])]
    # Under the threshold again: the history goes out as it is, its new reasoning included.
    assert trimmer.trim(extended) is extended


EMPTY_POLL = json.dumps({"type": "no_activity"})


def with_empty_poll(messages: list[ModelMessage], index: int, call_id: str) -> None:
    """Insert one empty read_notifications round-trip at ``index``, its reply reasoned over."""
    poll = ModelResponse(
        parts=[
            ThinkingPart("anything new?", signature="sig"),
            ToolCallPart("read_notifications", {}, call_id),
        ]
    )
    messages[index:index] = [
        poll,
        ModelRequest(parts=[ToolReturnPart("read_notifications", EMPTY_POLL, call_id)]),
    ]


def test_the_append_only_cleanup_keeps_empty_polls_that_a_reply_followed():
    # The reply after the poll was reasoned over a history holding it, so the poll must stay.
    messages = workspace_history(act_calls=3, reported_input_tokens=4_000)
    with_empty_poll(messages=messages, index=5, call_id="poll1")
    assert clean_history_append_only(messages) == messages
    assert len(clean_history(messages)) == len(messages) - 2


def test_a_signed_trim_drops_the_empty_polls_too():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    with_empty_poll(messages=messages, index=5, call_id="poll1")
    trimmed = make_signed_trimmer().trim(messages)
    calls = [
        part.tool_name
        for message in trimmed
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert "read_notifications" in calls  # the card delivery, which is not empty
    assert len(trimmed) == len(messages) - 2
    assert thinking_count(trimmed) == 0


def test_reasoning_that_is_not_sent_back_is_priced_at_zero_and_left_alone():
    """With thinking off, ThinkingParts cost nothing and stripping them is no gain.

    Under budget, the reasoning stays in the stored history for the event log.
    Over budget, tool results go and the reasoning still stays.
    """
    messages = workspace_history(act_calls=20, reported_input_tokens=6_000)
    trimmer = make_trimmer(thinking_in_requests=False, thinking_kept=1)
    assert trimmer.trim(messages) is messages

    # Over budget on observations alone: tool results go, reasoning does not.
    heavy = workspace_history(act_calls=30, reported_input_tokens=80_000)
    trimmed = make_trimmer(thinking_in_requests=False, thinking_kept=1).trim(heavy)
    assert thinking_count(trimmed) == 30
    assert any(part.content == TRIMMED_TOOL_RESULT for part in tool_returns(trimmed))


MESSAGE_BLOCK = "NEW PUBLIC MESSAGES\n[round 1; Crafter 2 via workspace] I will make r000123"


def history_with_delivery(result: object, tool_name: str) -> list[ModelMessage]:
    """A long workspace history whose first act result delivered a public message."""
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    delivering = messages[4]
    assert isinstance(delivering, ModelRequest)
    part = delivering.parts[0]
    assert isinstance(part, ToolReturnPart)
    messages[4] = ModelRequest(parts=[ToolReturnPart(tool_name, result, part.tool_call_id)])
    return messages


def test_a_trimmed_result_keeps_the_public_messages_it_delivered():
    messages = history_with_delivery(result=f"{DEPOT}\n\n{MESSAGE_BLOCK}", tool_name="act")
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    content = tool_returns(trimmed)[1].content
    assert isinstance(content, str)
    assert content.startswith(TRIMMED_TOOL_RESULT)
    assert content.endswith(MESSAGE_BLOCK)
    assert DEPOT not in content


def test_messages_inside_json_results_are_kept():
    wake = json.dumps(
        {
            "wake_reasons": ["new_public_message"],
            "workspace": f"{DEPOT}\n\n{MESSAGE_BLOCK}",
            "lifecycle": [],
        }
    )
    conflict = {
        "status": "conflict",
        "new_messages": [{"round": 1, "sender": "Crafter 2", "text": "hold r000123"}],
    }
    for result, tool_name in ((wake, "wait"), (conflict, "send_message")):
        trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(
            history_with_delivery(result=result, tool_name=tool_name)
        )
        content = tool_returns(trimmed)[1].content
        assert isinstance(content, str)
        assert content.startswith(TRIMMED_TOOL_RESULT)
        assert ("I will make r000123" in content) or ("hold r000123" in content)


def test_an_empty_message_block_is_not_kept():
    messages = history_with_delivery(
        result=f"{DEPOT}\n\nNEW PUBLIC MESSAGES\nnone", tool_name="act"
    )
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    assert tool_returns(trimmed)[1].content == TRIMMED_TOOL_RESULT


def test_trimming_that_keeps_messages_is_idempotent():
    messages = history_with_delivery(result=f"{DEPOT}\n\n{MESSAGE_BLOCK}", tool_name="act")
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    once = trimmer.trim(messages)
    twice = trimmer.trim(once)
    assert [m.parts for m in twice] == [m.parts for m in once]


def test_a_briefing_delivered_again_is_pinned_only_in_its_latest_copy():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    resent = json.dumps(
        {"type": "new_info", "text": "YOUR PRIVATE TASK: retain r956917", "pending_count": 0}
    )
    # Replace an old act step with a poll that re-sent the same card.
    messages[5] = ModelResponse(parts=[ToolCallPart("read_notifications", {}, "resend")])
    messages[6] = ModelRequest(parts=[ToolReturnPart("read_notifications", resent, "resend")])
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    returns = {part.tool_call_id: part.content for part in tool_returns(trimmed)}
    assert returns["card"] == TRIMMED_TOOL_RESULT
    assert returns["resend"] == resent


OLD_TABLE = ["agent_2 | CLAIMED sort 3m | intent 20s ago: sort ties | nothing on main yet"]
NEW_TABLE = ["agent_2 | done 1 (last sort) | intent 5s ago: csv quoting | pushed sort.py 1m ago"]


def bash_result(table: list[str], output: str) -> str:
    """An env_bridge bash result that delivered a team table."""
    return json.dumps({"result": {"output": output, "returncode": 0}, "team_table": table})


def with_result(messages: list[ModelMessage], index: int, content: str) -> None:
    """Replace the tool result at ``index`` with ``content``, keeping its call id."""
    request = messages[index]
    assert isinstance(request, ModelRequest)
    part = request.parts[0]
    assert isinstance(part, ToolReturnPart)
    messages[index] = ModelRequest(parts=[ToolReturnPart("act", content, part.tool_call_id)])


def test_a_trimmed_result_keeps_the_latest_team_table_only():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    with_result(messages=messages, index=4, content=bash_result(table=OLD_TABLE, output=DEPOT))
    with_result(
        messages=messages,
        index=8,
        content=bash_result(table=NEW_TABLE, output=f"{DEPOT}\n\n{MESSAGE_BLOCK}"),
    )
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    trimmed = trimmer.trim(messages)
    returns = tool_returns(trimmed)
    assert returns[1].content == TRIMMED_TOOL_RESULT, "an older table goes with its result"
    content = returns[3].content
    assert isinstance(content, str)
    assert content.startswith(TRIMMED_TOOL_RESULT) and DEPOT not in content
    assert content.endswith("\n".join(["TEAM TABLE", *NEW_TABLE]))
    assert MESSAGE_BLOCK in content
    assert [m.parts for m in trimmer.trim(trimmed)] == [m.parts for m in trimmed]


def test_a_kept_team_table_goes_once_a_newer_one_arrives():
    messages = workspace_history(act_calls=30, reported_input_tokens=80_000)
    with_result(
        messages=messages,
        index=4,
        content=bash_result(table=OLD_TABLE, output=f"{DEPOT}\n\n{MESSAGE_BLOCK}"),
    )
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    kept = tool_returns(trimmed)[1].content
    assert isinstance(kept, str) and OLD_TABLE[0] in kept
    # A later, recent result delivers a newer table and the history is over budget again.
    with_result(
        messages=trimmed,
        index=len(trimmed) - 1,
        content=bash_result(table=NEW_TABLE, output=DEPOT),
    )
    last = trimmed[-2]
    assert isinstance(last, ModelResponse)
    last.usage = RequestUsage(input_tokens=80_000, output_tokens=200)
    again = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(trimmed)
    returns = tool_returns(again)
    content = returns[1].content
    assert isinstance(content, str)
    assert OLD_TABLE[0] not in content and "TEAM TABLE" not in content
    assert content.endswith(MESSAGE_BLOCK), "the messages it kept stay"
    assert NEW_TABLE[0] in str(returns[-1].content)


def estimate_after_trim(
    original: list[ModelMessage], trimmed: list[ModelMessage], reported: int
) -> float:
    """What the trimmer prices ``trimmed`` at, given ``original`` was ``reported`` tokens."""
    before = _message_characters(messages=original, count_thinking=True)
    after = _message_characters(messages=trimmed, count_thinking=True)
    return reported * after / before


def test_a_trim_cuts_to_the_target_and_later_requests_extend_the_trimmed_history():
    """One batch goes well under the threshold; the next steps need no trim and keep the prefix."""
    messages = workspace_history(act_calls=30, reported_input_tokens=60_000)
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    trimmed = trimmer.trim(messages)
    assert estimate_after_trim(original=messages, trimmed=trimmed, reported=60_200) <= TARGET
    # The server now reports the trimmed history plus one step, still under the threshold.
    trimmed.append(
        ModelResponse(
            parts=[ThinkingPart(REASONING), ToolCallPart("act", {"command": "depot"}, "next")],
            usage=RequestUsage(input_tokens=TARGET + 1_000, output_tokens=200),
        )
    )
    trimmed.append(ModelRequest(parts=[ToolReturnPart("act", DEPOT, "next")]))
    assert trimmer.trim(trimmed) is trimmed


def test_reasoning_survives_on_the_latest_responses_it_is_told_to_keep():
    messages = workspace_history(act_calls=20, reported_input_tokens=21_000)
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=4).trim(messages)
    responses = [message for message in trimmed if isinstance(message, ModelResponse)]
    assert thinking_count(trimmed) == 4
    assert all(isinstance(response.parts[0], ThinkingPart) for response in responses[-4:])


def test_a_retried_request_is_trimmed_the_same_way():
    """A request that failed after a trim comes back untrimmed, and is priced as untrimmed."""
    messages = workspace_history(act_calls=30, reported_input_tokens=60_000)
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    first = trimmer.trim(messages)
    retried = trimmer.trim(messages)
    assert [m.parts for m in retried] == [m.parts for m in first]


SOURCE_LINES = "\n".join(f"    value_{n} = compute({n})  # step {n}" for n in range(80))


def coding_history(file_writes: int, reported_input_tokens: int) -> list[ModelMessage]:
    """A coding agent that writes whole files through heredocs; each write prints a short result."""
    messages: list[ModelMessage] = [
        ModelRequest(parts=[SystemPromptPart("rules"), UserPromptPart("start")]),
    ]
    for index in range(file_writes):
        command = (
            f"cd /workspace && cat > pkg/mod{index}.py <<'EOF'\ndef run():\n{SOURCE_LINES}\nEOF"
        )
        messages.append(
            ModelResponse(parts=[ToolCallPart("bash", {"command": command}, f"w{index}")])
        )
        messages.append(ModelRequest(parts=[ToolReturnPart("bash", "ok", f"w{index}")]))
    last = messages[-2]
    assert isinstance(last, ModelResponse)
    last.usage = RequestUsage(input_tokens=reported_input_tokens, output_tokens=200)
    return messages


def bash_commands(messages: list[ModelMessage]) -> list[str]:
    return [
        part.args_as_dict(raise_if_invalid=True)["command"]
        for message in messages
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]


def test_old_file_writes_are_cut_to_their_first_line_and_recent_ones_are_kept():
    messages = coding_history(file_writes=40, reported_input_tokens=40_000)
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    trimmed = trimmer.trim(messages)
    commands = bash_commands(trimmed)
    assert commands[0].startswith("cd /workspace && cat > pkg/mod0.py <<'EOF' [")
    assert SHORTENED_ARGUMENT_NOTE in commands[0]
    assert "value_5" not in commands[0]
    recent = trimmed[-RECENT_MESSAGES_KEPT:]
    assert all(SOURCE_LINES in command for command in bash_commands(recent))
    assert [part.tool_call_id for part in tool_returns(trimmed)] == [f"w{n}" for n in range(40)]
    assert estimate_after_trim(original=messages, trimmed=trimmed, reported=40_200) <= TARGET
    again = trimmer.trim(trimmed)
    assert [m.parts for m in again] == [m.parts for m in trimmed]


def test_messages_the_agent_sent_are_never_shortened():
    """The send call is the sender's only copy of what it told the team."""
    report = "Diffs I found in your reader:\n" + "\n".join(
        f"- case {n}: expected Emph, got Str" for n in range(40)
    )
    messages = coding_history(file_writes=40, reported_input_tokens=40_000)
    messages.insert(1, ModelResponse(parts=[ToolCallPart("send", {"text": report}, "s0")]))
    messages.insert(2, ModelRequest(parts=[ToolReturnPart("send", "sent", "s0")]))
    trimmed = make_trimmer(thinking_in_requests=True, thinking_kept=1).trim(messages)
    sent = trimmed[1]
    assert isinstance(sent, ModelResponse)
    assert sent.parts[0] == messages[1].parts[0]
    assert SHORTENED_ARGUMENT_NOTE in bash_commands(trimmed[3:])[0]


def _without_usage(messages: list[ModelMessage]) -> list[ModelMessage]:
    for message in messages:
        if isinstance(message, ModelResponse):
            message.usage = RequestUsage()
    return messages


def test_a_history_without_usage_is_priced_by_its_characters():
    """A history rebuilt for a resume carries no usage: a long one is trimmed before it is sent."""
    short = _without_usage(messages=workspace_history(act_calls=3, reported_input_tokens=1))
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    assert trimmer.trim(short) is short
    long = _without_usage(messages=workspace_history(act_calls=30, reported_input_tokens=1))
    characters = _message_characters(messages=long, count_thinking=True)
    assert characters * UNPRICED_TOKENS_PER_CHARACTER > THRESHOLD
    trimmed = trimmer.trim(long)
    after = _message_characters(messages=trimmed, count_thinking=True)
    assert after * UNPRICED_TOKENS_PER_CHARACTER <= TARGET
    assert trimmer.trim(trimmed) is trimmed


def test_a_rejection_still_prices_a_history_without_usage():
    messages = _without_usage(messages=workspace_history(act_calls=3, reported_input_tokens=1))
    trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
    assert trimmer.trim(messages) is messages
    trimmer.note_context_overflow(input_tokens=60_000)
    trimmed = trimmer.trim(messages)
    assert thinking_count(trimmed) == 1


def test_a_rejection_trims_even_when_the_estimate_is_under_the_threshold():
    for reported_by_server in (40_000, None):
        messages = workspace_history(act_calls=30, reported_input_tokens=15_000)
        trimmer = make_trimmer(thinking_in_requests=True, thinking_kept=1)
        assert trimmer.trim(messages) is messages
        trimmer.note_context_overflow(input_tokens=reported_by_server)
        trimmed = trimmer.trim(messages)
        assert thinking_count(trimmed) == 1


def make_truncator() -> SlidingWindowTruncator:
    return SlidingWindowTruncator(
        agent_id="crafter_3",
        token_threshold=THRESHOLD,
        token_target=TARGET,
        thinking_in_requests=True,
    )


def test_truncation_leaves_a_history_under_budget_alone():
    history = workspace_history(act_calls=4, reported_input_tokens=TARGET)
    assert make_truncator().trim(messages=history) == history


def test_truncation_drops_the_oldest_turns_whole_and_keeps_the_first_request_and_latest_turn():
    history = workspace_history(act_calls=30, reported_input_tokens=THRESHOLD + 5_000)
    cut = make_truncator().trim(messages=history)
    assert cut[0] is history[0], "the system prompt and task stay"
    assert cut[-2:] == history[-2:], "the latest turn stays"
    assert len(cut) < len(history)
    assert (len(history) - len(cut)) % 2 == 0, "turns go whole"
    kinds = [type(m) for m in cut]
    assert all(a is not b for a, b in zip(kinds, kinds[1:])), (
        "requests and responses still alternate"
    )
    calls = {
        p.tool_call_id
        for m in cut
        if isinstance(m, ModelResponse)
        for p in m.parts
        if isinstance(p, ToolCallPart)
    }
    returns = {p.tool_call_id for p in tool_returns(cut)}
    assert calls == returns, "every kept tool call keeps its result and no result lost its call"
    assert thinking_count(cut) == sum(isinstance(m, ModelResponse) for m in cut[1:]), (
        "nothing inside a turn is edited"
    )


def test_truncation_after_a_server_rejection_cuts_even_under_the_estimate():
    history = workspace_history(act_calls=30, reported_input_tokens=THRESHOLD - 1)
    truncator = make_truncator()
    truncator.note_context_overflow(input_tokens=THRESHOLD + 10_000)
    assert len(truncator.trim(messages=history)) < len(history)
