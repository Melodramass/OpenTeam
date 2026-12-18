"""Which seats a resume finds parked by finish(): the occupant's last call, still unanswered."""

from glossogen.message_history_builder import HANDED_OFF_RESULT, pending_seat_leaving_call
from glossogen.models.event import SimulationEvent, ToolCallInvoked, ToolResultReceived


def invoked(agent_id: str, call_id: str, tool_name: str) -> ToolCallInvoked:
    return ToolCallInvoked(
        agent_id=agent_id,
        call_id=call_id,
        tool_name=tool_name,
        arguments={"note": "done"},
        round_number=1,
    )


def answered(agent_id: str, call_id: str, tool_name: str, result: str) -> ToolResultReceived:
    return ToolResultReceived(
        agent_id=agent_id,
        tool_name=tool_name,
        call_id=call_id,
        arguments={"note": "done"},
        result=result,
        round_number=1,
    )


def test_an_unanswered_finish_as_the_last_call_parks_the_seat() -> None:
    events: list[SimulationEvent] = [
        invoked(agent_id="agent_1", call_id="c1", tool_name="bash"),
        answered(agent_id="agent_1", call_id="c1", tool_name="bash", result="ok"),
        invoked(agent_id="agent_1", call_id="c2", tool_name="finish"),
        invoked(agent_id="agent_2", call_id="c3", tool_name="bash"),
    ]
    call = pending_seat_leaving_call(events=events, agent_id="agent_1")
    assert call is not None
    assert (call.tool_name, call.tool_call_id, call.args_as_dict()) == (
        "finish",
        "c2",
        {"note": "done"},
    )
    assert pending_seat_leaving_call(events=events, agent_id="agent_2") is None


def test_a_finish_that_was_answered_or_followed_by_more_work_does_not() -> None:
    woken: list[SimulationEvent] = [
        invoked(agent_id="agent_1", call_id="c1", tool_name="finish"),
        answered(agent_id="agent_1", call_id="c1", tool_name="finish", result='{"woken": true}'),
    ]
    assert pending_seat_leaving_call(events=woken, agent_id="agent_1") is None
    later: list[SimulationEvent] = [
        invoked(agent_id="agent_1", call_id="c1", tool_name="finish"),
        invoked(agent_id="agent_1", call_id="c2", tool_name="bash"),
    ]
    assert pending_seat_leaving_call(events=later, agent_id="agent_1") is None


def test_only_the_current_occupant_of_a_handed_off_seat_counts() -> None:
    events: list[SimulationEvent] = [
        invoked(agent_id="agent_1", call_id="c1", tool_name="finish"),
        answered(agent_id="agent_1", call_id="c1", tool_name="finish", result=HANDED_OFF_RESULT),
    ]
    assert pending_seat_leaving_call(events=events, agent_id="agent_1") is None
    events.append(invoked(agent_id="agent_1", call_id="c2", tool_name="finish"))
    call = pending_seat_leaving_call(events=events, agent_id="agent_1")
    assert call is not None and call.tool_call_id == "c2"
