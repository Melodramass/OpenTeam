"""An agent the server keeps rejecting as too long gives its seat to a new agent, when the scenario
has one, instead of leaving the seat empty for the rest of the run."""

from typing import Any

from glossogen.message_history_builder import HANDED_OFF_RESULT, events_of_current_occupant
from glossogen.models.event import (
    InjectionDelivered,
    SimulationEvent,
    ToolCallInvoked,
    ToolResultReceived,
)
from glossogen.runners.pydantic_ai_runner import PydanticAIRunner


class RecordingLogger:
    def __init__(self) -> None:
        self.events: list[Any] = []

    async def log(self, event: Any) -> None:
        self.events.append(event)


class Session:
    def __init__(self) -> None:
        self.notifications: list[Any] = []

    def push_notification(self, notification: Any) -> None:
        self.notifications.append(notification)


class Scenario:
    def __init__(self, refusal: str | None) -> None:
        self.refusal = refusal
        self.notes: list[str] = []

    async def hand_off_seat(self, agent_id: str, note: str) -> str | None:
        _ = agent_id
        self.notes.append(note)
        return self.refusal

    def get_injection(self, round_number: int, agent_id: str) -> str:
        _ = round_number, agent_id
        return "task card"


class Runtime:
    def __init__(self, scenario: Scenario) -> None:
        self.scenario = scenario
        self.current_round = 1
        self.session = Session()

    def resolve_session(self, agent_id: str) -> Session:
        _ = agent_id
        return self.session


def runner() -> PydanticAIRunner:
    return PydanticAIRunner(
        max_turns=10,
        event_bus=None,  # pyright: ignore[reportArgumentType]
        run_id="run",
        scenario_name="env_bridge",
        telemetry_enabled=False,
    )


async def test_a_seat_the_scenario_resets_is_logged_as_handed_off_and_gets_the_task_card_again():
    scenario = Scenario(refusal=None)
    runtime = Runtime(scenario=scenario)
    logger = RecordingLogger()
    handed = await runner()._hand_off_overflowed_seat(  # pyright: ignore[reportPrivateUsage]
        agent_id="agent_3",
        runtime=runtime,  # pyright: ignore[reportArgumentType]
        event_logger=logger,  # pyright: ignore[reportArgumentType]
        rejections=3,
    )
    assert handed
    assert "rejected 3 requests" in scenario.notes[0]
    result, injection = logger.events
    assert isinstance(result, ToolResultReceived)
    assert (result.agent_id, result.tool_name, result.result) == (
        "agent_3",
        "handoff",
        HANDED_OFF_RESULT,
    )
    assert isinstance(injection, InjectionDelivered)
    assert len(runtime.session.notifications) == 1


async def test_a_seat_the_scenario_refuses_logs_nothing():
    runtime = Runtime(scenario=Scenario(refusal="The episode is over."))
    logger = RecordingLogger()
    handed = await runner()._hand_off_overflowed_seat(  # pyright: ignore[reportPrivateUsage]
        agent_id="agent_3",
        runtime=runtime,  # pyright: ignore[reportArgumentType]
        event_logger=logger,  # pyright: ignore[reportArgumentType]
        rejections=3,
    )
    assert not handed
    assert logger.events == []
    assert runtime.session.notifications == []


async def test_a_resume_rebuilds_the_seat_from_the_new_agent_only():
    logger = RecordingLogger()
    await runner()._hand_off_overflowed_seat(  # pyright: ignore[reportPrivateUsage]
        agent_id="agent_3",
        runtime=Runtime(scenario=Scenario(refusal=None)),  # pyright: ignore[reportArgumentType]
        event_logger=logger,  # pyright: ignore[reportArgumentType]
        rejections=3,
    )
    old = ToolCallInvoked(
        agent_id="agent_3", call_id="c1", tool_name="bash", arguments={}, round_number=1
    )
    new = ToolCallInvoked(
        agent_id="agent_3", call_id="c2", tool_name="bash", arguments={}, round_number=1
    )
    events: list[SimulationEvent] = [old, logger.events[0], new]
    assert events_of_current_occupant(events=events, agent_id="agent_3") == [new]
