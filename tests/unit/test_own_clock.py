"""Per-agent virtual time: each agent pays its own latencies and never waits for a teammate."""

import asyncio
import contextvars

from glossogen.runtime.own_clock import OwnClock
from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.runtime.virtual_clock import StepTiming, VirtualClockConfig

# One second of overhead plus a tenth of a second per output token.
CONFIG = VirtualClockConfig(
    base_latency_s=1.0,
    output_tokens_per_second=10.0,
    input_tokens_per_second=None,
    per_agent_time=True,
    start_stagger_s=0.0,
)


async def settle() -> None:
    """Let every ready task run until it blocks again."""
    for _ in range(5):
        await asyncio.sleep(0)


def respond(clock: OwnClock, agent_id: str, tokens: int) -> asyncio.Task[StepTiming]:
    return asyncio.create_task(
        clock.complete_inference(agent_id=agent_id, output_tokens=tokens, uncached_input_tokens=0)
    )


def seen_by(clock: OwnClock, agent_id: str | None) -> float:
    """The clock's time() as read from ``agent_id``'s task."""

    def read() -> float:
        calling_agent_id.set(agent_id)
        return clock.time()

    return contextvars.copy_context().run(read)


async def test_a_response_is_released_at_once_and_moves_only_its_own_agent():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    slow = respond(clock=clock, agent_id="b", tokens=100)
    await settle()
    assert slow.done(), "b does not wait for a, who is still thinking"
    assert slow.result() == StepTiming(started_at=0.0, completed_at=11.0)
    assert clock.agent_times() == {"a": 0.0, "b": 11.0}
    fast = respond(clock=clock, agent_id="a", tokens=5)
    await settle()
    assert fast.result() == StepTiming(started_at=0.0, completed_at=1.5)
    assert clock.agent_times() == {"a": 1.5, "b": 11.0}
    assert clock.frontier() == 11.0
    assert clock.team_elapsed_s() == 11.0


async def test_time_is_the_calling_agents_own_and_the_frontier_without_one():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    await respond(clock=clock, agent_id="b", tokens=40)
    assert seen_by(clock=clock, agent_id="a") == 0.0
    assert seen_by(clock=clock, agent_id="b") == 5.0
    assert seen_by(clock=clock, agent_id=None) == 5.0


async def test_a_command_advances_its_agent_by_its_run_time():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    await respond(clock=clock, agent_id="a", tokens=10)  # a at 2.0
    clock.begin_command(agent_id="a", elapsed_s=lambda: 0.0, recheck_interval_s=None)
    clock.command_ran(agent_id="a", ran_s=30.0)
    await clock.end_command(agent_id="a", duration_s=30.0)
    assert clock.agent_times() == {"a": 32.0, "b": 0.0}
    clock.begin_inference(agent_id="a")
    await respond(clock=clock, agent_id="a", tokens=0)
    assert clock.agent_times()["a"] == 33.0


async def test_a_retried_request_keeps_its_first_start_and_streamed_output():
    clock = OwnClock(config=CONFIG, agent_ids=["a"])
    clock.report_progress(agent_id="a", output_tokens=50)
    clock.begin_inference(agent_id="a")  # a retry: still the same request
    timing = await respond(clock=clock, agent_id="a", tokens=10)
    assert timing == StepTiming(started_at=0.0, completed_at=6.0)


async def test_a_wake_moves_the_parked_agent_to_the_wakers_time():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    await respond(clock=clock, agent_id="a", tokens=10)  # a at 2.0
    clock.park(agent_id="a")
    await respond(clock=clock, agent_id="b", tokens=90)  # b at 10.0

    def wake_from_b() -> None:
        calling_agent_id.set("b")
        clock.wake(agent_id="a")

    contextvars.copy_context().run(wake_from_b)
    assert clock.agent_times()["a"] == 10.0, "a cannot read b's message before b sent it"
    await respond(clock=clock, agent_id="a", tokens=0)
    assert clock.agent_times()["a"] == 11.0


async def test_a_wait_deadline_fires_once_an_acting_agent_passes_it():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    woken: list[float] = []

    def on_deadline() -> None:
        woken.append(clock.time())
        clock.wake(agent_id="a")

    def register_as_a() -> None:
        calling_agent_id.set("a")
        clock.schedule_timer(delay_seconds=20.0, callback=on_deadline)
        clock.park(agent_id="a")

    contextvars.copy_context().run(register_as_a)
    await respond(clock=clock, agent_id="b", tokens=100)  # b at 11.0
    assert woken == []
    clock.begin_inference(agent_id="b")
    await respond(clock=clock, agent_id="b", tokens=100)  # b at 22.0, past a's deadline at 20.0
    assert woken == [20.0]
    assert clock.agent_times()["a"] == 20.0


async def test_a_deadline_fires_at_once_when_nobody_else_can_act():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    clock.retire(agent_id="b")
    woken: list[float] = []

    def register_as_a() -> None:
        calling_agent_id.set("a")
        clock.schedule_timer(delay_seconds=20.0, callback=lambda: woken.append(clock.time()))
        clock.park(agent_id="a")

    contextvars.copy_context().run(register_as_a)
    assert woken == [20.0]


async def test_agents_stop_at_the_limit_and_the_round_ends_when_all_have():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    ended: list[bool] = []
    clock.start_round(limit_s=10.0, on_deadline=lambda: ended.append(True))
    a = respond(clock=clock, agent_id="a", tokens=200)  # would end at 21.0
    await settle()
    assert not a.done(), "a waits at the limit"
    assert clock.agent_times()["a"] == 10.0
    assert ended == []
    b = respond(clock=clock, agent_id="b", tokens=50)  # ends at 6.0, still inside
    await settle()
    assert b.done()
    assert ended == []
    clock.begin_inference(agent_id="b")
    b = respond(clock=clock, agent_id="b", tokens=50)  # would end at 12.0
    await settle()
    assert ended == [True]
    clock.stop()
    await settle()
    assert a.done() and b.done()


STAGGERED = VirtualClockConfig(
    base_latency_s=1.0,
    output_tokens_per_second=10.0,
    input_tokens_per_second=None,
    per_agent_time=True,
    start_stagger_s=5.0,
)


async def test_a_staggered_agent_starts_after_the_agents_before_it_reach_its_start():
    clock = OwnClock(config=STAGGERED, agent_ids=["a", "b", "c"])
    clock.start_round(limit_s=None, on_deadline=None)
    first_b = respond(clock=clock, agent_id="b", tokens=0)
    first_c = respond(clock=clock, agent_id="c", tokens=0)
    await settle()
    assert not first_b.done(), "b starts at 5 s and a is still at 0"
    assert not first_c.done()
    await respond(clock=clock, agent_id="a", tokens=40)
    await settle()
    assert first_b.result() == StepTiming(started_at=5.0, completed_at=6.0)
    assert not first_c.done(), "c starts at 10 s; a is at 5 s and b at 6 s"
    await respond(clock=clock, agent_id="a", tokens=60)
    await settle()
    assert not first_c.done(), "b is still at 6 s"
    await respond(clock=clock, agent_id="b", tokens=40)
    await settle()
    assert first_c.result() == StepTiming(started_at=10.0, completed_at=11.0)
    assert clock.agent_times() == {"a": 12.0, "b": 11.0, "c": 11.0}


async def test_a_parked_agent_does_not_hold_back_a_later_start():
    clock = OwnClock(config=STAGGERED, agent_ids=["a", "b"])
    clock.start_round(limit_s=None, on_deadline=None)
    first_b = respond(clock=clock, agent_id="b", tokens=0)
    await settle()
    assert not first_b.done()
    clock.park(agent_id="a")
    await settle()
    assert first_b.result() == StepTiming(started_at=5.0, completed_at=6.0)


async def test_stop_releases_an_agent_waiting_for_its_start():
    clock = OwnClock(config=STAGGERED, agent_ids=["a", "b"])
    clock.start_round(limit_s=None, on_deadline=None)
    first_b = respond(clock=clock, agent_id="b", tokens=0)
    await settle()
    clock.stop()
    await settle()
    assert first_b.done()


async def test_without_stagger_the_first_responses_start_at_zero():
    clock = OwnClock(config=CONFIG, agent_ids=["a", "b"])
    clock.start_round(limit_s=None, on_deadline=None)
    first_b = respond(clock=clock, agent_id="b", tokens=10)
    await settle()
    assert first_b.result() == StepTiming(started_at=0.0, completed_at=2.0)
