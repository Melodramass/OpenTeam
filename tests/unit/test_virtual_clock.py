"""The virtual clock: responses run in simulated-latency order, not arrival order."""

import asyncio

import pytest

from glossogen.channel_router import ChannelRouter
from glossogen.models.channel import Channel
from glossogen.runtime.agent_session import AgentSession
from glossogen.runtime.virtual_clock import StepTiming, VirtualClock, VirtualClockConfig
from glossogen.runtime.wait_registry import WaitCondition, WaitRegistry, WakeReason

# One second of overhead plus a tenth of a second per output token.
CONFIG = VirtualClockConfig(
    base_latency_s=1.0,
    output_tokens_per_second=10.0,
    input_tokens_per_second=None,
    per_agent_time=False,
    start_stagger_s=0.0,
)


async def settle() -> None:
    """Let every ready task run until it blocks again."""
    for _ in range(5):
        await asyncio.sleep(0)


def respond(clock: VirtualClock, agent_id: str, tokens: int) -> asyncio.Task[StepTiming]:
    return asyncio.create_task(
        clock.complete_inference(agent_id=agent_id, output_tokens=tokens, uncached_input_tokens=0)
    )


def test_latency_counts_own_tokens_and_optional_prefill():
    assert CONFIG.latency_s(output_tokens=20, uncached_input_tokens=5000) == 3.0
    prefill = VirtualClockConfig(
        base_latency_s=0.5,
        output_tokens_per_second=50.0,
        input_tokens_per_second=1000.0,
        per_agent_time=False,
        start_stagger_s=0.0,
    )
    assert prefill.latency_s(output_tokens=100, uncached_input_tokens=2000) == 4.5
    assert CONFIG.minimum_latency_s == 1.0
    with pytest.raises(ValueError):
        VirtualClockConfig(
            base_latency_s=-1,
            output_tokens_per_second=1,
            input_tokens_per_second=None,
            per_agent_time=False,
            start_stagger_s=0.0,
        )
    with pytest.raises(ValueError):
        VirtualClockConfig(
            base_latency_s=0,
            output_tokens_per_second=0,
            input_tokens_per_second=None,
            per_agent_time=False,
            start_stagger_s=0.0,
        )


async def test_a_short_response_that_arrives_later_still_acts_first():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    slow = respond(clock, "b", tokens=100)  # back first in real time, ends at 11.0
    await settle()
    assert not slow.done(), "a is still thinking and could finish before 11.0"
    fast = respond(clock, "a", tokens=5)  # ends at 1.5
    await settle()
    assert fast.done() and not slow.done()
    assert fast.result() == StepTiming(started_at=0.0, completed_at=1.5)
    assert clock.time() == 1.5
    # a's next request starts at 1.5; it could still end before b does.
    clock.begin_inference(agent_id="a")
    await settle()
    assert not slow.done()
    clock.park(agent_id="a")
    await settle()
    assert slow.done()
    assert clock.time() == 11.0


async def test_streamed_output_releases_a_response_that_ends_earlier():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    pending = respond(clock, "b", tokens=50)  # ends at 6.0
    await settle()
    assert not pending.done(), "a could still end before 6.0"
    clock.report_progress(agent_id="a", output_tokens=40)  # a cannot end before 5.0
    await settle()
    assert not pending.done()
    clock.report_progress(agent_id="a", output_tokens=50)  # nor before 6.0: ties go to b
    await settle()
    assert pending.done()
    assert clock.time() == 6.0


async def test_a_retry_is_charged_at_least_what_its_failed_attempt_streamed():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    clock.report_progress(agent_id="a", output_tokens=80)  # lower bound 9.0
    pending = respond(clock, "b", tokens=70)  # ends at 8.0, released on that bound
    await settle()
    assert pending.done()
    clock.park(agent_id="b")
    # The first attempt failed; its retry produced fewer tokens than were streamed.
    retried = respond(clock, "a", tokens=10)
    await settle()
    assert retried.result() == StepTiming(started_at=0.0, completed_at=9.0)


async def test_progress_resets_with_each_new_request():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    clock.report_progress(agent_id="a", output_tokens=100)
    first = respond(clock, "a", tokens=100)  # ends at 11.0
    await settle()
    assert not first.done(), "b could still end before 11.0"
    clock.park(agent_id="b")
    await settle()
    assert first.done()
    clock.begin_inference(agent_id="a")  # a new request at 11.0 starts from zero output
    clock.wake(agent_id="b")
    pending = respond(clock, "b", tokens=5)  # ends at 12.5
    await settle()
    assert not pending.done(), "a's new request could end at 12.0"
    clock.report_progress(agent_id="a", output_tokens=20)  # a cannot end before 14.0
    await settle()
    assert pending.done()


async def test_only_one_released_agent_executes_at_a_time():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    first = respond(clock, "a", tokens=10)
    second = respond(clock, "b", tokens=10)  # same instant; ties go by agent id
    await settle()
    assert first.done() and not second.done()
    clock.park(agent_id="a")
    await settle()
    assert second.done()
    assert clock.time() == 2.0


async def test_a_woken_agent_starts_its_request_at_the_waking_instant():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    clock.park(agent_id="b")
    released = respond(clock, "a", tokens=10)
    await settle()
    assert released.done() and clock.time() == 2.0
    clock.wake(agent_id="b")  # a's message woke b at 2.0
    clock.park(agent_id="a")
    reply = respond(clock, "b", tokens=5)
    await settle()
    assert reply.result() == StepTiming(started_at=2.0, completed_at=3.5)


async def test_timers_fire_in_virtual_order_before_later_responses():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    fired: list[float] = []
    clock.schedule_timer(5.0, lambda: fired.append(clock.time()))
    clock.park(agent_id="a")
    late = respond(clock, "b", tokens=90)  # ends at 10.0
    await settle()
    assert fired == [5.0]
    assert late.done() and clock.time() == 10.0
    cancelled: list[float] = []
    cancel = clock.schedule_timer(1.0, lambda: cancelled.append(clock.time()))
    cancel()
    clock.park(agent_id="b")
    assert cancelled == []


async def test_round_deadline_stops_time_until_the_next_round():
    clock = VirtualClock(config=CONFIG, agent_ids=["a"])
    reached: list[float] = []
    clock.start_round(limit_s=5.0, on_deadline=lambda: reached.append(clock.time()))
    held = respond(clock, "a", tokens=90)  # would end at 10.0
    await settle()
    assert reached == [5.0] and not held.done()
    assert clock.round_elapsed_s() == 5.0
    clock.start_round(limit_s=None, on_deadline=None)
    await settle()
    assert held.done() and clock.time() == 10.0
    assert clock.round_elapsed_s() == 5.0


async def test_all_parked_without_timers_is_left_to_the_round_rules():
    clock = VirtualClock(config=CONFIG, agent_ids=["a"])
    reached: list[float] = []
    clock.start_round(limit_s=5.0, on_deadline=lambda: reached.append(clock.time()))
    clock.park(agent_id="a")
    assert reached == [] and clock.time() == 0.0


async def test_retiring_or_stopping_releases_what_would_otherwise_hang():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b", "c"])
    blocked = respond(clock, "b", tokens=10)
    await settle()
    assert not blocked.done()
    clock.retire(agent_id="a")
    await settle()
    assert not blocked.done(), "c is still inferring"
    clock.stop()
    await settle()
    assert blocked.done()
    after = await clock.complete_inference(agent_id="c", output_tokens=1, uncached_input_tokens=0)
    assert after.completed_at == pytest.approx(1.1)


async def test_a_response_reporting_no_tokens_is_not_overtaken():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    one_token = respond(clock, "b", tokens=1)  # ends at 1.1
    await settle()
    assert not one_token.done(), "a could report no usage and end at 1.0"
    no_usage = respond(clock, "a", tokens=0)  # ends at 1.0
    await settle()
    assert no_usage.done() and not one_token.done()
    assert no_usage.result().completed_at == 1.0


async def test_stopping_moves_time_to_the_latest_released_completion():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    held = respond(clock, "a", tokens=100)  # ends at 11.0, held while b infers
    await settle()
    assert not held.done()
    clock.stop()
    await settle()
    assert held.result().completed_at == 11.0
    assert clock.time() == 11.0
    clock.begin_inference(agent_id="a")
    after = await clock.complete_inference(agent_id="a", output_tokens=0, uncached_input_tokens=0)
    assert after == StepTiming(started_at=11.0, completed_at=12.0)


async def test_a_seat_enlisted_after_its_runner_retired_is_scheduled_again():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    clock.retire(agent_id="a")  # a swap drained the old runner
    clock.enlist(agent_id="a")  # and started a new one on the same seat
    slow = respond(clock, "b", tokens=100)  # ends at 11.0
    await settle()
    assert not slow.done(), "the new runner could finish before 11.0"
    fast = respond(clock, "a", tokens=5)
    await settle()
    assert fast.result() == StepTiming(started_at=0.0, completed_at=1.5)
    assert not slow.done()
    clock.enlist(agent_id="a")  # a seat that is not retired is left as it is
    clock.park(agent_id="a")
    await settle()
    assert slow.done() and clock.time() == 11.0


async def test_registry_deadlines_and_waited_time_are_virtual():
    router = ChannelRouter(
        channels=[Channel(channel_id="workspace", name="workspace", member_agent_ids=["a", "b"])]
    )
    sessions = {agent_id: AgentSession(agent_id=agent_id) for agent_id in ("a", "b")}
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    registry = WaitRegistry(
        channel_router=router,
        agent_sessions=sessions,
        current_round=lambda: 1,
        schedule_timer=clock.schedule_timer,
        clock=clock.time,
        on_park=clock.park,
        on_resume=clock.wake,
    )
    condition = WaitCondition(
        any_new_public_message=True,
        workspace_predicate=None,
        description={},
        workspace_version=None,
        default_deadline_s=None,
    )
    long_think = respond(clock, "b", tokens=400)  # ends at 41.0
    first = respond(clock, "a", tokens=10)  # a acts at 2.0
    await settle()
    assert first.done() and not long_think.done()
    wait = registry.register(
        agent_id="a", round_id=1, condition=condition, deadline_s=30.0, implicit=False
    )
    signal = await registry.wait_for_resume(wait=wait)
    assert signal.reasons == [WakeReason.DEADLINE]
    assert signal.waited_seconds == 30.0
    assert not long_think.done(), "a woke at 32.0 and could act before 41.0"
    clock.park(agent_id="a")
    await settle()
    assert long_think.done() and clock.time() == 41.0


async def test_an_occupied_agent_lets_teammates_act_and_resumes_after_its_duration():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    a_turn = respond(clock, "a", tokens=10)  # ends at 2.0
    b_turn = respond(clock, "b", tokens=30)  # ends at 4.0
    await settle()
    assert a_turn.done() and not b_turn.done()
    busy = asyncio.create_task(clock.occupy(agent_id="a", duration_s=10.0))
    await settle()
    assert b_turn.done() and not busy.done(), "b acts at 4.0 while a's craft runs"
    assert clock.time() == 4.0
    clock.begin_inference(agent_id="b")
    b_next = respond(clock, "b", tokens=150)  # starts at 4.0, ends at 20.0
    await settle()
    assert busy.done() and not b_next.done()
    assert clock.time() == 12.0
    clock.park(agent_id="a")
    await settle()
    assert b_next.done()
    assert clock.time() == 20.0


async def test_parallel_tool_calls_that_each_occupy_the_agent_all_resume():
    """Two searches in one response both end; the first to resume must not strand the second.

    c's next request (started at 1.5) bounds time, so both of a's intervals are
    registered before either timer can fire.
    """
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "c"])
    c_turn = respond(clock, "c", tokens=5)  # ends at 1.5
    a_turn = respond(clock, "a", tokens=10)  # ends at 2.0
    await settle()
    assert c_turn.done() and not a_turn.done()
    clock.begin_inference(agent_id="c")  # in flight from 1.5: a lower bound of 2.5
    await settle()
    assert a_turn.done()
    first = asyncio.create_task(clock.occupy(agent_id="a", duration_s=1.0))
    second = asyncio.create_task(clock.occupy(agent_id="a", duration_s=1.0))
    await settle()
    assert not first.done() and not second.done(), "c could still act before 3.0"
    c_next = respond(clock, "c", tokens=100)  # ends at 12.5
    await settle()
    assert first.done() and second.done()
    assert clock.time() == 3.0
    assert not c_next.done()
    clock.begin_inference(agent_id="a")
    a_next = respond(clock, "a", tokens=10)  # starts at 3.0, ends at 5.0
    await settle()
    assert a_next.done() and clock.time() == 5.0


async def test_stopping_releases_every_parallel_occupied_interval():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "c"])
    respond(clock, "c", tokens=5)
    respond(clock, "a", tokens=10)
    await settle()
    clock.begin_inference(agent_id="c")
    await settle()
    first = asyncio.create_task(clock.occupy(agent_id="a", duration_s=1.0))
    second = asyncio.create_task(clock.occupy(agent_id="a", duration_s=1.0))
    await settle()
    clock.stop()
    await settle()
    assert first.done() and second.done()


async def test_a_command_then_an_occupy_from_one_response_both_resume():
    """A concurrent command and another timed call of the same response must not strand each other."""
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "c"])
    respond(clock, "c", tokens=5)  # ends at 1.5
    a_turn = respond(clock, "a", tokens=10)  # ends at 2.0
    await settle()
    clock.begin_inference(agent_id="c")  # bound 2.5
    await settle()
    assert a_turn.done()
    clock.begin_command(agent_id="a", elapsed_s=lambda: 0.0, recheck_interval_s=None)
    clock.command_ran(agent_id="a", ran_s=2.0)
    ended = asyncio.create_task(clock.end_command(agent_id="a", duration_s=2.0))
    busy = asyncio.create_task(clock.occupy(agent_id="a", duration_s=1.0))
    await settle()
    respond(clock, "c", tokens=100)  # ends at 12.5
    await settle()
    assert ended.done() and busy.done()
    assert clock.time() == 4.0


async def test_stopping_ends_an_occupied_interval():
    clock = VirtualClock(config=CONFIG, agent_ids=["a"])
    await respond(clock, "a", tokens=10)
    busy = asyncio.create_task(clock.occupy(agent_id="a", duration_s=30.0))
    await settle()
    assert busy.done(), "nobody else can act, so the timer fires at once"
    assert clock.time() == 32.0
    clock.begin_inference(agent_id="a")
    await respond(clock, "a", tokens=10)
    stalled = asyncio.create_task(clock.occupy(agent_id="a", duration_s=30.0))
    clock.stop()
    await settle()
    assert stalled.done()


class FakeRunTime:
    """A command's elapsed run time, advanced by the test instead of by the wall clock."""

    def __init__(self) -> None:
        self.elapsed = 0.0

    def __call__(self) -> float:
        return self.elapsed


async def test_a_running_command_releases_teammates_that_fall_before_its_elapsed_time():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    clock.report_progress(agent_id="b", output_tokens=15)  # b cannot end before 2.5
    first = respond(clock, "a", tokens=10)  # a ends at 2.0 and starts a command
    await settle()
    assert first.done()
    run_time = FakeRunTime()
    clock.begin_command(agent_id="a", elapsed_s=run_time, recheck_interval_s=None)
    pending = respond(clock, "b", tokens=20)  # ends at 3.0
    await settle()
    assert not pending.done(), "a's command could still end before 3.0"
    run_time.elapsed = 1.5  # the command cannot end before 3.5
    clock.recheck()
    await settle()
    assert pending.done(), "b runs while a's command is still running"
    assert clock.time() == 3.0
    clock.park(agent_id="b")
    clock.command_ran(agent_id="a", ran_s=4.0)
    ended = asyncio.create_task(clock.end_command(agent_id="a", duration_s=4.0))
    await settle()
    assert ended.done()
    assert clock.time() == 6.0


async def test_a_finished_command_holds_back_only_what_comes_after_its_end():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    later = respond(clock, "b", tokens=30)  # ends at 4.0
    first = respond(clock, "a", tokens=10)  # 2.0
    await settle()
    assert first.done() and not later.done()
    clock.begin_command(agent_id="a", elapsed_s=FakeRunTime(), recheck_interval_s=None)
    clock.command_ran(agent_id="a", ran_s=1.0)  # ends at 3.0
    await settle()
    assert not later.done()
    ended = asyncio.create_task(clock.end_command(agent_id="a", duration_s=1.0))
    await settle()
    assert ended.done() and not later.done(), "a acts at 3.0, before b's 4.0"
    assert clock.time() == 3.0
    clock.park(agent_id="a")
    await settle()
    assert later.done()


async def test_commands_of_two_agents_run_at_once():
    clock = VirtualClock(config=CONFIG, agent_ids=["a", "b"])
    first = respond(clock, "a", tokens=10)  # 2.0
    second = respond(clock, "b", tokens=10)  # 2.0, after a by agent id
    await settle()
    assert first.done() and not second.done()
    clock.begin_command(agent_id="a", elapsed_s=FakeRunTime(), recheck_interval_s=None)
    await settle()
    assert second.done(), "the slot is free while a's command runs"
    clock.begin_command(agent_id="b", elapsed_s=FakeRunTime(), recheck_interval_s=None)
    clock.command_ran(agent_id="a", ran_s=2.0)
    clock.command_ran(agent_id="b", ran_s=1.0)
    a_done = asyncio.create_task(clock.end_command(agent_id="a", duration_s=2.0))
    b_done = asyncio.create_task(clock.end_command(agent_id="b", duration_s=1.0))
    await settle()
    assert b_done.done() and not a_done.done()
    assert clock.time() == 3.0
    clock.park(agent_id="b")
    await settle()
    assert a_done.done()
    assert clock.time() == 4.0


async def test_the_round_deadline_waits_for_a_running_command():
    clock = VirtualClock(config=CONFIG, agent_ids=["a"])
    ended = []
    clock.start_round(limit_s=5.0, on_deadline=lambda: ended.append(clock.time()))
    first = respond(clock, "a", tokens=10)  # 2.0
    await settle()
    assert first.done()
    run_time = FakeRunTime()
    clock.begin_command(agent_id="a", elapsed_s=run_time, recheck_interval_s=None)
    run_time.elapsed = 10.0  # past the deadline at 5.0, but the command has not returned
    clock.recheck()
    await settle()
    assert ended == []
    clock.command_ran(agent_id="a", ran_s=10.0)
    await settle()
    assert ended == [], "its bookkeeping still runs until end_command"
    done = asyncio.create_task(clock.end_command(agent_id="a", duration_s=10.0))
    await settle()
    assert ended == [5.0]
    assert not done.done()
    clock.stop()
    await settle()
    assert done.done()


def test_a_start_stagger_needs_per_agent_time():
    with pytest.raises(ValueError, match="start_stagger_s needs per_agent_time"):
        VirtualClockConfig(
            base_latency_s=1.0,
            output_tokens_per_second=10.0,
            input_tokens_per_second=None,
            per_agent_time=False,
            start_stagger_s=5.0,
        )
