"""Virtual time kept per agent: nobody waits for a teammate's simulated turn.

``VirtualClock`` orders every agent's responses by simulated latency, so a
response the GPU finished early waits until no teammate could still act at an
earlier simulated instant. ``OwnClock`` charges the same latencies but gives
each agent its own timeline: a response is released as soon as it is back, and
the agent's time moves to that response's simulated end. A short reply that
started late acts before a long one that started early, in real time as in
simulated time, and agents interact (pushes, messages, board records) in the
order those actions really happen.

Each agent's time advances by its own costs only:

* a model response: ``base_latency_s + output_tokens / output_tokens_per_second``
  (+ uncached input when configured), from where its request started;
* a command: its run time (``begin_command`` / ``end_command``), or
  ``occupy``'s duration;
* a wake: a parked agent resumed by a teammate's action moves to that
  teammate's time if it is later (it cannot read a message before it was sent);
  a wait deadline moves it to the deadline.

``time()`` is the calling agent's own time (``calling_agent_id``, set in each
runner's task and inherited by its tool calls and worker threads). Without a
calling agent it is the team frontier, the latest time any agent has reached.

Wait deadlines fire once an agent that is still acting has reached them, or at
once when every agent is parked, done or retired. An agent whose next step
would end past the round limit stops at the limit and waits there; the round
ends once no agent can act before the limit.
"""

import asyncio
import contextvars
import heapq
import itertools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

from glossogen.runtime.scenario_mcp_tool import calling_agent_id
from glossogen.runtime.virtual_clock import (
    CancelTimer,
    StepTiming,
    VirtualClock,
    VirtualClockConfig,
)

logger = logging.getLogger(__name__)


class _Phase(str, Enum):
    """Whether an agent can still act on its own."""

    ACTIVE = "active"
    """Requesting, executing tools or running a command."""
    PARKED = "parked"
    """Suspended on a wait; a teammate's action or a deadline resumes it."""
    DONE = "done"
    """Reached the round limit; waits there until the round ends."""
    RETIRED = "retired"
    """Its runner has returned."""


@dataclass
class _Timeline:
    """One agent's own virtual time and where it is."""

    time: float
    phase: _Phase
    inferring: bool
    request_started_at: float
    streamed_output_tokens: int
    command_started_at: float
    done_gate: asyncio.Future[None] | None
    start_at: float
    """Where its first response starts, relative to the round start (``start_stagger_s`` times its seat)."""
    start_gate: asyncio.Future[None] | None
    """Set while its first response waits for the agents before it to reach ``start_at``."""
    started: bool


class OwnClock(VirtualClock):
    """Charges ``VirtualClock``'s latencies on per-agent timelines, without ordering agents."""

    def __init__(self, config: VirtualClockConfig, agent_ids: list[str]) -> None:
        super().__init__(config=config, agent_ids=agent_ids)
        self._timelines = {
            agent_id: _Timeline(
                time=0.0,
                phase=_Phase.ACTIVE,
                inferring=True,
                request_started_at=0.0,
                streamed_output_tokens=0,
                command_started_at=0.0,
                done_gate=None,
                start_at=0.0,
                start_gate=None,
                started=False,
            )
            for agent_id in agent_ids
        }
        self._seat_order = list(agent_ids)
        self._own_timers: list[tuple[float, int, Callable[[], None]]] = []
        self._own_cancelled: set[int] = set()
        self._own_timer_ids = itertools.count()
        self._firing_at: float | None = None
        self._limit: float | None = None
        self._round_start = 0.0
        self._on_limit: Callable[[], None] | None = None
        self._limit_reached = False
        self._own_stopped = False
        self._firing = False

    # ------------------------------------------------------------------ time

    def time(self) -> float:
        """The calling agent's own time; the team frontier when no agent is calling."""
        if self._firing_at is not None:
            return self._firing_at
        timeline = self._timelines.get(calling_agent_id.get() or "")
        if timeline is not None:
            return timeline.time
        return self.frontier()

    def frontier(self) -> float:
        """The latest virtual time any agent has reached."""
        return max((t.time for t in self._timelines.values()), default=0.0)

    def round_elapsed_s(self) -> float:
        """The calling agent's virtual seconds since the round started."""
        return self.time() - self._round_start

    def team_elapsed_s(self) -> float:
        """The team frontier's virtual seconds since the round started."""
        return self.frontier() - self._round_start

    def agent_time(self, agent_id: str) -> float:
        """One agent's own virtual time."""
        return self._timelines[agent_id].time

    def agent_times(self) -> dict[str, float]:
        """Every agent's own virtual time."""
        return {agent_id: t.time for agent_id, t in self._timelines.items()}

    def start_round(self, limit_s: float | None, on_deadline: Callable[[], None] | None) -> None:
        """Start the round at the frontier; each agent may act until ``start + limit_s``."""
        first_round = self.frontier() == 0.0
        self._round_start = self.frontier()
        for seat, agent_id in enumerate(self._seat_order):
            timeline = self._timelines[agent_id]
            timeline.time = max(timeline.time, self._round_start)
            if first_round:
                # Only an episode's first start is staggered; a resumed round restarts every agent at the frontier.
                timeline.start_at = seat * self.config.start_stagger_s
        self._limit = None if limit_s is None else self._round_start + limit_s
        self._on_limit = on_deadline
        self._limit_reached = False
        self._settle()

    # ------------------------------------------------------------------ model requests

    def begin_inference(self, agent_id: str) -> None:
        """The agent issues a request at its own time; a retry keeps the first start."""
        timeline = self._timelines[agent_id]
        if timeline.inferring or timeline.phase is not _Phase.ACTIVE:
            return
        timeline.inferring = True
        timeline.request_started_at = timeline.time
        timeline.streamed_output_tokens = 0

    def report_progress(self, agent_id: str, output_tokens: int) -> None:
        """Remember the streamed output, so a retried request is charged at least that much."""
        timeline = self._timelines[agent_id]
        if timeline.inferring:
            timeline.streamed_output_tokens = max(timeline.streamed_output_tokens, output_tokens)

    async def complete_inference(
        self, agent_id: str, output_tokens: int, uncached_input_tokens: int
    ) -> StepTiming:
        """Move the agent to the response's simulated end and release it at once."""
        timeline = self._timelines[agent_id]
        started_at = timeline.request_started_at if timeline.inferring else timeline.time
        if not timeline.started:
            timeline.started = True
            if timeline.start_at > 0:
                # The first request carries only the opening prompt, so holding its response until the agents
                # before this one reach its start is the same as starting this agent there.
                started_at = max(started_at, self._round_start + timeline.start_at)
                await self._wait_for_start(timeline=timeline)
        charged = max(output_tokens, timeline.streamed_output_tokens)
        ready_at = started_at + self.config.latency_s(
            output_tokens=charged, uncached_input_tokens=uncached_input_tokens
        )
        timing = StepTiming(started_at=started_at, completed_at=ready_at)
        timeline.inferring = False
        timeline.streamed_output_tokens = 0
        if timeline.phase is _Phase.RETIRED or self._own_stopped:
            timeline.time = max(timeline.time, ready_at)
            return timing
        await self._advance_to(timeline=timeline, until=ready_at)
        return timing

    # ------------------------------------------------------------------ waits

    def park(self, agent_id: str) -> None:
        """The agent suspended on a wait."""
        timeline = self._timelines[agent_id]
        if timeline.phase is not _Phase.ACTIVE:
            return
        timeline.phase = _Phase.PARKED
        self._settle()

    def wake(self, agent_id: str) -> None:
        """Resume the agent at the waker's time if later; its next request starts there."""
        timeline = self._timelines[agent_id]
        if timeline.phase is not _Phase.PARKED:
            return
        timeline.phase = _Phase.ACTIVE
        timeline.time = max(timeline.time, self.time())
        if self._limit is not None:
            timeline.time = min(timeline.time, self._limit)
        timeline.inferring = True
        timeline.request_started_at = timeline.time
        timeline.streamed_output_tokens = 0
        self._settle()

    def schedule_timer(self, delay_seconds: float, callback: Callable[[], None]) -> CancelTimer:
        """Run ``callback`` once an acting agent reaches ``time() + delay_seconds``."""
        timer_id = next(self._own_timer_ids)
        due = self.time() + max(0.0, delay_seconds)
        heapq.heappush(self._own_timers, (due, timer_id, callback))

        def cancel() -> None:
            self._own_cancelled.add(timer_id)

        self._settle()
        return cancel

    # ------------------------------------------------------------------ commands

    async def occupy(self, agent_id: str, duration_s: float) -> None:
        """A tool call that lasts ``duration_s`` of the agent's own time."""
        timeline = self._timelines[agent_id]
        if duration_s <= 0 or self._own_stopped or timeline.phase is not _Phase.ACTIVE:
            return
        await self._advance_to(timeline=timeline, until=timeline.time + duration_s)

    def begin_command(
        self, agent_id: str, elapsed_s: Callable[[], float], recheck_interval_s: float | None
    ) -> None:
        """Record where the agent's command starts; nobody is bounded by it."""
        _ = elapsed_s, recheck_interval_s
        timeline = self._timelines[agent_id]
        timeline.command_started_at = timeline.time

    def command_ran(self, agent_id: str, ran_s: float) -> None:
        """Nothing to do: no teammate waits on a running command."""
        _ = agent_id, ran_s

    async def end_command(self, agent_id: str, duration_s: float) -> None:
        """Move the agent to the command's end."""
        timeline = self._timelines[agent_id]
        if self._own_stopped or timeline.phase is not _Phase.ACTIVE:
            return
        end_at = max(timeline.time, timeline.command_started_at + duration_s)
        await self._advance_to(timeline=timeline, until=end_at)

    def recheck(self) -> None:
        """Nothing is bounded by wall time here."""

    # ------------------------------------------------------------------ lifecycle

    def retire(self, agent_id: str) -> None:
        """The agent's runner returned."""
        timeline = self._timelines.get(agent_id)
        if timeline is None:
            return
        timeline.phase = _Phase.RETIRED
        self._open(timeline=timeline)
        self._settle()

    def enlist(self, agent_id: str) -> None:
        """A new runner takes a retired seat and continues that seat's time."""
        timeline = self._timelines[agent_id]
        if timeline.phase is not _Phase.RETIRED:
            return
        timeline.phase = _Phase.ACTIVE
        timeline.inferring = True
        timeline.request_started_at = timeline.time
        timeline.streamed_output_tokens = 0
        self._settle()

    def stop(self) -> None:
        """The run is over: release every agent waiting at the limit or for its start."""
        self._own_stopped = True
        for timeline in self._timelines.values():
            self._open(timeline=timeline)
            self._release_start(timeline=timeline)

    # ------------------------------------------------------------------ internals

    async def _advance_to(self, timeline: _Timeline, until: float) -> None:
        """Move an acting agent to ``until``, or stop it at the round limit and wait there."""
        if self._limit is not None and until > self._limit:
            timeline.time = max(timeline.time, self._limit)
            timeline.phase = _Phase.DONE
            gate: asyncio.Future[None] = asyncio.get_running_loop().create_future()
            timeline.done_gate = gate
            self._settle()
            await gate
            return
        timeline.time = max(timeline.time, until)
        self._settle()

    async def _wait_for_start(self, timeline: _Timeline) -> None:
        """Block until every acting agent seated before this one has reached its start."""
        if self._own_stopped or self._may_start(timeline=timeline):
            return
        gate: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        timeline.start_gate = gate
        await gate

    def _may_start(self, timeline: _Timeline) -> bool:
        """Whether the agents seated before this one are past its start or not acting."""
        due = self._round_start + timeline.start_at
        for agent_id in self._seat_order:
            other = self._timelines[agent_id]
            if other is timeline:
                return True
            if other.phase is _Phase.ACTIVE and other.time < due:
                return False
        return True

    @staticmethod
    def _release_start(timeline: _Timeline) -> None:
        """Let an agent waiting for its start go on."""
        if timeline.start_gate is not None and not timeline.start_gate.done():
            timeline.start_gate.set_result(None)
        timeline.start_gate = None

    @staticmethod
    def _open(timeline: _Timeline) -> None:
        """Release an agent waiting at the limit, if it is."""
        if timeline.done_gate is not None and not timeline.done_gate.done():
            timeline.done_gate.set_result(None)
        timeline.done_gate = None

    def _next_timer(self) -> tuple[float, int, Callable[[], None]] | None:
        """The earliest timer that has not been cancelled."""
        while self._own_timers and self._own_timers[0][1] in self._own_cancelled:
            _, timer_id, _ = heapq.heappop(self._own_timers)
            self._own_cancelled.discard(timer_id)
        if not self._own_timers:
            return None
        return self._own_timers[0]

    def _settle(self) -> None:
        """Fire the timers some acting agent has passed, then end the round if nobody can act."""
        if self._firing or self._own_stopped:
            return
        self._firing = True
        try:
            for timeline in self._timelines.values():
                if timeline.start_gate is not None and self._may_start(timeline=timeline):
                    self._release_start(timeline=timeline)
            while True:
                timer = self._next_timer()
                if timer is None:
                    break
                acting = [t.time for t in self._timelines.values() if t.phase is _Phase.ACTIVE]
                horizon = max(acting) if acting else math.inf
                due = timer[0]
                if self._limit is not None and due > self._limit:
                    break
                if due > horizon:
                    break
                heapq.heappop(self._own_timers)
                self._fire(due=due, callback=timer[2])
            self._check_limit()
        finally:
            self._firing = False

    def _fire(self, due: float, callback: Callable[[], None]) -> None:
        """Run a timer outside any agent's identity, at its due time."""

        def run() -> None:
            calling_agent_id.set(None)
            self._firing_at = due
            try:
                callback()
            finally:
                self._firing_at = None

        contextvars.copy_context().run(run)

    def _check_limit(self) -> None:
        """End the round once no agent can act before the limit."""
        if self._limit is None or self._limit_reached:
            return
        if any(t.phase is _Phase.ACTIVE for t in self._timelines.values()):
            return
        timer = self._next_timer()
        if timer is not None and timer[0] <= self._limit:
            return
        self._limit_reached = True
        logger.info("Every agent reached the virtual round limit at %.3fs", self._limit)
        if self._on_limit is not None:
            self._on_limit()
