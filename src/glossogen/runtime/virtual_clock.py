"""Virtual time that charges each model request what a hosted API would.

A local inference server shares one GPU across every agent, so a request's real
latency grows with how many teammates are generating at the same moment, and
the order in which agents act follows that contention. A hosted API does not
behave this way: each request costs roughly a fixed overhead plus its own
tokens, whatever other callers are doing. This clock simulates the API case on
any backend.

Each agent's request starts at a virtual instant and completes at::

    start + base_latency_s
          + output_tokens / output_tokens_per_second
          + uncached_input_tokens / input_tokens_per_second   (when set)

computed from that request's own usage, so it is independent of server load.
The runner reports each response here before executing any of its tool calls
and waits to be released. The clock is a conservative discrete-event scheduler:
it releases the earliest pending response only once no agent could still act at
an earlier virtual instant. An agent whose request is still in flight
contributes a lower bound of ``start + minimum_latency_s``, raised to the
latency of the output it has streamed so far when the runner reports progress
(``report_progress``). A request's output only grows, so that bound still holds
when it completes, and teammates whose responses end before it are released
while it is generating. Tool calls are
instantaneous in virtual time, and at most one released agent executes at a
time, so the environment sees effects in virtual order, not in the order the
GPU happened to finish them.

A scenario whose commands cost their own run time can run them outside that
slot (``begin_command`` / ``command_ran`` / ``end_command``). While a command
runs, its agent is a lower bound of ``start + elapsed run time``, so virtual time
follows wall time inside the command and teammates whose events fall before
that bound are released alongside it.

The clock is the runtime's time source while it runs. It times out waits
(``wait(deadline_s=...)`` counts virtual seconds) and reports their waited
duration. A parked agent is not a lower bound: it acts again only when an
action, a message or one of these timers wakes it, at the instant that did so.
Wall-clock limits still apply as a safety net and should be set generously.
"""

import asyncio
import heapq
import itertools
import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VirtualClockConfig:
    """The latency model a scenario asks the runtime to simulate.

    ``input_tokens_per_second`` None treats prompt processing as free, which is
    close to a hosted API with prompt caching. Otherwise uncached input tokens
    (input minus cache reads) cost prefill time too. ``per_agent_time`` gives
    each agent its own timeline (``OwnClock``) instead of one ordered team clock.
    ``start_stagger_s`` (per-agent time only) starts the k-th agent k times that
    many seconds into the episode, after the agents before it have got there.
    """

    base_latency_s: float
    output_tokens_per_second: float
    input_tokens_per_second: float | None
    per_agent_time: bool
    start_stagger_s: float

    def __post_init__(self) -> None:
        """Reject a model that could make a request free or time run backwards."""
        if not math.isfinite(self.base_latency_s) or self.base_latency_s < 0:
            raise ValueError("base_latency_s must be finite and nonnegative")
        if not math.isfinite(self.start_stagger_s) or self.start_stagger_s < 0:
            raise ValueError("start_stagger_s must be finite and nonnegative")
        if self.start_stagger_s > 0 and not self.per_agent_time:
            raise ValueError("start_stagger_s needs per_agent_time")
        if not self.output_tokens_per_second > 0:
            raise ValueError("output_tokens_per_second must be positive")
        if self.input_tokens_per_second is not None and not self.input_tokens_per_second > 0:
            raise ValueError("input_tokens_per_second must be positive when set")

    def latency_s(self, output_tokens: int, uncached_input_tokens: int) -> float:
        """Virtual duration of one request with the given usage."""
        latency = self.base_latency_s + max(0, output_tokens) / self.output_tokens_per_second
        if self.input_tokens_per_second is not None:
            latency += max(0, uncached_input_tokens) / self.input_tokens_per_second
        return latency

    @property
    def minimum_latency_s(self) -> float:
        """The least any request can take, including one that reports no usage."""
        return self.latency_s(output_tokens=0, uncached_input_tokens=0)


class _Phase(str, Enum):
    """Where an agent is, as far as virtual time is concerned."""

    INFERRING = "inferring"
    """A model request is in flight; its completion time is not known yet."""
    PENDING = "pending"
    """The response is back and its virtual completion time known; tools not run yet."""
    EXECUTING = "executing"
    """Released: its tools are running at the current instant."""
    COMMAND = "command"
    """Running a command outside the execution slot; it ends no earlier than its elapsed run time."""
    PARKED = "parked"
    """Suspended on a wait; only a wake or a timer moves it."""
    RETIRED = "retired"
    """Its runner has returned."""


class _Occupied(NamedTuple):
    """One tool call's interval inside ``occupy`` or ``end_command``: the gate it waits on and when it ends."""

    gate: asyncio.Future[None]
    ends_at: float


@dataclass
class _AgentState:
    """One agent's phase, when its request started, and the gates it waits on.

    ``gate`` belongs to a pending response; ``occupied`` holds the intervals of
    tool calls still parked in ``occupy`` or ``end_command``. One response can
    run several such calls at once, so there can be more than one.
    """

    phase: _Phase
    started_at: float
    ready_at: float
    gate: asyncio.Future[None] | None
    streamed_output_tokens: int
    """Output tokens the in-flight request has streamed so far (0 when not reported)."""
    command_elapsed_s: Callable[[], float] | None
    """Wall seconds the running command has taken so far, while in ``COMMAND``."""
    command_ran_s: float | None
    """The command's final run time once its process has ended."""
    occupied: list[_Occupied]


class StepTiming(NamedTuple):
    """The virtual interval one released request occupied."""

    started_at: float
    completed_at: float


CancelTimer = Callable[[], None]


class VirtualClock:
    """Orders agents' model responses by simulated API latency."""

    def __init__(self, config: VirtualClockConfig, agent_ids: list[str]) -> None:
        self._config = config
        self._now = 0.0
        # Every runner starts by issuing a request at time zero.
        self._agents = {
            agent_id: _AgentState(
                phase=_Phase.INFERRING,
                started_at=0.0,
                ready_at=0.0,
                gate=None,
                streamed_output_tokens=0,
                command_elapsed_s=None,
                command_ran_s=None,
                occupied=[],
            )
            for agent_id in agent_ids
        }
        self._timers: list[tuple[float, int, Callable[[], None]]] = []
        self._cancelled_timers: set[int] = set()
        self._timer_ids = itertools.count()
        self._round_started_at = 0.0
        self._round_deadline: float | None = None
        self._on_round_deadline: Callable[[], None] | None = None
        self._deadline_reached = False
        self._stopped = False
        self._advancing = False
        self._advance_again = False

    @property
    def config(self) -> VirtualClockConfig:
        """The latency model in use."""
        return self._config

    def time(self) -> float:
        """The current virtual instant, in seconds since the run started."""
        return self._now

    def round_elapsed_s(self) -> float:
        """Virtual seconds since the current round started."""
        return self._now - self._round_started_at

    def team_elapsed_s(self) -> float:
        """Virtual seconds the team has reached since the round started; one clock, so the same."""
        return self.round_elapsed_s()

    def start_round(self, limit_s: float | None, on_deadline: Callable[[], None] | None) -> None:
        """Start a round at the current instant, optionally capped at ``limit_s``.

        When nothing can happen before ``now + limit_s``, virtual time stops at
        that instant and ``on_deadline`` runs once. The clock then releases
        nothing until the next ``start_round`` or ``stop``.
        """
        self._round_started_at = self._now
        self._round_deadline = None
        if limit_s is not None:
            self._round_deadline = self._now + limit_s
        self._on_round_deadline = on_deadline
        self._deadline_reached = False
        self._advance()

    def begin_inference(self, agent_id: str) -> None:
        """Record that ``agent_id`` is issuing a model request now.

        A request already in flight keeps its original start, so a retried
        request is charged from the first attempt.
        """
        state = self._agents[agent_id]
        if state.phase is _Phase.INFERRING or state.phase is _Phase.RETIRED:
            return
        state.phase = _Phase.INFERRING
        state.started_at = self._now
        state.streamed_output_tokens = 0
        self._advance()

    async def complete_inference(
        self, agent_id: str, output_tokens: int, uncached_input_tokens: int
    ) -> StepTiming:
        """Report a finished response and wait until virtual time reaches its end."""
        state = self._agents[agent_id]
        started_at = self._now
        if state.phase is _Phase.INFERRING:
            started_at = state.started_at
        # A retried request keeps its first start; charging at least the output an
        # earlier attempt streamed keeps the in-flight bound a true lower bound.
        charged_output_tokens = max(output_tokens, state.streamed_output_tokens)
        ready_at = started_at + self._config.latency_s(
            output_tokens=charged_output_tokens, uncached_input_tokens=uncached_input_tokens
        )
        timing = StepTiming(started_at=started_at, completed_at=ready_at)
        if state.phase is _Phase.RETIRED:
            return timing
        if self._stopped:
            # Nothing is ordered any more; keep each agent's timeline consistent.
            self._now = max(self._now, ready_at)
            state.phase = _Phase.EXECUTING
            return timing
        gate: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        state.phase = _Phase.PENDING
        state.ready_at = ready_at
        state.gate = gate
        self._advance()
        await gate
        return timing

    def report_progress(self, agent_id: str, output_tokens: int) -> None:
        """Record that ``agent_id``'s in-flight request has streamed ``output_tokens`` so far.

        Raises that agent's lower bound to ``start + latency(output_tokens)``,
        which can release a teammate's response that ends earlier.
        """
        state = self._agents[agent_id]
        if state.phase is not _Phase.INFERRING or output_tokens <= state.streamed_output_tokens:
            return
        state.streamed_output_tokens = output_tokens
        self._advance()

    def park(self, agent_id: str) -> None:
        """Record that ``agent_id`` suspended on a wait."""
        state = self._agents[agent_id]
        if state.phase is _Phase.RETIRED:
            return
        state.phase = _Phase.PARKED
        self._advance()

    def wake(self, agent_id: str) -> None:
        """Record that ``agent_id`` resumed now; its next request starts at this instant."""
        state = self._agents[agent_id]
        if state.phase is _Phase.RETIRED:
            return
        state.phase = _Phase.INFERRING
        state.started_at = self._now
        state.streamed_output_tokens = 0
        self._advance()

    async def occupy(self, agent_id: str, duration_s: float) -> None:
        """Keep the executing ``agent_id`` busy inside a tool call for ``duration_s``.

        The agent stops holding the execution slot, so teammates act meanwhile,
        and it is not a lower bound: only the timer that ends the interval moves
        it. When that timer fires the agent takes the slot back and its tool call
        resumes at ``now + duration_s``; its next request starts when the call
        returns. ``stop`` and ``retire`` end the interval early.
        """
        state = self._agents[agent_id]
        if duration_s <= 0 or self._stopped or state.phase is _Phase.RETIRED:
            return
        await self._park_until(state=state, end_at=self._now + duration_s)

    def begin_command(
        self, agent_id: str, elapsed_s: Callable[[], float], recheck_interval_s: float | None
    ) -> None:
        """Run the executing ``agent_id``'s command outside the execution slot.

        The command starts at the current instant. Until ``command_ran``, the
        agent bounds everyone at ``start + elapsed_s()``, which must not exceed
        the duration later passed to ``end_command``. That bound grows with wall
        time and not with events, so with ``recheck_interval_s`` set the clock
        re-evaluates itself at that wall interval while the command runs.
        """
        state = self._agents[agent_id]
        if self._stopped or state.phase is not _Phase.EXECUTING:
            return
        state.phase = _Phase.COMMAND
        state.started_at = self._now
        state.command_elapsed_s = elapsed_s
        state.command_ran_s = None
        if recheck_interval_s is not None:
            self._schedule_recheck(state=state, interval_s=recheck_interval_s)
        self._advance()

    def command_ran(self, agent_id: str, ran_s: float) -> None:
        """Fix the running command's bound at ``start + ran_s`` once its process has ended."""
        state = self._agents[agent_id]
        if state.phase is not _Phase.COMMAND:
            return
        state.command_ran_s = ran_s
        self._advance()

    async def end_command(self, agent_id: str, duration_s: float) -> None:
        """Finish ``agent_id``'s command, which lasted ``duration_s`` from its start.

        The agent waits until virtual time reaches the command's end and takes
        the execution slot back there, as after ``occupy``.
        """
        state = self._agents[agent_id]
        if state.phase is not _Phase.COMMAND:
            return
        state.command_elapsed_s = None
        if self._stopped:
            state.phase = _Phase.EXECUTING
            return
        end_at = max(self._now, state.started_at + duration_s)
        await self._park_until(state=state, end_at=end_at)

    def recheck(self) -> None:
        """Re-evaluate what can be released; a running command's bound has grown since."""
        self._advance()

    def _schedule_recheck(self, state: _AgentState, interval_s: float) -> None:
        """Call ``recheck`` every ``interval_s`` wall seconds while ``state`` runs a command."""
        loop = asyncio.get_running_loop()

        def tick() -> None:
            if state.phase is not _Phase.COMMAND or state.command_ran_s is not None:
                return
            self.recheck()
            loop.call_later(interval_s, tick)

        loop.call_later(interval_s, tick)

    async def _park_until(self, state: _AgentState, end_at: float) -> None:
        """Park ``state`` until virtual ``end_at``, then give it the execution slot back.

        Parallel tool calls from one response each get their own interval. The
        agent takes the execution slot back only when the last of them ends: a
        call that resumed earlier runs on meanwhile, since holding the slot
        would stop the clock from firing the remaining calls' timers.
        """
        gate: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        interval = _Occupied(gate=gate, ends_at=end_at)
        state.phase = _Phase.PARKED
        state.occupied.append(interval)

        def finish() -> None:
            if gate.done() or state.phase is _Phase.RETIRED:
                return
            state.occupied.remove(interval)
            if not state.occupied:
                state.phase = _Phase.EXECUTING
            gate.set_result(None)

        self.schedule_timer(end_at - self._now, finish)
        await gate

    def retire(self, agent_id: str) -> None:
        """Remove ``agent_id`` from scheduling once its runner has returned."""
        state = self._agents.get(agent_id)
        if state is None:
            return
        state.phase = _Phase.RETIRED
        if state.gate is not None and not state.gate.done():
            state.gate.set_result(None)
        for interval in state.occupied:
            if not interval.gate.done():
                interval.gate.set_result(None)
        state.occupied.clear()
        self._advance()

    def enlist(self, agent_id: str) -> None:
        """Schedule ``agent_id`` again once a new runner replaces its retired one.

        The new runner's first request starts at the current instant.
        """
        state = self._agents[agent_id]
        if state.phase is not _Phase.RETIRED:
            return
        state.phase = _Phase.INFERRING
        state.started_at = self._now
        state.streamed_output_tokens = 0
        state.gate = None
        self._advance()

    def stop(self) -> None:
        """Release every pending response at once; the run is over.

        Time moves to the latest released completion, so no agent's next
        request starts before its own previous one ended.
        """
        self._stopped = True
        for state in self._agents.values():
            if state.gate is not None and not state.gate.done():
                self._now = max(self._now, state.ready_at)
                state.phase = _Phase.EXECUTING
                state.gate.set_result(None)
            for interval in state.occupied:
                if not interval.gate.done():
                    self._now = max(self._now, interval.ends_at)
                    state.phase = _Phase.EXECUTING
                    interval.gate.set_result(None)
            state.occupied.clear()

    def schedule_timer(self, delay_seconds: float, callback: Callable[[], None]) -> CancelTimer:
        """Run ``callback`` once virtual time reaches ``now + delay_seconds``."""
        timer_id = next(self._timer_ids)
        heapq.heappush(self._timers, (self._now + max(0.0, delay_seconds), timer_id, callback))

        def cancel() -> None:
            self._cancelled_timers.add(timer_id)

        self._advance()
        return cancel

    def _next_timer(self) -> tuple[float, int, Callable[[], None]] | None:
        """The earliest timer that has not been cancelled."""
        while self._timers and self._timers[0][1] in self._cancelled_timers:
            _, timer_id, _ = heapq.heappop(self._timers)
            self._cancelled_timers.discard(timer_id)
        if not self._timers:
            return None
        return self._timers[0]

    def _advance(self) -> None:
        """Release the next event whose time has certainly come.

        Reentrant calls (a timer's callback waking an agent) only flag another
        pass, so the loop below sees one consistent state per step.
        """
        if self._advancing:
            self._advance_again = True
            return
        self._advancing = True
        try:
            self._advance_again = True
            while self._advance_again:
                self._advance_again = False
                self._step()
        finally:
            self._advancing = False

    def _lower_bound(self, state: _AgentState) -> float:
        """The earliest instant ``state`` could still act at, or infinity if it cannot on its own."""
        if state.phase is _Phase.INFERRING:
            return state.started_at + self._config.latency_s(
                output_tokens=state.streamed_output_tokens, uncached_input_tokens=0
            )
        if state.phase is _Phase.COMMAND:
            ran = state.command_ran_s
            if ran is None:
                assert state.command_elapsed_s is not None
                ran = state.command_elapsed_s()
            return state.started_at + ran
        return math.inf

    def _step(self) -> None:
        """Process events until one agent is released or nothing more is certain."""
        while not self._stopped and not self._deadline_reached:
            states = self._agents.values()
            if any(state.phase is _Phase.EXECUTING for state in states):
                return
            bound = min(
                (self._lower_bound(state=state) for state in states),
                default=math.inf,
            )
            pending = min(
                (
                    (state.ready_at, agent_id)
                    for agent_id, state in self._agents.items()
                    if state.phase is _Phase.PENDING
                ),
                default=None,
            )
            timer = self._next_timer()
            event_at = math.inf
            if pending is not None:
                event_at = pending[0]
            if timer is not None:
                event_at = min(event_at, timer[0])
            horizon = min(event_at, bound)
            deadline = self._round_deadline
            if deadline is not None and math.isfinite(horizon) and horizon > deadline:
                if any(state.phase is _Phase.COMMAND for state in states):
                    # A running command's process or its bookkeeping is still going; the round
                    # ends only once it is parked at its end, as it would be after occupy.
                    return
                # Nothing can happen before the deadline: stop virtual time there.
                self._now = max(self._now, deadline)
                self._deadline_reached = True
                logger.info("Virtual round deadline reached at %.3fs", self._now)
                if self._on_round_deadline is not None:
                    self._on_round_deadline()
                return
            if not math.isfinite(event_at) or event_at > bound:
                return
            self._now = max(self._now, event_at)
            if timer is not None and timer[0] <= event_at:
                heapq.heappop(self._timers)
                timer[2]()
                continue
            assert pending is not None
            released = self._agents[pending[1]]
            released.phase = _Phase.EXECUTING
            assert released.gate is not None
            released.gate.set_result(None)
            return
