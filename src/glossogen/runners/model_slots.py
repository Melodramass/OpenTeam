"""Wall-clock admission of agents to a shared self-hosted model server.

With per-agent virtual time every agent can have a request on the server at once, and the server's
KV cache then has to hold every agent's context. When it cannot, an LRU prefix cache visited by the
agents in turn misses on nearly every request (measured with 40 agents on two 4-GPU servers: the prefix hit
rate fell from 98% to under 1% once the pool filled, and generation from ~3.3k to ~0.3k tokens/s).

``ModelSlots`` lets at most ``slots`` agents send chat requests at a time. An agent keeps its slot
for ``quantum_s`` wall seconds, so its prefix stays cached across its consecutive requests; once its
quantum is over and someone is waiting, the slot goes to the next agent in line and the agent queues
again. Waiting costs wall time only: a per-agent virtual clock charges each request its own tokens,
whenever it is sent. ``ModelSlotTransport`` applies the slots to an httpx client, reading the
calling agent from ``calling_agent_id``.
"""

import asyncio
import collections
import logging
from collections.abc import AsyncIterator, Callable

import httpx

from glossogen.runtime.scenario_mcp_tool import calling_agent_id

logger = logging.getLogger(__name__)

CHAT_PATH_SUFFIX = "/chat/completions"


class ModelSlots:
    """At most ``slots`` agents hold a slot; a holder keeps it ``quantum_s`` while others wait."""

    def __init__(self, slots: int, quantum_s: float, now: Callable[[], float]) -> None:
        if slots < 1 or quantum_s <= 0:
            raise ValueError("model slots need slots >= 1 and quantum_s > 0")
        self._slots = slots
        self._quantum_s = quantum_s
        self._now = now
        self._holders: dict[str, float] = {}
        self._in_flight: set[str] = set()
        self._waiters: collections.deque[tuple[str, asyncio.Future[None]]] = collections.deque()
        self._tick_armed = False
        self._behind: Callable[[str], float] | None = None

    def serve_furthest_behind(self, own_time: Callable[[str], float]) -> None:
        """Hand a free slot to the waiter with the lowest ``own_time`` instead of the first in line.

        With per-agent virtual time, agents holding slots move ahead while the others wait; this
        keeps the team's timelines close together.
        """
        self._behind = own_time

    def holders(self) -> list[str]:
        """Agents holding a slot, in the order they were granted."""
        return list(self._holders)

    def waiting(self) -> list[str]:
        """Agents waiting for a slot, first in line first."""
        return [agent_id for agent_id, future in self._waiters if not future.done()]

    def begin_request(self, agent_id: str) -> None:
        """The agent's request is on the server: its slot cannot be reclaimed until it ends."""
        self._in_flight.add(agent_id)

    def end_request(self, agent_id: str) -> None:
        """The agent's request has ended; an expired slot can be reclaimed from now on."""
        self._in_flight.discard(agent_id)
        self.reclaim()

    async def acquire(self, agent_id: str) -> None:
        """Return once ``agent_id`` holds a slot."""
        # An agent sends one request at a time, so its previous one has ended.
        self._in_flight.discard(agent_id)
        self.reclaim()
        granted_at = self._holders.get(agent_id)
        if granted_at is not None:
            if self._now() - granted_at < self._quantum_s or not self.waiting():
                return
            del self._holders[agent_id]
            self._grant()
        if len(self._holders) < self._slots and not self.waiting():
            self._holders[agent_id] = self._now()
            return
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        self._waiters.append((agent_id, future))
        self._arm_tick()
        await future

    def reclaim(self) -> None:
        """While agents wait, take back slots whose quantum is over and whose holder has no request
        on the server, and hand them out in order."""
        if not self.waiting():
            return
        now = self._now()
        for agent_id, granted_at in list(self._holders.items()):
            if now - granted_at >= self._quantum_s and agent_id not in self._in_flight:
                del self._holders[agent_id]
        self._grant()

    def _grant(self) -> None:
        """Give free slots to the agents first in line."""
        while self._waiters and len(self._holders) < self._slots:
            entry = self._waiters[0]
            pending = [waiter for waiter in self._waiters if not waiter[1].done()]
            if self._behind is not None and pending:
                entry = min(pending, key=self._waiter_time)
            self._waiters.remove(entry)
            agent_id, future = entry
            if future.done():
                continue
            self._holders[agent_id] = self._now()
            future.set_result(None)

    def _waiter_time(self, waiter: tuple[str, asyncio.Future[None]]) -> float:
        """A waiting agent's own virtual time, for serving the one furthest behind."""
        assert self._behind is not None
        return self._behind(waiter[0])

    def _arm_tick(self) -> None:
        """Re-check expired holders while agents wait: a holder in a long command sends nothing."""
        if self._tick_armed:
            return
        self._tick_armed = True
        asyncio.get_running_loop().call_later(self._quantum_s / 4, self._tick)

    def _tick(self) -> None:
        self._tick_armed = False
        self.reclaim()
        if self.waiting():
            self._arm_tick()


class _EndOnClose(httpx.AsyncByteStream):
    """A response body that tells the slots the request has ended once it is read or closed."""

    def __init__(self, inner: httpx.AsyncByteStream, slots: ModelSlots, agent_id: str) -> None:
        self._inner = inner
        self._slots = slots
        self._agent_id = agent_id
        self._ended = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        async for chunk in self._inner:
            yield chunk
        self._end()

    async def aclose(self) -> None:
        await self._inner.aclose()
        self._end()

    def _end(self) -> None:
        if not self._ended:
            self._ended = True
            self._slots.end_request(agent_id=self._agent_id)


class ModelSlotTransport(httpx.AsyncBaseTransport):
    """Wraps a transport; a chat request waits until its calling agent holds a model slot, and
    keeps the slot until its response has been read."""

    def __init__(self, inner: httpx.AsyncBaseTransport, slots: ModelSlots) -> None:
        self._inner = inner
        self._slots = slots

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        agent_id = calling_agent_id.get()
        if agent_id is None or not request.url.path.endswith(CHAT_PATH_SUFFIX):
            return await self._inner.handle_async_request(request)
        await self._slots.acquire(agent_id=agent_id)
        self._slots.begin_request(agent_id=agent_id)
        try:
            response = await self._inner.handle_async_request(request)
        except BaseException:
            self._slots.end_request(agent_id=agent_id)
            raise
        assert isinstance(response.stream, httpx.AsyncByteStream)
        return httpx.Response(
            status_code=response.status_code,
            headers=response.headers,
            stream=_EndOnClose(inner=response.stream, slots=self._slots, agent_id=agent_id),
            request=request,
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()
