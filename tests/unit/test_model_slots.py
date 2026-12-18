"""Model slots: at most N agents send requests at once, each keeping its slot for a quantum."""

import asyncio

import httpx
import pytest

from glossogen.runners.model_slots import ModelSlots, ModelSlotTransport
from glossogen.runtime.scenario_mcp_tool import calling_agent_id


class FakeTime:
    """A clock the test moves by hand."""

    def __init__(self) -> None:
        self.t = 0.0

    def now(self) -> float:
        return self.t


async def settle() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


async def test_free_slots_are_taken_at_once_and_a_holder_keeps_its_slot():
    time = FakeTime()
    slots = ModelSlots(slots=2, quantum_s=60.0, now=time.now)
    await slots.acquire(agent_id="a")
    await slots.acquire(agent_id="b")
    await slots.acquire(agent_id="a")
    assert slots.holders() == ["a", "b"]
    c = asyncio.create_task(slots.acquire(agent_id="c"))
    await settle()
    assert not c.done() and slots.waiting() == ["c"]
    time.t = 30.0
    await slots.acquire(agent_id="a")  # inside its quantum: keeps the slot although c waits
    assert slots.holders() == ["a", "b"] and not c.done()


async def test_a_holder_past_its_quantum_yields_to_the_first_in_line_and_queues_again():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    await slots.acquire(agent_id="a")
    b = asyncio.create_task(slots.acquire(agent_id="b"))
    await settle()
    time.t = 61.0
    a_again = asyncio.create_task(slots.acquire(agent_id="a"))
    await settle()
    assert b.done() and not a_again.done()
    assert slots.holders() == ["b"] and slots.waiting() == ["a"]


async def test_a_holder_past_its_quantum_keeps_its_slot_when_nobody_waits():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    await slots.acquire(agent_id="a")
    time.t = 500.0
    await slots.acquire(agent_id="a")
    assert slots.holders() == ["a"]


async def test_expired_holders_that_send_nothing_are_reclaimed_for_waiters():
    time = FakeTime()
    slots = ModelSlots(slots=2, quantum_s=60.0, now=time.now)
    await slots.acquire(agent_id="a")
    await slots.acquire(agent_id="b")
    c = asyncio.create_task(slots.acquire(agent_id="c"))
    await settle()
    time.t = 61.0  # a and b are parked or in long commands and send nothing
    slots.reclaim()
    await settle()
    assert c.done() and slots.holders() == ["c"]


async def test_a_cancelled_waiter_is_skipped():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    await slots.acquire(agent_id="a")
    b = asyncio.create_task(slots.acquire(agent_id="b"))
    c = asyncio.create_task(slots.acquire(agent_id="c"))
    await settle()
    b.cancel()
    await settle()
    time.t = 61.0
    slots.reclaim()
    await settle()
    assert c.done() and slots.holders() == ["c"]


def test_invalid_settings_are_refused():
    with pytest.raises(ValueError):
        ModelSlots(slots=0, quantum_s=60.0, now=FakeTime().now)
    with pytest.raises(ValueError):
        ModelSlots(slots=1, quantum_s=0.0, now=FakeTime().now)


class RecordingTransport(httpx.AsyncBaseTransport):
    """Answers every request with 200 and remembers the paths it saw."""

    def __init__(self) -> None:
        self.paths: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(request.url.path)
        return httpx.Response(status_code=200, json={})


async def test_the_transport_gates_chat_requests_of_the_calling_agent_only():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    inner = RecordingTransport()
    client = httpx.AsyncClient(transport=ModelSlotTransport(inner=inner, slots=slots))
    await slots.acquire(agent_id="other")

    async def as_agent(agent_id: str | None, path: str) -> None:
        calling_agent_id.set(agent_id)
        await client.post(f"http://server/v1{path}", json={})

    models = asyncio.create_task(as_agent(agent_id="a", path="/models"))
    anonymous = asyncio.create_task(as_agent(agent_id=None, path="/chat/completions"))
    chat = asyncio.create_task(as_agent(agent_id="a", path="/chat/completions"))
    await settle()
    assert models.done() and anonymous.done() and not chat.done()
    time.t = 61.0
    slots.reclaim()
    await chat
    assert inner.paths == ["/v1/models", "/v1/chat/completions", "/v1/chat/completions"]
    await client.aclose()


async def test_a_free_slot_goes_to_the_waiter_furthest_behind_in_its_own_time():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    own = {"a": 0.0, "b": 900.0, "c": 300.0}
    slots.serve_furthest_behind(own_time=lambda agent_id: own[agent_id])
    await slots.acquire(agent_id="a")
    b = asyncio.create_task(slots.acquire(agent_id="b"))
    c = asyncio.create_task(slots.acquire(agent_id="c"))
    await settle()
    time.t = 61.0
    slots.reclaim()
    await settle()
    assert c.done() and not b.done(), "c is further behind than b, which queued first"
    assert slots.holders() == ["c"]


async def test_a_holder_with_a_request_on_the_server_keeps_its_slot_past_its_quantum():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    await slots.acquire(agent_id="a")
    slots.begin_request(agent_id="a")
    b = asyncio.create_task(slots.acquire(agent_id="b"))
    await settle()
    time.t = 61.0
    slots.reclaim()
    await settle()
    assert not b.done(), "a's long reply is still being generated"
    slots.end_request(agent_id="a")
    await settle()
    assert b.done() and slots.holders() == ["b"]


async def test_the_transport_ends_the_request_once_the_response_is_read():
    time = FakeTime()
    slots = ModelSlots(slots=1, quantum_s=60.0, now=time.now)
    client = httpx.AsyncClient(
        transport=ModelSlotTransport(inner=RecordingTransport(), slots=slots)
    )
    calling_agent_id.set("a")
    response = await client.post("http://server/v1/chat/completions", json={})
    assert response.status_code == 200
    b = asyncio.create_task(slots.acquire(agent_id="b"))
    await settle()
    time.t = 61.0
    slots.reclaim()
    await settle()
    assert b.done(), "a's response was read, so its expired slot goes to b"
    await client.aclose()
