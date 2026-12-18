"""Opt-in polling for sandboxes that suppress worker-thread event-loop wakeups.

No IO adapter, runtime or event logger is changed. A timer makes the loop check
completed worker futures even when the kernel fails to wake its selector.
Ordinary CI uses the event loop without this timer.
"""

import asyncio
import os

import pytest_asyncio


@pytest_asyncio.fixture(autouse=True)
async def optional_loop_polling():
    """Keep production paths intact when validating in a restricted kernel."""
    if os.environ.get("GLOSSOGEN_TEST_POLL_LOOP") != "1":
        yield
        return

    loop = asyncio.get_running_loop()

    def tick():
        if not loop.is_closed():
            loop.call_later(0.01, tick)

    # Retain polling through shutdown_default_executor too: its completion also
    # comes from a worker. loop.close() discards the remaining timer automatically.
    loop.call_later(0.01, tick)
    yield
