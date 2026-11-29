"""Waiting on the editor's event loop, shared by the UI tests."""

import asyncio


async def until(condition, timeout=60.0):
    """Wait on the running loop until ``condition()`` holds."""
    loop = asyncio.get_running_loop()
    end = loop.time() + timeout
    while not condition():
        if loop.time() > end:
            raise AssertionError("timed out")
        await asyncio.sleep(0.01)
