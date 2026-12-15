"""Admission control for inference work that cannot be interrupted safely."""

import asyncio
from collections.abc import Awaitable, Callable


class WorkersBusy(Exception):
    """All inference slots are occupied."""


async def run_bounded[T](slots: asyncio.Semaphore, work: Callable[[], Awaitable[T]], timeout: float) -> T:
    if slots.locked():
        raise WorkersBusy
    await slots.acquire()

    def finished(task: asyncio.Task) -> None:
        slots.release()
        if not task.cancelled():
            task.exception()

    task = asyncio.create_task(work())
    task.add_done_callback(finished)
    # A deadline ends the HTTP wait, but native inference can still be running.
    return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
