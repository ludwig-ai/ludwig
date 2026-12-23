"""Limits that keep one client from using up the resources of a prediction server."""

import asyncio
import json
from collections.abc import AsyncIterable, Awaitable, Callable
from typing import Any

MAX_BATCH_ROWS = 256
MAX_CONCURRENT_PREDICTIONS = 2
MAX_REQUEST_BYTES = 64 * 1024 * 1024
PREDICTION_TIMEOUT = 30.0


class RequestTooLarge(ValueError):
    """The request exceeds a serving limit."""


class WorkersBusy(Exception):
    """All inference slots are occupied."""


def check_batch_rows(num_rows: int, max_rows: int | None = None) -> None:
    """Raises `RequestTooLarge` if a batch has too many rows.

    Args:
        num_rows: Number of rows to predict.
        max_rows: Number of rows that are allowed, by default `MAX_BATCH_ROWS`.

    Example:
        >>> check_batch_rows(2)
    """
    if max_rows is None:
        max_rows = MAX_BATCH_ROWS
    if num_rows > max_rows:
        raise RequestTooLarge(f"Prediction batch exceeds {max_rows} rows.")


async def read_json(stream: AsyncIterable[bytes]) -> Any:
    """Parses the JSON body of a request, and stops reading it when it is too large.

    Args:
        stream: The chunks of the body, for example `request.stream()`.

    Returns:
        The parsed JSON value. Raises `RequestTooLarge` or, if it is not valid JSON, another `ValueError`.

    Example:
        >>> payload = await read_json(request.stream())
    """
    body = bytearray()
    async for chunk in stream:
        body += chunk
        if len(body) > MAX_REQUEST_BYTES:
            raise RequestTooLarge("Prediction request exceeds the byte limit.")
    return json.loads(body)


class LimitRequestSize:
    """ASGI middleware that answers requests with a body over the byte limit with status 413.

    Example:
        >>> app.add_middleware(LimitRequestSize)
    """

    def __init__(self, app: Callable[..., Awaitable[None]]):
        self.app = app

    async def __call__(self, scope: dict, receive: Callable[[], Awaitable[dict]], send: Callable) -> None:
        num_bytes = 0

        async def limited_receive() -> dict:
            nonlocal num_bytes
            message = await receive()
            num_bytes += len(message.get("body", b""))
            if num_bytes > MAX_REQUEST_BYTES:
                from starlette.exceptions import HTTPException

                raise HTTPException(status_code=413, detail="Prediction request exceeds the byte limit.")
            return message

        await self.app(scope, limited_receive, send)


async def run_bounded[T](slots: asyncio.Semaphore, work: Callable[[], Awaitable[T]], timeout: float) -> T:
    """Runs inference in one of a fixed number of slots, and stops waiting for it after a deadline.

    Args:
        slots: One permit for each inference that may run at the same time.
        work: Starts the inference.
        timeout: Seconds to wait for it.

    Returns:
        What the inference returns. Raises `WorkersBusy` if no slot is free, and `TimeoutError` after the deadline.

    Example:
        >>> predictions = await run_bounded(slots, lambda: asyncio.to_thread(predict), timeout=30)
    """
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
