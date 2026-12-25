"""Limits that keep one client from using up the resources of a prediction server."""

import asyncio
from collections.abc import AsyncIterable, Awaitable, Callable

MAX_BATCH_ROWS = 256
MAX_CONCURRENT_PREDICTIONS = 2
# Tokenizers need far more memory than the text that they read. The first limit is for each value, the second for all.
MAX_VALUE_CHARS = 100_000
MAX_REQUEST_CHARS = 2_000_000
MAX_REQUEST_BYTES = 64 * 1024 * 1024
PREDICTION_TIMEOUT = 30.0
# Bodies up to the first size are always received. The others share what is received at the same time.
SMALL_BODY_BYTES = 1024 * 1024
MAX_INCOMPLETE_BYTES = 4 * MAX_REQUEST_BYTES
BODY_TIMEOUT = 30.0


class RequestTooLarge(ValueError):
    """The request exceeds a serving limit."""


class RequestTooSlow(Exception):
    """The body of a request did not arrive in time."""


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


async def read_body(stream: AsyncIterable[bytes]) -> bytes:
    """Reads the body of a request, and stops when it is too large or takes too long.

    Args:
        stream: The chunks of the body, for example `request.stream()`.

    Returns:
        The body. Raises `RequestTooLarge` if it exceeds the byte limit, and `RequestTooSlow` after the deadline.

    Example:
        >>> body = await read_body(request.stream())
    """
    body = bytearray()
    try:
        async with asyncio.timeout(BODY_TIMEOUT):
            async for chunk in stream:
                body += chunk
                if len(body) > MAX_REQUEST_BYTES:
                    raise RequestTooLarge("Prediction request exceeds the byte limit.")
    except TimeoutError as exc:
        raise RequestTooSlow("The request took too long to arrive.") from exc
    return bytes(body)


class LimitRequestSize:
    """ASGI middleware that limits the size of request bodies, the time to send them, and what arrives at once.

    Requests get status 413, 408 or 503 when they exceed a limit.

    Example:
        >>> app.add_middleware(LimitRequestSize)
    """

    def __init__(self, app: Callable[..., Awaitable[None]]):
        self.app = app
        self._num_incomplete_bytes = 0

    async def __call__(self, scope: dict, receive: Callable[[], Awaitable[dict]], send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        from starlette.exceptions import HTTPException

        num_bytes = 0
        num_reserved_bytes = 0
        is_complete = False
        deadline = asyncio.get_running_loop().time() + BODY_TIMEOUT

        def reserve(new_reservation: int) -> None:
            nonlocal num_reserved_bytes
            self._num_incomplete_bytes += new_reservation - num_reserved_bytes
            num_reserved_bytes = new_reservation

        async def limited_receive() -> dict:
            nonlocal num_bytes, is_complete
            if is_complete:  # what follows the body is the end of the connection, which can take any time
                return await receive()
            try:
                async with asyncio.timeout_at(deadline):
                    message = await receive()
            except TimeoutError as exc:
                raise HTTPException(status_code=408, detail="The request took too long to arrive.") from exc
            num_bytes += len(message.get("body", b""))
            is_complete = not message.get("more_body", False)
            if num_bytes > MAX_REQUEST_BYTES:
                raise HTTPException(status_code=413, detail="Prediction request exceeds the byte limit.")
            if is_complete:
                reserve(0)
            elif num_bytes > SMALL_BODY_BYTES:
                if self._num_incomplete_bytes + num_bytes - num_reserved_bytes > MAX_INCOMPLETE_BYTES:
                    raise HTTPException(status_code=503, detail="Prediction workers are busy.")
                reserve(num_bytes)
            return message

        try:
            await self.app(scope, limited_receive, send)
        finally:
            reserve(0)


async def run_bounded[T](
    slots: asyncio.Semaphore, work: Callable[[], Awaitable[T]], timeout: float, waits: bool = False
) -> T:
    """Runs inference in one of a fixed number of slots, and stops waiting for it after a deadline.

    Args:
        slots: One permit for each inference that may run at the same time.
        work: Starts the inference.
        timeout: Seconds to wait for it.
        waits: Whether to wait for a free slot as well, up to the same number of seconds.

    Returns:
        What the inference returns. Raises `WorkersBusy` if no slot is free, and `TimeoutError` after the deadline.

    Example:
        >>> predictions = await run_bounded(slots, lambda: asyncio.to_thread(predict), timeout=30)
    """
    if slots.locked() and not waits:
        raise WorkersBusy
    try:
        async with asyncio.timeout(timeout):
            await slots.acquire()
    except TimeoutError as exc:
        raise WorkersBusy from exc

    def finished(task: asyncio.Task) -> None:
        slots.release()
        if not task.cancelled():
            task.exception()

    task = asyncio.create_task(work())
    task.add_done_callback(finished)
    # A deadline ends the HTTP wait, but native inference can still be running.
    return await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
