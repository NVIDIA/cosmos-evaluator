# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Concurrency slot management for FastAPI service endpoints."""

import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from typing import TypeVar

T = TypeVar("T")


class CapacityError(Exception):
    """Raised when a service is at capacity."""

    def __init__(self, limit: int, active: int) -> None:
        self.limit = limit
        self.active = active
        super().__init__(f"At capacity ({active}/{limit} slots in use)")


class ConcurrencyLimiter:
    """Manages a fixed pool of processing slots for a service endpoint."""

    def __init__(self, limit: int) -> None:
        """Initialize with the maximum number of concurrent requests."""
        self._limit = limit
        self._active = 0
        self._lock = asyncio.Lock()

    async def try_acquire(self) -> bool:
        """Try to acquire a slot without waiting. Returns True if acquired."""
        async with self._lock:
            if self._active >= self._limit:
                return False
            self._active += 1
            return True

    async def release(self) -> None:
        """Release a previously acquired slot."""
        async with self._lock:
            self._active = max(0, self._active - 1)

    @asynccontextmanager
    async def slot(self) -> AsyncGenerator[None]:
        """Context manager that acquires a slot and releases it on exit.

        Raises:
            CapacityError: If no slots are available.

        Note:
            Do **not** use this around an ``async def event_stream()`` generator and a
            ``return StreamingResponse(event_stream())``. The ``return`` statement exits the ``async with`` block (and
            releases the slot) **before** FastAPI iterates the response body, so the slot is held only for the few
            microseconds it takesto construct the response object — effectively zero serialization. Use
            :meth:`slot_for_stream` for streaming endpoints; it acquires the slot eagerly and releases it only when the
            wrapper generator is exhausted or closed.
        """
        if not await self.try_acquire():
            raise CapacityError(self._limit, self._active)
        try:
            yield
        finally:
            await self.release()

    async def slot_for_stream(self, gen: AsyncIterator[T]) -> AsyncGenerator[T]:
        """Acquire a slot eagerly and wrap ``gen`` so the slot is held across iteration.

        The intended use is from a FastAPI ``/process/stream`` handler::

            try:
                stream_gen = await _limiter.slot_for_stream(event_stream())
            except CapacityError:
                return JSONResponse({...}, status_code=503)
            return StreamingResponse(stream_gen, media_type="application/x-ndjson")

        Acquisition happens synchronously inside this coroutine, so a ``CapacityError`` is raised before the response
        body starts — the 503 path returns without ever yielding the stream. Release happens in the wrapper generator's
        ``finally`` block, which runs when the wrapper is exhausted, raises, or is closed (e.g. on client disconnect via
        ``StreamingResponse``'s ``aclose``). This is the streaming-safe counterpart to :meth:`slot`; using :meth:`slot`
        around ``return StreamingResponse(...)`` would release the slot before the response body runs.

        Raises:
            CapacityError: If no slots are available. The inner ``gen`` is left unstarted (its ``finally`` blocks do not
            run) and is garbage-collected by the caller.
        """
        if not await self.try_acquire():
            raise CapacityError(self._limit, self._active)

        async def _wrapped() -> AsyncGenerator[T]:
            try:
                async for item in gen:
                    yield item
            finally:
                await self.release()

        return _wrapped()

    @property
    def active(self) -> int:
        """Number of currently active requests."""
        return self._active

    @property
    def limit(self) -> int:
        """Maximum concurrent requests."""
        return self._limit
