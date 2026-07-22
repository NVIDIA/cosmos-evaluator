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

import asyncio
from collections.abc import AsyncIterator
import sys

import pytest

from services.framework.concurrency import CapacityError, ConcurrencyLimiter


@pytest.mark.asyncio
async def test_try_acquire_succeeds_up_to_limit() -> None:
    limiter = ConcurrencyLimiter(3)
    assert await limiter.try_acquire() is True
    assert await limiter.try_acquire() is True
    assert await limiter.try_acquire() is True
    assert limiter.active == 3


@pytest.mark.asyncio
async def test_try_acquire_fails_when_at_limit() -> None:
    limiter = ConcurrencyLimiter(2)
    await limiter.try_acquire()
    await limiter.try_acquire()
    assert await limiter.try_acquire() is False
    assert limiter.active == 2


@pytest.mark.asyncio
async def test_release_frees_a_slot() -> None:
    limiter = ConcurrencyLimiter(1)
    await limiter.try_acquire()
    assert await limiter.try_acquire() is False
    await limiter.release()
    assert await limiter.try_acquire() is True


@pytest.mark.asyncio
async def test_release_when_active_is_zero_is_a_noop() -> None:
    limiter = ConcurrencyLimiter(2)
    await limiter.release()  # should not raise
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_context_manager_acquires_and_releases() -> None:
    limiter = ConcurrencyLimiter(1)
    async with limiter.slot():
        assert limiter.active == 1
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_raises_capacity_error_when_full() -> None:
    limiter = ConcurrencyLimiter(1)
    await limiter.try_acquire()
    with pytest.raises(CapacityError) as exc_info:
        async with limiter.slot():
            pass
    assert exc_info.value.limit == 1
    assert exc_info.value.active == 1


@pytest.mark.asyncio
async def test_slot_releases_on_exception() -> None:
    limiter = ConcurrencyLimiter(2)
    with pytest.raises(RuntimeError):
        async with limiter.slot():
            raise RuntimeError("boom")
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_active_counter_is_accurate_under_concurrency() -> None:
    limiter = ConcurrencyLimiter(5)
    peak_active: list[int] = []

    async def worker() -> None:
        async with limiter.slot():
            peak_active.append(limiter.active)
            await asyncio.sleep(0)

    await asyncio.gather(*[worker() for _ in range(5)])
    assert limiter.active == 0
    assert max(peak_active) <= 5


@pytest.mark.asyncio
async def test_limit_property() -> None:
    limiter = ConcurrencyLimiter(7)
    assert limiter.limit == 7


@pytest.mark.asyncio
async def test_capacity_error_message() -> None:
    err = CapacityError(limit=3, active=3)
    assert "3/3" in str(err)


# ---------------------------------------------------------------------------
# slot_for_stream — streaming-safe slot lifetime
# ---------------------------------------------------------------------------
#
# These tests cover the contract relied upon by every ``/process/stream`` handler: the slot must be acquired BEFORE the
# wrapper generator is returned to the caller (so capacity-exhausted requests can synchronously return 503 without ever
# starting the response body), AND the slot must be held for the entire iteration of the wrapper (so a second concurrent
# /process/stream cannot race past the limit while the first stream is still being drained).
#
# Without ``slot_for_stream``, the natural pattern of ``async with limiter.slot(): return StreamingResponse(gen())``
# releases the slot as soon as ``return`` exits the context manager — i.e. before FastAPI iterates the response body —
# which silently disables the concurrency limit for streaming endpoints. ``slot_for_stream`` fixes that.


async def _three_event_stream() -> AsyncIterator[str]:
    """A short async generator that yields three NDJSON-style strings."""
    yield "a"
    yield "b"
    yield "c"


@pytest.mark.asyncio
async def test_slot_for_stream_acquires_synchronously_before_yielding() -> None:
    """The slot must be held by the time ``slot_for_stream`` returns, not on first iter."""
    limiter = ConcurrencyLimiter(2)
    wrapped = await limiter.slot_for_stream(_three_event_stream())
    assert limiter.active == 1, "slot must be held immediately after slot_for_stream returns"
    items = [item async for item in wrapped]
    assert items == ["a", "b", "c"]
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_for_stream_holds_slot_across_iteration() -> None:
    """A second slot_for_stream must 503 while the first wrapper is mid-iteration."""
    limiter = ConcurrencyLimiter(1)
    started = asyncio.Event()
    proceed = asyncio.Event()

    async def inner() -> AsyncIterator[str]:
        started.set()
        await proceed.wait()
        yield "done"

    wrapped = await limiter.slot_for_stream(inner())
    assert limiter.active == 1

    consumer: asyncio.Task[str] = asyncio.create_task(wrapped.__anext__())
    await started.wait()
    # First wrapper is mid-iteration; limiter is full — second acquire must fail.
    with pytest.raises(CapacityError):
        await limiter.slot_for_stream(_three_event_stream())
    assert limiter.active == 1

    proceed.set()
    assert await consumer == "done"
    # Drain remaining items so the wrapper's finally block runs.
    with pytest.raises(StopAsyncIteration):
        await wrapped.__anext__()
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_for_stream_releases_after_normal_exhaustion() -> None:
    """After the wrapper is fully drained, the slot is released."""
    limiter = ConcurrencyLimiter(1)
    wrapped = await limiter.slot_for_stream(_three_event_stream())
    async for _ in wrapped:
        pass
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_for_stream_releases_when_inner_raises() -> None:
    """If the inner generator raises mid-stream, the slot is still released."""
    limiter = ConcurrencyLimiter(1)

    async def boom_after_one() -> AsyncIterator[str]:
        yield "a"
        raise RuntimeError("inner failure")

    wrapped = await limiter.slot_for_stream(boom_after_one())
    assert limiter.active == 1
    with pytest.raises(RuntimeError, match="inner failure"):
        async for _ in wrapped:
            pass
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_for_stream_releases_on_aclose() -> None:
    """Closing the wrapper early (e.g. client disconnect) releases the slot."""
    limiter = ConcurrencyLimiter(1)

    async def long_running() -> AsyncIterator[str]:
        yield "first"
        # Without aclose, this generator would yield forever.
        while True:
            await asyncio.sleep(0)
            yield "more"

    wrapped = await limiter.slot_for_stream(long_running())
    first = await wrapped.__anext__()
    assert first == "first"
    assert limiter.active == 1

    await wrapped.aclose()
    assert limiter.active == 0


@pytest.mark.asyncio
async def test_slot_for_stream_raises_capacity_error_when_full() -> None:
    """When the limiter is full, slot_for_stream raises CapacityError synchronously."""
    limiter = ConcurrencyLimiter(1)
    await limiter.try_acquire()

    async def never_iterated() -> AsyncIterator[str]:
        yield "should-not-run"

    with pytest.raises(CapacityError) as exc_info:
        await limiter.slot_for_stream(never_iterated())
    assert exc_info.value.limit == 1
    assert exc_info.value.active == 1
    # The active count is unchanged — the caller's pre-existing slot is not affected.
    assert limiter.active == 1


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
