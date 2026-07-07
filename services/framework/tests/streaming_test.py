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
import json
import sys

import pytest

from services.framework.streaming import (
    accepted_event,
    completed_event,
    error_event,
    ndjson_event,
    progress_event,
    progress_pump,
)


def _parse(line: str) -> dict:
    """Parse an NDJSON event line."""
    assert line.endswith("\n"), "Event line must end with newline"
    return json.loads(line)


def test_ndjson_event_produces_valid_json_line() -> None:
    line = ndjson_event("ping", foo="bar")
    obj = _parse(line)
    assert obj == {"event": "ping", "foo": "bar"}


def test_ndjson_event_ends_with_newline() -> None:
    assert ndjson_event("x").endswith("\n")


def test_accepted_event() -> None:
    obj = _parse(accepted_event())
    assert obj == {"event": "accepted"}


def test_completed_event_with_dict_data() -> None:
    obj = _parse(completed_event({"score": 0.95}))
    assert obj["event"] == "completed"
    assert obj["data"] == {"score": 0.95}


def test_completed_event_with_none_data() -> None:
    obj = _parse(completed_event(None))
    assert obj["event"] == "completed"
    assert obj["data"] is None


def test_error_event_without_details() -> None:
    obj = _parse(error_event("CUDA out of memory"))
    assert obj == {"event": "error", "error": "CUDA out of memory"}


def test_error_event_with_details() -> None:
    obj = _parse(error_event("failed", details="traceback here"))
    assert obj["event"] == "error"
    assert obj["error"] == "failed"
    assert obj["details"] == "traceback here"


def test_error_event_omits_details_when_none() -> None:
    obj = _parse(error_event("oops", details=None))
    assert "details" not in obj


def test_progress_event_without_percent() -> None:
    obj = _parse(progress_event("Loading model..."))
    assert obj == {"event": "progress", "message": "Loading model..."}


def test_progress_event_with_percent() -> None:
    obj = _parse(progress_event("halfway", percent=50))
    assert obj["event"] == "progress"
    assert obj["percent"] == 50


def test_progress_event_omits_percent_when_none() -> None:
    obj = _parse(progress_event("starting"))
    assert "percent" not in obj


# ---------------------------------------------------------------------------
# progress_pump
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_progress_pump_yields_at_interval_while_work_runs() -> None:
    """Pump should yield a progress event roughly once per ``interval`` until ``work`` completes."""

    async def slow_work() -> int:
        await asyncio.sleep(0.2)
        return 7

    work = asyncio.create_task(slow_work())
    events: list[str] = []
    async for ev in progress_pump(work, interval=0.05):
        events.append(ev)
    result = await work

    assert result == 7
    assert len(events) >= 2, f"expected >=2 progress events, got {len(events)}"
    for ev in events:
        obj = _parse(ev)
        assert obj == {"event": "progress", "message": "processing"}


@pytest.mark.asyncio
async def test_progress_pump_exits_immediately_when_work_already_done() -> None:
    """If ``work`` is already complete the pump must exit cleanly without yielding."""

    async def quick() -> int:
        return 1

    work = asyncio.create_task(quick())
    await asyncio.sleep(0)  # let the task complete
    assert work.done()

    events: list[str] = []
    async for ev in progress_pump(work, interval=0.01):
        events.append(ev)

    assert events == []


@pytest.mark.asyncio
async def test_progress_pump_cancels_work_when_caller_cancels() -> None:
    """Closing the consumer (e.g. client disconnect) must cancel the underlying ``work`` task."""

    async def long_running() -> None:
        await asyncio.sleep(60)

    work = asyncio.create_task(long_running())

    async def driver() -> None:
        # Start consuming the pump but cancel the outer driver after the first event.
        async for _ev in progress_pump(work, interval=0.01):
            return  # leaving the body closes the async generator

    await asyncio.wait_for(driver(), timeout=2.0)
    # The pump's ``finally`` cancels work on generator close. Yield once so the cancel propagates.
    try:
        await asyncio.wait_for(work, timeout=1.0)
    except asyncio.CancelledError:
        pass

    assert work.cancelled() or work.done()


@pytest.mark.asyncio
async def test_progress_pump_propagates_work_exception_via_caller() -> None:
    """The pump itself does not swallow exceptions raised by the pipeline; ``await work`` surfaces them."""

    async def failing_work() -> None:
        await asyncio.sleep(0.05)
        raise ValueError("pipeline boom")

    work = asyncio.create_task(failing_work())
    async for _ev in progress_pump(work, interval=0.01):
        pass

    with pytest.raises(ValueError, match="pipeline boom"):
        await work


@pytest.mark.asyncio
async def test_progress_pump_uses_custom_message() -> None:
    """The ``message`` argument is reflected verbatim in each emitted event."""

    async def slow_work() -> int:
        await asyncio.sleep(0.05)
        return 0

    work = asyncio.create_task(slow_work())
    events: list[str] = []
    async for ev in progress_pump(work, interval=0.01, message="downloading"):
        events.append(ev)
    await work

    assert any(_parse(ev)["message"] == "downloading" for ev in events)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
