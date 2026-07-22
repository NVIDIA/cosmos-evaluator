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

"""NDJSON event helpers for /process/stream endpoints.

Each function returns a newline-terminated JSON string representing a single event in the arbitrator streaming protocol:

  accepted  -- checker has reserved a concurrency slot and will process the job
  completed -- processing finished successfully; carries the result payload
  error     -- processing failed after acceptance
  progress  -- optional mid-processing status update

The :func:`progress_pump` async generator drives a checker's processing pipeline and yields ``progress_event`` lines at
a fixed interval so the arbitrator's HTTP read timer stays warm during long jobs.
"""

import asyncio
from collections.abc import AsyncIterator
import json
from typing import Any, TypeVar

T = TypeVar("T")


def ndjson_event(event: str, **fields: Any) -> str:
    """Format a single NDJSON event line."""
    return json.dumps({"event": event, **fields}) + "\n"


def accepted_event() -> str:
    """The 'accepted' event: checker has reserved capacity and will process the job."""
    return ndjson_event("accepted")


def completed_event(data: Any) -> str:
    """The 'completed' event: processing finished successfully."""
    return ndjson_event("completed", data=data)


def error_event(error: str, details: str | None = None) -> str:
    """The 'error' event: processing failed after acceptance."""
    fields: dict[str, Any] = {"error": error}
    if details:
        fields["details"] = details
    return ndjson_event("error", **fields)


def progress_event(message: str, percent: int | None = None) -> str:
    """Optional progress event during processing."""
    fields: dict[str, Any] = {"message": message}
    if percent is not None:
        fields["percent"] = percent
    return ndjson_event("progress", **fields)


async def progress_pump(
    work: "asyncio.Task[T]",
    *,
    interval: float = 30.0,
    message: str = "processing",
) -> AsyncIterator[str]:
    """Yield ``progress_event`` lines every ``interval`` seconds while ``work`` runs.

    Designed to be driven from inside a ``/process/stream`` event_stream() generator::

        yield accepted_event()
        work = asyncio.create_task(_run_pipeline(...))
        async for ev in progress_pump(work):
            yield ev
        result = await work          # propagates pipeline exceptions
        yield completed_event(result)

    On caller cancellation (e.g. client disconnect closing the StreamingResponse generator), ``work`` is cancelled too
    so the checker does not keep computing. Exits cleanly when ``work`` finishes — the caller is responsible for
    ``await work`` afterwards to surface any exception raised by the pipeline.
    """
    try:
        while not work.done():
            done, _ = await asyncio.wait({work}, timeout=interval)
            if not done:
                yield progress_event(message)
    except BaseException:
        work.cancel()
        raise
