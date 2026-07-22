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

"""Shared test helpers for the arbitrator's streaming dispatcher.

The :class:`StreamCM` async-context-manager stub mirrors ``httpx.AsyncClient.stream(...)`` for tests that exercise
``send_checker_request_streaming`` (whether unit-style against the dispatcher itself or end-to-end through the wave
loop). Centralized here so unit and end-to-end suites stay in sync on response shape and behavior.
"""

from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock, MagicMock


class StreamCM:
    """Async-context-manager stub for ``client.stream(...)``.

    Mirrors httpx's behavior: ``__aenter__`` returns a response whose ``aiter_lines`` yields the configured lines,
    and ``aread`` returns the configured body. ``status_code`` is set on the response object so the dispatcher's
    early-return branches (503/non-200) work without entering the iterator.

    Args:
        status_code: HTTP status code surfaced on the stubbed response.
        lines: NDJSON event lines yielded by ``aiter_lines`` (one per call). Ignored when ``line_iter_factory`` is
            provided.
        body: Body bytes returned by ``aread`` (used by the dispatcher's 503/non-200 branches).
        line_iter_factory: Optional caller-supplied async-iterator factory (zero-arg callable returning an
            ``AsyncIterator[str]``). Used to simulate truncation, mid-stream exceptions, or read timeouts.
    """

    def __init__(
        self,
        status_code: int = 200,
        lines: list[str] | None = None,
        body: bytes = b"",
        line_iter_factory: Callable[[], AsyncIterator[str]] | None = None,
    ) -> None:
        self.response = MagicMock()
        self.response.status_code = status_code
        self._lines = lines or []
        self._body = body
        self.response.aread = AsyncMock(return_value=body)

        if line_iter_factory is not None:
            self.response.aiter_lines = line_iter_factory
        else:

            async def _aiter() -> AsyncIterator[str]:
                for line in self._lines:
                    yield line

            self.response.aiter_lines = _aiter

    async def __aenter__(self) -> MagicMock:
        return self.response

    async def __aexit__(self, *_: object) -> None:
        return None
