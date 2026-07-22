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

"""Checker execution record for tracking individual checker executions via the Database REST API."""

from dataclasses import dataclass, field
from datetime import UTC, datetime
import logging
from typing import Any

from database.api_client import ApiClient

logger = logging.getLogger(__name__)


@dataclass
class CheckerExecutionRecord:
    """Tracks execution of a single checker via the Database REST API.

    Lifecycle (matches ``checker_executions.status``):

    - ``save()`` — INSERT with default ``status='queued'``.
    - ``queued()`` — flip back to ``queued`` after a 503 rebound (no other
      column changes).
    - ``dispatched()`` — flip to ``dispatched`` immediately before the
      arbitrator sends the HTTP request to the checker.
    - ``accepted()`` — flip to ``in_progress`` and refine ``start_time`` to
      the moment the checker confirmed it would process the job (streaming
      ``accepted`` event).
    - ``complete()`` / ``fail()`` / ``timeout()`` / ``skipped()`` — terminal
      states.

    For per-camera fan-out checkers (single-view, egomotion, vlm),
    ``checker_name`` stores the base name (e.g. ``av.objects_single_view``)
    and ``camera_name`` holds the full RDS camera stream id (e.g.
    ``camera_front_wide_120fov``). Non-parameterized checkers
    (e.g. ``av.objects_multi_view``) leave ``camera_name`` as ``None``.
    """

    api_client: ApiClient
    request_id: int
    checker_name: str
    request_json: dict[str, Any]
    version: str = ""
    commit_sha: str = ""
    camera_name: str | None = None
    execution_id: int | None = field(default=None, init=False)

    async def save(self) -> bool:
        """Create checker execution record with 'queued' status.

        Returns True if successful.
        """
        try:
            self.execution_id = await self.api_client.create_checker_execution(
                request_id=self.request_id,
                checker_name=self.checker_name,
                request_json=self.request_json,
                version=self.version,
                commit_sha=self.commit_sha,
                camera_name=self.camera_name,
            )
            if self.execution_id:
                logger.debug("Created checker execution record: %s (id: %s)", self.checker_name, self.execution_id)
                return True
            return False
        except Exception:
            logger.exception("Failed to create checker execution record")
            return False

    async def queued(self) -> None:
        """Flip status back to 'queued' (used after a 503 rebound)."""
        await self._update_status_only("queued")

    async def dispatched(self) -> None:
        """Flip status to 'dispatched' immediately before the HTTP call."""
        await self._update_status_only("dispatched")

    async def accepted(self, *, timestamp: datetime | None = None) -> None:
        """Flip status to ``in_progress`` and refine ``start_time``.

        Called from the streaming dispatcher's ``accepted``-event callback.
        For streaming checkers the row's ``start_time`` is overwritten from
        its row-insertion placeholder (effectively the wave-loop dispatch
        moment) to the acceptance moment. Sync checkers (``av.vlm``) call
        this from the wave-loop's 200-branch and inherit the same status
        transition.

        Idempotent on retry: a successful re-acceptance after a 503 rebound
        overwrites ``start_time`` to the latest acceptance moment, which
        matches how ``end_time`` and ``duration_ms`` are recomputed each
        attempt.
        """
        if not self.execution_id:
            logger.warning(
                "Cannot record acceptance: execution_id is None (request_id: %s, checker: %s)",
                self.request_id,
                self.checker_name,
            )
            return
        try:
            await self.api_client.update_checker_execution(
                execution_id=self.execution_id,
                status="in_progress",
                start_time=timestamp or datetime.now(UTC),
            )
            logger.debug(
                "Refined checker execution %s start_time to acceptance moment (status=in_progress)",
                self.execution_id,
            )
        except Exception:
            logger.exception("Failed to record acceptance for checker execution %s", self.execution_id)

    async def complete(
        self,
        response_json: dict[str, Any],
        duration_ms: int,
        output_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update status to 'success' with response."""
        await self._update_final("success", response_json, duration_ms, output_metadata=output_metadata)

    async def fail(
        self,
        response_json: dict[str, Any],
        duration_ms: int,
        error_message: str | None = None,
    ) -> None:
        """Update status to 'fail' with error response."""
        await self._update_final("fail", response_json, duration_ms, error_message=error_message)

    async def timeout(self, error_message: str) -> None:
        """Update status to 'timeout'."""
        await self._update_final("timeout", {}, 0, error_message=error_message)

    async def skipped(self, error_message: str | None = None) -> None:
        """Update status to 'skipped' (a dependency hit a non-success terminal state)."""
        await self._update_final("skipped", {}, 0, error_message=error_message)

    async def _update_status_only(self, status: str) -> None:
        """Update only the status field (no end_time / response_json / etc. clobbering)."""
        if not self.execution_id:
            logger.warning(
                "Cannot update checker execution status to '%s': execution_id is None (request_id: %s, checker: %s)",
                status,
                self.request_id,
                self.checker_name,
            )
            return
        try:
            await self.api_client.update_checker_execution(execution_id=self.execution_id, status=status)
            logger.debug("Updated checker execution %s to status: %s (status-only)", self.execution_id, status)
        except Exception:
            logger.exception("Failed to update checker execution record %s", self.execution_id)

    async def _update_final(
        self,
        status: str,
        response_json: dict[str, Any],
        duration_ms: int,
        error_message: str | None = None,
        output_metadata: dict[str, Any] | None = None,
    ) -> None:
        """Update status with final response data."""
        if not self.execution_id:
            logger.warning(
                "Cannot update checker execution to final status '%s': execution_id is None "
                "(request_id: %s, checker: %s)",
                status,
                self.request_id,
                self.checker_name,
            )
            return
        try:
            await self.api_client.update_checker_execution(
                execution_id=self.execution_id,
                status=status,
                response_json=response_json,
                duration_ms=duration_ms,
                error_message=error_message,
                output_metadata=output_metadata,
            )
            logger.info(
                "Updated checker execution %s to final status: %s (request_id: %s, checker: %s)",
                self.execution_id,
                status,
                self.request_id,
                self.checker_name,
            )
        except Exception:
            logger.exception("Failed to update checker execution record %s", self.execution_id)
