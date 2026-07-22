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

"""Client-agnostic database service: async read/write access to the arbitrator tables.

This is the base data-access layer shared by every deployment of the Database REST API. It owns the asyncpg connection
pool and the arbitrator queries — ``arbitrator_executions``, ``checker_executions``, and ``clients``. No HTTP concepts
live here; it is pure data access driven by a Settings instance.
"""

from datetime import datetime
import json
import logging
from typing import Any
from urllib.parse import quote_plus

import asyncpg

from services.database.settings import Settings

logger = logging.getLogger(__name__)


class PoolUnavailableError(RuntimeError):
    """Raised when a write needs the asyncpg pool but it is not configured/available.

    Lets the transport layer tell infrastructure unavailability (HTTP 503) apart from a well-formed
    request that simply matched no row (HTTP 404).
    """


def _build_postgres_url(db_config: dict[str, Any]) -> str:
    """Assemble a ``postgresql://`` DSN from a db_config mapping, URL-escaping the credentials."""
    return (
        f"postgresql://{quote_plus(db_config['user'])}:{quote_plus(db_config['password'])}"
        f"@{db_config['host']}:{db_config['port']}/{db_config['database']}"
    )


def _command_tag_rowcount(tag: str) -> int:
    """Return the affected-row count from an asyncpg command tag such as ``"UPDATE 1"`` (0 if unparseable)."""
    try:
        return int(tag.rsplit(" ", 1)[-1])
    except (AttributeError, IndexError, ValueError):
        return 0


class DatabaseService:
    """Async data-access layer for the arbitrator database tables.

    Holds the asyncpg pool and exposes raw-SQL queries for ``arbitrator_executions``, ``checker_executions``, and
    ``clients``.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._pool: asyncpg.Pool | None = None
        self._db_url: str | None = None

    async def init(self) -> None:
        """Initialize the asyncpg connection pool from ``settings.db_config`` (no-op when unconfigured)."""
        db_config = self._settings.db_config
        if not db_config:
            logger.warning("No database configured, service will operate without DB")
            return

        self._db_url = _build_postgres_url(db_config)
        self._pool = await asyncpg.create_pool(
            self._db_url,
            min_size=1,
            max_size=10,
            command_timeout=60,
            timeout=db_config.get("connect_timeout", 10),
        )
        logger.info("asyncpg connection pool initialized")

    async def close(self) -> None:
        """Close the asyncpg connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None
            logger.info("asyncpg pool closed")

    # =========================================================================
    # Arbitrator tables — reads (asyncpg)
    # =========================================================================

    async def get_execution(self, request_id: int) -> dict[str, Any] | None:
        """Get a single arbitrator execution by request_id."""
        if not self._pool:
            logger.debug("asyncpg pool not available, skipping get_execution")
            return None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM arbitrator_executions WHERE request_id = $1",
                request_id,
            )

        if not row:
            return None

        result = dict(row)
        if result.get("timestamp"):
            result["timestamp"] = result["timestamp"].isoformat()
        return result

    async def get_checker_executions_for_request(self, request_id: int) -> list[dict[str, Any]]:
        """Get all checker_executions rows for a given arbitrator request_id.

        Returns rows ordered by ``start_time`` so the caller can render
        per-checker progress in dispatch order. Used by the arbitrator's
        ``GET /executions/{request_id}`` snapshot endpoint to assemble the
        full execution-state response.
        """
        if not self._pool:
            logger.debug("asyncpg pool not available, skipping get_checker_executions_for_request")
            return []

        query = """
            SELECT execution_id, request_id, checker_name, camera_name, status,
                   start_time, end_time, duration_ms, error_message, version, commit_sha,
                   output_metadata, response_json
            FROM checker_executions
            WHERE request_id = $1
            ORDER BY start_time ASC, execution_id ASC
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, request_id)

        results = []
        for row in rows:
            r = dict(row)
            for ts_field in ("start_time", "end_time"):
                if r.get(ts_field):
                    r[ts_field] = r[ts_field].isoformat()
            results.append(r)
        return results

    # =========================================================================
    # Arbitrator tables — writes (asyncpg)
    # =========================================================================

    async def create_execution(
        self,
        client_id: int,
        request_json: dict[str, Any],
        version: str,
        commit_sha: str,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        """Insert a new arbitrator execution with 'queued' status. Returns request_id."""
        if not self._pool:
            logger.debug("asyncpg pool not available, skipping create_execution")
            return None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO arbitrator_executions
                    (client_id, timestamp, status, request_json, response_json, duration_ms, metadata,
                     version, commit_sha)
                VALUES ($1, NOW(), 'queued', $2::json, '{}'::json, 0, $3::jsonb, $4, $5)
                RETURNING request_id
                """,
                client_id,
                json.dumps(request_json),
                json.dumps(metadata) if metadata is not None else None,
                version,
                commit_sha,
            )
        return row["request_id"] if row else None

    async def update_execution(
        self,
        request_id: int,
        status: str,
        response_json: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> bool:
        """Update an arbitrator execution's status, response, and duration.

        Returns ``True`` when a row was updated, ``False`` when no ``arbitrator_executions`` row matched
        ``request_id`` (so the transport layer can answer 404). Raises ``PoolUnavailableError`` when the
        asyncpg pool is unavailable (transport answers 503).
        """
        if not self._pool:
            raise PoolUnavailableError("asyncpg pool not available for update_execution")

        async with self._pool.acquire() as conn:
            if response_json is not None:
                result = await conn.execute(
                    """
                    UPDATE arbitrator_executions
                    SET status = $1, response_json = $2::json, duration_ms = $3
                    WHERE request_id = $4
                    """,
                    status,
                    json.dumps(response_json),
                    duration_ms or 0,
                    request_id,
                )
            elif duration_ms is not None:
                result = await conn.execute(
                    "UPDATE arbitrator_executions SET status = $1, duration_ms = $2 WHERE request_id = $3",
                    status,
                    duration_ms,
                    request_id,
                )
            else:
                result = await conn.execute(
                    "UPDATE arbitrator_executions SET status = $1 WHERE request_id = $2",
                    status,
                    request_id,
                )
        return _command_tag_rowcount(result) > 0

    async def create_checker_execution(
        self,
        request_id: int,
        checker_name: str,
        request_json: dict[str, Any],
        version: str = "",
        commit_sha: str = "",
        camera_name: str | None = None,
    ) -> int | None:
        """Insert a new checker execution with 'queued' status. Returns execution_id.

        ``camera_name`` is the full RDS camera stream id (e.g.
        ``camera_front_wide_120fov``) for per-camera fan-out checkers
        (single-view, egomotion, vlm). It is ``None`` for non-parameterized
        checkers such as ``av.objects_multi_view``.
        """
        if not self._pool:
            logger.debug("asyncpg pool not available, skipping create_checker_execution")
            return None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO checker_executions
                    (request_id, checker_name, camera_name, start_time, end_time, duration_ms,
                     status, request_json, response_json, version, commit_sha)
                VALUES ($1, $2, $3, NOW(), NOW(), 0, 'queued', $4::json, '{}'::json, $5, $6)
                RETURNING execution_id
                """,
                request_id,
                checker_name,
                camera_name,
                json.dumps(request_json),
                version,
                commit_sha,
            )
        return row["execution_id"] if row else None

    async def update_checker_execution(
        self,
        execution_id: int,
        status: str | None = None,
        response_json: dict[str, Any] | None = None,
        duration_ms: int | None = None,
        error_message: str | None = None,
        output_metadata: dict[str, Any] | None = None,
        start_time: datetime | None = None,
    ) -> bool:
        """Update one or more columns on a checker_executions row.

        Two distinct shapes:

        - **Terminal update** — ``status`` together with at least one of
          ``response_json`` / ``duration_ms`` / ``error_message`` /
          ``output_metadata``. This is the wave-loop's
          ``record.complete()`` / ``fail()`` / ``timeout()`` / ``skipped()``
          path: writes the final-state payload columns and stamps
          ``end_time = NOW()`` so the row's wall-clock close time reflects
          when the result landed.
        - **Partial update** — any subset of columns without the
          terminal-payload combo. Used by ``record.queued()`` /
          ``record.dispatched()`` (status-only flips between
          ``queued`` / ``dispatched``) and ``record.accepted()`` (status +
          ``start_time`` together) so that *no* terminal columns
          (``end_time`` / ``response_json`` / ``duration_ms``) are
          clobbered. The dynamic ``SET`` list touches only the columns the
          caller actually supplied.

        Returns ``True`` when a row was updated, ``False`` when no ``checker_executions`` row matched
        ``execution_id`` (so the transport layer can answer 404). Raises ``PoolUnavailableError`` when the
        asyncpg pool is unavailable (transport answers 503). The no-op case (no columns supplied) returns
        ``True`` without issuing a query.
        """
        if not self._pool:
            raise PoolUnavailableError("asyncpg pool not available for update_checker_execution")

        is_terminal_update = status is not None and (
            response_json is not None
            or duration_ms is not None
            or error_message is not None
            or output_metadata is not None
        )

        # Terminal/final update path. Sets end_time = NOW() and writes the response payload.
        if is_terminal_update:
            async with self._pool.acquire() as conn:
                # ``start_time`` is supported alongside a terminal update for defensive
                # callers; today no caller exercises this.
                if start_time is not None:
                    result = await conn.execute(
                        """
                        UPDATE checker_executions
                        SET status = $1, start_time = $2, end_time = NOW(), duration_ms = $3,
                            response_json = $4::json, error_message = $5, output_metadata = $6::jsonb
                        WHERE execution_id = $7
                        """,
                        status,
                        start_time,
                        duration_ms or 0,
                        json.dumps(response_json) if response_json is not None else "{}",
                        error_message,
                        json.dumps(output_metadata) if output_metadata is not None else None,
                        execution_id,
                    )
                else:
                    result = await conn.execute(
                        """
                        UPDATE checker_executions
                        SET status = $1, end_time = NOW(), duration_ms = $2,
                            response_json = $3::json, error_message = $4, output_metadata = $5::jsonb
                        WHERE execution_id = $6
                        """,
                        status,
                        duration_ms or 0,
                        json.dumps(response_json) if response_json is not None else "{}",
                        error_message,
                        json.dumps(output_metadata) if output_metadata is not None else None,
                        execution_id,
                    )
            return _command_tag_rowcount(result) > 0

        # Partial update path: only refine columns that were actually provided. Used by
        # ``record.queued()`` / ``record.dispatched()`` (status-only) and
        # ``record.accepted()`` (status + start_time) — both of which must NOT clobber
        # ``end_time`` / ``response_json`` / ``duration_ms``.
        set_clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            params.append(status)
            set_clauses.append(f"status = ${len(params)}")
        if start_time is not None:
            params.append(start_time)
            set_clauses.append(f"start_time = ${len(params)}")
        if duration_ms is not None:
            params.append(duration_ms)
            set_clauses.append(f"duration_ms = ${len(params)}")
        if response_json is not None:
            params.append(json.dumps(response_json))
            set_clauses.append(f"response_json = ${len(params)}::json")
        if error_message is not None:
            params.append(error_message)
            set_clauses.append(f"error_message = ${len(params)}")
        if output_metadata is not None:
            params.append(json.dumps(output_metadata))
            set_clauses.append(f"output_metadata = ${len(params)}::jsonb")

        if not set_clauses:
            logger.debug("update_checker_execution called with no fields for execution_id=%s; no-op", execution_id)
            return True

        params.append(execution_id)
        query = f"UPDATE checker_executions SET {', '.join(set_clauses)} WHERE execution_id = ${len(params)}"
        async with self._pool.acquire() as conn:
            result = await conn.execute(query, *params)
        return _command_tag_rowcount(result) > 0

    async def record_client(
        self, ip_address: str, name: str | None = None, description: str | None = None
    ) -> dict[str, Any] | None:
        """Upsert a client record by IP address."""
        if not self._pool:
            logger.debug("asyncpg pool not available, skipping record_client")
            return None

        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO clients (ip_address, name, description)
                VALUES ($1::inet, $2, $3)
                ON CONFLICT (ip_address) DO UPDATE SET
                    name = COALESCE(EXCLUDED.name, clients.name),
                    description = COALESCE(EXCLUDED.description, clients.description)
                RETURNING client_id, ip_address, name, description
                """,
                ip_address,
                name,
                description,
            )

        return dict(row) if row else None
