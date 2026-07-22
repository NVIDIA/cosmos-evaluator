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

"""
Async HTTP client for the Database REST API service (orchestration subset).

Provides access to the orchestration tables (clients, arbitrator executions, checker executions) over HTTP via the
Database REST API.

All public methods are ``async def`` and must be awaited. Synchronous CLI entry points wrap their main loops in
``asyncio.run(...)``; FastAPI / async services call the methods directly from inside their event loops, which keeps the
loop unblocked while a database round-trip is in flight.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime
import logging
from typing import Any, Self, TypeVar

import httpx

logger = logging.getLogger(__name__)

# Connect timeout covers TCP connect + TLS handshake.
_DEFAULT_CONNECT_TIMEOUT = 30.0
_DEFAULT_READ_TIMEOUT = 30.0
_DEFAULT_MAX_RETRIES = 3
_DEFAULT_BACKOFF_BASE = 1.0
_DEFAULT_BACKOFF_FACTOR = 2.0

# Keep idle TLS connections in the pool well beyond the default 5 s so bursty traffic (e.g. arbitrator dispatching
# several writes per request) reuses one TLS session instead of re-handshaking each time.
_DEFAULT_KEEPALIVE_EXPIRY = 120.0
_DEFAULT_MAX_KEEPALIVE_CONNECTIONS = 10
_DEFAULT_MAX_CONNECTIONS = 20

# Connection-level errors that warrant a retry (server never received the request).
_RETRYABLE_CONNECT_EXCEPTIONS = (httpx.ConnectError, httpx.ConnectTimeout)

# HTTP status codes from upstream proxies / cold-starting pods where the request never reached a stable application
# handler. Safe to retry for idempotent methods (GET).
_RETRYABLE_HTTP_STATUSES = frozenset({502, 503, 504, 530})

_T = TypeVar("_T")


class ApiClient:
    """Async HTTP client for the orchestration subset of the Database REST API.

    Base interface for the arbitrator and checker containers. Provides the HTTP plumbing (connection pooling, retries,
    payload unwrapping) plus the orchestration-table operations (clients, arbitrator_executions, checker_executions).

    Connection-level failures (SSL handshake timeouts, DNS resolution errors) are retried with exponential backoff on
    every call. Transient upstream 5xx responses (502/503/504/530) are additionally retried for idempotent requests
    (GET); 4xx and non-transient 5xx propagate immediately. Write requests (POST/PUT/DELETE) never retry on HTTP status
    so a server-side effect can't be replayed.

    The underlying ``httpx.AsyncClient`` uses HTTP/2 with a long keep-alive expiry so that idle TLS connections survive
    between bursts of requests.

    Synchronous callers (CLIs that don't otherwise need an event loop) should wrap their entry points in
    ``asyncio.run(main())`` and ``await`` the methods normally; this is dramatically simpler than the previous sync
    client because the per-call overhead is identical and the lifecycle moves into a single ``async with`` block.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        backoff_base: float = _DEFAULT_BACKOFF_BASE,
        backoff_factor: float = _DEFAULT_BACKOFF_FACTOR,
    ) -> None:
        if not isinstance(max_retries, int) or max_retries < 1:
            raise ValueError(f"max_retries must be an int >= 1, got {max_retries!r}")
        if timeout is None:
            timeout = httpx.Timeout(_DEFAULT_READ_TIMEOUT, connect=_DEFAULT_CONNECT_TIMEOUT)
        limits = httpx.Limits(
            max_connections=_DEFAULT_MAX_CONNECTIONS,
            max_keepalive_connections=_DEFAULT_MAX_KEEPALIVE_CONNECTIONS,
            keepalive_expiry=_DEFAULT_KEEPALIVE_EXPIRY,
        )
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"X-API-Key": api_key},
            timeout=timeout,
            limits=limits,
            http2=True,
        )
        self._max_retries = max_retries
        self._backoff_base = backoff_base
        self._backoff_factor = backoff_factor

    async def aclose(self) -> None:
        """Close the underlying HTTP connection pool."""
        await self._client.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    async def _request_with_retry(self, fn: Callable[[], Awaitable[_T]], *, idempotent: bool = False) -> _T:
        """Execute *fn* (an awaitable factory) with retries on transient failures.

        Connection-level failures (SSL handshake timeout, DNS errors, TCP refused) are retried for every call. Transient
        upstream HTTP responses (502/503/504/530) are retried only when ``idempotent`` is True — POST/PUT/DELETE pass
        False to avoid replaying writes. All other HTTP errors (4xx, non-transient 5xx) propagate immediately.
        """
        last_exc: BaseException | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                return await fn()
            except _RETRYABLE_CONNECT_EXCEPTIONS as exc:
                last_exc = exc
                if attempt == self._max_retries:
                    break
                delay = self._backoff_base * (self._backoff_factor ** (attempt - 1))
                logger.warning(
                    "Connection failed (attempt %d/%d): %s — retrying in %.1fs",
                    attempt,
                    self._max_retries,
                    exc,
                    delay,
                )
                await asyncio.sleep(delay)
            except httpx.HTTPStatusError as exc:
                if not idempotent or exc.response.status_code not in _RETRYABLE_HTTP_STATUSES:
                    raise
                last_exc = exc
                if attempt == self._max_retries:
                    break
                delay = self._backoff_base * (self._backoff_factor ** (attempt - 1))
                logger.warning(
                    "HTTP %d from upstream (attempt %d/%d) — retrying in %.1fs",
                    exc.response.status_code,
                    attempt,
                    self._max_retries,
                    delay,
                )
                await asyncio.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def _unwrap(self, response: httpx.Response) -> Any:
        response.raise_for_status()
        return response.json().get("data")

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        """Issue a GET request and return the unwrapped ``data`` payload."""

        async def _do() -> Any:
            return self._unwrap(await self._client.get(path, params=params))

        return await self._request_with_retry(_do, idempotent=True)

    async def _post(self, path: str, json_body: dict[str, Any]) -> Any:
        """Issue a POST request and return the unwrapped ``data`` payload."""

        async def _do() -> Any:
            return self._unwrap(await self._client.post(path, json=json_body))

        return await self._request_with_retry(_do)

    async def _put(self, path: str, json_body: dict[str, Any]) -> Any:
        """Issue a PUT request and return the unwrapped ``data`` payload."""

        async def _do() -> Any:
            return self._unwrap(await self._client.put(path, json=json_body))

        return await self._request_with_retry(_do)

    async def _delete(self, path: str) -> Any:
        """Issue a DELETE request and return the unwrapped ``data`` payload."""

        async def _do() -> Any:
            return self._unwrap(await self._client.delete(path))

        return await self._request_with_retry(_do)

    # ------------------------------------------------------------------
    # arbitrator tables: reads
    # ------------------------------------------------------------------

    async def get_execution(self, request_id: int) -> dict[str, Any] | None:
        """Get a single arbitrator_executions row by request_id (None on 404)."""
        try:
            return await self._get(f"/arbitrator-executions/{request_id}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    async def get_checker_executions_for_request(self, request_id: int) -> list[dict[str, Any]]:
        """List checker_executions rows for an arbitrator request_id.

        Returns rows ordered by start_time. Used by the arbitrator's snapshot endpoint to assemble the per-checker
        progress array.
        """
        return await self._get(f"/arbitrator-executions/{request_id}/checker-executions") or []

    async def get_checker_executions_by_video(
        self,
        video_uuid: str,
        checker_name: str | None = None,
        camera_name: str | None = None,
        status: str = "success",
    ) -> list[dict[str, Any]]:
        """Get checker execution results for a video UUID.

        ``camera_name`` filters to a specific full RDS camera stream id; pass ``"null"`` to match rows where
        camera_name is NULL (multi-view).
        """
        params: dict[str, Any] = {"status": status}
        if checker_name:
            params["checker_name"] = checker_name
        if camera_name is not None:
            params["camera_name"] = camera_name
        return await self._get(f"/checker-executions/by-video/{video_uuid}", params=params) or []

    # ------------------------------------------------------------------
    # arbitrator tables: writes
    # ------------------------------------------------------------------

    async def record_client(
        self, ip_address: str, name: str | None = None, description: str | None = None
    ) -> dict[str, Any] | None:
        """Upsert a client record by IP address."""
        payload: dict[str, Any] = {"ip_address": ip_address}
        if name is not None:
            payload["name"] = name
        if description is not None:
            payload["description"] = description
        return await self._post("/clients", payload)

    async def create_execution(
        self,
        client_id: int,
        request_json: dict[str, Any],
        version: str,
        commit_sha: str,
        metadata: dict[str, Any] | None = None,
    ) -> int | None:
        """Create an arbitrator execution record. Returns the request_id."""
        payload: dict[str, Any] = {
            "client_id": client_id,
            "request_json": request_json,
            "version": version,
            "commit_sha": commit_sha,
        }
        if metadata is not None:
            payload["metadata"] = metadata
        data = await self._post("/arbitrator-executions", payload)
        return data.get("request_id") if data else None

    async def update_execution(
        self,
        request_id: int,
        status: str,
        response_json: dict[str, Any] | None = None,
        duration_ms: int | None = None,
    ) -> bool:
        """Update an arbitrator execution's status, response, and duration."""
        payload: dict[str, Any] = {"status": status}
        if response_json is not None:
            payload["response_json"] = response_json
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        await self._put(f"/arbitrator-executions/{request_id}", payload)
        return True

    async def create_checker_execution(
        self,
        request_id: int,
        checker_name: str,
        request_json: dict[str, Any],
        version: str = "",
        commit_sha: str = "",
        camera_name: str | None = None,
    ) -> int | None:
        """Create a checker execution record. Returns the execution_id.

        ``camera_name`` is the full RDS camera stream id (e.g. ``camera_front_wide_120fov``) for per-camera fan-out
        checkers, or ``None`` for non-parameterized checkers like multi-view.
        """
        payload: dict[str, Any] = {
            "request_id": request_id,
            "checker_name": checker_name,
            "request_json": request_json,
            "version": version,
            "commit_sha": commit_sha,
        }
        if camera_name is not None:
            payload["camera_name"] = camera_name
        data = await self._post("/checker-executions", payload)
        return data.get("execution_id") if data else None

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
        """Update a checker execution.

        All fields are optional so a single call can refine just one column without clobbering the others. The
        streaming dispatcher's ``record.accepted()`` lifecycle method uses this to overwrite ``start_time`` to the
        actual acceptance moment without disturbing the row's status.

        Datetimes are serialized as ISO-8601 strings so the JSON payload is encoder-friendly; the database endpoint
        converts them back via Pydantic.
        """
        payload: dict[str, Any] = {}
        if status is not None:
            payload["status"] = status
        if response_json is not None:
            payload["response_json"] = response_json
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        if error_message is not None:
            payload["error_message"] = error_message
        if output_metadata is not None:
            payload["output_metadata"] = output_metadata
        if start_time is not None:
            payload["start_time"] = start_time.isoformat()
        await self._put(f"/checker-executions/{execution_id}", payload)
        return True
