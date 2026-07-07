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
Client-agnostic Arbitrator REST API.

This API orchestrates the execution of one or more checks and returns the final aggregated result to the client. The
client-agnostic base supports a single checker — ``av.objects_single_view`` — and records orchestration rows through
the cosmos_eval :class:`~database.api_client.ApiClient`. Client overlays extend :class:`ArbitratorApp` (overriding the
``init_api_client`` / ``request_model`` / ``build_checker_request`` / ``resolve_dispatch`` / report / finalize seams)
to add more checkers and client-specific behavior without forking this module.

The scheduling engine (the per-replica :class:`~services.arbitrator.waiting_room_queue.WaitingRoom`) is fully generic:
it is wired with this app's ``build_checker_request`` / ``resolve_dispatch`` / ``_store_checker_result`` /
``resolve_endpoint`` / ``streaming_dispatcher`` callables, so overriding those instance methods is sufficient to change
checker behavior.

NOTE: This module intentionally does NOT use ``from __future__ import annotations``. The route handlers in
:meth:`ArbitratorApp.create_app` use the instance's ``request_model`` (a class bound to a local variable) as a real
function annotation so FastAPI parses each request body against the concrete model; string annotations would break that.
"""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import time
from typing import Any, Literal
import uuid

from fastapi import FastAPI, Path, Request, status
from fastapi.responses import JSONResponse, PlainTextResponse
import httpx
from pydantic import BaseModel, Field

from database.api_client import ApiClient
from services import utils
from services.arbitrator.checker_queue import CheckerJob, CheckerQueue, JobState
from services.arbitrator.records.checker_execution_record import CheckerExecutionRecord
from services.arbitrator.records.execution_record import ExecutionRecord
from services.arbitrator.settings import Settings, get_settings
from services.arbitrator.waiting_room_queue import LIVE_JOB_STATES, ActiveRequest, WaitingRoom, WaitingRoomMetrics
from services.attribute_verification.models import AttributeVerificationCloudRequest
from services.framework.auth import install_api_key_auth
from services.framework.response_formatters.json_response_formatter import JsonResponseFormatter
from services.framework.url.expiry import inspect_signed_url
from services.hallucination.models import HallucinationCloudRequest
from services.objects.single_view.models import ObjectsCloudRequest
from utils.environment import Environment

logger = logging.getLogger(__name__)

CheckerName = str

# Base name of the per-camera single-view check.
_SINGLE_VIEW_CHECKER = "av.objects_single_view"
# Base name of the per-camera hallucination check (consumes a per-camera original/reference video).
_HALLUCINATION_CHECKER = "metropolis.hallucination"
# Base name of the per-camera attribute-verification check (consumes only the per-camera augmented video).
_ATTRIBUTE_VERIFICATION_CHECKER = "metropolis.attribute_verification"

# httpx read timeout for streaming dispatch. Set to 3x the checker-side keepalive interval (30 s) so that a healthy
# checker — which emits a `progress` event every 30 s during long processing — keeps the connection warm and the
# arbitrator detects a truly hung checker after ~90 s instead of waiting out the full ``CHECKER_TIMEOUT`` (600 s).
STREAMING_READ_TIMEOUT = 90.0

# Number of times the streaming dispatcher re-dispatches a request when the connection is severed *mid-stream* by a
# connection-level fault (httpx ``RemoteProtocolError`` / ``NetworkError``) rather than by the checker itself. The
# observed trigger is a platform/gateway connection recycle that resets all in-flight upstream streams on a periodic
# cycle: connections living long enough to span a recycle are dropped even though the checker is healthy and the
# request was never a real failure. Re-dispatch is idempotent (a fresh ``/process/stream`` POST that re-runs the
# check), and ``on_accepted`` is fired at most once across attempts so the scheduler's accept bookkeeping is not
# double-applied. Timeouts (``httpx.TimeoutException``) are intentionally *not* retried here — a read timeout means a
# genuinely hung checker, which the wave-loop handles via ``record.timeout()``.
STREAMING_MAX_CONNECTION_RETRIES = 2

# Key used by the single-view objects service to identify the dynamic results JSON in its
# ``results_json_(presigned_)urls`` maps. Must stay in sync with the keys produced in
# ``services/objects/single_view/rest_api_common.py``.
_SINGLE_VIEW_DYNAMIC_KEY = "objects.dynamic"

# Prometheus exposition format v0.0.4 -- the version most Prometheus scrapers expect when negotiating ``text/plain``.
# The version token in the content type lets scrapers detect the textual format (rather than the protobuf format)
# without parsing the body.
_PROMETHEUS_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"

# Parent execution statuses that mean "the run is over and clients should stop polling". Mirrors the values written
# by ExecutionRecord.complete() / .fail() and the underlying arbitrator_executions.status column.
_TERMINAL_STATUSES = frozenset({"success", "fail"})

_TAG_DISCOVERY = "Discovery"
_TAG_SUBMISSION = "Submission"
_TAG_OBSERVATION = "Observation"
_TAG_HEALTH = "Health"

_APP_DESCRIPTION = """
The Arbitrator orchestrates per-checker REST services and aggregates their results.

## Request lifecycle

The recommended pattern is **submit + poll**:

1. ``POST /process/async`` — submit a request. Returns ``202 Accepted`` with
   ``{"request_id": <int>}`` immediately and runs the work in the background.
2. ``GET /executions/{request_id}`` — poll for progress. The snapshot includes
   parent + per-checker status; clients should stop polling once
   ``execution.is_terminal`` is ``true``.

## Response envelope

Every endpoint wraps its payload in the standard envelope produced by
``services/framework`` :

```json
{ "success": true, "data": <endpoint-specific>, "timestamp": "..." }
```

Errors use the same shape with ``"success": false`` and an ``error`` object
(``type``, ``message``, etc.).

## Metrics

``GET /metrics`` is the one exception to the envelope contract. It returns
**Prometheus text exposition format** (``text/plain; version=0.0.4``) so it can be scraped directly by a Prometheus
server. Gauges are computed from this replica's in-memory waiting-room state -- each replica reports only its own
admitted requests; cross-replica aggregation is the scraper's responsibility.
""".strip()


@dataclass
class Client:
    """Client information corresponding to the clients table schema."""

    client_id: int | None = None  # Auto-generated by database
    ip_address: str = ""  # Required: IPv4 or IPv6 address
    name: str | None = None  # Optional name/nickname
    description: str | None = None  # Optional description


@dataclass
class CheckerHealth:
    """Health status of a checker."""

    name: CheckerName
    is_healthy: bool
    version: str = ""
    commit_sha: str = ""


@dataclass
class CheckerResponse:
    """Normalized view of a checker's response, consumed by the waiting-room scheduler.

    Both the sync ``send_checker_request`` and ``send_checker_request_streaming`` produce this shape so the
    scheduler's response handling is dispatcher-agnostic. The sync path populates ``response_json`` from
    ``httpx.Response.json()`` on 200 (the checker's full ``{"data": ..., "metadata": ...}`` envelope) and
    ``error_text`` from ``response.text`` on failure; the streaming path synthesizes the equivalent envelope from
    NDJSON events while consuming the chunked response body.
    """

    status_code: int
    response_json: dict[str, Any] | None = None
    error_text: str = ""


class CheckerInputs(BaseModel):
    """Inputs for a checker.

    The ``augmented_video_urls`` dict drives camera fan-out. Keys are full RDS camera stream ids (e.g.
    ``camera_front_wide_120fov``); values are the per-camera augmented video URLs. Every per-view checker is fanned out
    into one parameterized job per entry.

    ``world_model_video_urls`` parallels ``augmented_video_urls``: a per-camera dict of rendered world-model (control)
    video URLs, consumed only by the single-view (CWIP) static check. There is no shared fallback, so when single-view
    is requested a camera without an entry has its single-view job skipped (the rest of the request still runs).

    ``original_video_urls`` likewise parallels ``augmented_video_urls``: a per-camera dict of original/reference video
    URLs, consumed only by the ``metropolis.hallucination`` check (its motion baseline). There is no shared fallback,
    so when hallucination is requested a camera without an entry has its hallucination job skipped (the rest of the
    request still runs).
    """

    augmented_video_urls: dict[str, str] = Field(
        ...,
        min_length=1,
        description=(
            "Mapping of full RDS camera stream id -> augmented video URL. Keys drive per-view fan-out. "
            "Example: {'camera_front_wide_120fov': 's3://.../front_wide.mp4', "
            "'camera_cross_right_120fov': 's3://.../cross_right.mp4'}"
        ),
    )
    rds_hq_url: str | None = Field(
        default=None,
        description=(
            "URL or path to the RDS-HQ dataset zip (shared across cameras). Required only when the "
            "``av.objects_single_view`` checker is requested; Metropolis checks (hallucination, "
            "attribute_verification) do not consume it, so it may be omitted for Metropolis-only requests."
        ),
    )
    world_model_video_urls: dict[str, str] | None = Field(
        default=None,
        description=(
            "Mapping of full RDS camera stream id -> per-camera rendered world-model (control) video URL. "
            "Parallels ``augmented_video_urls``: the authoritative per-camera source for the single-view static "
            "(CWIP) check. Optional overall; there is no shared fallback (a top-down BEV would collapse static scores "
            "to ~0), so when single-view is requested a camera without an entry has its single-view job skipped (the "
            "rest of the request still runs). "
            "Example: {'camera_front_wide_120fov': 's3://.../camera_front_wide_120fov_..._0.mp4'}"
        ),
    )
    original_video_urls: dict[str, str] | None = Field(
        default=None,
        description=(
            "Mapping of full RDS camera stream id -> per-camera original/reference video URL. Parallels "
            "``augmented_video_urls``: the authoritative per-camera source for the ``metropolis.hallucination`` "
            "check's motion baseline. Optional overall; there is no shared fallback, so when hallucination is "
            "requested a camera without an entry has its hallucination job skipped (the rest of the request still "
            "runs). "
            "Example: {'camera_front_wide_120fov': 's3://.../front_wide_original.mp4'}"
        ),
    )

    config: dict[str, Any] | None = Field(default=None, description="Configuration dictionary for processing")


class ArbitratorRequest(BaseModel):
    """Request model for the client-agnostic Arbitrator service."""

    inputs: CheckerInputs = Field(..., description="Inputs for the checks")

    checks: list[CheckerName] = Field(default=[], description="List of checkers to execute")
    output_storage_prefix: str | None = Field(
        default=None,
        description=(
            "Optional caller-supplied prefix for checker output storage keys (e.g. 'my-team/run-42/'). Passed through "
            "unchanged to each individual checker; each checker then appends its own "
            "'<checker_name>/<camera_name>/' (and a per-invocation uuid) to guarantee per-camera uniqueness within "
            "this request. Cross-request isolation (e.g. keeping history of multiple runs of the same clip) is the "
            "caller's responsibility: pass a unique prefix per run/experiment/analysis. If omitted or empty, checker "
            "outputs land at the bucket root with no caller-specific grouping."
        ),
    )


class ArbitratorResult(BaseModel):
    """Result model for the client-agnostic Arbitrator service."""

    checker_results: dict[CheckerName, Any] = Field(default_factory=dict, description="Results of the checks")


# ----------------------------------------------------------------------------------------------------------------------
# Response envelope models.
#
# Every endpoint returns the standard envelope produced by ``JsonResponseFormatter`` (``{success, data, timestamp,
# [metadata]}`` on success; ``{success: false, error: {...}, timestamp}`` on error). The endpoints construct
# ``JSONResponse`` directly, so these models do not perform runtime validation of responses; they exist to populate
# the OpenAPI schema rendered at ``/docs`` so callers see the actual response shape per endpoint.
# ----------------------------------------------------------------------------------------------------------------------


class ApiSuccessEnvelope[DataT](BaseModel):
    """Standard success envelope returned by every endpoint."""

    success: Literal[True] = Field(default=True, description="Always ``true`` for success responses.")
    data: DataT = Field(..., description="Endpoint-specific success payload.")
    timestamp: str = Field(..., description="ISO 8601 UTC timestamp of when the response was produced.")
    metadata: dict[str, Any] | None = Field(
        default=None, description="Optional response metadata (omitted by default)."
    )


class ApiErrorDetails(BaseModel):
    """Body of the ``error`` field on error envelopes."""

    type: str = Field(..., description="Exception class name (e.g. ``ValueError``).")
    message: str = Field(..., description="Human-readable error message.")
    code: str | None = Field(default=None, description="Optional error code (only set when raised exception has one).")
    details: Any | None = Field(default=None, description="Optional structured error details.")
    field: str | None = Field(default=None, description="Optional field name for validation-style errors.")


class ApiErrorEnvelope(BaseModel):
    """Standard error envelope returned for non-2xx responses."""

    success: Literal[False] = Field(default=False, description="Always ``false`` for error responses.")
    error: ApiErrorDetails = Field(..., description="Error type and message.")
    timestamp: str = Field(..., description="ISO 8601 UTC timestamp of when the error response was produced.")


class ExpiredUrlDetail(BaseModel):
    """Per-URL diagnostic for a rejected expired-signature input."""

    field: str = Field(
        ...,
        description=(
            "JSON-path label of the offending request field, "
            "e.g. ``inputs.augmented_video_urls[camera_front_wide_120fov]``."
        ),
    )
    scheme: str = Field(
        ...,
        description=(
            "Detected signature scheme: one of ``aws_sigv4``, ``aws_sigv2``, ``azure_sas``, ``gcs_v4``, or ``unknown``."
        ),
    )
    expires_at: str = Field(
        ...,
        description=(
            "ISO 8601 UTC expiry timestamp parsed from the signature, or ``unknown`` when the "
            "scheme was detected but its expiry parameters could not be read."
        ),
    )
    detail: str = Field(
        ...,
        description="Human-readable rejection reason, e.g. ``expired 312s ago``.",
    )


class ExpiredInputUrlsErrorDetails(BaseModel):
    """Structured ``error.details`` payload for ``ExpiredInputUrlError``."""

    request_id: int = Field(
        ...,
        description=(
            "Minted ``arbitrator_executions.request_id`` for the rejected request. Clients can "
            "poll ``GET /executions/{request_id}`` to inspect the persisted ``fail`` row."
        ),
    )
    expired_urls: list[ExpiredUrlDetail] = Field(
        ...,
        description="Per-URL breakdown of every input URL whose presigned signature has expired.",
    )


class ExpiredInputUrlsError(BaseModel):
    """Body of the ``error`` field on the 422 expired-input-URL envelope."""

    type: Literal["ExpiredInputUrlError"] = Field(
        default="ExpiredInputUrlError",
        description="Always ``ExpiredInputUrlError``; clients can dispatch on this discriminator.",
    )
    message: str = Field(..., description="Human-readable error message.")
    details: ExpiredInputUrlsErrorDetails = Field(
        ...,
        description="Typed details payload identifying the rejected request and every expired URL.",
    )


class ExpiredInputUrlsErrorEnvelope(BaseModel):
    """Error envelope returned with HTTP 422 when one or more input URLs have expired signatures."""

    success: Literal[False] = Field(default=False, description="Always ``false`` for error responses.")
    error: ExpiredInputUrlsError = Field(..., description="Typed error payload for expired-input-URL rejections.")
    timestamp: str = Field(..., description="ISO 8601 UTC timestamp of when the error response was produced.")


class CheckersData(BaseModel):
    """Payload of ``GET /checkers``."""

    checkers: list[str] = Field(
        ...,
        description="Names of checkers whose ``/health`` endpoint reported healthy at request time.",
    )


class DependencyGraphCheckerEntry(BaseModel):
    """One entry in the dependency graph map."""

    deps: list[str] = Field(..., description="Names of checkers this checker depends on (must finish first).")
    priority: int = Field(
        ...,
        description=(
            "Topological priority used by the wave scheduler. Lower values run earlier; "
            "checkers with the same priority can run in parallel."
        ),
    )


class DependencyGraphData(BaseModel):
    """Payload of ``GET /dependency-graph``."""

    checkers: dict[str, DependencyGraphCheckerEntry] = Field(
        ...,
        description="Map of checker name to its dependency-graph entry (deps + priority).",
    )


class ConfigData(BaseModel):
    """Payload of ``GET /config``."""

    config: dict[str, Any] = Field(
        ...,
        description=(
            "Map of checker name to that checker's default configuration object as returned by the "
            "checker's own ``/config`` endpoint. Entries whose checker did not respond contain ``{'error': ...}``."
        ),
    )


class HealthData(BaseModel):
    """Payload of ``GET /health``."""

    service: str = Field(..., description="FastAPI app title (``Arbitrator Service API``).")
    status: Literal["healthy"] = Field(..., description="Always ``healthy`` if this endpoint returns 200.")
    version: str = Field(..., description="Service version string.")
    git_sha: str = Field(..., description="Git commit SHA the service was built from.")
    environment: str = Field(..., description="Environment the service is running in (``local``/``dev``/...).")


class ProcessAsyncData(BaseModel):
    """Payload of ``POST /process/async``."""

    request_id: int = Field(
        ...,
        description=(
            "Database-issued id for the newly created arbitrator execution. "
            "Pass to ``GET /executions/{request_id}`` to observe progress."
        ),
    )


class ExecutionRow(BaseModel):
    """Parent ``arbitrator_executions`` row (with ``is_terminal`` derived)."""

    request_id: int = Field(..., description="Database id of this arbitrator execution.")
    status: str = Field(
        ...,
        description=(
            "Lifecycle status. One of ``queued`` (admitted to the waiting room; no checker has accepted any of "
            "this request's jobs yet), ``in_progress`` (at least one checker has accepted a job from this "
            "request), ``success`` (terminal), or ``fail`` (terminal)."
        ),
    )
    is_terminal: bool = Field(
        ...,
        description=(
            "Convenience flag derived from ``status``. ``true`` iff the execution has reached a terminal "
            "state (``success`` or ``fail``) and clients should stop polling."
        ),
    )
    timestamp: str | None = Field(default=None, description="ISO 8601 timestamp the execution row was created.")
    duration_ms: int | None = Field(
        default=None,
        description="End-to-end duration in milliseconds. ``0`` while in-progress; final on success/fail.",
    )
    version: str | None = Field(default=None, description="Service version that handled the run.")
    commit_sha: str | None = Field(default=None, description="Git commit SHA the service was running.")
    response_json: ArbitratorResult | dict[str, Any] | None = Field(
        default=None,
        description=(
            "Final aggregated arbitrator response (``ArbitratorResult`` shape) **only** when "
            "``is_terminal`` is ``true``. ``null`` while pending/in-progress."
        ),
    )


class CheckerExecutionRow(BaseModel):
    """One projection of a ``checker_executions`` row for a given ``request_id``.

    Mirrors most of the DB columns, but **omits ``response_json``**. The raw per-checker payload is redundant with
    ``execution.response_json`` once the run is terminal (which carries the same data unwrapped + nested by base_name
    → camera_name) and is otherwise reachable by querying the ``checker_executions`` table directly. Excluding it
    from the snapshot keeps poll responses small even on multi-camera 7-stream runs.

    Fields not yet populated by the wave loop come back ``null``.
    """

    execution_id: int = Field(..., description="Database id of this checker_execution row.")
    request_id: int = Field(..., description="Parent arbitrator execution id this row belongs to.")
    checker_name: str = Field(..., description="Logical checker name (e.g. ``av.objects_single_view``).")
    camera_name: str | None = Field(default=None, description="RDS camera stream id this checker invocation ran on.")
    status: str = Field(
        ...,
        description=(
            "Per-checker status. One of ``queued`` (waiting on dependencies or the per-checker gate; also "
            "covers post-503 rebound), ``dispatched`` (HTTP request sent; awaiting accepted/200), "
            "``in_progress`` (checker confirmed acceptance and is processing), ``success`` (terminal), "
            "``fail`` (terminal — checker error or non-503 5xx / generic exception), ``timeout`` (terminal — "
            "per-call HTTP timeout fired), or ``skipped`` (terminal — a dependency hit a non-success "
            "terminal state, so this job was never dispatched)."
        ),
    )
    start_time: str | None = Field(default=None, description="ISO 8601 timestamp the checker invocation started.")
    end_time: str | None = Field(default=None, description="ISO 8601 timestamp the checker invocation ended.")
    duration_ms: int | None = Field(default=None, description="Per-checker duration in milliseconds.")
    error_message: str | None = Field(default=None, description="Error message when ``status == 'fail'``.")
    version: str | None = Field(default=None, description="Checker service version.")
    commit_sha: str | None = Field(default=None, description="Checker service commit SHA.")
    output_metadata: dict[str, Any] | None = Field(
        default=None, description="Per-checker output metadata (e.g. result URLs)."
    )


class CheckersGroup(BaseModel):
    """Aggregate progress info plus the underlying checker_execution rows."""

    completed: int = Field(..., description="Count of child rows whose status is terminal (``success`` or ``fail``).")
    total: int = Field(..., description="Total number of child checker_execution rows for this request.")
    items: list[CheckerExecutionRow] = Field(
        ..., description="The underlying ``checker_executions`` rows ordered by ``start_time``."
    )


class ExecutionSnapshotData(BaseModel):
    """Payload of ``GET /executions/{request_id}``."""

    execution: ExecutionRow = Field(..., description="Parent execution row with ``is_terminal`` derived.")
    checkers: CheckersGroup = Field(..., description="Children rows plus aggregate progress counts.")


CheckersResponse = ApiSuccessEnvelope[CheckersData]
DependencyGraphResponse = ApiSuccessEnvelope[DependencyGraphData]
ConfigResponse = ApiSuccessEnvelope[ConfigData]
HealthResponse = ApiSuccessEnvelope[HealthData]
ProcessAsyncResponse = ApiSuccessEnvelope[ProcessAsyncData]
ExecutionSnapshotResponse = ApiSuccessEnvelope[ExecutionSnapshotData]


class ExpiredInputUrlError(ValueError):
    """One or more input URLs carry a presigned signature that has already expired.

    Attaches ``details`` so :meth:`JsonResponseFormatter.format_error` surfaces both the minted ``request_id`` (clients
    can poll ``GET /executions/{request_id}`` to inspect the persisted rejection row) and the per-URL diagnostic
    payload alongside the standard error envelope.
    """

    def __init__(self, request_id: int, expired_urls: list[dict[str, str]]) -> None:
        fields = [entry.get("field", "?") for entry in expired_urls]
        super().__init__(f"One or more input URLs are expired: {fields}")
        self.details = {
            "request_id": request_id,
            "expired_urls": expired_urls,
        }


@dataclass(frozen=True)
class _ValidatedAdmission:
    """Cached health-probe + queue-build result, threaded from validation into finalization."""

    checkers_to_run: list[CheckerName]
    checker_health_info: dict[str, CheckerHealth]
    queue: CheckerQueue


async def check_service_health(
    client: httpx.AsyncClient, name: str, url: str, max_retries: int = 5, retry_delay: float = 0.5
) -> CheckerHealth:
    """Check if a service is healthy."""
    health_url = f"{url.rstrip('/')}/health"

    for attempt in range(max_retries + 1):
        try:
            response = await client.get(health_url)

            if response.status_code == status.HTTP_200_OK:
                data = response.json().get("data", {})
                is_healthy = data.get("status") == "healthy"
                version = data.get("version", "")
                commit_sha = data.get("git_sha", "")
                if not is_healthy:
                    logger.warning("Checker %s at %s returned unhealthy status: %s", name, health_url, data)
                return CheckerHealth(name=name, is_healthy=is_healthy, version=version, commit_sha=commit_sha)
            elif response.status_code >= 500 and response.status_code < 600 and attempt < max_retries:
                logger.warning(
                    "Checker %s at %s returned %s, retrying (%s/%s)...",
                    name,
                    health_url,
                    response.status_code,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(retry_delay * (2**attempt))
                continue
            else:
                logger.warning("Checker %s at %s returned status code %s", name, health_url, response.status_code)
                return CheckerHealth(name=name, is_healthy=False)
        except Exception as e:  # noqa: BLE001 - a health probe must treat *any* failure as "unhealthy", never escape.
            logger.warning("Failed to connect to checker %s at %s: %s", name, url, e)
            return CheckerHealth(name=name, is_healthy=False)

    return CheckerHealth(name=name, is_healthy=False)


async def send_checker_request(
    client: httpx.AsyncClient,
    name: str,
    url: str,
    request_json: dict,
    max_retries: int = 3,
    retry_delay: float = 0.5,
) -> CheckerResponse:
    """
    Send a POST request to a checker service with retry logic for 5xx errors and timeouts.

    HTTP 503 (Service Unavailable, used by checkers to signal "at capacity") is propagated to the caller immediately
    without inner retries. The waiting-room scheduler's per-checker, per-replica gate paces all 503 retries (see
    :class:`services.arbitrator.waiting_room_queue.CheckerGate`); a second retry layer here would (a) hammer a
    known-busy checker before yielding to the scheduler and (b) double-count attempts in monitoring.

    Other 5xx codes (500/502/504) and timeouts indicate a checker fault rather than capacity backpressure, so they
    are still retried here with a shorter budget.

    Args:
        client: The httpx async client to use
        name: Checker name (for logging)
        url: The URL to POST to
        request_json: The JSON payload to send
        max_retries: Maximum number of retries for 5xx (excluding 503) and timeouts
        retry_delay: Base delay between retries (uses exponential backoff)

    Returns:
        A :class:`CheckerResponse` capturing the status code, parsed success envelope, or error text.

    Raises:
        httpx.TimeoutException: If all retries are exhausted due to timeouts
        Exception: If a non-retryable error occurs
    """
    last_exception: Exception | None = None
    response: httpx.Response | None = None

    for attempt in range(max_retries + 1):
        try:
            response = await client.post(url, json=request_json)

            if response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
                return CheckerResponse(status_code=503, error_text=response.text)

            if response.status_code >= 500 and response.status_code < 600 and attempt < max_retries:
                logger.warning(
                    "Checker %s at %s returned %s, retrying (%s/%s)...",
                    name,
                    url,
                    response.status_code,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(retry_delay * (2**attempt))
                continue

            if response.status_code == status.HTTP_200_OK:
                return CheckerResponse(status_code=200, response_json=response.json())
            return CheckerResponse(status_code=response.status_code, error_text=response.text)

        except httpx.TimeoutException as e:
            last_exception = e
            if attempt < max_retries:
                logger.warning("Checker %s at %s timed out, retrying (%s/%s)...", name, url, attempt + 1, max_retries)
                await asyncio.sleep(retry_delay * (2**attempt))
                continue

    if last_exception:
        raise last_exception
    # Mirror the original code path's fallthrough behavior (loop exited because retries were exhausted on a 5xx
    # response that was never returned). ``response`` is set on the last iteration.
    assert response is not None
    if response.status_code == status.HTTP_200_OK:
        return CheckerResponse(status_code=200, response_json=response.json())
    return CheckerResponse(status_code=response.status_code, error_text=response.text)


async def send_checker_request_streaming(
    client: httpx.AsyncClient,
    name: str,
    url: str,
    request_json: dict,
    on_accepted: Callable[[], Awaitable[None]] | None = None,
    timeout: httpx.Timeout | None = None,
    max_retries: int = STREAMING_MAX_CONNECTION_RETRIES,
    retry_delay: float = 0.5,
) -> CheckerResponse:
    """Consume a checker's ``/process/stream`` NDJSON response and produce a :class:`CheckerResponse`.

    The streaming protocol observed by the arbitrator is::

        accepted        -- exactly one, first event after HTTP 200
        ( progress )*   -- zero or more, at >= 30 s intervals during processing
        { completed | error }   -- exactly one terminal event

    On HTTP 503 (returned **before** streaming begins by the checker's ConcurrencyLimiter), no events are consumed
    and the waiting-room's per-checker gate is closed for the configured backoff window.

    **Mid-stream connection drops are retried.** If the connection is severed by a connection-level fault
    (``httpx.RemoteProtocolError`` such as "peer closed connection without sending complete message body", or an
    ``httpx.NetworkError``) *before* a terminal ``completed``/``error`` event arrives, the request is re-dispatched up
    to ``max_retries`` times with exponential backoff. This absorbs the platform/gateway connection recycle that
    periodically resets all in-flight upstream streams (see ``STREAMING_MAX_CONNECTION_RETRIES``). Timeouts
    (``httpx.TimeoutException``) are *not* retried — they signal a genuinely hung checker and propagate to the caller,
    which the wave-loop records via ``record.timeout()``. Once retries are exhausted the last connection error is
    re-raised so the scheduler still records a terminal failure.

    ``on_accepted`` is invoked **at most once** across all attempts, when the first ``accepted`` event arrives. The
    scheduler uses it to flip ``JobState DISPATCHED -> ACCEPTED``, open the gate (resetting the backoff window), and
    refine the DB row's ``start_time`` + status via ``record.accepted()``; re-firing it on a retry would double-apply
    that bookkeeping, so it is guarded.

    The synthesized success envelope mirrors the non-streaming checker response shape so the scheduler's response
    handling is dispatcher-agnostic. ``metadata.duration_ms`` is bookended on the ``accepted`` event (not the stream
    open), matching today's checker-reported sync semantic and staying consistent with ``end_time - start_time`` once
    ``record.accepted()`` overwrites ``start_time`` to the acceptance moment.
    """
    if timeout is None:
        timeout = httpx.Timeout(connect=10.0, read=STREAMING_READ_TIMEOUT, write=60.0, pool=60.0)

    accepted_fired = False

    async def _fire_accepted_once() -> None:
        # ``on_accepted`` must run exactly once even if an earlier attempt already reached the ``accepted`` event
        # before its connection dropped; otherwise a retry would re-open the gate and re-refine ``start_time``.
        nonlocal accepted_fired
        if accepted_fired:
            return
        accepted_fired = True
        if on_accepted is not None:
            await on_accepted()

    last_error: httpx.RemoteProtocolError | httpx.NetworkError | None = None
    for attempt in range(max_retries + 1):
        accepted_at: float | None = None
        try:
            async with client.stream("POST", url, json=request_json, timeout=timeout) as response:
                if response.status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
                    text = (await response.aread()).decode(errors="replace")
                    return CheckerResponse(status_code=503, error_text=text)
                if response.status_code != status.HTTP_200_OK:
                    text = (await response.aread()).decode(errors="replace")
                    return CheckerResponse(status_code=response.status_code, error_text=text)

                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Checker %s sent non-JSON stream line: %r", name, raw_line)
                        continue

                    event_type = event.get("event")
                    if event_type == "accepted":
                        accepted_at = time.monotonic()
                        await _fire_accepted_once()
                    elif event_type == "completed":
                        # Bookend on accepted (not stream open) so duration_ms reflects post-accept work only. Matches
                        # today's sync semantic and stays consistent with end_time - start_time once record.accepted()
                        # refines start_time to the accept moment.
                        if accepted_at is None:
                            logger.warning("Checker %s sent 'completed' without prior 'accepted'", name)
                            accepted_at = time.monotonic()
                        duration_ms = int((time.monotonic() - accepted_at) * 1000)
                        return CheckerResponse(
                            status_code=200,
                            response_json={
                                "data": event.get("data"),
                                "metadata": {"duration_ms": duration_ms},
                            },
                        )
                    elif event_type == "error":
                        return CheckerResponse(
                            status_code=500,
                            error_text=event.get("error", "Unknown streaming error"),
                        )
                    elif event_type == "progress":
                        # Bytes-on-the-wire reset httpx's read-timer; that is the keepalive's whole job. No bookkeeping
                        # needed — log at DEBUG for diagnostics only.
                        logger.debug("Checker %s progress: %s", name, event.get("message", ""))
                    else:
                        logger.warning("Checker %s sent unknown stream event: %s", name, event_type)

                # Connection closed cleanly at a line boundary without a terminal event. This is not a connection-level
                # exception, so it is not retried here — surface it as a 500 like before.
                return CheckerResponse(
                    status_code=500,
                    error_text="Stream ended without completed event",
                )

        except (httpx.RemoteProtocolError, httpx.NetworkError) as exc:
            last_error = exc
            if attempt < max_retries:
                logger.warning(
                    "Checker %s stream to %s dropped mid-response (%s); re-dispatching (%s/%s)...",
                    name,
                    url,
                    exc.__class__.__name__,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(retry_delay * (2**attempt))
                continue
            logger.error(
                "Checker %s stream to %s failed after %s re-dispatch attempts: %r",
                name,
                url,
                max_retries,
                exc,
            )
            raise

    # The loop body always returns a CheckerResponse or raises; this line only exists to satisfy the type checker
    # (which cannot prove ``range(max_retries + 1)`` is non-empty).
    assert last_error is not None
    raise last_error


def _extract_single_view_result_url(single_view_result: Any) -> str | None:
    """Return the presigned URL of the dynamic single-view results JSON, if present.

    The single-view objects service emits its results URL maps keyed by ``"objects.dynamic"`` / ``"objects.static"``
    (see ``services/objects/single_view/rest_api_common.py``). Multi-view only consumes the dynamic results, so this
    helper looks up that specific key. Presigned URLs are preferred over raw storage URLs.
    """
    if not isinstance(single_view_result, dict):
        return None
    presigned = single_view_result.get("results_json_presigned_urls") or {}
    if isinstance(presigned, dict):
        url = presigned.get(_SINGLE_VIEW_DYNAMIC_KEY)
        if isinstance(url, str) and url:
            return url
    # Fall back to raw storage URLs
    raw = single_view_result.get("results_json_urls") or {}
    if isinstance(raw, dict):
        url = raw.get(_SINGLE_VIEW_DYNAMIC_KEY)
        if isinstance(url, str) and url:
            return url
    return None


def _store_checker_result(
    results: dict[str, Any],
    job: CheckerJob,
    value: Any,
) -> None:
    """Write ``value`` into the Arbitrator's aggregated ``checker_results`` dict.

    Per-camera (parameterized) jobs are nested under their base checker name, keyed by full camera name:

        {"av.objects_single_view": {"camera_front_wide_120fov": <value>, ...}}

    Non-parameterized jobs are stored flat under their ``job.name``.
    """
    camera_name = job.params.get("camera_name") if job.params else None
    if camera_name:
        base_bucket = results.setdefault(job.base_name, {})
        if not isinstance(base_bucket, dict):
            # Defensive: if a non-parameterized value ever collided with a base name, preserve it under a sentinel so
            # it isn't silently lost.
            logger.warning(
                "Existing non-dict value for base checker %s; replacing with per-camera bucket",
                job.base_name,
            )
            base_bucket = {}
            results[job.base_name] = base_bucket
        base_bucket[camera_name] = value
    else:
        results[job.name] = value


def _render_metrics(metrics: WaitingRoomMetrics) -> str:
    """Render a :class:`WaitingRoomMetrics` snapshot as Prometheus v0.0.4 text exposition.

    Per-checker lines are emitted in sorted ``(checker, state)`` order so the body is byte-stable across scrapes for
    a given snapshot (helps with diffs in test failures and avoids any accidental ordering coupling on scrapers).
    """
    lines: list[str] = [
        (
            "# HELP arbitrator_requests_in_progress Number of admitted requests on this replica where at least "
            "one checker has accepted a job."
        ),
        "# TYPE arbitrator_requests_in_progress gauge",
        f"arbitrator_requests_in_progress {metrics.in_progress}",
        (
            "# HELP arbitrator_requests_queued Number of admitted requests on this replica waiting for the first "
            "checker to accept a job."
        ),
        "# TYPE arbitrator_requests_queued gauge",
        f"arbitrator_requests_queued {metrics.queued}",
        (
            "# HELP arbitrator_checker_jobs Per-checker count of jobs in each live state (pending, ready, dispatched, "
            "accepted) across all admitted requests on this replica."
        ),
        "# TYPE arbitrator_checker_jobs gauge",
    ]
    for checker in sorted(metrics.per_checker_state):
        for state in sorted(metrics.per_checker_state[checker]):
            count = metrics.per_checker_state[checker][state]
            lines.append(f'arbitrator_checker_jobs{{checker="{checker}",state="{state}"}} {count}')
    return "\n".join(lines) + "\n"


class ArbitratorApp:
    """Client-agnostic Arbitrator application.

    Holds the per-replica orchestration state (Database API client, waiting-room scheduler, outbound HTTP client,
    scheduler task) and builds the FastAPI app via :meth:`create_app`. Client overlays subclass this and override the
    seam methods (``init_api_client`` / ``build_checker_request`` / ``resolve_dispatch`` / ``_build_result`` /
    ``_on_finalize``) plus the ``request_model`` class attribute to add checkers and client-specific behavior.
    """

    # Request body model parsed by ``POST /process/async``. Overlays set a subclass adding their own input fields.
    request_model: type[ArbitratorRequest] = ArbitratorRequest

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings: Settings = settings if settings is not None else self._build_settings()
        self._json_formatter = JsonResponseFormatter()
        self._api_client: ApiClient | None = None
        self._waiting_room: WaitingRoom | None = None
        self._http_client: httpx.AsyncClient | None = None
        self._scheduler_task: asyncio.Task[None] | None = None
        self._app: FastAPI | None = None
        self._version: str = ""
        # Per-checker URL + dispatcher map for the client-agnostic base. Looked up by ``CheckerJob.base_name``. The
        # default (``/process`` + sync dispatcher) covers any checker not listed here.
        self._dispatch_table: dict[str, tuple[str, Callable[..., Awaitable[CheckerResponse]]]] = {
            _SINGLE_VIEW_CHECKER: ("/process/stream", send_checker_request_streaming),
            _HALLUCINATION_CHECKER: ("/process/stream", send_checker_request_streaming),
            _ATTRIBUTE_VERIFICATION_CHECKER: ("/process/stream", send_checker_request_streaming),
        }
        self._default_dispatch: tuple[str, Callable[..., Awaitable[CheckerResponse]]] = (
            "/process",
            send_checker_request,
        )

    # ------------------------------------------------------------------
    # Seams (overridden by client overlays)
    # ------------------------------------------------------------------

    def _build_settings(self) -> Settings:
        """Return the settings instance. Overlays return their own (e.g. ``SettingsAg``)."""
        return get_settings()

    def init_api_client(self) -> ApiClient | None:
        """Initialize the Database API client from settings, or ``None`` when no URL is configured.

        Overlays return a client subclass (e.g. ``SdgClient``) carrying extra client-specific endpoints.
        """
        if not self._settings.database_api_url:
            logger.info("No database_api_url configured, skipping API client initialization")
            return None
        client = ApiClient(
            base_url=self._settings.database_api_url,
            api_key=self._settings.database_api_key,
        )
        logger.info("Database API client initialized (url=%s)", self._settings.database_api_url)
        return client

    def resolve_dispatch(self, base_name: str) -> tuple[str, Callable[..., Awaitable[CheckerResponse]]]:
        """Return (process_path, dispatcher_callable) for a given checker base name."""
        return self._dispatch_table.get(base_name, self._default_dispatch)

    def build_checker_request(
        self,
        job: CheckerJob,
        request: ArbitratorRequest,
        queue: CheckerQueue | None = None,
    ) -> dict:
        """Build the checker-specific request JSON from the arbitrator request and job.

        The client-agnostic base knows how to build the ``av.objects_single_view``, ``metropolis.hallucination``, and
        ``metropolis.attribute_verification`` payloads. Overlays override this (calling ``super()``) to add their own
        checkers.

        Raises:
            NotImplementedError: If the checker type is not supported by this app.
        """
        base_name = job.base_name
        if base_name == _SINGLE_VIEW_CHECKER:
            return self._build_single_view_request(job, request).model_dump(mode="json")
        if base_name == _HALLUCINATION_CHECKER:
            return self._build_hallucination_request(job, request).model_dump(mode="json")
        if base_name == _ATTRIBUTE_VERIFICATION_CHECKER:
            return self._build_attribute_verification_request(job, request).model_dump(mode="json")
        raise NotImplementedError(f"Checker {base_name} not yet implemented")

    def _build_single_view_request(self, job: CheckerJob, request: ArbitratorRequest) -> ObjectsCloudRequest:
        """Build the single-view cloud request from a per-camera job and the arbitrator request."""
        camera_name = job.params["camera_name"]
        augmented_video_url = job.params["augmented_video_url"]
        # The static (CWIP) check needs the per-camera *perspective* control video. The dependency graph resolves it
        # per camera from ``world_model_video_urls`` during fan-out and bakes it into job.params — symmetric with
        # ``augmented_video_url`` — so it is always present for single-view jobs.
        world_model_video_url = job.params["world_model_video_url"]
        return ObjectsCloudRequest(
            camera_name=camera_name,
            rds_hq_url=request.inputs.rds_hq_url,
            augmented_video_url=augmented_video_url,
            world_model_video_url=world_model_video_url,
            output_storage_prefix=request.output_storage_prefix,
            config=request.inputs.config,
        )

    def _build_hallucination_request(self, job: CheckerJob, request: ArbitratorRequest) -> HallucinationCloudRequest:
        """Build the hallucination cloud request from a per-camera job and the arbitrator request.

        The hallucination checker has no client-supplied clip identifier on the arbitrator request, so a fresh uuid4 is
        generated per job for result identity / log naming. The per-camera original/reference video is resolved during
        fan-out from ``original_video_urls`` and baked into ``job.params`` (symmetric with ``augmented_video_url``), so
        it is always present for hallucination jobs (cameras without one are SKIPPED at admission and never reach here).
        """
        return HallucinationCloudRequest(
            clip_id=str(uuid.uuid4()),
            original_video_url=job.params["original_video_url"],
            augmented_video_url=job.params["augmented_video_url"],
            output_storage_prefix=request.output_storage_prefix,
            config=request.inputs.config,
        )

    def _build_attribute_verification_request(
        self, job: CheckerJob, request: ArbitratorRequest
    ) -> AttributeVerificationCloudRequest:
        """Build the attribute-verification cloud request from a per-camera job and the arbitrator request.

        Like hallucination, there is no client-supplied clip identifier, so a fresh uuid4 is generated per job. This
        check consumes only the per-camera augmented video.
        """
        return AttributeVerificationCloudRequest(
            clip_id=str(uuid.uuid4()),
            augmented_video_url=job.params["augmented_video_url"],
            output_storage_prefix=request.output_storage_prefix,
            config=request.inputs.config,
        )

    def _build_result(self, aggregated_results: dict[str, Any], request: ArbitratorRequest) -> ArbitratorResult:
        """Build the arbitrator result model from the aggregated checker results. Overlays add a display widget."""
        return ArbitratorResult(checker_results=aggregated_results)

    async def _on_finalize(self, active: ActiveRequest) -> None:
        """Hook run after the execution row is marked terminal. No-op in the base; overlays record extra rows."""

    def _read_version(self) -> str:
        """Read the service version string from runfiles (resolved against the build-root ``_main`` repo)."""
        return utils.get_contents_from_runfile("services/arbitrator/version.txt")

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def _checker_headers(self) -> dict[str, str]:
        """Default headers for outbound checker requests.

        Attaches the per-environment ``X-API-Key`` when one is configured (staging/prod) so checker apps protected by
        the framework auth middleware accept the request. Returns an empty mapping when no key is active (local/dev).
        """
        key = self._settings.active_api_key
        return {"X-API-Key": key} if key else {}

    async def _close_api_client(self) -> None:
        """Close the Database API client (awaits the underlying httpx.AsyncClient pool shutdown)."""
        if self._api_client:
            await self._api_client.aclose()
            self._api_client = None
            logger.info("Database API client closed")

    async def record_client(self, request: Request) -> Client | None:
        """Record client information to the database if not already present."""
        if not self._api_client:
            logger.warning("Database API client not initialized, skipping client recording")
            return None

        client_ip = None
        if request.client:
            client_ip = request.client.host

        forwarded_for = request.headers.get("X-Forwarded-For")
        if forwarded_for:
            client_ip = forwarded_for.split(",")[0].strip()

        if not client_ip:
            logger.warning("Could not determine client IP address")
            return None

        client_name = request.headers.get("X-Client-Name")
        client_description = request.headers.get("X-Client-Description")

        try:
            result = await self._api_client.record_client(
                ip_address=client_ip,
                name=client_name,
                description=client_description,
            )
            if not result:
                return None

            logger.debug("Recorded client: %s (id: %s)", client_ip, result.get("client_id"))
            return Client(
                client_id=result.get("client_id"),
                ip_address=str(result.get("ip_address", "")),
                name=result.get("name"),
                description=result.get("description"),
            )
        except Exception:
            logger.exception("Failed to record client")
            return None

    async def _create_execution(self, request: ArbitratorRequest, http_request: Request) -> ExecutionRecord | None:
        """Record the client and create an ExecutionRecord for the request.

        Returns ``None`` if no client could be recorded, the database is not available, or the initial
        ``ExecutionRecord.save()`` failed (in which case the record has no ``request_id`` and is not safe to hand back
        to callers).
        """
        recorded_client = await self.record_client(http_request)
        if not (recorded_client and recorded_client.client_id and self._api_client):
            return None

        execution = ExecutionRecord(
            api_client=self._api_client,
            client_id=recorded_client.client_id,
            request_json=request.model_dump(mode="json"),
            version=self._version,
            commit_sha=utils.get_git_sha() or "",
        )
        if not await execution.save():
            return None
        return execution

    async def _gather_healthy_checkers(
        self,
        request: ArbitratorRequest,
    ) -> tuple[list[CheckerName], dict[str, CheckerHealth]]:
        """Probe each candidate checker's ``/health`` endpoint in parallel.

        If ``request.checks`` is empty, every configured checker is probed. Otherwise only the requested checkers are
        probed (and a warning is logged for any names that aren't in the configured endpoints).
        """
        checkers_to_run: list[CheckerName] = []
        checker_health_info: dict[str, CheckerHealth] = {}
        # Health-probe budget per checker is intentionally tight: a single retry with a 0.2 s delay caps total
        # per-call wait at ~0.4 s. Under burst admissions, the 5-retry exponential-backoff default (~15.5 s
        # worst-case) amplifies upstream checker pressure into per-request 503s. Failing fast here lets the client
        # retry quickly against the arbitrator's next probe.
        async with httpx.AsyncClient(timeout=5.0) as client:
            if not request.checks:
                tasks = []
                for name, url in self._settings.checker_endpoints.items():
                    tasks.append(check_service_health(client, name, url, max_retries=2, retry_delay=0.2))
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if not isinstance(result, BaseException) and result.is_healthy:
                        checkers_to_run.append(result.name)
                        checker_health_info[result.name] = result
            else:
                tasks = []
                for name in request.checks:
                    if name in self._settings.checker_endpoints:
                        tasks.append(
                            check_service_health(
                                client, name, self._settings.checker_endpoints[name], max_retries=2, retry_delay=0.2
                            )
                        )
                    else:
                        logger.warning("Requested checker %s not found in configuration", name)
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for result in results:
                    if isinstance(result, BaseException):
                        continue
                    if result.is_healthy:
                        checkers_to_run.append(result.name)
                        checker_health_info[result.name] = result
                    else:
                        logger.warning("Requested checker %s is not healthy", result.name)
        return checkers_to_run, checker_health_info

    async def _create_checker_execution_records(
        self,
        queue: CheckerQueue,
        request: ArbitratorRequest,
        execution: ExecutionRecord,
        checker_health_info: dict[str, CheckerHealth],
    ) -> dict[str, CheckerExecutionRecord]:
        """Eagerly insert one ``checker_executions`` row per non-terminal job, all born ``queued``."""
        records: dict[str, CheckerExecutionRecord] = {}
        if not (execution.request_id and self._api_client):
            return records

        for job in queue.iter_jobs():
            if job.state in (JobState.SKIPPED, JobState.FAILED, JobState.COMPLETED):
                continue
            try:
                request_json = self.build_checker_request(job, request, queue)
            except (KeyError, NotImplementedError):
                # Expected at admission time: deps may not yet be satisfied (missing dep-resolved params -> KeyError)
                # or the checker is built by an overlay that cannot assemble the payload yet (NotImplementedError).
                request_json = {}
            except Exception:
                # The row's ``request_json`` is purely informational and the scheduler rebuilds the real payload on
                # dispatch, so any other construction failure must never break admission — log it and carry on.
                logger.exception("Unexpected error building informational request_json for %s", job.name)
                request_json = {}

            health_info = checker_health_info.get(job.base_name)
            camera_name = job.params.get("camera_name") if job.params else None
            record = CheckerExecutionRecord(
                api_client=self._api_client,
                request_id=execution.request_id,
                checker_name=job.base_name,
                request_json=request_json,
                version=health_info.version if health_info else "",
                commit_sha=health_info.commit_sha if health_info else "",
                camera_name=camera_name,
            )
            if await record.save():
                records[job.name] = record
            else:
                logger.warning(
                    "Failed to create checker execution row for %s, request_id=%s",
                    job.name,
                    execution.request_id,
                )
        return records

    async def _finalize_request(self, active: ActiveRequest) -> JSONResponse:
        """Build the final JSONResponse and update ``arbitrator_executions`` to its terminal state.

        Invoked by :class:`WaitingRoom` once every job in the request's queue has reached a terminal state. Aggregates
        SKIPPED-job result entries into ``active.aggregated_results``, builds the result model (overlays attach a
        display widget), finalizes the execution row, and runs the :meth:`_on_finalize` hook (overlays record extra
        rows there).
        """
        request = active.request
        queue = active.queue
        aggregated_results = active.aggregated_results
        execution = active.execution

        # Synthesize result entries for SKIPPED jobs that the scheduler didn't already record. Per-camera fan-out
        # checkers nest under ``base_name``; flat-key jobs use their job name. Don't overwrite real results.
        for name, job_info in queue.get_results().items():
            if job_info["state"] != "skipped":
                continue
            skipped_job = queue.get_job(name)
            camera_name = skipped_job.params.get("camera_name") if skipped_job.params else None
            if camera_name:
                existing = aggregated_results.get(skipped_job.base_name)
                if isinstance(existing, dict) and camera_name in existing:
                    continue
            elif name in aggregated_results:
                continue
            _store_checker_result(
                aggregated_results,
                skipped_job,
                {"error": f"Skipped: {job_info['error']}"},
            )

        arbitrator_result = self._build_result(aggregated_results, request)
        response_data = arbitrator_result.model_dump(mode="json", exclude_none=True)
        response_metadata: dict[str, Any] | None = None
        try:
            duration_ms = await execution.complete(response_data)
            response_metadata = {"duration_ms": duration_ms}
            await self._on_finalize(active)
        except Exception:
            logger.exception("Failed to finalize execution row for request_id=%s", execution.request_id)

        return await self._json_formatter.format_success(response_data, metadata=response_metadata)

    async def _validate_admission(
        self,
        request: ArbitratorRequest,
    ) -> tuple[_ValidatedAdmission | None, JSONResponse | None]:
        """Run all pre-DB admission gates: probe checker health and build the queue."""
        logger.info("Checker endpoints: %s", list(self._settings.checker_endpoints.keys()))
        logger.info("Checking service health for checkers...")
        checkers_to_run, checker_health_info = await self._gather_healthy_checkers(request)

        if not checkers_to_run:
            error_response = await self._json_formatter.format_error(
                RuntimeError("No healthy checkers available to run"),
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
            return None, error_response

        logger.info("Running checkers: %s", checkers_to_run)

        # A single-view camera missing its per-camera world-model (control) video — or a hallucination camera missing
        # its per-camera original/reference video — does not fail admission: ``build_queue`` inserts that camera's job
        # already in the SKIPPED terminal state, so the remaining cameras/checkers still run.
        queue = self._settings.dependency_graph.build_queue(
            checkers_to_run,
            request.inputs.augmented_video_urls,
            world_model_video_urls=request.inputs.world_model_video_urls,
            original_video_urls=request.inputs.original_video_urls,
        )

        # ``rds_hq_url`` is consumed only by the single-view (AV) check. Validate against the *resolved* queue rather
        # than the pre-resolution ``checkers_to_run`` so transitively auto-included single-view jobs (e.g. pulled in as
        # a multi-view dependency) are also covered. Require it when any single-view job is present, but allow
        # Metropolis-only requests (hallucination, attribute_verification) to omit it.
        if not request.inputs.rds_hq_url and any(j.base_name == _SINGLE_VIEW_CHECKER for j in queue.iter_jobs()):
            error_response = await self._json_formatter.format_error(
                ValueError(f"rds_hq_url is required when the {_SINGLE_VIEW_CHECKER} checker is requested"),
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )
            return None, error_response

        return _ValidatedAdmission(checkers_to_run, checker_health_info, queue), None

    async def _reject_for_expired_urls(
        self,
        execution: ExecutionRecord,
        expired_urls: list[dict[str, str]],
    ) -> JSONResponse:
        """Fail the just-minted execution row and return the 422 envelope to the client."""
        assert execution.request_id is not None, "_reject_for_expired_urls requires a minted execution row"
        logger.warning(
            "Rejecting request_id=%s for expired input URLs: %s",
            execution.request_id,
            [entry["field"] for entry in expired_urls],
        )
        try:
            await execution.fail(
                {
                    "rejected": True,
                    "reason": "expired_input_urls",
                    "expired_urls": expired_urls,
                }
            )
        except Exception as exc:
            logger.exception(
                "Failed to mark execution failed for expired-URL rejection (request_id=%s)",
                execution.request_id,
            )
            return await self._json_formatter.format_error(
                exc,
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

        return await self._json_formatter.format_error(
            ExpiredInputUrlError(execution.request_id, expired_urls),
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        )

    async def _finalize_admission(
        self,
        request: ArbitratorRequest,
        execution: ExecutionRecord,
        validated: _ValidatedAdmission,
    ) -> ActiveRequest:
        """Create ``checker_executions`` rows, build the :class:`ActiveRequest`, and consume the reserved slot."""
        assert self._waiting_room is not None, "_finalize_admission requires a running waiting_room"
        checker_executions = await self._create_checker_execution_records(
            validated.queue, request, execution, validated.checker_health_info
        )
        active = ActiveRequest(
            execution=execution,
            request=request,
            queue=validated.queue,
            checker_executions=checker_executions,
            health_info=dict(validated.checker_health_info),
            aggregated_results={},
            completion_future=asyncio.get_running_loop().create_future(),
            finalize=self._finalize_request,
        )
        self._waiting_room.admit(active)
        return active

    async def _format_queue_full_response(self) -> JSONResponse:
        """503 envelope returned when the waiting-room queue is at capacity."""
        return await self._json_formatter.format_error(
            asyncio.QueueFull("Arbitrator queue is at capacity; retry later."),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    async def _format_scheduler_not_initialized_response(self) -> JSONResponse:
        """503 envelope returned when the FastAPI lifespan never populated the waiting room."""
        return await self._json_formatter.format_error(
            RuntimeError("Arbitrator scheduler not initialized"),
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )

    # ------------------------------------------------------------------
    # Endpoint implementations (registered by create_app)
    # ------------------------------------------------------------------

    async def _get_checkers(self, http_request: Request) -> JSONResponse:
        await self.record_client(http_request)
        try:
            healthy_checkers = []
            async with httpx.AsyncClient(timeout=5.0, headers=self._checker_headers()) as client:
                tasks = []
                for name, url in self._settings.checker_endpoints.items():
                    tasks.append(check_service_health(client, name, url))
                results = await asyncio.gather(*tasks, return_exceptions=True)
                healthy_checkers = [
                    result.name for result in results if not isinstance(result, BaseException) and result.is_healthy
                ]
            return await self._json_formatter.format_success({"checkers": healthy_checkers})
        except Exception as e:
            logger.exception("Error checking health of endpoints")
            return await self._json_formatter.format_error(e)

    async def _get_dependency_graph(self) -> JSONResponse:
        try:
            all_deps = self._settings.dependency_graph.get_all_deps()
            checkers = {
                name: {
                    "deps": deps,
                    "priority": self._settings.dependency_graph.compute_priority(name),
                }
                for name, deps in all_deps.items()
            }
            return await self._json_formatter.format_success({"checkers": checkers})
        except Exception as e:
            logger.exception("Error getting dependency graph")
            return await self._json_formatter.format_error(e)

    async def _get_config(self, http_request: Request) -> JSONResponse:
        await self.record_client(http_request)
        try:
            aggregated_config = {}
            async with httpx.AsyncClient(timeout=5.0, headers=self._checker_headers()) as client:
                tasks = []
                checker_names = []
                for name, url in self._settings.checker_endpoints.items():
                    config_url = f"{url.rstrip('/')}/config"
                    tasks.append(client.get(config_url))
                    checker_names.append(name)
                results = await asyncio.gather(*tasks, return_exceptions=True)
                for name, result in zip(checker_names, results, strict=True):
                    if isinstance(result, Exception):
                        logger.warning("Failed to get config from checker %s: %s", name, result)
                        aggregated_config[name] = {"error": str(result)}
                    elif isinstance(result, httpx.Response):
                        if result.status_code == status.HTTP_200_OK:
                            try:
                                response_data = result.json()
                                data = response_data.get("data", {}).get("default_config", {}).get(name, {})
                                aggregated_config[name] = data
                            except (ValueError, AttributeError) as e:
                                # ValueError: non-JSON body; AttributeError: JSON payload that is not a dict.
                                logger.warning("Failed to parse config response from checker %s: %s", name, e)
                                aggregated_config[name] = {"error": f"Failed to parse response: {e}"}
                        else:
                            logger.warning("Checker %s returned status code %s", name, result.status_code)
                            aggregated_config[name] = {"error": f"Status {result.status_code}"}
            return await self._json_formatter.format_success({"config": aggregated_config})
        except Exception as e:
            logger.exception("Error fetching checker configurations")
            return await self._json_formatter.format_error(e)

    async def _health_check(self) -> JSONResponse:
        assert self._app is not None
        return await self._json_formatter.format_success(
            {
                "service": self._app.title,
                "status": "healthy",
                "version": self._app.version,
                "git_sha": utils.get_git_sha(),
                "environment": self._settings.env.value,
            }
        )

    async def _get_metrics(self) -> PlainTextResponse:
        checker_names = list(self._settings.checker_endpoints)
        if self._waiting_room is None:
            per_checker_state = {name: {state.value: 0 for state in LIVE_JOB_STATES} for name in checker_names}
            metrics = WaitingRoomMetrics(in_progress=0, queued=0, per_checker_state=per_checker_state)
        else:
            metrics = self._waiting_room.snapshot_metrics(checker_names)
        return PlainTextResponse(content=_render_metrics(metrics), media_type=_PROMETHEUS_CONTENT_TYPE)

    async def _process_async(self, request: ArbitratorRequest, http_request: Request) -> JSONResponse:
        """Submit an arbitration request and return immediately with ``request_id``."""
        logger.info("Submitting async request: %s", request)

        if self._waiting_room is None:
            return await self._format_scheduler_not_initialized_response()

        # Gate 1: capacity. No DB writes if rejected.
        if not self._waiting_room.try_admit():
            logger.warning(
                "Arbitrator queue at capacity (%s); rejecting async request",
                self._waiting_room.capacity,
            )
            return await self._format_queue_full_response()

        reservation_consumed = False
        execution: ExecutionRecord | None = None
        try:
            try:
                # Gate 2: healthy-checker validation + queue build. No DB writes if rejected.
                validated, validation_error = await self._validate_admission(request)
                if validated is None:
                    assert validation_error is not None
                    return validation_error

                # Gate 3: mint the request_id.
                execution = await self._create_execution(request, http_request)
                if execution is None or execution.request_id is None:
                    return await self._json_formatter.format_error(
                        RuntimeError(
                            "Database is not available; cannot submit async request because no request_id can be "
                            "issued. Check arbitrator/database connectivity."
                        ),
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    )

                # Gate 4: reject expired presigned input URLs (auditable as a terminal ``fail`` row).
                expired_urls = _find_expired_urls(request)
                if expired_urls:
                    return await self._reject_for_expired_urls(execution, expired_urls)

                # All gates passed — create child rows and admit.
                try:
                    await self._finalize_admission(request, execution, validated)
                    reservation_consumed = True
                except Exception as exc:
                    logger.exception("Error finalizing admission for request_id=%s", execution.request_id)
                    try:
                        await execution.fail({"error": str(exc)})
                    except Exception:
                        logger.exception("Failed to mark execution failed after finalization error")
                    return await self._json_formatter.format_error(exc)

                response = await self._json_formatter.format_success({"request_id": execution.request_id})
                response.status_code = status.HTTP_202_ACCEPTED
                return response
            except Exception as exc:
                logger.exception("Unexpected error in /process/async admission pipeline")
                if execution is not None and execution.request_id is not None and not reservation_consumed:
                    try:
                        await execution.fail({"error": str(exc)})
                    except Exception:
                        logger.exception(
                            "Failed to mark execution failed after backstop in /process/async admission pipeline"
                        )
                return await self._json_formatter.format_error(exc)
        finally:
            if not reservation_consumed:
                self._waiting_room.release()

    async def _get_execution_snapshot(self, request_id: int) -> JSONResponse:
        """Return a progress snapshot of an arbitration execution by ``request_id``."""
        if not self._api_client:
            return await self._json_formatter.format_error(
                ValueError("Database is not available; cannot fetch execution snapshot"),
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        try:
            execution = await self._api_client.get_execution(request_id)
        except Exception as e:
            logger.exception("Failed to fetch execution %s", request_id)
            return await self._json_formatter.format_error(e, status_code=status.HTTP_502_BAD_GATEWAY)

        if execution is None:
            return await self._json_formatter.format_error(
                LookupError(f"Execution {request_id} not found"),
                status_code=status.HTTP_404_NOT_FOUND,
            )

        try:
            checker_rows = await self._api_client.get_checker_executions_for_request(request_id)
        except Exception as e:
            logger.exception("Failed to fetch checker executions for %s", request_id)
            return await self._json_formatter.format_error(e, status_code=status.HTTP_502_BAD_GATEWAY)

        parent_status = str(execution.get("status") or "pending")
        is_terminal = parent_status in _TERMINAL_STATUSES

        completed = sum(1 for row in checker_rows if str(row.get("status") or "") in _TERMINAL_STATUSES)
        total = len(checker_rows)
        response_json: Any = execution.get("response_json") if is_terminal else None
        projected_checker_rows = [{k: v for k, v in row.items() if k != "response_json"} for row in checker_rows]

        snapshot = {
            "execution": {
                "request_id": execution.get("request_id", request_id),
                "status": parent_status,
                "is_terminal": is_terminal,
                "timestamp": execution.get("timestamp"),
                "duration_ms": execution.get("duration_ms"),
                "version": execution.get("version"),
                "commit_sha": execution.get("commit_sha"),
                "response_json": response_json,
            },
            "checkers": {
                "completed": completed,
                "total": total,
                "items": projected_checker_rows,
            },
        }

        return await self._json_formatter.format_success(snapshot)

    # ------------------------------------------------------------------
    # Lifespan + app assembly
    # ------------------------------------------------------------------

    @asynccontextmanager
    async def _lifespan(self, _: FastAPI) -> AsyncGenerator[None]:
        """Application lifespan manager for service initialization and cleanup."""
        logger.info("Initializing ArbitratorService for %s environment...", self._settings.env.value)

        try:
            self._api_client = self.init_api_client()
        except Exception:
            logger.exception("Failed to initialize Database API client. Client tracking will be disabled.")
            self._api_client = None

        async with httpx.AsyncClient(timeout=WaitingRoom.CHECKER_TIMEOUT, headers=self._checker_headers()) as client:
            self._http_client = client
            raw_capacity = getattr(self._settings, "queue_capacity", None)
            capacity = raw_capacity if isinstance(raw_capacity, int) else None
            self._waiting_room = WaitingRoom(
                client=client,
                build_request=self.build_checker_request,
                resolve_dispatch=self.resolve_dispatch,
                store_result=_store_checker_result,
                resolve_endpoint=lambda base_name: self._settings.checker_endpoints.get(base_name),
                streaming_dispatcher=send_checker_request_streaming,
                capacity=capacity,
            )
            self._scheduler_task = asyncio.create_task(self._waiting_room.scheduler_loop())
            logger.info("Service initialized successfully")

            try:
                yield
            finally:
                logger.info("Shutting down service...")
                if self._scheduler_task is not None:
                    self._scheduler_task.cancel()
                    try:
                        await self._scheduler_task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.exception("Scheduler task raised during shutdown")
                    self._scheduler_task = None
                self._waiting_room = None
                self._http_client = None
        await self._close_api_client()
        logger.info("Service shutdown complete")

    def create_app(self) -> FastAPI:
        """Build and return the FastAPI application with all routes registered."""
        self._version = self._read_version()
        app = FastAPI(
            title="Arbitrator Service API",
            description=_APP_DESCRIPTION,
            version=self._version,
            lifespan=self._lifespan,
            debug=self._settings.env == Environment.LOCAL,
            openapi_tags=[
                {"name": _TAG_SUBMISSION, "description": "Submit arbitration requests for execution."},
                {"name": _TAG_OBSERVATION, "description": "Observe in-flight or completed executions."},
                {
                    "name": _TAG_DISCOVERY,
                    "description": (
                        "Inspect available checkers, their dependency graph, and aggregated default configuration."
                    ),
                },
                {"name": _TAG_HEALTH, "description": "Service health and version metadata."},
            ],
        )
        self._app = app

        # Enforce the per-environment API key on inbound requests (no-op unless settings.active_api_key is set).
        install_api_key_auth(app, self._settings.active_api_key)

        # The request body model is resolved from the instance so overlays can supply a richer model. The
        # ``process_async`` handler is annotated with the base ``ArbitratorRequest`` for the static type checker, then
        # its runtime ``__annotations__`` are rebound to the concrete model and the route is registered explicitly (not
        # via the decorator) so FastAPI parses each request body against the overlay's model while mypy stays happy.
        request_model = self.request_model

        @app.get(
            "/checkers",
            tags=[_TAG_DISCOVERY],
            summary="List healthy checkers",
            response_model=CheckersResponse,
            responses={500: {"model": ApiErrorEnvelope, "description": "Internal error while polling checker health."}},
        )
        async def get_checkers(http_request: Request) -> JSONResponse:
            return await self._get_checkers(http_request)

        @app.get(
            "/dependency-graph",
            tags=[_TAG_DISCOVERY],
            summary="Get checker dependency graph",
            response_model=DependencyGraphResponse,
            responses={500: {"model": ApiErrorEnvelope, "description": "Internal error while computing the graph."}},
        )
        async def get_dependency_graph() -> JSONResponse:
            return await self._get_dependency_graph()

        @app.get(
            "/config",
            tags=[_TAG_DISCOVERY],
            summary="Get aggregated checker default configurations",
            response_model=ConfigResponse,
            responses={
                500: {"model": ApiErrorEnvelope, "description": "Internal error while aggregating configurations."}
            },
        )
        async def get_config(http_request: Request) -> JSONResponse:
            return await self._get_config(http_request)

        @app.get(
            "/health",
            tags=[_TAG_HEALTH],
            summary="Service health & version",
            response_model=HealthResponse,
        )
        async def health_check() -> JSONResponse:
            return await self._health_check()

        @app.get(
            "/metrics",
            tags=[_TAG_HEALTH],
            summary="Prometheus metrics (per-replica)",
            response_class=PlainTextResponse,
            responses={
                200: {
                    "description": (
                        "Prometheus exposition format (v0.0.4). Gauges reflect this replica's in-memory "
                        "waiting-room state."
                    ),
                    "content": {"text/plain": {"schema": {"type": "string"}}},
                }
            },
        )
        async def get_metrics() -> PlainTextResponse:
            return await self._get_metrics()

        async def process_async(request: ArbitratorRequest, http_request: Request) -> JSONResponse:
            return await self._process_async(request, http_request)

        # Rebind the runtime annotation to the overlay-provided concrete model so FastAPI parses the full request body
        # and then register the route explicitly.
        process_async.__annotations__["request"] = request_model
        app.post(
            "/process/async",
            status_code=status.HTTP_202_ACCEPTED,
            tags=[_TAG_SUBMISSION],
            summary="Submit an arbitration request asynchronously",
            response_model=ProcessAsyncResponse,
            responses={
                202: {
                    "model": ProcessAsyncResponse,
                    "description": "Request accepted and is now running in the background.",
                },
                422: {
                    "model": ExpiredInputUrlsErrorEnvelope,
                    "description": (
                        "One or more input URLs carry a presigned signature that has already expired. A terminal "
                        "``fail`` row IS written to ``arbitrator_executions`` and the response includes the "
                        "``request_id`` plus a per-URL breakdown under ``error.details``."
                    ),
                },
                503: {
                    "model": ApiErrorEnvelope,
                    "description": (
                        "Admission was rejected: the waiting room is at capacity, no healthy checkers are currently "
                        "available, or the database is unreachable. No ``arbitrator_executions`` row is written."
                    ),
                },
            },
        )(process_async)

        @app.get(
            "/executions/{request_id}",
            tags=[_TAG_OBSERVATION],
            summary="Get an execution progress snapshot",
            response_model=ExecutionSnapshotResponse,
            responses={
                404: {"model": ApiErrorEnvelope, "description": "No execution exists with the given ``request_id``."},
                502: {
                    "model": ApiErrorEnvelope,
                    "description": "Upstream Database REST API returned an unexpected error.",
                },
                503: {
                    "model": ApiErrorEnvelope,
                    "description": "Database is not available; snapshot cannot be fetched.",
                },
            },
        )
        async def get_execution_snapshot(
            request_id: int = Path(
                ...,
                description=(
                    "Database id of the arbitrator execution to observe. Issued by ``POST /process/async`` at submit "
                    "time."
                ),
                ge=1,
                examples=[42],
            ),
        ) -> JSONResponse:
            return await self._get_execution_snapshot(request_id)

        return app


def _collect_input_urls(request: ArbitratorRequest) -> list[tuple[str, str]]:
    """Return ``[(field_label, url), ...]`` for every fetchable URL on the request.

    Field labels mirror the request body's JSON path so error responses point clients directly at the input that needs
    to be regenerated.
    """
    urls: list[tuple[str, str]] = []
    if request.inputs.rds_hq_url:
        urls.append(("inputs.rds_hq_url", request.inputs.rds_hq_url))
    for camera_name, video_url in request.inputs.augmented_video_urls.items():
        urls.append((f"inputs.augmented_video_urls[{camera_name}]", video_url))
    for camera_name, video_url in (request.inputs.world_model_video_urls or {}).items():
        urls.append((f"inputs.world_model_video_urls[{camera_name}]", video_url))
    for camera_name, video_url in (request.inputs.original_video_urls or {}).items():
        urls.append((f"inputs.original_video_urls[{camera_name}]", video_url))
    return urls


def _find_expired_urls(request: ArbitratorRequest) -> list[dict[str, str]]:
    """Return a structured list of input URLs whose presigned signatures have expired.

    Unsigned URLs (plain ``https://`` without recognized signature query params, or ``s3://`` URIs) are ignored here
    — the storage provider re-presigns those at fetch time. URLs recognized as signed but with unparseable expiry
    parameters are *not* flagged: the rejection is reserved for definitively-expired cases so a malformed-but-fresh
    URL still has a chance to succeed downstream.
    """
    expired: list[dict[str, str]] = []
    for field_label, url in _collect_input_urls(request):
        info = inspect_signed_url(url)
        if info.is_signed and info.is_expired:
            expired.append(
                {
                    "field": field_label,
                    "scheme": info.signature_scheme or "unknown",
                    "expires_at": info.expires_at.isoformat() if info.expires_at else "unknown",
                    "detail": info.reason or "expired",
                }
            )
    return expired
