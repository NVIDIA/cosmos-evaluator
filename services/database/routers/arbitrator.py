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

"""Endpoints for the arbitrator database tables.

Covers ``arbitrator_executions``, ``checker_executions``, and ``clients``.

Read endpoints require a read key (or admin key).
Write endpoints require the admin key.
"""

from datetime import datetime
import logging
from typing import Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from services.database.auth import require_admin_key
from services.database.service import DatabaseService, PoolUnavailableError
from services.framework.response_formatters.json_response_formatter import JsonResponseFormatter

logger = logging.getLogger(__name__)
router = APIRouter(tags=["arbitrator"])
json_formatter = JsonResponseFormatter()


def _get_service(request: Request) -> DatabaseService:
    return request.app.state.service


@router.get("/arbitrator-executions/{request_id}")
async def get_execution(request_id: int, request: Request) -> JSONResponse:
    """Get a single arbitrator execution by request_id."""
    service = _get_service(request)
    result = await service.get_execution(request_id)
    if not result:
        return await json_formatter.format_error(ValueError(f"Execution {request_id} not found"), status_code=404)
    return await json_formatter.format_success(result)


@router.get("/arbitrator-executions/{request_id}/checker-executions")
async def get_checker_executions_for_request(request_id: int, request: Request) -> JSONResponse:
    """List all checker_executions rows for a given arbitrator request_id.

    Used by the arbitrator's ``GET /executions/{request_id}`` snapshot endpoint
    to assemble the per-checker progress array. Rows are ordered by start_time.
    """
    service = _get_service(request)
    results = await service.get_checker_executions_for_request(request_id)
    return await json_formatter.format_success(results)


# ── write endpoints (require admin key) ───────────────────────────


class RecordClientRequest(BaseModel):
    ip_address: str
    name: str | None = None
    description: str | None = None


class CreateExecutionRequest(BaseModel):
    client_id: int
    request_json: dict
    version: str
    commit_sha: str
    metadata: dict | None = None


class UpdateExecutionRequest(BaseModel):
    """Update payload for ``arbitrator_executions``.

    ``status`` is one of the four lifecycle values ``queued`` / ``in_progress`` / ``success`` /
    ``fail`` (see ``cosmos_eval/database/schemas/orchestration.sql``). ``response_json`` and ``duration_ms`` are
    populated together on the terminal transitions written by ``ExecutionRecord.complete()`` /
    ``fail()``; the ``in_progress`` flip from ``ExecutionRecord.dispatched()`` writes ``status``
    only.
    """

    status: Literal["queued", "in_progress", "success", "fail"]
    response_json: dict | None = None
    duration_ms: int | None = None


class CreateCheckerExecutionRequest(BaseModel):
    request_id: int
    checker_name: str
    request_json: dict
    version: str = ""
    commit_sha: str = ""
    # Full RDS camera stream id for per-camera fan-out checkers (single-view,
    # egomotion, vlm). NULL for non-parameterized checkers (multi-view).
    camera_name: str | None = None


class UpdateCheckerExecutionRequest(BaseModel):
    """Update payload for ``checker_executions``.

    All fields are optional so callers can refine just the columns they actually need to change.
    Two distinct shapes are supported by the underlying service:

    - **Terminal update** (``record.complete()`` / ``fail()`` / ``timeout()`` / ``skipped()``) —
      ``status`` together with at least one of ``response_json`` / ``duration_ms`` /
      ``error_message`` / ``output_metadata``. Stamps ``end_time = NOW()`` server-side.
    - **Partial update** (``record.queued()`` / ``record.dispatched()`` /
      ``record.accepted()``) — any subset of ``status`` and/or ``start_time`` without the
      terminal-payload columns. Touches only the requested columns; ``end_time`` /
      ``response_json`` / ``duration_ms`` are left intact.

    ``status`` accepts the seven lifecycle values ``queued`` / ``dispatched`` / ``in_progress`` /
    ``success`` / ``fail`` / ``timeout`` / ``skipped``. ``start_time`` is overwritten via
    ``record.accepted()`` to the moment the checker actually began processing (replacing the
    coarse row-insertion placeholder) so SQL postmortems can compute end-to-end timing
    accurately.
    """

    status: Literal["queued", "dispatched", "in_progress", "success", "fail", "timeout", "skipped"] | None = None
    response_json: dict | None = None
    duration_ms: int | None = None
    error_message: str | None = None
    output_metadata: dict | None = None
    start_time: datetime | None = None


@router.post("/clients", dependencies=[Depends(require_admin_key)], status_code=201)
async def record_client(body: RecordClientRequest, request: Request) -> JSONResponse:
    """Upsert a client record by IP address."""
    service = _get_service(request)
    result = await service.record_client(body.ip_address, name=body.name, description=body.description)
    if not result:
        return await json_formatter.format_error(ValueError("Database pool not available"), status_code=503)
    response = await json_formatter.format_success(result)
    response.status_code = 201
    return response


@router.post("/arbitrator-executions", dependencies=[Depends(require_admin_key)], status_code=201)
async def create_execution(body: CreateExecutionRequest, request: Request) -> JSONResponse:
    """Create a new arbitrator execution record with 'queued' status."""
    service = _get_service(request)
    request_id = await service.create_execution(
        client_id=body.client_id,
        request_json=body.request_json,
        version=body.version,
        commit_sha=body.commit_sha,
        metadata=body.metadata,
    )
    if request_id is None:
        return await json_formatter.format_error(ValueError("Database pool not available"), status_code=503)
    response = await json_formatter.format_success({"request_id": request_id})
    response.status_code = 201
    return response


@router.put("/arbitrator-executions/{request_id}", dependencies=[Depends(require_admin_key)])
async def update_execution(request_id: int, body: UpdateExecutionRequest, request: Request) -> JSONResponse:
    """Update an arbitrator execution's status, response, and duration."""
    service = _get_service(request)
    try:
        updated = await service.update_execution(
            request_id=request_id,
            status=body.status,
            response_json=body.response_json,
            duration_ms=body.duration_ms,
        )
    except PoolUnavailableError as exc:
        return await json_formatter.format_error(exc, status_code=503)
    if not updated:
        return await json_formatter.format_error(ValueError(f"Execution {request_id} not found"), status_code=404)
    return await json_formatter.format_success({"request_id": request_id, "status": body.status})


@router.post("/checker-executions", dependencies=[Depends(require_admin_key)], status_code=201)
async def create_checker_execution(body: CreateCheckerExecutionRequest, request: Request) -> JSONResponse:
    """Create a new checker execution record with 'queued' status."""
    service = _get_service(request)
    execution_id = await service.create_checker_execution(
        request_id=body.request_id,
        checker_name=body.checker_name,
        request_json=body.request_json,
        version=body.version,
        commit_sha=body.commit_sha,
        camera_name=body.camera_name,
    )
    if execution_id is None:
        return await json_formatter.format_error(ValueError("Database pool not available"), status_code=503)
    response = await json_formatter.format_success({"execution_id": execution_id})
    response.status_code = 201
    return response


@router.put("/checker-executions/{execution_id}", dependencies=[Depends(require_admin_key)])
async def update_checker_execution(
    execution_id: int, body: UpdateCheckerExecutionRequest, request: Request
) -> JSONResponse:
    """Update a checker execution.

    All body fields are optional so a single call can refine just one column. Streaming checkers send
    ``{"start_time": "..."}`` from their accepted-event handler to overwrite the placeholder dispatch-moment
    timestamp with the actual acceptance moment.
    """
    service = _get_service(request)
    try:
        updated = await service.update_checker_execution(
            execution_id=execution_id,
            status=body.status,
            response_json=body.response_json,
            duration_ms=body.duration_ms,
            error_message=body.error_message,
            output_metadata=body.output_metadata,
            start_time=body.start_time,
        )
    except PoolUnavailableError as exc:
        return await json_formatter.format_error(exc, status_code=503)
    if not updated:
        return await json_formatter.format_error(
            ValueError(f"Checker execution {execution_id} not found"), status_code=404
        )
    return await json_formatter.format_success({"execution_id": execution_id, "status": body.status})
