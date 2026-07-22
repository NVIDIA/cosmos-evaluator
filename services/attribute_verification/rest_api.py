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
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging
import os
import time
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse

from checks.utils.multistorage import setup_msc_config
from services import utils
from services.attribute_verification.models import (
    AttributeVerificationCloudRequest,
    AttributeVerificationRequest,
)
from services.attribute_verification.service import AttributeVerificationService
from services.attribute_verification.settings import get_settings
from services.framework.concurrency import CapacityError, ConcurrencyLimiter
from services.framework.response_formatters.json_response_formatter import JsonResponseFormatter
from services.framework.streaming import accepted_event, completed_event, error_event, progress_pump
from services.settings_base import LOG_FORMAT, LogLevel, build_log_config
from utils.environment import Environment

settings = get_settings()

# Create logger
logger = logging.getLogger("rest_api")

# Global service instance
service: AttributeVerificationService | None = None
_limiter: ConcurrencyLimiter = ConcurrencyLimiter(settings.process_concurrency_limit)

log_level: LogLevel = LogLevel.INFO


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Application lifespan manager for service initialization and cleanup.

    Args:
        _: FastAPI application instance
    """
    global service

    # Startup
    logger.info("Initializing Attribute Verification Service for %s environment...", settings.env.value)

    service = AttributeVerificationService(verbose=log_level.value)
    setup_msc_config(os.environ.get("MULTISTORAGECLIENT_CONFIGURATION"))

    logger.info("Service initialized successfully")

    yield

    # Shutdown
    logger.info("Shutting down service...")
    logger.info("Service shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Attribute Verification Service API",
    description="REST API for attribute verification",
    version=utils.get_contents_from_runfile("services/attribute_verification/version.txt"),
    lifespan=lifespan,
    debug=settings.env == Environment.LOCAL,  # Enable debug in local
)

json_formatter = JsonResponseFormatter()


def _to_local_request(request: AttributeVerificationCloudRequest) -> AttributeVerificationRequest:
    """Map the URL-based cloud request onto the local-path request.

    The processor downloads remote inputs itself via ``multistorageclient``, so the URL flows straight into the
    local-path field without a separate transport download step.
    """
    return AttributeVerificationRequest(
        clip_id=request.clip_id,
        augmented_video_path=request.augmented_video_url,
        config=request.config,
        verbose=request.verbose,
        output_storage_prefix=request.output_storage_prefix,
    )


@app.get("/health")
async def health_check() -> JSONResponse:
    """Health check endpoint."""
    if not service:
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    return await json_formatter.format_success(
        {
            "service": app.title,
            "status": "healthy",
            "version": app.version,
            "git_sha": utils.get_git_sha(),
            "environment": settings.env.value,
        }
    )


@app.post("/process", response_model=dict[str, Any])
async def process(request: AttributeVerificationCloudRequest) -> JSONResponse:
    """
    Process attribute verification (synchronous).

    This endpoint processes a complete clip and returns the final results.
    Use this for smaller clips or when you don't need progress updates.

    Args:
        request: Request object containing the request body
    """
    if not service:
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    start_time = time.perf_counter()
    local_request = _to_local_request(request)
    try:
        async with _limiter.slot():
            try:
                # Validate attribute verification service input. Log only non-sensitive identifiers at INFO to avoid
                # emitting presigned URLs / configs that may contain auth tokens; full request bodies stay at DEBUG.
                logger.info(
                    "Validating attribute verification service input: clip_id=%s verbose=%s",
                    request.clip_id,
                    request.verbose,
                )
                logger.debug("AttributeVerificationCloudRequest payload: %s", request)
                await service.validate_input(local_request)
            except ValueError as e:
                # ``validate_input`` raises ``ValueError`` for genuine bad input (the framework's validation contract);
                # map only those to 400. Any other failure here is unexpected (storage/network/etc.) and is a server
                # error, so it is surfaced as 500 rather than being mislabeled as a client error.
                logger.exception("Attribute verification input validation failed")
                return await json_formatter.format_error(e, status_code=400)
            except Exception as e:
                logger.exception("Unexpected error while validating attribute verification input")
                return await json_formatter.format_error(e, status_code=500)
            try:
                result = await service.process(local_request)
            except HTTPException as e:
                return await json_formatter.format_error(Exception(e.detail), status_code=e.status_code)
            except Exception as e:
                logger.exception("Attribute verification processing failed")
                return await json_formatter.format_error(e, status_code=500)

            duration_ms = (time.perf_counter() - start_time) * 1000
            return await json_formatter.format_success(
                data=result.model_dump(mode="json"), metadata={"duration_ms": duration_ms}
            )
    except CapacityError as e:
        logger.warning("Rejecting /process request because capacity is full (%s)", e)
        response = await json_formatter.format_error(
            Exception("Service is at capacity. Please retry."),
            status_code=503,
        )
        response.headers["Retry-After"] = "1"
        return response


@app.post("/process/stream", response_model=None)
async def process_stream(request: AttributeVerificationCloudRequest) -> StreamingResponse | JSONResponse:
    """
    Process attribute verification (streaming).

    Immediately returns an NDJSON stream. The first event is 'accepted' once a concurrency slot is reserved; the final
    event is 'completed' (with results) or 'error'. Returns HTTP 503 without streaming if the service is at capacity.
    """
    if not service:
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    local_request = _to_local_request(request)

    async def event_stream() -> AsyncGenerator[str]:
        assert service is not None
        yield accepted_event()

        async def _pipeline() -> dict[str, Any]:
            await service.validate_input(local_request)
            result = await service.process(local_request)
            return result.model_dump(mode="json")

        work = asyncio.create_task(_pipeline())
        try:
            async for ev in progress_pump(work, interval=30.0):
                yield ev
            response_data = await work
            yield completed_event(response_data)
        except asyncio.CancelledError:
            # Client disconnect / generator teardown: never swallow cancellation — propagate after the finally block
            # has cancelled and awaited the in-flight pipeline task below.
            raise
        except Exception as e:
            logger.exception("Stream processing error")
            yield error_event(str(e))
        finally:
            # Ensure the background pipeline never outlives the stream: cancel and await it if it is still running
            # (e.g. client disconnect mid-processing), suppressing the resulting cancellation.
            if not work.done():
                work.cancel()
                try:
                    await work
                except asyncio.CancelledError:
                    pass

    try:
        stream_gen = await _limiter.slot_for_stream(event_stream())
    except CapacityError as e:
        logger.warning("Rejecting /process/stream request because capacity is full (%s)", e)
        response = await json_formatter.format_error(
            Exception("Service is at capacity. Please retry."),
            status_code=503,
        )
        response.headers["Retry-After"] = "1"
        return response
    return StreamingResponse(stream_gen, media_type="application/x-ndjson")


@app.get("/config")
async def get_default_config() -> JSONResponse:
    """
    Get the default configuration for attribute verification.

    This endpoint provides the default configuration for attribute verification.
    """
    if not service:
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    default_config = await service.get_default_config()

    return await json_formatter.format_success(
        {"default_config": default_config, "description": "Default configuration for attribute verification processing"}
    )


if __name__ == "__main__":
    import argparse

    import uvicorn

    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Run the Attribute Verification API")
    parser.add_argument("--host", default=os.getenv("UVICORN_HOST", "0.0.0.0"), help="Host to bind to")
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("UVICORN_PORT", "8080")),
        choices=range(1, 65536),
        help="Port to bind to",
        metavar="[1-65535]",
    )
    parser.add_argument(
        "--log-level",
        default=settings.log_level.value,
        choices=[log_level.value for log_level in LogLevel],
        help="Log level",
    )

    args = parser.parse_args()

    # log_level is a module global the lifespan reads to set the service's verbosity, so keep it assigned here.
    log_level = LogLevel(args.log_level)
    logging.basicConfig(level=log_level.value, format=LOG_FORMAT)
    logger.info("Starting Attribute Verification API on %s:%s", args.host, args.port)
    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level=args.log_level.lower(),
        log_config=build_log_config(log_level.value),
    )
