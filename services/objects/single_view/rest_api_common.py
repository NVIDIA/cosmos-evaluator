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
FastAPI application for the Objects Single-View Service.

This application provides a REST API for the Objects Single-View Service, providing both synchronous and streaming
endpoints for objects single-view processing.
"""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, asynccontextmanager
import ctypes
import ctypes.util
import logging
from pathlib import Path
import shutil
import tempfile
import time
from typing import Any
import zipfile

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
import onnxruntime as ort
import torch

from services import utils
from services.framework.auth import install_api_key_auth
from services.framework.concurrency import CapacityError, ConcurrencyLimiter
from services.framework.protocols.storage_provider import StorageProvider, StorageUrls
from services.framework.request_handlers.json_request_handler import RequestValidationError
from services.framework.response_formatters.json_response_formatter import JsonResponseFormatter
from services.framework.storage_providers.factory import (
    build_input_storage_provider,
    build_output_storage_provider,
)
from services.framework.streaming import accepted_event, completed_event, error_event, progress_pump
from services.objects.single_view.models import (
    ObjectsCloudRequest,
    ObjectsCloudResult,
    ObjectsRequest,
    ObjectsResult,
)
from services.objects.single_view.service import ObjectsService
from services.objects.single_view.settings import get_settings
from utils.environment import Environment

# Get settings instance
settings = get_settings()

# Create logger
logger = logging.getLogger(__name__)

# Global service instance
service: ObjectsService | None = None

# Long-lived storage providers for input downloads and output uploads. Both are
# constructed once at lifespan startup and reused for every request so the boto3
# client / connection pool is shared. The per-request key prefix is concatenated
# into the key passed to ``store_file`` rather than baked into the provider.
input_storage_provider: StorageProvider | None = None
output_storage_provider: StorageProvider | None = None
_storage_stack: AsyncExitStack | None = None

# Dedicated /process capacity limit. Requests over this limit are rejected immediately.
_limiter: ConcurrencyLimiter = ConcurrencyLimiter(settings.process_concurrency_limit)


def _verify_model_devices(device: str) -> None:
    """Fail fast at startup when configured for CUDA but the GPU stack is unavailable.

    Enforced only when ``device == "cuda"`` (the production default). CWIP runs on torch and SegFormer on onnxruntime -
    two independent CUDA stacks - and ``checks/utils/onnx.get_inference_session`` silently falls back to
    ``CPUExecutionProvider`` on any CUDA error, so torch reporting CUDA does not imply SegFormer is on GPU. A silent CPU
    fallback would be 10-100x slower and push activation tensors back into host RAM so check both backends and raise.
    Skipped when ``device == "cpu"`` so CPU-only dev/test deployments (``OBJECTS_MODEL_DEVICE=cpu``) start normally.
    """
    if device != "cuda":
        return

    if not torch.cuda.is_available():
        raise RuntimeError("OBJECTS_MODEL_DEVICE=cuda but CUDA is unavailable for CWIP (torch).")

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(
            "OBJECTS_MODEL_DEVICE=cuda but CUDAExecutionProvider is unavailable for SegFormer (onnxruntime)."
        )


def _release_freed_heap() -> None:
    """Best-effort return of freed heap memory to the OS via glibc ``malloc_trim``.

    Each request allocates large transient CPU buffers (CWIP patch logits, native-resolution index maps, etc.). glibc
    keeps freed chunks in its per-thread arenas instead of returning them to the OS, which manifests as a steady RSS
    climb across requests in this long-lived process. Calling ``malloc_trim(0)`` after each request - together with
    ``MALLOC_ARENA_MAX`` set in the service image env - hands that memory back. This is a no-op on non-glibc platforms
    (e.g. macOS dev machines), where the C library has no ``malloc_trim`` symbol.
    """
    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        return
    try:
        libc = ctypes.CDLL(libc_name)
        malloc_trim = libc.malloc_trim
    except (OSError, AttributeError):
        # Non-glibc libc (musl, macOS) has no malloc_trim symbol; nothing to do.
        return
    try:
        malloc_trim(0)
    except OSError as exc:
        logger.debug("malloc_trim(0) failed: %s", exc)


async def _process_request(
    api_request: ObjectsCloudRequest,
) -> tuple[ObjectsRequest, Path]:
    """Downloads/resolves input files and prepares the request for processing.

    Args:
        api_request: Request object containing cloud storage URLs or local file paths

    Returns:
        Tuple of (internal_request, temp_dir) where temp_dir should be cleaned up after processing
    """
    # Create a temporary directory for this request
    temp_dir = Path(tempfile.mkdtemp(prefix="objects_"))

    logger.info("Processing request using temp directory: %s", temp_dir)
    try:
        if not input_storage_provider:
            logger.error("Input storage provider not initialized")
            raise ValueError("Input storage provider not initialized")

        # Download the RDS HQ zip, augmented video, and (optionally) world video concurrently -- they
        # are independent inputs fetched from the same storage provider, so there is no reason to pay
        # their download latency sequentially.
        rds_hq_zip_path = temp_dir / "rds_hq.zip"
        video_path = temp_dir / "generated_video.mp4"
        world_video_download_path = temp_dir / "world_video.mp4"

        downloads = [
            input_storage_provider.download_from_url(api_request.rds_hq_url, rds_hq_zip_path),
            input_storage_provider.download_from_url(api_request.augmented_video_url, video_path),
        ]
        if api_request.world_model_video_url:
            downloads.append(
                input_storage_provider.download_from_url(api_request.world_model_video_url, world_video_download_path)
            )
        await asyncio.gather(*downloads)

        world_video_path: str | None = str(world_video_download_path) if api_request.world_model_video_url else None

        # Extract RDS HQ zip file
        rds_hq_extracted_path = temp_dir / "rds_hq_extracted"
        logger.info("Extracting RDS HQ zip to %s", rds_hq_extracted_path)
        with zipfile.ZipFile(rds_hq_zip_path, "r") as zip_ref:
            for info in zip_ref.infolist():
                if ".." in info.filename or info.filename.startswith("/"):
                    raise ValueError(f"Zip file contains unsafe path: {info.filename}")
            zip_ref.extractall(rds_hq_extracted_path)

        # If the zip contained a single wrapper directory, descend into it so
        # the expected RDS-HQ layout (all_object_info/, pose/, …) is at the top level.
        top_entries = list(rds_hq_extracted_path.iterdir())
        if len(top_entries) == 1 and top_entries[0].is_dir():
            rds_hq_extracted_path = top_entries[0]

        # Extract clip ID from the tar files
        clip_id = utils.extract_clip_id(rds_hq_extracted_path)

        # Create the internal request object
        internal_request = ObjectsRequest(
            input_data_path=str(rds_hq_extracted_path),
            clip_id=clip_id,
            camera_name=api_request.camera_name,
            video_path=str(video_path),
            world_video_path=world_video_path,
            config=api_request.config,
            model_device=settings.model_device,
            verbose=api_request.verbose,
            trial_frames=api_request.trial_frames,
            output_storage_prefix=api_request.output_storage_prefix,
        )

        return internal_request, temp_dir

    except Exception:
        logger.exception("Error processing request")
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
            logger.info("Cleaned up temp directory: %s", temp_dir)
        raise


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
    """Application lifespan manager for service initialization and cleanup.

    Args:
        _: FastAPI application instance
    """
    global service, input_storage_provider, output_storage_provider, _storage_stack

    # Startup
    logger.info("Initializing ObjectsService for %s environment...", settings.env.value)

    # Fail fast before doing any other startup work if the configured device is CUDA but the GPU stack (torch for CWIP,
    # onnxruntime for SegFormer) is unavailable. Silently degrading to CPU is far worse than crashing (it is 10-100x
    # slower)
    _verify_model_devices(settings.model_device)

    service = ObjectsService()

    _storage_stack = AsyncExitStack()
    input_storage_provider = await _storage_stack.enter_async_context(build_input_storage_provider(settings))
    output_storage_provider = await _storage_stack.enter_async_context(build_output_storage_provider(settings))

    logger.info("Service initialized successfully")

    try:
        yield
    finally:
        # Shutdown
        logger.info("Shutting down service...")
        await _storage_stack.aclose()
        input_storage_provider = None
        output_storage_provider = None
        _storage_stack = None
        logger.info("Service shutdown complete")


# Create FastAPI application
app = FastAPI(
    title="Objects Single-View Service API",
    description="REST API for objects single-view analysis using computer vision and world model data",
    version=utils.get_contents_from_runfile("services/objects/single_view/version.txt"),
    lifespan=lifespan,
    debug=settings.env == Environment.LOCAL,  # Enable debug in local
)

# Enforce the per-environment API key (no-op unless settings.active_api_key is set).
install_api_key_auth(app, settings.active_api_key)

# Initialize response formatters
json_formatter = JsonResponseFormatter()


@app.get("/health")
async def health_check() -> JSONResponse:
    """Health check endpoint."""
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
async def process(request: ObjectsCloudRequest) -> JSONResponse:
    """
    Process objects analysis (synchronous).

    This endpoint processes a complete clip and returns the final results.
    Use this for smaller clips or when you don't need progress updates.

    Args:
        request: Request object containing the request body

    Returns:
        JSONResponse containing the result of the objects analysis

    Raises:
        RequestValidationError: If the request is invalid
        ValueError: If the input is invalid
        Exception: If there is an error processing the request
    """
    if not service:
        logger.error("Service not initialized")
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    try:
        async with _limiter.slot():
            return await _run_process(request)
    except CapacityError as e:
        logger.warning("Rejecting /process request because capacity is full (%s)", e)
        return await json_formatter.format_error(
            Exception("Objects /process is at capacity. Please retry."),
            status_code=503,
        )


async def _run_process(request: ObjectsCloudRequest) -> JSONResponse:
    """Execute objects processing after a concurrency slot has been acquired."""
    assert service is not None
    start_time = time.perf_counter()
    temp_dir: Path | None = None

    local_request: ObjectsRequest | None = None
    result: ObjectsResult | None = None

    logger.info("Processing ObjectsCloudRequest")
    try:
        local_request, temp_dir = await _process_request(request)

        # Validate objects service input
        logger.info("Validating objects service input: %s", local_request)
        await service.validate_input(local_request)

        logger.info("Processing objects...")
        result = await service.process(local_request)

        response_data = await _build_response_data(request, result)

        logger.debug("Processed frames: %s, Total video frames: %s", result.processed_frames, result.total_video_frames)
        processing_rate = (
            f"{(100.0 * result.processed_frames / result.total_video_frames):.1f}%"
            if result.total_video_frames > 0
            else "null"
        )

        duration_ms = (time.perf_counter() - start_time) * 1000
        logger.info("Sending response for clip ID: %s", result.clip_id)
        return await json_formatter.format_success(
            data=response_data, metadata={"processing_rate": processing_rate, "duration_ms": duration_ms}
        )

    except Exception as e:
        duration_ms = (time.perf_counter() - start_time) * 1000
        metadata = {"duration_ms": duration_ms}
        if isinstance(e, RequestValidationError):
            logger.exception("Request validation error")
            return await json_formatter.format_error(e, status_code=400, metadata=metadata)
        elif isinstance(e, ValueError):
            logger.exception("Value error")
            return await json_formatter.format_error(e, status_code=422, metadata=metadata)
        else:
            logger.exception("Processing error")
            return await json_formatter.format_error(e, status_code=500, metadata=metadata)
    finally:
        if temp_dir and temp_dir.exists():
            try:
                shutil.rmtree(temp_dir)
                logger.info("Cleaned up temp directory: %s", temp_dir)
            except OSError as cleanup_error:
                logger.warning("Error cleaning up temp directory: %s", cleanup_error)

        if result:
            await service.cleanup(Path(result.output_dir))

        # Hand the request's freed transient buffers back to the OS so RSS does not creep up across requests in this
        # long-lived process. Run off the event loop since malloc_trim can walk the heap for a few ms after a large
        # clip. Guard the await so a trim failure in this finally stays best-effort and cannot mask the request's
        # original outcome.
        try:
            await asyncio.to_thread(_release_freed_heap)
        except Exception:
            logger.debug("heap trim failed", exc_info=True)


async def _build_response_data(request: ObjectsCloudRequest, result: ObjectsResult) -> dict[str, Any]:
    """Upload outputs to storage and return the serialised cloud result.

    The storage layout is::

        [<output_storage_prefix>/]<clip_id>.<dynamic|static>.objects[.results].<ext>

    Deliberately flat and stable (no per-camera subfolder, no per-invocation uuid) rather than upstream
    cosmos-evaluator's ``objects_single_view/<camera_name>/<file_stem>.<uuid>.<ext>`` layout, so that:

    - re-running the same clip/camera overwrites the previous run's files at the same key instead of
      accumulating an ever-growing set of differently-hashed videos with no reliable way to tell which
      one is current (the consumer here has no last-modified metadata to sort by);
    - the key is predictable without listing the bucket.

    This assumes the caller always passes a ``output_storage_prefix`` already scoped to a single camera
    (true for this deployment's only caller) and never runs another checker type (hallucination,
    attribute_verification) against that same prefix -- upstream's ``camera_name`` segment exists
    specifically to avoid that collision. Two genuinely concurrent runs for the same clip+camera will
    race and last-write-wins, which is acceptable for a debug/viz artifact.

    The provider's ``make_key_prefix`` owns the per-backend slash semantics: in cloud mode ``output_storage_prefix``
    is treated as a key prefix and leading slashes are stripped; in local mode it may be an absolute filesystem path
    that anchors uploads at the filesystem root.
    """
    if not output_storage_provider:
        raise ValueError("Output storage provider not initialized")

    prefix = output_storage_provider.make_key_prefix(request.output_storage_prefix)
    output_dir_path = Path(result.output_dir)

    results_json_outputs: dict[str, tuple[Path, str]] = {
        "objects.dynamic": (
            output_dir_path / f"{result.clip_id}.dynamic.objects.results.json",
            f"{prefix}{result.clip_id}.dynamic.objects.results.json",
        ),
        "objects.static": (
            output_dir_path / f"{result.clip_id}.static.objects.results.json",
            f"{prefix}{result.clip_id}.static.objects.results.json",
        ),
    }

    viz_video_outputs: dict[str, tuple[Path, str]] = {
        "objects.dynamic": (
            output_dir_path / f"{result.clip_id}.dynamic.objects.mp4",
            f"{prefix}{result.clip_id}.dynamic.objects.mp4",
        ),
        "objects.static": (
            output_dir_path / f"{result.clip_id}.static.objects.mp4",
            f"{prefix}{result.clip_id}.static.objects.mp4",
        ),
    }

    async def _upload_if_present(
        local_path: Path, storage_key: str, content_type: str, description: str
    ) -> StorageUrls | None:
        """Upload one output file, or return None (with a warning) if it wasn't produced."""
        if not local_path.exists():
            logger.warning("%s not found at: %s\nSkipping upload.", description, local_path)
            return None
        assert output_storage_provider is not None
        return await output_storage_provider.store_file(local_path, storage_key, content_type)

    # All (up to 4) output files are independent uploads to the same storage provider -- fire them
    # concurrently instead of paying their upload latency one at a time.
    results_json_keys = list(results_json_outputs.keys())
    viz_video_keys = list(viz_video_outputs.keys())
    upload_results = await asyncio.gather(
        *(
            _upload_if_present(local_path, storage_key, "application/json", "Results JSON")
            for local_path, storage_key in results_json_outputs.values()
        ),
        *(
            _upload_if_present(local_path, storage_key, "video/mp4", "Visualization video")
            for local_path, storage_key in viz_video_outputs.values()
        ),
    )
    num_json = len(results_json_keys)
    results_json_storage_urls: dict[str, StorageUrls] = {
        key: urls for key, urls in zip(results_json_keys, upload_results[:num_json]) if urls is not None
    }
    viz_video_storage_urls: dict[str, StorageUrls] = {
        key: urls for key, urls in zip(viz_video_keys, upload_results[num_json:]) if urls is not None
    }

    cloud_result = ObjectsCloudResult(
        **result.model_dump(),
        results_json_presigned_urls={
            key: urls.presigned for key, urls in results_json_storage_urls.items() if urls.presigned
        },
        results_json_urls={key: urls.raw for key, urls in results_json_storage_urls.items() if urls.raw},
        visualizations_presigned_urls={
            key: urls.presigned for key, urls in viz_video_storage_urls.items() if urls.presigned
        },
        visualizations_urls={key: urls.raw for key, urls in viz_video_storage_urls.items() if urls.raw},
    )

    return cloud_result.model_dump(mode="json")


@app.post("/process/stream", response_model=None)
async def process_stream(request: ObjectsCloudRequest) -> StreamingResponse | JSONResponse:
    """
    Process objects analysis (streaming).

    Immediately returns an NDJSON stream. The first event is 'accepted' once a concurrency slot is reserved; the final
    event is 'completed' (with results) or 'error'. Returns HTTP 503 without streaming if the service is at capacity.
    """
    if not service:
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    async def event_stream() -> AsyncGenerator[str]:
        assert service is not None
        temp_dir: Path | None = None
        result: ObjectsResult | None = None
        yield accepted_event()

        async def _pipeline() -> dict[str, Any]:
            nonlocal temp_dir, result
            local_request, temp_dir = await _process_request(request)
            await service.validate_input(local_request)
            result = await service.process(local_request)
            return await _build_response_data(request, result)

        work = asyncio.create_task(_pipeline())
        try:
            async for ev in progress_pump(work, interval=30.0):
                yield ev
            response_data = await work
            yield completed_event(response_data)
        except Exception as e:
            logger.exception("Stream processing error")
            yield error_event(str(e))
        finally:
            if temp_dir and temp_dir.exists():
                try:
                    shutil.rmtree(temp_dir)
                    logger.info("Cleaned up temp directory: %s", temp_dir)
                except OSError as cleanup_error:
                    logger.warning("Error cleaning up temp directory: %s", cleanup_error)
            if result:
                await service.cleanup(Path(result.output_dir))

            # Hand the request's freed transient buffers back to the OS so RSS does not creep up across requests in this
            # long-lived process. Run off the event loop since malloc_trim can walk the heap for a few ms after a large
            # clip. Guard the await so a trim failure in this finally stays best-effort and cannot mask the request's
            # original outcome.
            try:
                await asyncio.to_thread(_release_freed_heap)
            except Exception:
                logger.debug("heap trim failed", exc_info=True)

    try:
        stream_gen = await _limiter.slot_for_stream(event_stream())
    except CapacityError as e:
        logger.warning("Rejecting /process/stream request because capacity is full (%s)", e)
        return await json_formatter.format_error(
            Exception("Objects /process/stream is at capacity. Please retry."),
            status_code=503,
        )
    return StreamingResponse(stream_gen, media_type="application/x-ndjson")


@app.get("/config")
async def get_default_config() -> JSONResponse:
    """
    Get the default configuration for object processing.

    This endpoint provides the default configuration for object processing.
    """
    if not service:
        return await json_formatter.format_error(Exception("Service not initialized"), status_code=503)

    default_config = await service.get_default_config()

    return await json_formatter.format_success(
        {
            "default_config": default_config,
            "description": "Default configuration for object processing",
        }
    )
