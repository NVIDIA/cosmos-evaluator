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

from collections.abc import Iterable, Iterator, Sequence
import enum
import logging
import os
import random
import subprocess
import threading
import time
from typing import IO, Any, TypedDict, cast

import cv2
import numpy as np
import torch
import torch.distributed as dist
from torchcodec.decoders import VideoDecoder
from torchvision.transforms import v2
from tqdm import tqdm

# Cached NVDEC (GPU) decode status for torchcodec: None = not tested, True = NVDEC works,
# False = NVDEC unusable so use CPU decoding for the rest of the process. Guarded by ``_nvdec_lock`` because the
# check-then-act probe/latch runs from concurrent service threads (decode work is dispatched via run_in_executor).
_nvdec_usable: bool | None = None
_nvdec_lock = threading.Lock()

logger = logging.getLogger(__name__)


class WorldCameraVideoPairSampleMethod(enum.StrEnum):
    """How to pick frame indices along a timeline (single stream or logical paired timeline)."""

    UNIFORM = "uniform"
    RANDOM = "random"
    FIRST = "first"
    LAST = "last"
    MIDDLE = "middle"
    MIXED = "mixed"


class WorldCameraVideoPairResult(TypedDict):
    """Structured return from :func:`preprocess_world_camera_video_pair` and
    :func:`_preprocess_camera_only_with_black_world`.

    Fields:
        world_video: World stream frames, shape ``(N, C, H, W)``, dtype float in ``[0, 1]`` before transforms.
        camera_video: Camera stream frames, same shape convention as ``world_video``.
        world_fps: Reported frames per second of the world video.
        camera_fps: Reported frames per second of the camera video.
        num_frames: Number of frames after sampling (``N``).
        camera_frame_indices: Decoder indices used for the camera stream.
        world_frame_indices: Decoder indices used for the world stream.
    """

    world_video: torch.Tensor
    camera_video: torch.Tensor
    world_fps: float
    camera_fps: float
    num_frames: int
    camera_frame_indices: list[int]
    world_frame_indices: list[int]


def _normalize_sample_method(
    sample_method: str | WorldCameraVideoPairSampleMethod,
) -> WorldCameraVideoPairSampleMethod:
    """Coerce a sampling method string or enum member to :class:`WorldCameraVideoPairSampleMethod`.

    Args:
        sample_method: Enum member or string matching a member value (e.g. ``"uniform"``).

    Returns:
        The corresponding :class:`WorldCameraVideoPairSampleMethod` member.

    Raises:
        ValueError: If ``sample_method`` is not a valid enum value.
    """
    if isinstance(sample_method, WorldCameraVideoPairSampleMethod):
        return sample_method
    return WorldCameraVideoPairSampleMethod(sample_method)


def _open_torchcodec_decoder(path: str) -> VideoDecoder:
    """Open a torchcodec :class:`~torchcodec.decoders.VideoDecoder`, preferring NVDEC then falling back to CPU.

    Uses GPU (NVDEC) decoding when a CUDA device is available and NVDEC has not already been marked unusable for
    this process. On the first GPU open it sanity-decodes frame ``0`` to validate the pipeline; if that (or the
    open itself) raises, the process-global ``_nvdec_usable`` flag latches to ``False`` and decoding falls back to
    ``device="cpu"`` for this and all subsequent opens.

    Args:
        path: Filesystem path to the video file.

    Returns:
        A :class:`~torchcodec.decoders.VideoDecoder` bound to the GPU (NVDEC) or CPU backend.
    """
    global _nvdec_usable
    # Hold the lock across the decision, one-time probe, and latch so reads/writes of ``_nvdec_usable`` stay
    # consistent across threads. This serializes only decoder *construction* (and the first-open probe); the heavy
    # multi-frame decode happens in callers via ``get_frames_at``, outside this lock.
    with _nvdec_lock:
        use_cuda = torch.cuda.is_available() and _nvdec_usable is not False
        device = "cuda" if use_cuda else "cpu"
        try:
            decoder = VideoDecoder(path, num_ffmpeg_threads=0, device=device)
            if device == "cuda" and _nvdec_usable is None:
                # Sanity-decode a frame to confirm NVDEC actually works (e.g. catches AV_PIX_FMT_CUDA mismatches).
                decoder.get_frames_at([0])
                _nvdec_usable = True
            return decoder
        except (NotImplementedError, RuntimeError) as e:
            if device != "cuda":
                raise
            _nvdec_usable = False
            logger.warning(
                "NVDEC decode failed (%s); falling back to CPU torchcodec for all subsequent decoding in this process.",
                e,
            )
            return VideoDecoder(path, num_ffmpeg_threads=0, device="cpu")


def _open_video_reader(path: str) -> tuple[VideoDecoder, float, int]:
    """Open a single video with torchcodec (NVDEC when available, CPU fallback otherwise).

    Args:
        path: Filesystem path to the video file.

    Returns:
        Tuple ``(decoder, fps, total_frame_count)`` where ``decoder`` is a
        :class:`~torchcodec.decoders.VideoDecoder`, ``fps`` is average FPS, and ``total_frame_count`` is the
        number of frames.
    """
    decoder = _open_torchcodec_decoder(path)
    # torchcodec types ``metadata.average_fps``/``num_frames`` as Optional; the decoder validates them.
    return decoder, cast(float, decoder.metadata.average_fps), cast(int, decoder.metadata.num_frames)


def _sample_frame_indices_single_stream(
    effective_total_frames: int,
    num_frames: int,
    sample_method: str | WorldCameraVideoPairSampleMethod,
    seed: int | None,
    *,
    invalid_fallback_uniform: bool = False,
) -> tuple[int, list[int], WorldCameraVideoPairSampleMethod]:
    """Pick frame indices along one timeline (single stream or shared logical index space before FPS mapping).

    When ``num_frames == -1``, all frames ``0 .. effective_total_frames - 1`` are used; ``sample_method`` does not
    affect which frames are chosen (only the returned resolved label).

    Args:
        effective_total_frames: Number of frames available on that timeline.
        num_frames: Target count, or ``-1`` to use every frame.
        sample_method: Sampling strategy; ``MIXED`` picks another strategy at random (when ``seed`` is set,
            sampling is deterministic for that stream).
        seed: Optional RNG seed for ``RANDOM``, ``MIXED``, and sub-method selection.
        invalid_fallback_uniform: If ``True``, strings that are not valid enum values fall back to uniform
            sampling (camera-only legacy). If ``False``, invalid methods raise :class:`ValueError`.

    Returns:
        Tuple ``(n, frame_indices, resolved_method)`` where ``n`` is the number of frames selected,
        ``frame_indices`` are integer indices into the stream, and ``resolved_method`` is the strategy used
        after resolving ``MIXED`` (and after fallback, if any).

    Raises:
        ValueError: If the sampling method is invalid and ``invalid_fallback_uniform`` is ``False``.
    """
    if invalid_fallback_uniform:
        try:
            sm = _normalize_sample_method(sample_method)
        except ValueError:
            sm = WorldCameraVideoPairSampleMethod.UNIFORM
    else:
        sm = _normalize_sample_method(sample_method)
    if num_frames == -1:
        n = effective_total_frames
        return n, list(range(n)), sm
    n = min(num_frames, effective_total_frames)
    rng = random.Random(seed) if seed is not None else random
    if sm == WorldCameraVideoPairSampleMethod.MIXED:
        other_methods = [m for m in WorldCameraVideoPairSampleMethod if m != WorldCameraVideoPairSampleMethod.MIXED]
        sm = rng.choice(other_methods)
    if sm == WorldCameraVideoPairSampleMethod.UNIFORM:
        frame_indices = [int(i * (effective_total_frames / n)) for i in range(n)]
    elif sm == WorldCameraVideoPairSampleMethod.RANDOM:
        frame_indices = rng.sample(range(effective_total_frames), n)
    elif sm == WorldCameraVideoPairSampleMethod.FIRST:
        frame_indices = list(range(n))
    elif sm == WorldCameraVideoPairSampleMethod.LAST:
        frame_indices = list(range(effective_total_frames - n, effective_total_frames))
    elif sm == WorldCameraVideoPairSampleMethod.MIDDLE:
        frame_indices = list(
            range(
                (effective_total_frames - n) // 2,
                (effective_total_frames - n) // 2 + n,
            )
        )
    elif invalid_fallback_uniform:
        frame_indices = [int(i * (effective_total_frames / n)) for i in range(n)]
        sm = WorldCameraVideoPairSampleMethod.UNIFORM
    else:
        raise ValueError(f"Invalid sample method: {sm}")
    return n, frame_indices, sm


def _decode_video_frames_to_tensor(decoder: VideoDecoder, frame_indices: list[int]) -> torch.Tensor:
    """Decode the given frame indices to a float tensor.

    Args:
        decoder: ``torchcodec.decoders.VideoDecoder`` instance.
        frame_indices: Zero-based frame indices to decode, in order.

    Returns:
        Tensor of shape ``(N, C, H, W)`` with values in ``[0, 1]`` (uint8 source scaled by ``1/255``).
    """
    return decoder.get_frames_at(frame_indices).data.float() / 255.0


def _open_world_camera_decoders(
    world_video_path: str,
    camera_video_path: str,
    verbose: bool,
) -> tuple[VideoDecoder, VideoDecoder, float, float, int, int]:
    """Open both videos with torchcodec (NVDEC when available, CPU fallback otherwise).

    The shared :func:`_open_torchcodec_decoder` helper prefers GPU (NVDEC) decoding, sanity-decodes frame ``0`` on
    the first GPU open to validate the pipeline, and latches to CPU decoding for the rest of the process if NVDEC
    fails.

    Args:
        world_video_path: Path to the world (e.g. multiview) video.
        camera_video_path: Path to the camera video.
        verbose: If ``True``, log basic stream statistics (module logger).

    Returns:
        Tuple ``(world_decoder, camera_decoder, world_fps, camera_fps, world_total_frames, camera_total_frames)``.
    """
    world_decoder, world_fps, world_total_frames = _open_video_reader(world_video_path)
    camera_decoder, camera_fps, camera_total_frames = _open_video_reader(camera_video_path)
    if verbose:
        logger.info("Using torchcodec VideoDecoder")
        logger.info("World video: %s frames at %.2f FPS", world_total_frames, world_fps)
        logger.info("Camera video: %s frames at %.2f FPS", camera_total_frames, camera_fps)
    return world_decoder, camera_decoder, world_fps, camera_fps, world_total_frames, camera_total_frames


def to_uint8(x: np.ndarray) -> np.ndarray:
    """Convert an image array to ``uint8``, scaling from ``[0, 1]`` when appropriate.

    Args:
        x: Input array. If already ``uint8``, returned unchanged. If values appear normalized (max ``<= 1.5``),
            values are clipped to ``[0, 1]`` and multiplied by 255; otherwise clipped to ``[0, 255]`` and cast.

    Returns:
        ``uint8`` array with the same shape as ``x``.
    """
    if x.dtype == np.uint8:
        return x

    # Store the original max value to avoid double-checking
    # Use 1.5 instead of 1.0 in case of pixel values are slightly greater than 1.0
    original_max = x.max()
    x = np.clip(x, 0, 1) if original_max <= 1.5 else np.clip(x, 0, 255)
    result = (x * 255).astype(np.uint8) if original_max <= 1.5 else x.astype(np.uint8)

    return result


def tiled_frames_generator(
    tiles: Sequence[np.ndarray | None],
    num_rows: int,
    num_cols: int,
    num_frames: int,
    tile_height: int,
    tile_width: int,
    use_gpu: bool = True,
) -> Iterator[np.ndarray]:
    """
    Generator that yields tiled frames for video creation with flexible grid layout.

    Uses GPU acceleration for frame resizing when available for 3-5x speedup.

    Args:
        tiles: List of tile frame arrays, each with shape (num_frames, H, W, 3) or None for black placeholder
               Order is row-major: [row0_col0, row0_col1, ..., row1_col0, row1_col1, ...]
               Length must equal num_rows * num_cols
        num_rows: Number of rows in the grid
        num_cols: Number of columns in the grid
        num_frames: Number of frames to process
        tile_height: Target height for each tile
        tile_width: Target width for each tile
        use_gpu: Whether to use GPU acceleration for frame processing (default: True)

    Yields:
        ``uint8`` RGB frames of shape ``(num_rows * tile_height, num_cols * tile_width, 3)``.
    """
    expected_tiles = num_rows * num_cols
    if len(tiles) != expected_tiles:
        raise ValueError(f"Expected {expected_tiles} tiles for {num_rows}x{num_cols} grid, got {len(tiles)}")

    # Check if GPU acceleration is available
    use_gpu_accel = use_gpu and torch.cuda.is_available()

    if use_gpu_accel:
        logger.info("[FRAMES] Using GPU acceleration for frame resizing")
    else:
        logger.info("[FRAMES] Using CPU for frame resizing")

    logger.info("[FRAMES] Generating %s frames (%sx%s layout)...", num_frames, num_rows, num_cols)

    try:
        _hide_tqdm = dist.is_initialized() and dist.get_rank() != 0
    except (ImportError, RuntimeError, AttributeError):
        # RuntimeError: e.g. get_rank() if process group state is inconsistent
        # AttributeError: missing is_initialized / get_rank on very old or stub dist
        _hide_tqdm = False

    for i in tqdm(
        range(num_frames),
        desc=f"Creating {num_rows}x{num_cols} tiled video",
        disable=_hide_tqdm,
    ):
        rows = []
        for row_idx in range(num_rows):
            row_tiles = []
            for col_idx in range(num_cols):
                tile_idx = row_idx * num_cols + col_idx
                tile = tiles[tile_idx]

                if use_gpu_accel:
                    # GPU path: use torch.nn.functional.interpolate
                    if tile is not None:
                        # Convert single frame to GPU tensor: (H, W, 3) -> (1, 3, H, W)
                        frame = torch.from_numpy(tile[i]).permute(2, 0, 1).unsqueeze(0).float().cuda()
                        # Resize using bilinear interpolation on GPU
                        resized = torch.nn.functional.interpolate(
                            frame, size=(tile_height, tile_width), mode="bilinear", align_corners=False
                        )[0]  # Remove batch dim -> (3, H, W)
                        # Convert back to numpy: (3, H, W) -> (H, W, 3)
                        resized_tile = resized.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                    else:
                        resized_tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
                else:
                    # CPU path: use cv2.resize
                    if tile is not None:
                        resized_tile = cv2.resize(tile[i], (tile_width, tile_height), interpolation=cv2.INTER_AREA)
                    else:
                        resized_tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)

                row_tiles.append(resized_tile)

            # Concatenate tiles horizontally to form a row
            row = np.concatenate(row_tiles, axis=1)
            rows.append(row)

        # Stack rows vertically
        tiled = np.concatenate(rows, axis=0)
        yield tiled

    logger.info("[FRAMES] Finished generating all %s frames", num_frames)


# H.264 NVENC max resolution per dimension on most GPUs; HEVC NVENC supports up to 8192x8192
H264_NVENC_MAX_DIM = 4096

# Cache NVENC availability check results per codec
_NVENC_AVAILABLE_CACHE: dict[str, bool] = {}


def _check_nvenc_available(codec: str = "h264_nvenc") -> bool:
    """Check if an NVENC hardware encoder is available and usable via ffmpeg.

    Results are cached per ``codec`` in :data:`_NVENC_AVAILABLE_CACHE`. Performs a short test encode, not only
    ``ffmpeg -encoders`` listing (which can list encoders without a working GPU).

    Args:
        codec: NVENC codec to probe, e.g. ``h264_nvenc`` or ``hevc_nvenc``.

    Returns:
        ``True`` if the test encode succeeds, else ``False`` (also on timeout or unexpected errors).
    """
    if codec in _NVENC_AVAILABLE_CACHE:
        return _NVENC_AVAILABLE_CACHE[codec]

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=256x256:d=0.1",
                "-vcodec",
                codec,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        _NVENC_AVAILABLE_CACHE[codec] = result.returncode == 0
        if _NVENC_AVAILABLE_CACHE[codec]:
            logger.info("NVIDIA %s hardware encoder detected and available", codec)
        else:
            if "No capable devices found" in result.stderr or "Cannot load" in result.stderr:
                logger.warning("NVIDIA %s hardware encoder not available (no compatible GPU found)", codec)
            else:
                logger.warning("NVIDIA %s hardware encoder not available: %s", codec, result.stderr.strip())
        return _NVENC_AVAILABLE_CACHE[codec]
    except subprocess.TimeoutExpired:
        logger.warning("%s availability check timed out", codec)
        _NVENC_AVAILABLE_CACHE[codec] = False
        return False
    except Exception as e:  # noqa: BLE001 - codec probe is best-effort; treat any failure as unavailable
        logger.warning("Failed to check %s availability: %s", codec, e)
        _NVENC_AVAILABLE_CACHE[codec] = False
        return False


def _select_nvenc_codec(width: int, height: int) -> str:
    """Select NVENC H.264 vs HEVC based on output resolution.

    H.264 NVENC is limited to :data:`H264_NVENC_MAX_DIM` per dimension on most GPUs; HEVC NVENC supports larger
    dimensions (see module constants).

    Args:
        width: Video width in pixels.
        height: Video height in pixels.

    Returns:
        ``h264_nvenc`` or ``hevc_nvenc``.
    """
    if width > H264_NVENC_MAX_DIM or height > H264_NVENC_MAX_DIM:
        return "hevc_nvenc"
    return "h264_nvenc"


CPU_FALLBACK_CODECS = [
    ("libopenh264", ["-b:v", "2M"]),
    ("mpeg4", ["-q:v", "5"]),
]

_CPU_CODEC_AVAILABLE_CACHE: dict[str, bool] = {}


def _check_cpu_codec_available(codec: str) -> bool:
    """Check if a CPU video encoder is available in the local ffmpeg build.

    Results are cached per ``codec`` in :data:`_CPU_CODEC_AVAILABLE_CACHE`.

    Args:
        codec: ffmpeg video encoder name (e.g. ``libx264``, ``mpeg4``).

    Returns:
        ``True`` if a minimal test encode succeeds, else ``False``.
    """
    if codec in _CPU_CODEC_AVAILABLE_CACHE:
        return _CPU_CODEC_AVAILABLE_CACHE[codec]

    try:
        result = subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=64x64:d=0.04",
                "-vcodec",
                codec,
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        available = result.returncode == 0
        _CPU_CODEC_AVAILABLE_CACHE[codec] = available
        if available:
            logger.info("[VIDEO] CPU encoder '%s' is available", codec)
        else:
            logger.warning("[VIDEO] CPU encoder '%s' not available: %s", codec, result.stderr.strip())
        return available
    except Exception as e:  # noqa: BLE001 - codec probe is best-effort; treat any failure as unavailable
        logger.warning("[VIDEO] Failed to check '%s' availability: %s", codec, e)
        _CPU_CODEC_AVAILABLE_CACHE[codec] = False
        return False


def _select_cpu_fallback() -> tuple[str, list[str]]:
    """Select the best available CPU fallback encoder from :data:`CPU_FALLBACK_CODECS`.

    Tries each ``(codec, extra_args)`` entry in order; returns the first that passes
    :func:`_check_cpu_codec_available`. If none pass, returns the last entry (``mpeg4``) anyway.

    Returns:
        Tuple ``(codec_name, extra_ffmpeg_args)`` for use with :func:`_write_video_with_ffmpeg_internal`.
    """
    for codec, extra_args in CPU_FALLBACK_CODECS:
        if _check_cpu_codec_available(codec):
            return codec, extra_args
    return CPU_FALLBACK_CODECS[-1]


def write_video_with_ffmpeg(
    tiled_frames: Iterable[np.ndarray],
    output_path: str,
    out_width: int,
    out_height: int,
    fps: float,
) -> None:
    """Write a sequence of RGB ``uint8`` frames to a video file via an ffmpeg subprocess.

    Tries NVENC (:func:`_check_nvenc_available` + :func:`_select_nvenc_codec`) first, then CPU encoders from
    :func:`_select_cpu_fallback` if NVENC fails or is unavailable.

    Args:
        tiled_frames: Iterable or list of frames, each ``numpy.ndarray`` of shape ``(H, W, 3)``, RGB, ``uint8``.
            Non-list iterables are materialized to a list (may use substantial memory).
        output_path: Destination path for the encoded video file.
        out_width: Pixel width of each frame (must match frame content after any pipeline resize).
        out_height: Pixel height of each frame.
        fps: Output frame rate.

    Returns:
        ``None``. Raises :class:`RuntimeError` if ffmpeg exits non-zero after encoding.
    """
    logger.info(
        "[VIDEO] Entering video writer: will buffer frames (if streamed) then run ffmpeg/NVENC.",
    )
    logger.info("[VIDEO] Starting video encoding to: %s", output_path)
    logger.info("[VIDEO] Resolution: %sx%s, FPS: %s", out_width, out_height, fps)

    if not isinstance(tiled_frames, list):
        logger.info("[VIDEO] Materializing frame stream into memory (this can take a while)...")
        tiled_frames = list(tiled_frames)

    logger.info("[VIDEO] Have %s frames in memory; probing NVENC / CPU encoder...", len(tiled_frames))
    nvenc_codec = _select_nvenc_codec(out_width, out_height)

    if _check_nvenc_available(nvenc_codec):
        try:
            _write_video_with_ffmpeg_internal(
                tiled_frames, output_path, out_width, out_height, fps, nvenc_codec=nvenc_codec
            )
            return
        except RuntimeError:
            logger.warning("[VIDEO] NVENC encoding failed, falling back to CPU encoder")

    cpu_codec, cpu_extra_args = _select_cpu_fallback()
    _write_video_with_ffmpeg_internal(
        tiled_frames,
        output_path,
        out_width,
        out_height,
        fps,
        nvenc_codec=None,
        cpu_codec=cpu_codec,
        cpu_extra_args=cpu_extra_args,
    )


def _write_video_with_ffmpeg_internal(
    tiled_frames: Iterable[np.ndarray],
    output_path: str,
    out_width: int,
    out_height: int,
    fps: float,
    nvenc_codec: str | None,
    cpu_codec: str | None = None,
    cpu_extra_args: list[str] | None = None,
) -> None:
    """Encode raw RGB frames with ffmpeg, reading RGB24 from stdin.

    Args:
        tiled_frames: Sequence of ``(H, W, 3)`` ``uint8`` RGB frames matching ``out_width`` and ``out_height``.
        output_path: Output video path (overwritten if present; ``-y`` is passed to ffmpeg).
        out_width: Frame width in pixels.
        out_height: Frame height in pixels.
        fps: Output frames per second.
        nvenc_codec: NVENC encoder name (e.g. ``h264_nvenc``, ``hevc_nvenc``), or ``None`` to use CPU.
        cpu_codec: CPU encoder name when ``nvenc_codec`` is ``None``
            (default: last entry in :data:`CPU_FALLBACK_CODECS`).
        cpu_extra_args: Extra ffmpeg arguments for the CPU encoder (e.g. CRF / quality flags).

    Returns:
        ``None``. Raises :class:`RuntimeError` on ffmpeg failure or broken pipe during write.
    """
    if nvenc_codec is not None:
        codec = nvenc_codec
        extra_args = [
            "-preset",
            "p4",
            "-tune",
            "hq",
            "-rc",
            "vbr",
            "-cq",
            "23",
            "-b:v",
            "0",
        ]
    else:
        codec = cpu_codec or CPU_FALLBACK_CODECS[-1][0]
        extra_args = cpu_extra_args or CPU_FALLBACK_CODECS[-1][1]
    logger.info("[VIDEO] Using %s encoder", codec)

    # Build ffmpeg command
    ffmpeg_cmd = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-hide_banner",
        "-y",  # overwrite output file
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{out_width}x{out_height}",
        "-r",
        str(fps),
        "-i",
        "-",  # input from stdin
        "-an",  # no audio
        "-vcodec",
        codec,
        *extra_args,  # Add encoder-specific args
        "-pix_fmt",
        "yuv420p",
        output_path,
    ]

    logger.info("[VIDEO] Starting FFmpeg process...")
    # Never use PIPE for ffmpeg stdout/stderr without continuously reading them: ffmpeg may block once the ~64KiB stderr
    # buffer fills while Python is still writing raw frames to stdin. That looks like a hang right after CPU-side frame
    # generation (e.g. combined_patch 2x3 step).
    proc = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.info("[VIDEO] FFmpeg PID: %s", proc.pid)
    # ``stdin=subprocess.PIPE`` guarantees a writable stream; narrow away the ``IO[bytes] | None`` for mypy.
    proc_stdin = cast(IO[bytes], proc.stdin)

    try:
        logger.info("[VIDEO] Writing frames to FFmpeg stdin...")
        frame_count = 0
        last_progress_time = time.time()

        for frame in tiled_frames:
            proc_stdin.write(frame.tobytes())
            frame_count += 1

            # Show progress every 30 frames or every 2 seconds
            current_time = time.time()
            if frame_count % 30 == 0 or (current_time - last_progress_time) >= 2.0:
                logger.info("[VIDEO] Written %s frames to FFmpeg...", frame_count)
                last_progress_time = current_time

        logger.info("[VIDEO] Wrote %s frames to FFmpeg", frame_count)
        logger.info("[VIDEO] Closing FFmpeg stdin...")
        proc_stdin.close()
        mp_per_frame = (out_width * out_height) / 1_000_000
        logger.info(
            "[VIDEO] Raw RGB sent; NVENC is now encoding (%sx%s, ~%.1f MP/frame × %s f). "
            "This step has no per-frame output and can take several minutes at 4K-class sizes.",
            out_width,
            out_height,
            mp_per_frame,
            frame_count,
        )
    except BrokenPipeError as e:
        # FFmpeg died early (often encoder OOM / invalid params)
        logger.warning("[VIDEO] BrokenPipeError detected! FFmpeg process died at frame %s.", frame_count)
        try:
            proc_stdin.close()
        except (OSError, ValueError):
            pass  # stdin might already be closed or in error state
        proc.wait()
        raise RuntimeError(
            f"FFmpeg encoding failed after {frame_count} frames (stdin pipe broken; check NVENC limits, "
            f"resolution caps, and disk space). Original error: {e}"
        ) from e

    logger.info(
        "[VIDEO] Waiting for FFmpeg to exit (%s: encode + mux to disk). "
        "Stderr is disabled, so there is no encoder live log — heartbeats every 5s while the process runs.",
        codec,
    )
    # After stdin closes, ffmpeg may run a long time with no output (we discard stderr). Poll with timeout so users see
    # heartbeats instead of assuming a hang.
    wait_start = time.monotonic()
    heartbeat_s = 5.0
    while True:
        try:
            proc.wait(timeout=heartbeat_s)
            break
        except subprocess.TimeoutExpired:
            elapsed = time.monotonic() - wait_start
            still_running = proc.poll() is None
            state = "still encoding/muxing" if still_running else "process ended (joining)"
            logger.info(
                "[VIDEO] FFmpeg %s — %.0fs since stdin closed, pid=%s, %sx%s, → %s",
                state,
                elapsed,
                proc.pid,
                out_width,
                out_height,
                output_path,
            )
    wait_elapsed = time.monotonic() - wait_start
    logger.info(
        "[VIDEO] FFmpeg finished with return code: %s (post-stdin wait %.1fs)",
        proc.returncode,
        wait_elapsed,
    )
    # Check if encoding was successful
    if proc.returncode != 0:
        logger.warning("[VIDEO] FFmpeg exited with non-zero code %s", proc.returncode)
        raise RuntimeError(
            f"FFmpeg encoding failed with code {proc.returncode}. "
            "If this is intermittent under multi-GPU runs, try use_gpu_video_encoding=False or a single process."
        )
    else:
        logger.info(
            "[VIDEO] Video successfully encoded to: %s "
            "(container write complete; continuing visualization pipeline if any)",
            output_path,
        )


def get_pe_image_transform(
    image_size: int | tuple[int, int] | None = None,
    interpolation: v2.InterpolationMode = v2.InterpolationMode.BILINEAR,  # Match PE default resize behavior
    normalize: bool = True,
    include_resize: bool = True,
    inplace: bool = True,
) -> v2.Transform:
    """
    Get the image transform used in PE.

    Ref: https://github.com/facebookresearch/perception_models/blob/main/core/vision_encoder/transforms.py

    Args:
        image_size: the size of the image. Required when include_resize=True, ignored when include_resize=False.
        interpolation: the interpolation method. Only used when include_resize=True.
        normalize: whether to normalize the image.
        include_resize: whether to include resize operation. Set to False when resize is done before paired
            augmentation.
        inplace: whether Normalize mutates the input tensor in-place. Set to False when
            the input may still be referenced elsewhere (e.g. for visualization).

    Returns:
        A ``torchvision.transforms.v2.Compose`` pipeline applying resize (optional), ``ToDtype``, and optional
        ``Normalize`` to ImageNet-style ``[-1, 1]`` when ``normalize`` is ``True``.

    Raises:
        ValueError: If ``include_resize`` is ``True`` but ``image_size`` is ``None``.
    """
    transform_list: list[v2.Transform] = []

    if include_resize:
        if image_size is None:
            raise ValueError("image_size must be provided when include_resize=True")
        transform_list.append(v2.Resize(size=image_size, interpolation=interpolation))

    transform_list.append(v2.ToDtype(torch.float32, scale=True))

    if normalize:
        transform_list.append(v2.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5], inplace=inplace))
    return v2.Compose(transform_list)


def _preprocess_camera_only_with_black_world(
    camera_video_path: str,
    num_frames: int = 8,
    transform: v2.Transform | None = None,
    sample_method: str | WorldCameraVideoPairSampleMethod = "uniform",
    paired_augmentation: Any = None,
    image_size: tuple[int, int] | None = None,
    seed: int | None = None,
) -> WorldCameraVideoPairResult:
    """Load only the camera stream and build a black world tensor of the same shape.

    Used when the world video path is missing and :func:`preprocess_world_camera_video_pair` is called with
    ``create_black_world_if_missing=True`` (e.g. inference with ``blacken_input_world_frames``).

    Args:
        camera_video_path: Path to an existing camera video file.
        num_frames: Number of frames to sample, or ``-1`` for all frames in the file.
        transform: Optional per-stream transform (typically dtype + normalize) applied after decode.
        sample_method: Frame sampling strategy; invalid strings fall back to uniform (legacy behavior).
        paired_augmentation: Optional callable ``(world, camera) -> (world, camera)`` applied after resize when
            ``image_size`` is set.
        image_size: ``(H, W)`` resize target before ``paired_augmentation``; required if ``paired_augmentation`` is set.
        seed: RNG seed for stochastic sampling methods.

    Returns:
        :class:`WorldCameraVideoPairResult` with black ``world_video``, real ``camera_video``, identical FPS
        fields, and matching frame index lists.

    Raises:
        ValueError: If the camera path is missing, or ``paired_augmentation`` is set without ``image_size``.
    """
    if not camera_video_path or not os.path.exists(camera_video_path):
        raise ValueError(f"Invalid camera video path: '{camera_video_path}'")
    if paired_augmentation is not None and image_size is None:
        raise ValueError("image_size must be provided when paired_augmentation is used")

    camera_decoder, camera_fps, camera_total_frames = _open_video_reader(camera_video_path)
    effective_total_frames = camera_total_frames
    num_frames, camera_frame_indices, _ = _sample_frame_indices_single_stream(
        effective_total_frames,
        num_frames,
        sample_method,
        seed,
        invalid_fallback_uniform=True,
    )

    camera_video = _decode_video_frames_to_tensor(camera_decoder, camera_frame_indices)

    # Black world: same shape as camera; use 0 so transform (Normalize 0.5,0.5) yields -1
    world_video = torch.zeros_like(camera_video)

    if paired_augmentation is not None:
        resize_size = list(image_size) if image_size is not None else None
        camera_video = v2.functional.resize(camera_video, resize_size, interpolation=v2.InterpolationMode.BILINEAR)
        world_video = v2.functional.resize(world_video, resize_size, interpolation=v2.InterpolationMode.NEAREST_EXACT)
        world_video, camera_video = paired_augmentation(world_video, camera_video)

    if transform is not None:
        world_video = transform(world_video)
        camera_video = transform(camera_video)

    result: WorldCameraVideoPairResult = {
        "world_video": world_video,
        "camera_video": camera_video,
        "world_fps": camera_fps,
        "camera_fps": camera_fps,
        "num_frames": num_frames,
        "camera_frame_indices": camera_frame_indices,
        "world_frame_indices": camera_frame_indices,
    }
    return result


def preprocess_world_camera_video_pair(
    world_video_path: str,
    camera_video_path: str,
    num_frames: int = 8,
    transform: v2.Transform | None = None,
    sample_method: str | WorldCameraVideoPairSampleMethod = "uniform",
    verbose: bool = False,
    paired_augmentation: Any = None,
    image_size: tuple[int, int] | None = None,
    seed: int | None = None,
    world_frame_interpolation_mode: str = "nearest-exact",
    create_black_world_if_missing: bool = False,
) -> WorldCameraVideoPairResult:
    """Decode world and camera videos, sample aligned frames, optionally augment, and apply transforms.

    When streams differ in FPS, frames are aligned on a common logical timeline then mapped to each decoder's
    frame indices (see implementation). Delegates to :func:`_preprocess_camera_only_with_black_world` when
    ``create_black_world_if_missing`` is set and the world file is absent.

    Args:
        world_video_path: Path to the world (e.g. multiview) video, or empty/missing when
            ``create_black_world_if_missing`` is ``True``.
        camera_video_path: Path to the camera video (always required).
        num_frames: Target number of frames, or ``-1`` to use every effective frame on the shared timeline.
        transform: Optional transform applied independently to world and camera tensors after decode/resize.
        sample_method: :class:`WorldCameraVideoPairSampleMethod` or string value; ``MIXED`` picks another method
            at random (deterministic when ``seed`` is set).
        verbose: If ``True``, log timing and index information via the module logger.
        paired_augmentation: Optional ``(world, camera) -> (world, camera)`` applied after both are resized to
            ``image_size``.
        image_size: ``(H, W)`` for resize before ``paired_augmentation``; required when ``paired_augmentation`` is set.
        seed: RNG seed for sampling reproducibility.
        world_frame_interpolation_mode: Resize mode for world frames before paired augmentation: ``nearest-exact`` or
            ``nearest``; any other string uses nearest-exact (same as the ``else`` branch in the implementation).
        create_black_world_if_missing: If ``True``, when the world path is missing, run the camera-only black-world
            path instead of raising.

    Returns:
        :class:`WorldCameraVideoPairResult` whose keys are documented on that type: decoded tensors, FPS values,
        final frame count ``num_frames``, and per-stream ``*_frame_indices`` used for decoding.

    Raises:
        ValueError: Invalid paths, ``paired_augmentation`` without ``image_size``, or invalid ``sample_method`` when
            not using the camera-only fallback.
    """
    # Validate parameters
    if paired_augmentation is not None and image_size is None:
        raise ValueError("image_size must be provided when paired_augmentation is used")

    world_missing = not (world_video_path and world_video_path.strip() and os.path.exists(world_video_path))
    if world_missing and create_black_world_if_missing:
        # Load only camera and create black world frames (for inference with blacken_input_world_frames when TSV has no
        # world_video)
        return _preprocess_camera_only_with_black_world(
            camera_video_path=camera_video_path,
            num_frames=num_frames,
            transform=transform,
            sample_method=sample_method,
            paired_augmentation=paired_augmentation,
            image_size=image_size,
            seed=seed,
        )
    if world_missing:
        raise ValueError(f"Invalid world video path: '{world_video_path}'")

    # Debug: Check if paths are valid
    if verbose:
        logger.info("World video path: '%s' (type: %s)", world_video_path, type(world_video_path))
        logger.info("Camera video path: '%s' (type: %s)", camera_video_path, type(camera_video_path))
        logger.info(
            "World video exists: %s",
            os.path.exists(world_video_path) if world_video_path else False,
        )
        logger.info(
            "Camera video exists: %s",
            os.path.exists(camera_video_path) if camera_video_path else False,
        )

    # Validate camera path
    if not camera_video_path or not os.path.exists(camera_video_path):
        raise ValueError(f"Invalid camera video path: '{camera_video_path}'")

    world_decoder, camera_decoder, world_fps, camera_fps, world_total_frames, camera_total_frames = (
        _open_world_camera_decoders(world_video_path, camera_video_path, verbose)
    )

    # Calculate the reference FPS and the number of frames to sample from
    ref_fps = min(world_fps, camera_fps)
    world_every_n_frames = world_fps / ref_fps
    camera_every_n_frames = camera_fps / ref_fps
    # Calculate the effective number of frames at the reference FPS
    world_effective_frames = world_total_frames / world_every_n_frames
    camera_effective_frames = camera_total_frames / camera_every_n_frames
    effective_total_frames = int(min(world_effective_frames, camera_effective_frames))

    if world_effective_frames != camera_effective_frames and verbose:
        logger.info(
            "World and camera video have different effective number of frames: %s != %s. "
            "Using the smaller effective number of frames.",
            world_effective_frames,
            camera_effective_frames,
        )

    if world_fps != camera_fps and verbose:
        logger.info(
            "World and camera video have different FPS: %s != %s. Sample frames at their respective FPS.",
            world_fps,
            camera_fps,
        )

    if effective_total_frames < num_frames:
        if verbose:
            logger.info(
                "Video has less effective number of frames than requested: %s < %s. Using the first %s frames.",
                effective_total_frames,
                num_frames,
                effective_total_frames,
            )
        num_frames = effective_total_frames

    # Sample logical frame indices (shared timeline), then map to each stream's FPS
    if num_frames == -1:
        num_frames = effective_total_frames
        logical_indices = list(range(num_frames))
        resolved_sample_method = _normalize_sample_method(sample_method)
    else:
        num_frames, logical_indices, resolved_sample_method = _sample_frame_indices_single_stream(
            effective_total_frames,
            num_frames,
            sample_method,
            seed,
            invalid_fallback_uniform=False,
        )
    camera_frame_indices = [int(i * camera_every_n_frames) for i in logical_indices]
    world_frame_indices = [int(i * world_every_n_frames) for i in logical_indices]
    if verbose:
        logger.info("Sampling method: %s", resolved_sample_method)
        logger.info("Sampled frames from camera video: %s", camera_frame_indices)
        logger.info("Sampled frames from world video: %s", world_frame_indices)

    # Get frames using appropriate decoder interface
    if verbose:
        logger.info("Decoding %s frames from camera video...", len(camera_frame_indices))
        logger.info("Decoding %s frames from world video...", len(world_frame_indices))

    decoding_start_time = time.time()

    if verbose:
        logger.info("Using torchcodec for frame decoding...")
        logger.info("Decoding world video frames...")
        world_decode_start = time.time()
    world_video = _decode_video_frames_to_tensor(world_decoder, world_frame_indices)
    if verbose:
        world_decode_time = time.time() - world_decode_start
        logger.info("Decoding camera video frames...")
        camera_decode_start = time.time()
    camera_video = _decode_video_frames_to_tensor(camera_decoder, camera_frame_indices)
    if verbose:
        camera_decode_time = time.time() - camera_decode_start
        logger.info("World video decoding: %.3fs", world_decode_time)
        logger.info("Camera video decoding: %.3fs", camera_decode_time)

    if verbose:
        total_decoding_time = time.time() - decoding_start_time
        logger.info("Total frame decoding time: %.3fs", total_decoding_time)
        logger.info("Decoded shapes - World: %s, Camera: %s", world_video.shape, camera_video.shape)

    # CRITICAL: Resize both to target size BEFORE paired augmentation so they have the same resolution
    # This ensures spatial augmentations (crop, flip) are aligned between world and camera
    #
    # CONTRACT: When paired_augmentation is provided, we MUST resize both videos to the same size before applying the
    # augmentation. The dataset will skip resize in the transform to avoid redundant resizing (transform will only do
    # ToDtype + Normalize).
    if paired_augmentation is not None:
        # Resize both videos to target size first (validated that image_size is not None)
        if verbose:
            logger.info("Resizing both videos to %s before paired augmentation...", image_size)
        # Map world_frame_interpolation_mode string to v2.InterpolationMode enum
        if world_frame_interpolation_mode == "nearest-exact":
            world_interpolation = v2.InterpolationMode.NEAREST_EXACT
        elif world_frame_interpolation_mode == "nearest":
            world_interpolation = v2.InterpolationMode.NEAREST
        else:
            # Default to nearest-exact for other modes
            world_interpolation = v2.InterpolationMode.NEAREST_EXACT
        resize_size = list(image_size) if image_size is not None else None
        # Use nearest interpolation for world frames to preserve exact colors
        world_video = v2.functional.resize(world_video, resize_size, interpolation=world_interpolation)
        # Use bilinear for camera frames (standard for natural images)
        camera_video = v2.functional.resize(camera_video, resize_size, interpolation=v2.InterpolationMode.BILINEAR)

        if verbose:
            logger.info("After resize - World: %s, Camera: %s", world_video.shape, camera_video.shape)
            logger.info("Applying paired augmentation...")
            paired_aug_start = time.time()

        world_video, camera_video = paired_augmentation(world_video, camera_video)

        if verbose:
            paired_aug_time = time.time() - paired_aug_start
            logger.info("Paired augmentation time: %.3fs", paired_aug_time)

    # Apply independent transforms (if provided)
    # Note: If paired_augmentation was applied, we already resized, but the transform still contains the essential
    # ToDtype (uint8 → float32) and Normalize (to [-1, 1]) operations
    if transform is not None:
        world_video = transform(world_video)
        camera_video = transform(camera_video)

    result: WorldCameraVideoPairResult = {
        "world_video": world_video,
        "camera_video": camera_video,
        "world_fps": world_fps,
        "camera_fps": camera_fps,
        "num_frames": num_frames,
        "camera_frame_indices": camera_frame_indices,
        "world_frame_indices": world_frame_indices,
    }
    return result
