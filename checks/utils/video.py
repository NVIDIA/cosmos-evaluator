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

"""Video helper utilities and writer."""

from collections.abc import Callable, Generator, Sequence
from contextlib import suppress
import json
import logging
import os
from pathlib import Path
import select
import shutil
import subprocess
import tempfile

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_NVENC_AVAILABLE: bool | None = None

# Hard cap (seconds) on each blocking read from / probe of the ffmpeg child so a stuck or corrupt input cannot hang the
# caller (and, by extension, an inflight request).
_FFMPEG_DECODE_TIMEOUT_SECONDS = 30

# Wall-clock cap (seconds) for the encoder to flush and finalize the output file when a VideoWriter is released. The
# encode runs incrementally as frames are piped in, so release() only finalizes; the budget is generous to tolerate
# large buffered tails without hanging forever on a stuck child.
_FFMPEG_ENCODE_TIMEOUT_SECONDS = 120


class VideoDecodeError(Exception):
    """Raised when the vendored ffmpeg binary cannot probe or decode a video."""


NVENC_H264_FFMPEG_ARGS: list[str] = [
    "-c:v",
    "h264_nvenc",
    "-pix_fmt",
    "yuv420p",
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
    "-movflags",
    "+faststart",
]

OPENH264_FFMPEG_ARGS: list[str] = [
    "-c:v",
    "libopenh264",
    "-pix_fmt",
    "yuv420p",
    "-b:v",
    "2M",
    "-movflags",
    "+faststart",
]


def is_nvenc_available() -> bool:
    """Check if h264_nvenc is available by performing a test encode.

    Result is cached after the first call.
    """
    global _NVENC_AVAILABLE
    if _NVENC_AVAILABLE is not None:
        return _NVENC_AVAILABLE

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
                "h264_nvenc",
                "-f",
                "null",
                "-",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        _NVENC_AVAILABLE = result.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        _NVENC_AVAILABLE = False

    if _NVENC_AVAILABLE:
        logger.info("h264_nvenc hardware encoder detected")
    else:
        logger.info("h264_nvenc not available, will use libopenh264 CPU fallback")
    return _NVENC_AVAILABLE


def get_h264_ffmpeg_args(*, include_audio: bool = False) -> list[str]:
    """Return ffmpeg args for H.264 encoding, preferring NVENC with libopenh264 CPU fallback.

    Args:
        include_audio: If True, include ``-c:a aac`` for audio passthrough.
    """
    args = list(NVENC_H264_FFMPEG_ARGS if is_nvenc_available() else OPENH264_FFMPEG_ARGS)
    if include_audio:
        args.extend(["-c:a", "aac"])
    return args


def get_video_fps(video_path: str) -> float | None:
    """Get the FPS of a video via the ffprobe binary.

    Uses the repo's vendored LGPL ffmpeg/ffprobe (on PATH via //services:ffmpeg_layer). ``r_frame_rate`` is a rational
    string (e.g. ``"30000/1001"``), matching what cv2's ``CAP_PROP_FPS`` would return.

    Args:
        video_path: The path to the video

    Returns:
        The FPS of the video or None if the video cannot be opened or the FPS cannot be determined
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=r_frame_rate",
                "-of",
                "json",
                video_path,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=_FFMPEG_DECODE_TIMEOUT_SECONDS,
        )
    except (subprocess.TimeoutExpired, OSError):
        logger.exception("ffprobe failed to probe fps for %s", video_path)
        return None

    if result.returncode != 0:
        logger.error("ffprobe failed for %s: %s", video_path, result.stderr.strip())
        return None

    try:
        streams = json.loads(result.stdout).get("streams", [])
        if not streams:
            logger.error("ffprobe found no video stream in %s", video_path)
            return None
        rate = str(streams[0]["r_frame_rate"])
        num, _, den = rate.partition("/")
        fps = float(num) / float(den) if den else float(num)
    except (ValueError, KeyError, TypeError, ZeroDivisionError):
        logger.exception("Could not parse ffprobe fps for %s", video_path)
        return None

    if fps <= 0.0:
        logger.warning("Invalid FPS (%s) for video: %s", fps, video_path)
        return None

    return fps


def get_video_frame_count(video_path: str | Path) -> int | None:
    """Return the number of frames in a video's first video stream via ffprobe.

    Tries the fast container metadata field ``nb_frames`` first (analogous to cv2's ``CAP_PROP_FRAME_COUNT``), falling
    back to an exact ``-count_frames`` decode (``nb_read_frames``) when the container omits the count. Uses the repo's
    vendored LGPL ffprobe.

    Args:
        video_path: The path to the video.

    Returns:
        The frame count, or None if the video cannot be probed or the count cannot be determined.
    """
    path = str(video_path)

    def _probe(extra_args: list[str], field: str) -> int | None:
        try:
            result = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    *extra_args,
                    "-show_entries",
                    f"stream={field}",
                    "-of",
                    "json",
                    path,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
                timeout=_FFMPEG_DECODE_TIMEOUT_SECONDS,
            )
        except (subprocess.TimeoutExpired, OSError):
            logger.exception("ffprobe failed to probe frame count for %s", path)
            return None
        if result.returncode != 0:
            logger.error("ffprobe failed for %s: %s", path, result.stderr.strip())
            return None
        try:
            streams = json.loads(result.stdout).get("streams", [])
            if not streams:
                return None
            value = int(streams[0][field])
        except (ValueError, KeyError, TypeError):
            return None
        return value if value > 0 else None

    count = _probe([], "nb_frames")
    if count is not None:
        return count
    # nb_frames absent (common for some mp4 muxers): fall back to an exact decode count.
    return _probe(["-count_frames"], "nb_read_frames")


def _popen_ffmpeg(
    args: Sequence[str],
    *,
    stdin: int,
    stdout: int,
    nostdin: bool,
) -> subprocess.Popen[bytes]:
    """Spawn an ffmpeg child with the shared hardening flags.

    ``-hide_banner -loglevel error`` keep output quiet; readers also pass ``nostdin=True`` (``-nostdin``) so a stuck or
    corrupt input cannot make ffmpeg block on the terminal. The writer keeps ``nostdin=False`` because it feeds frames
    through stdin (``-i -``). stderr is always captured for diagnostics.

    Args:
        args: ffmpeg arguments following the global flags.
        stdin: ``subprocess`` stdin disposition (e.g. ``subprocess.DEVNULL`` or ``subprocess.PIPE``).
        stdout: ``subprocess`` stdout disposition.
        nostdin: Whether to pass ``-nostdin`` (readers) or not (the stdin-fed writer).

    Returns:
        The spawned ``Popen``.
    """
    cmd = ["ffmpeg"]
    if nostdin:
        cmd.append("-nostdin")
    cmd += ["-hide_banner", "-loglevel", "error", *args]
    return subprocess.Popen(cmd, stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, bufsize=0)


def _iter_raw_bgr_frames(
    ffmpeg_args: Sequence[str],
    width: int,
    height: int,
    video_path: str,
    timeout: float,
) -> Generator[np.ndarray]:
    """Spawn ffmpeg with ``ffmpeg_args`` (which must emit ``rawvideo``/``bgr24`` on stdout ``-``) and yield BGR frames.

    Shared decode core for :func:`iter_video_frames` and :func:`read_video_frame`. Every read is bounded by ``timeout``
    via ``select`` and the child is always terminated and reaped.
    """
    frame_size = width * height * 3
    try:
        proc = _popen_ffmpeg(ffmpeg_args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, nostdin=True)
    except OSError as e:
        raise VideoDecodeError(f"Failed to launch ffmpeg to decode video: {video_path}") from e

    assert proc.stdout is not None
    stdout_fd = proc.stdout.fileno()
    try:
        while True:
            buf = bytearray()
            while len(buf) < frame_size:
                ready, _, _ = select.select([stdout_fd], [], [], timeout)
                if not ready:
                    proc.kill()
                    raise VideoDecodeError(f"ffmpeg decode timed out after {timeout}s for video: {video_path}")
                chunk = os.read(stdout_fd, frame_size - len(buf))
                if not chunk:
                    break  # EOF
                buf += chunk
            if len(buf) < frame_size:
                break  # End of stream (clean EOF or trailing partial frame).
            # buf is a fresh bytearray each frame, so the frombuffer view does not alias across yields.
            yield np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
    finally:
        with suppress(Exception):
            proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        try:
            _, stderr = proc.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            proc.kill()
            with suppress(Exception):
                proc.communicate(timeout=timeout)
        else:
            if proc.returncode not in (0, None) and stderr:
                logger.debug(
                    "ffmpeg decode of %s exited %s: %s",
                    video_path,
                    proc.returncode,
                    stderr.decode(errors="replace").strip(),
                )


def get_video_dimensions(video_path: str) -> tuple[int, int] | None:
    """Return the (width, height) of a video's first video stream via the ffprobe binary.

    Uses the repo's vendored LGPL ffmpeg/ffprobe.

    Args:
        video_path: The path to the video.

    Returns:
        ``(width, height)`` or ``None`` if the video cannot be probed or reports invalid dimensions.
    """
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                video_path,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
            timeout=_FFMPEG_DECODE_TIMEOUT_SECONDS,
        )
    except (subprocess.TimeoutExpired, OSError):
        logger.exception("ffprobe failed to probe dimensions for %s", video_path)
        return None

    if result.returncode != 0:
        logger.error("ffprobe failed for %s: %s", video_path, result.stderr.strip())
        return None

    try:
        streams = json.loads(result.stdout).get("streams", [])
        if not streams:
            logger.error("ffprobe found no video stream in %s", video_path)
            return None
        width = int(streams[0]["width"])
        height = int(streams[0]["height"])
    except (ValueError, KeyError, TypeError):
        logger.exception("Could not parse ffprobe dimensions for %s", video_path)
        return None

    if width <= 0 or height <= 0:
        logger.error("ffprobe returned invalid dimensions (%sx%s) for %s", width, height, video_path)
        return None

    return width, height


def iter_video_frames(
    video_path: str,
    max_frames: int | None = None,
    start_frame: int = 0,
    step: int = 1,
    timeout: float = _FFMPEG_DECODE_TIMEOUT_SECONDS,
) -> Generator[np.ndarray]:
    """Decode a video into BGR frames using the vendored ffmpeg binary (a cv2.VideoCapture replacement).

    Each yielded frame is a BGR ``uint8`` array of shape ``(height, width, 3)`` - the same layout cv2.VideoCapture.read
    produces - so downstream image ops (to_gray, ensure_same_size, ...) are unaffected. Decoding goes through the repo's
    LGPL ffmpeg 8.1.2 binary. The return type is a generator (not a bare Iterator) so callers can ``close()`` it to
    promptly terminate the ffmpeg child.

    The ffmpeg child is isolated from stdin (``-nostdin`` plus ``stdin=DEVNULL``) and every read is bounded by
    ``timeout`` seconds via ``select``, so a stuck or corrupt input cannot hang the caller; the child is always
    terminated and reaped. Callers that only need a subset should pass ``max_frames`` / ``start_frame`` / ``step``
    and/or stop iterating early (closing the generator kills ffmpeg).

    Args:
        video_path: The path to the video to decode.
        max_frames: If set, yield at most this many frames (after start_frame/step filtering).
        start_frame: Skip this many leading frames (0-based index of the first yielded frame).
        step: Yield every ``step``-th frame starting from ``start_frame`` (``step=1`` yields all).
        timeout: Per-read wall-clock budget in seconds.

    Yields:
        One BGR ``uint8`` frame of shape ``(height, width, 3)`` per selected video frame.

    Raises:
        VideoDecodeError: If the video dimensions cannot be probed, ffmpeg fails to start, or a read times out.
        ValueError: If ``step`` is not a positive integer or ``start_frame`` is negative.
    """
    if step < 1:
        raise ValueError(f"`step` must be a positive integer (got {step})")
    if start_frame < 0:
        raise ValueError(f"`start_frame` must be non-negative (got {start_frame})")

    dims = get_video_dimensions(video_path)
    if dims is None:
        raise VideoDecodeError(f"Could not determine dimensions for video: {video_path}")
    width, height = dims

    args = ["-i", video_path]
    # Only push the cap down to ffmpeg when we are decoding contiguously from the start; with start_frame/step the
    # cap applies to *yielded* frames, so it must be enforced Python-side below.
    if max_frames is not None and start_frame == 0 and step == 1:
        args += ["-frames:v", str(int(max_frames))]
    args += ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"]

    frames = _iter_raw_bgr_frames(args, width, height, video_path, timeout)
    try:
        yielded = 0
        for idx, frame in enumerate(frames):
            if idx < start_frame or (idx - start_frame) % step != 0:
                continue
            yield frame
            yielded += 1
            if max_frames is not None and yielded >= max_frames:
                break
    finally:
        frames.close()


def read_video_frame(
    video_path: str,
    frame_idx: int,
    timeout: float = _FFMPEG_DECODE_TIMEOUT_SECONDS,
) -> np.ndarray | None:
    """Read a single frame (0-based ``frame_idx``) as a BGR ``uint8`` array, or None on failure.

    Frame-accurate random access (a drop-in for ``cap.set(CAP_PROP_POS_FRAMES, idx)`` + ``cap.read()``): the ffmpeg
    ``select`` filter decodes from the start and emits exactly the requested frame, avoiding the approximate keyframe
    seek of cv2. Returns BGR to match cv2's ``read()`` output; returns None (rather than raising) so callers keep the
    cv2-style "no frame" branch.

    Args:
        video_path: The path to the video.
        frame_idx: 0-based index of the frame to read.
        timeout: Per-read wall-clock budget in seconds.

    Returns:
        The BGR ``uint8`` frame of shape ``(height, width, 3)``, or None if it cannot be read.
    """
    if frame_idx < 0:
        logger.error("read_video_frame got negative frame index %s for %s", frame_idx, video_path)
        return None

    dims = get_video_dimensions(video_path)
    if dims is None:
        return None
    width, height = dims

    args = [
        "-i",
        video_path,
        "-vf",
        f"select=eq(n\\,{int(frame_idx)})",
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-",
    ]
    frames = _iter_raw_bgr_frames(args, width, height, video_path, timeout)
    try:
        for frame in frames:
            # Copy so the returned array does not alias the (closed) decode buffer.
            return frame.copy()
        logger.warning("Frame %s not available in %s", frame_idx, video_path)
        return None
    except VideoDecodeError:
        logger.exception("Failed to read frame %s from %s", frame_idx, video_path)
        return None
    finally:
        frames.close()


def convert_video_ffmpeg(
    input_video_path: Path,
    ffmpeg_args: Sequence[str],
    hide_output: bool = False,
    output_video_path: Path | None = None,
) -> Path | None:
    """Convert a video using ffmpeg, optionally replacing the input file.

    Args:
        input_video_path: The path to the input video
        ffmpeg_args: The arguments to pass to ffmpeg
        hide_output: Whether to hide the output
        output_video_path: The path to the output video

    Returns:
        The path to the output video or None if the video cannot be converted
    """
    if not input_video_path.exists():
        error_msg = f"Input video not found: {input_video_path}"
        logger.error(error_msg)
        return None

    temp_dir = None
    try:
        if not output_video_path:
            temp_dir = tempfile.mkdtemp(dir=input_video_path.parent)
            temp_path = Path(temp_dir) / f"{input_video_path.stem}.compatible.mp4"
            replace_original = True
        else:
            temp_path = output_video_path
            replace_original = False

        cmd = ["ffmpeg", "-y", "-i", str(input_video_path), *ffmpeg_args, str(temp_path)]

        logger.info("Converting video with ffmpeg: %s", cmd)
        subprocess.run(cmd, capture_output=hide_output, text=True, check=True)

        if temp_path.exists():
            if replace_original:
                input_video_path.unlink()
                temp_path.rename(input_video_path)
                logger.info("Successfully converted video: %s", input_video_path)
                return input_video_path
            else:
                logger.info("Successfully converted video: %s", temp_path)
                return temp_path
        else:
            logger.error("ffmpeg conversion completed but output file not found")
            return None

    except subprocess.CalledProcessError as e:
        logger.error("ffmpeg conversion failed: %s", e.stderr)
        return None
    except Exception as e:  # noqa: BLE001 - ffmpeg/IO failure surface is broad; log and return None
        logger.error("Error during video conversion: %s", e)
        return None
    finally:
        if temp_dir and Path(temp_dir).exists():
            try:
                shutil.rmtree(temp_dir)
                logger.info("Cleaned up temp directory: %s", temp_dir)
            except Exception as e:  # noqa: BLE001 - best-effort temp cleanup must not mask the result
                logger.error("Error during temp directory cleanup: %s", e)


class VideoWriter:
    """
    Helper for writing videos with optional per-frame preprocessing, encoding directly with the vendored LGPL ffmpeg.

    Accepts RGB frames and handles color conversion and resizing internally. Frames are piped (as raw BGR) straight to
    an ffmpeg child that encodes H.264 mp4 with the repo's NVENC/OpenH264 args - so no bundled opencv ffmpeg backend is
    needed and there is no separate post-conversion pass.
    """

    def __init__(
        self,
        output_path: Path,
        fps: float | None = None,
        frame_width: int | None = None,
        frame_height: int | None = None,
        preprocessor: Callable[[np.ndarray, int], np.ndarray] | None = None,
        ffmpeg_args: Sequence[str] | None = None,
    ) -> None:
        """Initialize the VideoWriter

        Args:
            output_path: The path to the output video
            fps: The FPS of the video
            frame_width: The width of the video
            frame_height: The height of the video
            preprocessor: The preprocessor to apply to the video
            ffmpeg_args: The output ffmpeg encoder arguments (defaults to the repo's H.264 args)
        """
        self.output_path = output_path
        self.fps = fps if fps is not None else 10.0
        self.frame_width = frame_width
        self.frame_height = frame_height
        self.preprocessor = preprocessor
        self.ffmpeg_args = list(ffmpeg_args) if ffmpeg_args is not None else get_h264_ffmpeg_args()

        self._proc: subprocess.Popen[bytes] | None = None
        self._frames_written: int = 0
        # ensure directory exists
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def _initialize_writer(self) -> bool:
        if self.frame_width is None or self.frame_height is None:
            logger.warning("Cannot initialize video writer without frame dimensions")
            return False
        try:
            # Raw BGR frames are fed on stdin; ffmpeg encodes to the output path with the configured encoder args.
            input_args = [
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.frame_width}x{self.frame_height}",
                "-r",
                str(self.fps),
                "-i",
                "-",
            ]
            args = [*input_args, *self.ffmpeg_args, str(self.output_path)]
            self._proc = _popen_ffmpeg(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, nostdin=False)
            return True
        except OSError as e:
            logger.warning("Video writer init failed: %s", e)
            return False

    def open(self) -> bool:
        """Eagerly start the underlying ffmpeg encoder.

        Returns:
            True if the encoder was started successfully
        """
        return self._initialize_writer()

    def write_frame(self, frame_rgb: np.ndarray, frame_idx: int) -> bool:
        """Write a frame (RGB) to the video, applying optional preprocessing.

        Args:
            frame_rgb: The frame to write
            frame_idx: The index of the frame

        Returns:
            True if the frame was written successfully
        """
        try:
            # Initialize dimensions on first write if not provided
            if self.frame_width is None or self.frame_height is None:
                self.frame_height, self.frame_width = int(frame_rgb.shape[0]), int(frame_rgb.shape[1])

            # Lazy start the encoder
            if self._proc is None and not self._initialize_writer():
                return False

            # Ensure size matches
            if frame_rgb.shape[:2] != (self.frame_height, self.frame_width):
                frame_rgb = cv2.resize(frame_rgb, (self.frame_width, self.frame_height))

            # Apply preprocessor (e.g., legend), if any
            if self.preprocessor is not None:
                try:
                    frame_rgb = self.preprocessor(frame_rgb, frame_idx)
                except Exception as e:  # noqa: BLE001 - user preprocessor callback can raise anything
                    logger.error("Frame preprocessing failed at %s: %s", frame_idx, e)

            # Convert to BGR and uint8
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            if frame_bgr.dtype != np.uint8:
                frame_bgr = frame_bgr.astype(np.uint8)
            frame_bgr = np.ascontiguousarray(frame_bgr)

            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(frame_bgr.tobytes())
            self._frames_written += 1
            return True
        except (BrokenPipeError, OSError) as e:
            # ffmpeg died mid-stream; surface its stderr for diagnostics and stop accepting frames.
            logger.error("ffmpeg encoder pipe broke at frame %s: %s", frame_idx, e)
            return False
        except Exception as e:  # noqa: BLE001 - per-frame write failure must not abort the video
            logger.error("Error writing frame %s: %s", frame_idx, e)
            return False

    def release(self) -> None:
        """Close the encoder stdin and finalize the output file."""
        if self._proc is None:
            return
        proc, self._proc = self._proc, None
        with suppress(Exception):
            if proc.stdin is not None:
                proc.stdin.close()
        try:
            _, stderr = proc.communicate(timeout=_FFMPEG_ENCODE_TIMEOUT_SECONDS)
        except (subprocess.TimeoutExpired, OSError):
            proc.kill()
            with suppress(Exception):
                proc.communicate(timeout=_FFMPEG_ENCODE_TIMEOUT_SECONDS)
            logger.error("ffmpeg encoder timed out finalizing %s", self.output_path)
            return
        if proc.returncode not in (0, None):
            logger.error(
                "ffmpeg encoder exited %s for %s: %s",
                proc.returncode,
                self.output_path,
                stderr.decode(errors="replace").strip() if stderr else "",
            )
