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

from collections.abc import Iterator
import os
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

import checks.utils.models.cwip.visualization.image_video_utils as mod
from checks.utils.models.cwip.visualization.image_video_utils import (
    WorldCameraVideoPairSampleMethod,
    _check_nvenc_available,
    _select_cpu_fallback,
    _write_video_with_ffmpeg_internal,
    get_pe_image_transform,
    preprocess_world_camera_video_pair,
    tiled_frames_generator,
    to_uint8,
    write_video_with_ffmpeg,
)


class TestToUint8(unittest.TestCase):
    """Tests for to_uint8 function."""

    def test_already_uint8(self) -> None:
        """Test that uint8 arrays pass through unchanged."""
        x = np.array([0, 128, 255], dtype=np.uint8)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, x)

    def test_from_float_normalized(self) -> None:
        """Test conversion from float [0, 1] to uint8."""
        x = np.array([0.0, 0.5, 1.0], dtype=np.float32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, np.array([0, 127, 255], dtype=np.uint8))

    def test_from_float_255_range(self) -> None:
        """Test conversion from float [0, 255] to uint8."""
        x = np.array([0.0, 127.5, 255.0], dtype=np.float32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result, np.array([0, 127, 255], dtype=np.uint8))

    def test_clips_negative_values(self) -> None:
        """Test that negative values are clipped to 0."""
        x = np.array([-0.5, 0.0, 0.5], dtype=np.float32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result[0], 0)

    def test_clips_values_above_one(self) -> None:
        """Test that values slightly above 1 are clipped."""
        x = np.array([0.5, 1.2, 1.4], dtype=np.float32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        # Values > 1 but < 1.5 are clipped to 1, then scaled to 255
        self.assertEqual(result[1], 255)
        self.assertEqual(result[2], 255)

    def test_3d_array(self) -> None:
        """Test conversion of 3D array (like image)."""
        x = np.random.rand(64, 64, 3).astype(np.float32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (64, 64, 3))

    def test_4d_array(self) -> None:
        """Test conversion of 4D array (like video frames)."""
        x = np.random.rand(10, 64, 64, 3).astype(np.float32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)
        self.assertEqual(result.shape, (10, 64, 64, 3))


class TestTiledFramesGenerator(unittest.TestCase):
    """Tests for tiled_frames_generator function."""

    def test_2x2(self) -> None:
        """Test tiled frames generator with 2x2 grid."""
        num_frames = 3
        tile_h, tile_w = 4, 6

        # Create 4 tiles for 2x2 grid
        tiles = [
            np.random.randint(0, 255, (num_frames, 8, 12, 3), dtype=np.uint8),
            np.random.randint(0, 255, (num_frames, 8, 12, 3), dtype=np.uint8),
            np.random.randint(0, 255, (num_frames, 8, 12, 3), dtype=np.uint8),
            np.random.randint(0, 255, (num_frames, 8, 12, 3), dtype=np.uint8),
        ]

        generator = tiled_frames_generator(
            tiles=tiles,
            num_rows=2,
            num_cols=2,
            num_frames=num_frames,
            tile_height=tile_h,
            tile_width=tile_w,
            use_gpu=False,  # Use CPU for testing
        )

        frames = list(generator)
        self.assertEqual(len(frames), num_frames)
        for frame in frames:
            self.assertEqual(frame.shape, (tile_h * 2, tile_w * 2, 3))
            self.assertEqual(frame.dtype, np.uint8)

    def test_with_none_tiles(self) -> None:
        """Test tiled frames generator with None tiles (black placeholders)."""
        num_frames = 2
        tile_h, tile_w = 4, 4

        # Create tiles with some None values
        tiles = [
            np.random.randint(0, 255, (num_frames, 8, 8, 3), dtype=np.uint8),
            None,  # This will be replaced with black tile
            None,
            np.random.randint(0, 255, (num_frames, 8, 8, 3), dtype=np.uint8),
        ]

        generator = tiled_frames_generator(
            tiles=tiles,
            num_rows=2,
            num_cols=2,
            num_frames=num_frames,
            tile_height=tile_h,
            tile_width=tile_w,
            use_gpu=False,
        )

        frames = list(generator)
        self.assertEqual(len(frames), num_frames)
        for frame in frames:
            self.assertEqual(frame.shape, (tile_h * 2, tile_w * 2, 3))
            self.assertEqual(frame.dtype, np.uint8)


class TestGetPeImageTransform(unittest.TestCase):
    """Tests for get_pe_image_transform function."""

    def test_with_int_size(self) -> None:
        """Test get_pe_image_transform with integer size."""
        transform = get_pe_image_transform(image_size=224, normalize=True)

        # Test on a sample tensor
        img = torch.randint(0, 255, (3, 512, 512), dtype=torch.uint8)
        result = transform(img)

        # Should be resized to 224x224 and normalized
        self.assertEqual(result.shape, (3, 224, 224))
        self.assertEqual(result.dtype, torch.float32)

    def test_with_tuple_size(self) -> None:
        """Test get_pe_image_transform with tuple size."""
        transform = get_pe_image_transform(image_size=(256, 384), normalize=False)

        # Test on a sample tensor
        img = torch.randint(0, 255, (3, 512, 512), dtype=torch.uint8)
        result = transform(img)

        # Should be resized to 256x384 and not normalized
        self.assertEqual(result.shape, (3, 256, 384))
        self.assertEqual(result.dtype, torch.float32)
        # Without normalization, values should be in [0, 1]
        self.assertGreaterEqual(result.min(), 0.0)
        self.assertLessEqual(result.max(), 1.0)


class TestWorldCameraVideoPairSampleMethod(unittest.TestCase):
    """Tests for WorldCameraVideoPairSampleMethod enum."""

    def test_enum_values(self) -> None:
        """Test that WorldCameraVideoPairSampleMethod enum values are correct."""
        self.assertEqual(WorldCameraVideoPairSampleMethod.UNIFORM, "uniform")
        self.assertEqual(WorldCameraVideoPairSampleMethod.RANDOM, "random")
        self.assertEqual(WorldCameraVideoPairSampleMethod.FIRST, "first")
        self.assertEqual(WorldCameraVideoPairSampleMethod.LAST, "last")
        self.assertEqual(WorldCameraVideoPairSampleMethod.MIDDLE, "middle")
        self.assertEqual(WorldCameraVideoPairSampleMethod.MIXED, "mixed")


class TestTiledFramesGeneratorEdgeCases(unittest.TestCase):
    """Additional tests for tiled_frames_generator function."""

    def test_3x2_grid(self) -> None:
        """Test tiled frames generator with 3x2 grid."""
        num_frames = 2
        tile_h, tile_w = 8, 8

        # Create 6 tiles for 3x2 grid
        tiles = [np.random.randint(0, 255, (num_frames, 16, 16, 3), dtype=np.uint8) for _ in range(6)]

        generator = tiled_frames_generator(
            tiles=tiles,
            num_rows=3,
            num_cols=2,
            num_frames=num_frames,
            tile_height=tile_h,
            tile_width=tile_w,
            use_gpu=False,
        )

        frames = list(generator)
        self.assertEqual(len(frames), num_frames)
        for frame in frames:
            self.assertEqual(frame.shape, (tile_h * 3, tile_w * 2, 3))

    def test_wrong_tile_count_raises(self) -> None:
        """Test that wrong number of tiles raises ValueError."""
        num_frames = 2
        tile_h, tile_w = 8, 8

        # Create 3 tiles but specify 2x2 grid (should need 4)
        tiles = [np.random.randint(0, 255, (num_frames, 16, 16, 3), dtype=np.uint8) for _ in range(3)]

        with self.assertRaises(ValueError):
            list(
                tiled_frames_generator(
                    tiles=tiles,
                    num_rows=2,
                    num_cols=2,
                    num_frames=num_frames,
                    tile_height=tile_h,
                    tile_width=tile_w,
                    use_gpu=False,
                )
            )

    def test_1x1_grid(self) -> None:
        """Test tiled frames generator with 1x1 grid (single tile)."""
        num_frames = 3
        tile_h, tile_w = 32, 32

        tiles = [np.random.randint(0, 255, (num_frames, 64, 64, 3), dtype=np.uint8)]

        generator = tiled_frames_generator(
            tiles=tiles,
            num_rows=1,
            num_cols=1,
            num_frames=num_frames,
            tile_height=tile_h,
            tile_width=tile_w,
            use_gpu=False,
        )

        frames = list(generator)
        self.assertEqual(len(frames), num_frames)
        for frame in frames:
            self.assertEqual(frame.shape, (tile_h, tile_w, 3))


class TestCheckNvencAvailable(unittest.TestCase):
    """Tests for _check_nvenc_available function."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils._NVENC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.run")
    def test_nvenc_available(self, mock_run: MagicMock) -> None:
        """Test when NVENC is available."""
        mock_run.return_value = MagicMock(returncode=0, stderr="")
        mod._NVENC_AVAILABLE_CACHE = {}

        result = _check_nvenc_available()
        self.assertTrue(result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils._NVENC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.run")
    def test_nvenc_not_available(self, mock_run: MagicMock) -> None:
        """Test when NVENC is not available."""
        mock_run.return_value = MagicMock(returncode=1, stderr="No capable devices found")
        mod._NVENC_AVAILABLE_CACHE = {}

        result = _check_nvenc_available()
        self.assertFalse(result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils._NVENC_AVAILABLE_CACHE", {"h264_nvenc": True})
    def test_uses_cached_result(self) -> None:
        """Test that cached result is used."""
        result = _check_nvenc_available()
        self.assertTrue(result)


class TestGetPeImageTransformEdgeCases(unittest.TestCase):
    """Additional tests for get_pe_image_transform function."""

    def test_with_list_size(self) -> None:
        """Test get_pe_image_transform with list size."""
        transform = get_pe_image_transform(image_size=(128, 256), normalize=True)

        img = torch.randint(0, 255, (3, 512, 512), dtype=torch.uint8)
        result = transform(img)

        self.assertEqual(result.shape, (3, 128, 256))

    def test_batch_of_images(self) -> None:
        """Test transform on batch of images."""
        transform = get_pe_image_transform(image_size=64, normalize=True)

        # Batch of 4 images
        imgs = torch.randint(0, 255, (4, 3, 128, 128), dtype=torch.uint8)
        result = transform(imgs)

        self.assertEqual(result.shape, (4, 3, 64, 64))

    def test_normalization_range(self) -> None:
        """Test that normalization produces expected range."""
        transform = get_pe_image_transform(image_size=32, normalize=True)

        img = torch.randint(0, 255, (3, 64, 64), dtype=torch.uint8)
        result = transform(img)

        # After ImageNet normalization, values can be negative
        # Just check it's float and transformed
        self.assertEqual(result.dtype, torch.float32)


class TestWriteVideoWithFfmpeg(unittest.TestCase):
    """Tests for write_video_with_ffmpeg function."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils._write_video_with_ffmpeg_internal")
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_nvenc_available", return_value=True)
    def test_uses_nvenc_when_available(self, mock_nvenc: MagicMock, mock_internal: MagicMock) -> None:
        """Test that NVENC is used when available."""
        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        write_video_with_ffmpeg(frames, "/tmp/test.mp4", 64, 64, 30)

        mock_internal.assert_called_once()
        _, kwargs = mock_internal.call_args
        self.assertEqual(kwargs.get("nvenc_codec"), "h264_nvenc")

    @patch("checks.utils.models.cwip.visualization.image_video_utils._write_video_with_ffmpeg_internal")
    @patch(
        "checks.utils.models.cwip.visualization.image_video_utils._select_cpu_fallback",
        return_value=("libopenh264", ["-b:v", "2M"]),
    )
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_nvenc_available", return_value=False)
    def test_falls_back_to_cpu_when_nvenc_unavailable(
        self, mock_nvenc: MagicMock, mock_select: MagicMock, mock_internal: MagicMock
    ) -> None:
        """Test CPU fallback when NVENC is not available."""
        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        write_video_with_ffmpeg(frames, "/tmp/test.mp4", 64, 64, 30)

        mock_internal.assert_called_once()
        _, kwargs = mock_internal.call_args
        self.assertIsNone(kwargs.get("nvenc_codec"))
        self.assertEqual(kwargs.get("cpu_codec"), "libopenh264")

    @patch("checks.utils.models.cwip.visualization.image_video_utils._write_video_with_ffmpeg_internal")
    @patch(
        "checks.utils.models.cwip.visualization.image_video_utils._select_cpu_fallback",
        return_value=("libopenh264", ["-b:v", "2M"]),
    )
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_nvenc_available", return_value=True)
    def test_falls_back_to_cpu_on_nvenc_error(
        self, mock_nvenc: MagicMock, mock_select: MagicMock, mock_internal: MagicMock
    ) -> None:
        """Test CPU fallback when NVENC encoding raises RuntimeError."""
        mock_internal.side_effect = [RuntimeError("NVENC failed"), None]
        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        write_video_with_ffmpeg(frames, "/tmp/test.mp4", 64, 64, 30)

        self.assertEqual(mock_internal.call_count, 2)
        # First call: NVENC
        _, kwargs1 = mock_internal.call_args_list[0]
        self.assertEqual(kwargs1.get("nvenc_codec"), "h264_nvenc")
        # Second call: CPU fallback
        _, kwargs2 = mock_internal.call_args_list[1]
        self.assertIsNone(kwargs2.get("nvenc_codec"))
        self.assertEqual(kwargs2.get("cpu_codec"), "libopenh264")

    @patch("checks.utils.models.cwip.visualization.image_video_utils._write_video_with_ffmpeg_internal")
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_nvenc_available", return_value=True)
    def test_converts_iterator_to_list(self, mock_nvenc: MagicMock, mock_internal: MagicMock) -> None:
        """Test that iterator frames are converted to list."""

        def frame_gen() -> Iterator[np.ndarray]:
            for _ in range(3):
                yield np.zeros((64, 64, 3), dtype=np.uint8)

        write_video_with_ffmpeg(frame_gen(), "/tmp/test.mp4", 64, 64, 30)
        mock_internal.assert_called_once()


class TestWriteVideoWithFfmpegInternal(unittest.TestCase):
    """Tests for _write_video_with_ffmpeg_internal function."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.Popen")
    def test_successful_encoding(self, mock_popen: MagicMock) -> None:
        """Test successful encoding."""
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_proc.returncode = 0
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        frames = [np.zeros((64, 64, 3), dtype=np.uint8) for _ in range(3)]
        _write_video_with_ffmpeg_internal(frames, "/tmp/test.mp4", 64, 64, 30, nvenc_codec="h264_nvenc")

        # stdin.write should be called for each frame
        self.assertEqual(mock_proc.stdin.write.call_count, 3)
        mock_proc.stdin.close.assert_called_once()
        # Avoid PIPE deadlock: ffmpeg stderr must not fill an unread pipe
        self.assertEqual(mock_popen.call_args.kwargs.get("stdout"), subprocess.DEVNULL)
        self.assertEqual(mock_popen.call_args.kwargs.get("stderr"), subprocess.DEVNULL)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.Popen")
    def test_broken_pipe_raises(self, mock_popen: MagicMock) -> None:
        """Test BrokenPipeError handling."""
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdin.write.side_effect = BrokenPipeError("pipe broken")
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_proc.returncode = 1
        mock_proc.wait.return_value = None
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        with self.assertRaises(RuntimeError):
            _write_video_with_ffmpeg_internal(frames, "/tmp/test.mp4", 64, 64, 30, nvenc_codec="h264_nvenc")

    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.Popen")
    def test_nonzero_returncode_raises(self, mock_popen: MagicMock) -> None:
        """Test non-zero return code raises RuntimeError."""
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_proc.stderr.read.return_value = b"encoding failed"
        mock_proc.returncode = 1
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        with self.assertRaises(RuntimeError):
            _write_video_with_ffmpeg_internal(frames, "/tmp/test.mp4", 64, 64, 30, nvenc_codec="h264_nvenc")

    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.Popen")
    def test_nvenc_encoding_args(self, mock_popen: MagicMock) -> None:
        """Test that NVENC encoding adds correct arguments."""
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_proc.returncode = 0
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        _write_video_with_ffmpeg_internal(frames, "/tmp/test.mp4", 64, 64, 30, nvenc_codec="h264_nvenc")

        # Check that h264_nvenc codec is used
        cmd = mock_popen.call_args[0][0]
        self.assertIn("h264_nvenc", cmd)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.Popen")
    def test_cpu_fallback_uses_mpeg4_when_passed(self, mock_popen: MagicMock) -> None:
        """Test that CPU fallback uses mpeg4 when cpu_codec=cpu_extra_args passed explicitly."""
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_proc.returncode = 0
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        _write_video_with_ffmpeg_internal(
            frames,
            "/tmp/test.mp4",
            64,
            64,
            30,
            nvenc_codec=None,
            cpu_codec="mpeg4",
            cpu_extra_args=["-q:v", "5"],
        )

        cmd = mock_popen.call_args[0][0]
        self.assertIn("mpeg4", cmd)
        self.assertNotIn("h264_nvenc", cmd)
        self.assertIn("-q:v", cmd)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.Popen")
    def test_cpu_fallback_uses_libopenh264_when_passed(self, mock_popen: MagicMock) -> None:
        """Test that CPU fallback uses libopenh264 when passed explicitly."""
        mock_proc = MagicMock()
        mock_proc.stdin = MagicMock()
        mock_proc.stdout = MagicMock()
        mock_proc.stderr = MagicMock()
        mock_proc.returncode = 0
        mock_proc.pid = 12345
        mock_popen.return_value = mock_proc

        frames = [np.zeros((64, 64, 3), dtype=np.uint8)]
        _write_video_with_ffmpeg_internal(
            frames,
            "/tmp/test.mp4",
            64,
            64,
            30,
            nvenc_codec=None,
            cpu_codec="libopenh264",
            cpu_extra_args=["-b:v", "2M"],
        )

        cmd = mock_popen.call_args[0][0]
        self.assertIn("libopenh264", cmd)
        self.assertNotIn("h264_nvenc", cmd)
        self.assertIn("-b:v", cmd)


class TestGetPeImageTransformExtended(unittest.TestCase):
    """Extended tests for get_pe_image_transform function."""

    def test_no_resize(self) -> None:
        """Test get_pe_image_transform without resize."""
        transform = get_pe_image_transform(image_size=None, normalize=True, include_resize=False)

        img = torch.randint(0, 255, (3, 128, 128), dtype=torch.uint8)
        result = transform(img)

        # Size should not change (no resize)
        self.assertEqual(result.shape, (3, 128, 128))
        self.assertEqual(result.dtype, torch.float32)

    def test_resize_required_without_size_raises(self) -> None:
        """Test that include_resize=True without image_size raises ValueError."""
        with self.assertRaises(ValueError):
            get_pe_image_transform(image_size=None, include_resize=True)

    def test_no_normalize(self) -> None:
        """Test get_pe_image_transform without normalization."""
        transform = get_pe_image_transform(image_size=64, normalize=False)

        img = torch.randint(0, 255, (3, 128, 128), dtype=torch.uint8)
        result = transform(img)

        self.assertEqual(result.shape, (3, 64, 64))
        # Without normalization, values should be in [0, 1] after ToDtype
        self.assertGreaterEqual(result.min(), 0.0)
        self.assertLessEqual(result.max(), 1.0)


class TestCheckNvencAvailableExtended(unittest.TestCase):
    """Extended tests for _check_nvenc_available function."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils._NVENC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.run")
    def test_timeout_returns_false(self, mock_run: MagicMock) -> None:
        """Test that timeout returns False."""
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ffmpeg", timeout=5)
        mod._NVENC_AVAILABLE_CACHE = {}

        result = _check_nvenc_available()
        self.assertFalse(result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils._NVENC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.run")
    def test_generic_exception_returns_false(self, mock_run: MagicMock) -> None:
        """Test that generic exception returns False."""
        mock_run.side_effect = OSError("ffmpeg not found")
        mod._NVENC_AVAILABLE_CACHE = {}

        result = _check_nvenc_available()
        self.assertFalse(result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils._NVENC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils.subprocess.run")
    def test_nvenc_error_message_cannot_load(self, mock_run: MagicMock) -> None:
        """Test NVENC error message with 'Cannot load' in stderr."""
        mock_run.return_value = MagicMock(returncode=1, stderr="Cannot load NVENC library")
        mod._NVENC_AVAILABLE_CACHE = {}

        result = _check_nvenc_available()
        self.assertFalse(result)


class TestToUint8Extended(unittest.TestCase):
    """Extended tests for to_uint8 function."""

    def test_int_array(self) -> None:
        """Test with int32 array in [0, 255] range."""
        x = np.array([0, 128, 255], dtype=np.int32)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)

    def test_float64_array(self) -> None:
        """Test with float64 array."""
        x = np.array([0.0, 0.5, 1.0], dtype=np.float64)
        result = to_uint8(x)
        self.assertEqual(result.dtype, np.uint8)


class TestWriteVideoWithFfmpegMock(unittest.TestCase):
    """Mock-based tests for write_video_with_ffmpeg function."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils._write_video_with_ffmpeg_internal")
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_nvenc_available", return_value=True)
    def test_nvenc_success(self, mock_nvenc: MagicMock, mock_internal: MagicMock) -> None:
        """Test that NVENC path is used when available."""
        frames = np.random.randint(0, 255, (4, 32, 32, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "test.mp4")
            mock_internal.return_value = None
            write_video_with_ffmpeg(frames, output_path, 32, 32, fps=30)
            mock_internal.assert_called_once()
            _, kwargs = mock_internal.call_args
            self.assertEqual(kwargs.get("nvenc_codec"), "h264_nvenc")


class TestTiledFramesGeneratorGrid(unittest.TestCase):
    """Grid-based tests for tiled_frames_generator."""

    def test_basic_1x2_tiling(self) -> None:
        """Test basic frame tiling with 1x2 grid."""
        tiles = [
            np.random.randint(0, 255, (4, 32, 32, 3), dtype=np.uint8),
            np.random.randint(0, 255, (4, 32, 32, 3), dtype=np.uint8),
        ]
        result = list(
            tiled_frames_generator(
                tiles, num_rows=1, num_cols=2, num_frames=4, tile_height=32, tile_width=32, use_gpu=False
            )
        )
        self.assertEqual(len(result), 4)  # 4 frames
        self.assertEqual(result[0].shape[0], 32)  # 1 row * 32
        self.assertEqual(result[0].shape[1], 64)  # 2 cols * 32

    def test_tiling_with_none_tile(self) -> None:
        """Test tiling when some tiles are None (black placeholder)."""
        tiles = [
            np.random.randint(0, 255, (4, 32, 32, 3), dtype=np.uint8),
            None,  # Black placeholder
        ]
        result = list(
            tiled_frames_generator(
                tiles, num_rows=1, num_cols=2, num_frames=4, tile_height=32, tile_width=32, use_gpu=False
            )
        )
        self.assertEqual(len(result), 4)

    def test_tiling_2x2_grid(self) -> None:
        """Test tiling with 2x2 grid."""
        tiles = [
            np.random.randint(0, 255, (2, 16, 16, 3), dtype=np.uint8),
            np.random.randint(0, 255, (2, 16, 16, 3), dtype=np.uint8),
            np.random.randint(0, 255, (2, 16, 16, 3), dtype=np.uint8),
            np.random.randint(0, 255, (2, 16, 16, 3), dtype=np.uint8),
        ]
        result = list(
            tiled_frames_generator(
                tiles, num_rows=2, num_cols=2, num_frames=2, tile_height=16, tile_width=16, use_gpu=False
            )
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].shape, (32, 32, 3))


class TestGetPeImageTransformAdditional(unittest.TestCase):
    """Additional tests for get_pe_image_transform."""

    def test_no_resize_no_normalize(self) -> None:
        """Test transform with no resize and no normalize."""
        transform = get_pe_image_transform(image_size=32, normalize=False, include_resize=False)
        self.assertIsNotNone(transform)

    def test_list_image_size(self) -> None:
        """Test transform with list image_size."""
        transform = get_pe_image_transform(image_size=(224, 224))
        self.assertIsNotNone(transform)

    def test_batch_of_images(self) -> None:
        """Test transform on a batch of images (4D tensor)."""
        transform = get_pe_image_transform(image_size=32, normalize=True)
        images = torch.randint(0, 255, (2, 3, 64, 64), dtype=torch.uint8)
        result = transform(images)
        self.assertEqual(result.shape, (2, 3, 32, 32))


class TestPreprocessWorldCameraVideoPair(unittest.TestCase):
    """Tests for preprocess_world_camera_video_pair function."""

    def setUp(self) -> None:
        """Reset the NVDEC-usability cache before each test."""
        mod._nvdec_usable = None

    def tearDown(self) -> None:
        """Reset the NVDEC-usability cache after each test."""
        mod._nvdec_usable = None

    def _create_mock_torchcodec_decoder(
        self, num_frames: int = 10, fps: float = 30.0, H: int = 64, W: int = 64
    ) -> MagicMock:
        """Create a mock VideoDecoder that returns consistent data."""
        mock_decoder = MagicMock()
        mock_metadata = MagicMock()
        mock_metadata.average_fps = fps
        mock_metadata.num_frames = num_frames
        mock_decoder.metadata = mock_metadata

        # Mock get_frames_at to return FrameBatch
        mock_frame_batch = MagicMock()
        mock_frame_batch.data = torch.randint(0, 255, (num_frames, 3, H, W), dtype=torch.uint8).float() / 255.0
        mock_decoder.get_frames_at.return_value = mock_frame_batch

        return mock_decoder

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_basic_torchcodec(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test basic preprocessing with torchcodec."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            sample_method="uniform",
        )
        self.assertIn("world_video", result)
        self.assertIn("camera_video", result)
        self.assertEqual(result["num_frames"], 4)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_first_sample_method(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test 'first' sample method."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=3,
            sample_method="first",
        )
        self.assertEqual(result["num_frames"], 3)
        self.assertEqual(result["camera_frame_indices"], [0, 1, 2])

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_last_sample_method(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test 'last' sample method."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=3,
            sample_method="last",
        )
        self.assertEqual(result["num_frames"], 3)
        self.assertEqual(result["camera_frame_indices"], [7, 8, 9])

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_middle_sample_method(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test 'middle' sample method."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            sample_method="middle",
        )
        self.assertEqual(result["num_frames"], 4)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_random_sample_method(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test 'random' sample method with seed."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            sample_method="random",
            seed=42,
        )
        self.assertEqual(result["num_frames"], 4)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_mixed_sample_method(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test 'mixed' sample method (randomly picks one of the other methods)."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            sample_method="mixed",
            seed=42,
        )
        self.assertEqual(result["num_frames"], 4)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_all_frames(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test num_frames=-1 to get all frames."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=-1,
        )
        self.assertEqual(result["num_frames"], 10)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_with_transform(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test preprocessing with a transform applied."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        transform = get_pe_image_transform(image_size=32, normalize=True)
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            transform=transform,
        )
        self.assertIn("world_video", result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_with_paired_augmentation(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test preprocessing with paired augmentation."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        # Simple paired augmentation: identity
        paired_aug = MagicMock(side_effect=lambda w, c: (w, c))
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            paired_augmentation=paired_aug,
            image_size=(64, 64),
        )
        self.assertIn("world_video", result)
        paired_aug.assert_called_once()

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_different_fps_videos(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test preprocessing when world and camera have different FPS."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=30, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=20, fps=20.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            verbose=True,
        )
        self.assertEqual(result["num_frames"], 4)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_fewer_frames_than_requested(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test when video has fewer frames than requested."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=3, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=3, fps=30.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=10,
            verbose=True,
        )
        # Should cap at available frames
        self.assertLessEqual(result["num_frames"], 3)

    def test_invalid_world_path(self) -> None:
        """Test that invalid world video path raises ValueError."""
        with self.assertRaises(ValueError):
            preprocess_world_camera_video_pair(
                world_video_path="/nonexistent/world.mp4",
                camera_video_path="/nonexistent/camera.mp4",
            )

    def test_paired_augmentation_without_image_size(self) -> None:
        """Test that paired_augmentation without image_size raises ValueError."""
        with self.assertRaises(ValueError):
            preprocess_world_camera_video_pair(
                world_video_path="/fake/world.mp4",
                camera_video_path="/fake/camera.mp4",
                paired_augmentation=lambda w, c: (w, c),
                image_size=None,
            )

    @patch("checks.utils.models.cwip.visualization.image_video_utils.torch.cuda.is_available", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_nvdec_open_failure_falls_back_to_cpu(
        self, mock_vd_cls: MagicMock, mock_exists: MagicMock, mock_cuda: MagicMock
    ) -> None:
        """When the GPU (NVDEC) decoder fails to construct, decoding falls back to a CPU torchcodec decoder."""

        def make_decoder(path: str, num_ffmpeg_threads: int = 0, device: str = "cpu") -> MagicMock:
            if device == "cuda":
                raise RuntimeError("NVDEC init failed")
            return self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0)

        mock_vd_cls.side_effect = make_decoder

        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            verbose=True,
        )
        self.assertIn("world_video", result)
        self.assertEqual(result["num_frames"], 4)
        # NVDEC was marked unusable and CPU decoders were constructed.
        self.assertFalse(mod._nvdec_usable)
        cpu_calls = [c for c in mock_vd_cls.call_args_list if c.kwargs.get("device") == "cpu"]
        self.assertTrue(cpu_calls)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_with_nearest_interpolation_mode(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test with 'nearest' world_frame_interpolation_mode."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        paired_aug = MagicMock(side_effect=lambda w, c: (w, c))
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            paired_augmentation=paired_aug,
            image_size=(32, 32),
            world_frame_interpolation_mode="nearest",
        )
        self.assertIn("world_video", result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_with_bilinear_interpolation_mode(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test with 'bilinear' world_frame_interpolation_mode (falls back to nearest-exact)."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        paired_aug = MagicMock(side_effect=lambda w, c: (w, c))
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            paired_augmentation=paired_aug,
            image_size=(32, 32),
            world_frame_interpolation_mode="bilinear",
        )
        self.assertIn("world_video", result)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_different_fps_verbose(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test with different world/camera FPS and verbose=True (covers L618-619)."""
        # World at 30fps, camera at 15fps -> different effective frames
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=30, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=15, fps=15.0),
        ]
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            verbose=True,
        )
        self.assertIn("world_video", result)
        self.assertEqual(result["num_frames"], 4)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_paired_augmentation_verbose(self, mock_vd_cls: MagicMock, mock_exists: MagicMock) -> None:
        """Test with paired_augmentation and verbose=True (covers L732, L747-755)."""
        mock_vd_cls.side_effect = [
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
        ]
        paired_aug = MagicMock(side_effect=lambda w, c: (w, c))
        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            paired_augmentation=paired_aug,
            image_size=(32, 32),
            verbose=True,
        )
        self.assertIn("world_video", result)
        paired_aug.assert_called_once()

    def test_invalid_sample_method(self) -> None:
        """Test that invalid sample method raises ValueError (covers L667)."""
        with (
            patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True),
            patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder") as mock_vd_cls,
        ):
            mock_vd_cls.side_effect = [
                self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
                self._create_mock_torchcodec_decoder(num_frames=10, fps=30.0),
            ]
            with self.assertRaises(ValueError):
                preprocess_world_camera_video_pair(
                    world_video_path="/fake/world.mp4",
                    camera_video_path="/fake/camera.mp4",
                    num_frames=4,
                    sample_method="invalid_method",
                )


class TestTorchcodecFallbackCaching(unittest.TestCase):
    """Tests for the torchcodec NVDEC sanity check, CPU fallback, and process-wide caching."""

    def setUp(self) -> None:
        """Reset the NVDEC-usability cache before each test."""
        mod._nvdec_usable = None

    def tearDown(self) -> None:
        """Reset the NVDEC-usability cache after each test to avoid polluting other tests."""
        mod._nvdec_usable = None

    def _create_mock_torchcodec_decoder(
        self, num_frames: int = 10, fps: float = 30.0, H: int = 64, W: int = 64
    ) -> MagicMock:
        """Create a mock VideoDecoder whose get_frames_at returns a consistent FrameBatch."""
        mock_decoder = MagicMock()
        mock_decoder.metadata.average_fps = fps
        mock_decoder.metadata.num_frames = num_frames
        mock_frame_batch = MagicMock()
        mock_frame_batch.data = torch.randint(0, 255, (num_frames, 3, H, W), dtype=torch.uint8).float() / 255.0
        mock_decoder.get_frames_at.return_value = mock_frame_batch
        return mock_decoder

    @patch("checks.utils.models.cwip.visualization.image_video_utils.torch.cuda.is_available", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_sanity_check_failure_falls_back_to_cpu(
        self, mock_vd_cls: MagicMock, mock_exists: MagicMock, mock_cuda: MagicMock
    ) -> None:
        """Simulate NVDEC failure (e.g. AV_PIX_FMT_CUDA mismatch) during the sanity-check decode."""

        def make_decoder(path: str, num_ffmpeg_threads: int = 0, device: str = "cpu") -> MagicMock:
            decoder = self._create_mock_torchcodec_decoder(num_frames=10)
            if device == "cuda":
                # Constructor succeeds but the sanity-check decode raises, like a real NVDEC failure.
                decoder.get_frames_at.side_effect = RuntimeError("Expected format to be AV_PIX_FMT_CUDA, got yuv420p")
            return decoder

        mock_vd_cls.side_effect = make_decoder

        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
            verbose=True,
        )
        self.assertIn("world_video", result)
        self.assertEqual(result["num_frames"], 4)
        self.assertFalse(mod._nvdec_usable)

    @patch("checks.utils.models.cwip.visualization.image_video_utils.torch.cuda.is_available", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_cached_failure_skips_nvdec(
        self, mock_vd_cls: MagicMock, mock_exists: MagicMock, mock_cuda: MagicMock
    ) -> None:
        """After NVDEC is marked unusable, only CPU decoders are constructed (no GPU attempt)."""
        mod._nvdec_usable = False
        mock_vd_cls.side_effect = lambda path, num_ffmpeg_threads=0, device="cpu": self._create_mock_torchcodec_decoder(
            num_frames=10
        )

        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
        )
        self.assertIn("world_video", result)
        # No CUDA decoder should ever be constructed once NVDEC is known-bad.
        cuda_calls = [c for c in mock_vd_cls.call_args_list if c.kwargs.get("device") == "cuda"]
        self.assertEqual(cuda_calls, [])

    @patch("checks.utils.models.cwip.visualization.image_video_utils.torch.cuda.is_available", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.os.path.exists", return_value=True)
    @patch("checks.utils.models.cwip.visualization.image_video_utils.VideoDecoder")
    def test_cached_success_skips_sanity_check(
        self, mock_vd_cls: MagicMock, mock_exists: MagicMock, mock_cuda: MagicMock
    ) -> None:
        """After NVDEC is verified, subsequent opens skip the sanity-check decode."""
        mod._nvdec_usable = True

        mock_decoder = self._create_mock_torchcodec_decoder(num_frames=10)
        mock_vd_cls.side_effect = [
            mock_decoder,
            self._create_mock_torchcodec_decoder(num_frames=10),
        ]

        result = preprocess_world_camera_video_pair(
            world_video_path="/fake/world.mp4",
            camera_video_path="/fake/camera.mp4",
            num_frames=4,
        )
        self.assertIn("world_video", result)
        # The sanity-check call is get_frames_at([0]); it must NOT appear when NVDEC is already verified.
        for call_args in mock_decoder.get_frames_at.call_args_list:
            self.assertNotEqual(call_args, unittest.mock.call([0]))


class TestWriteVideoWithFfmpegCpuFallbackReal(unittest.TestCase):
    """Real (un-mocked) encoding test verifying CPU fallback produces a valid video."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_nvenc_available", return_value=False)
    def test_cpu_fallback_produces_valid_video(self, _mock_nvenc: MagicMock) -> None:
        """Write frames through the real ffmpeg subprocess with best available CPU codec."""
        num_frames = 3
        H, W = 128, 128
        frames = [np.random.randint(0, 255, (H, W, 3), dtype=np.uint8) for _ in range(num_frames)]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "cpu_fallback.mp4")
            write_video_with_ffmpeg(frames, output_path, W, H, fps=30)

            self.assertTrue(os.path.exists(output_path))
            self.assertGreater(os.path.getsize(output_path), 0)


class TestSelectCpuFallback(unittest.TestCase):
    """Tests for _select_cpu_fallback and CPU fallback path using libopenh264 when available."""

    @patch("checks.utils.models.cwip.visualization.image_video_utils._CPU_CODEC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_cpu_codec_available")
    def test_prefers_libopenh264_when_available(self, mock_check: MagicMock) -> None:
        """Test that libopenh264 is preferred when available."""
        mock_check.return_value = True
        codec, args = _select_cpu_fallback()
        self.assertEqual(codec, "libopenh264")
        self.assertEqual(args, ["-b:v", "2M"])
        mock_check.assert_called_once_with("libopenh264")

    @patch("checks.utils.models.cwip.visualization.image_video_utils._CPU_CODEC_AVAILABLE_CACHE", {})
    @patch("checks.utils.models.cwip.visualization.image_video_utils._check_cpu_codec_available")
    def test_falls_back_to_mpeg4_when_libopenh264_unavailable(self, mock_check: MagicMock) -> None:
        """Test that mpeg4 is used when libopenh264 is unavailable."""
        mock_check.side_effect = [False, True]
        codec, args = _select_cpu_fallback()
        self.assertEqual(codec, "mpeg4")
        self.assertEqual(args, ["-q:v", "5"])
        self.assertEqual(mock_check.call_count, 2)


if __name__ == "__main__":
    unittest.main()
