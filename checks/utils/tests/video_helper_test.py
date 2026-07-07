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

"""Unit tests for image module."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, call, patch

import numpy as np

from checks.utils import video
from checks.utils.overlay_video_helper import OverlayVideoHelper


class TestIsNvencAvailable(unittest.TestCase):
    """Tests for is_nvenc_available function."""

    def setUp(self) -> None:
        video._NVENC_AVAILABLE = None

    def tearDown(self) -> None:
        video._NVENC_AVAILABLE = None

    @patch("checks.utils.video.subprocess.run")
    def test_returns_true_when_nvenc_works(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        self.assertTrue(video.is_nvenc_available())

    @patch("checks.utils.video.subprocess.run")
    def test_returns_false_when_nvenc_fails(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=1, stderr="No capable devices found")
        self.assertFalse(video.is_nvenc_available())

    @patch("checks.utils.video.subprocess.run")
    def test_caches_result(self, mock_run: MagicMock) -> None:
        mock_run.return_value = MagicMock(returncode=0)
        video.is_nvenc_available()
        video.is_nvenc_available()
        mock_run.assert_called_once()

    @patch("checks.utils.video.subprocess.run")
    def test_timeout_returns_false(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = subprocess.TimeoutExpired(cmd="ffmpeg", timeout=5)
        self.assertFalse(video.is_nvenc_available())

    @patch("checks.utils.video.subprocess.run")
    def test_oserror_returns_false(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = OSError("ffmpeg not found")
        self.assertFalse(video.is_nvenc_available())


class TestGetH264FfmpegArgs(unittest.TestCase):
    """Tests for get_h264_ffmpeg_args function."""

    def tearDown(self) -> None:
        video._NVENC_AVAILABLE = None

    @patch("checks.utils.video.is_nvenc_available", return_value=True)
    def test_returns_nvenc_args_when_available(self, _: MagicMock) -> None:
        args = video.get_h264_ffmpeg_args()
        self.assertIn("h264_nvenc", args)
        self.assertNotIn("libopenh264", args)

    @patch("checks.utils.video.is_nvenc_available", return_value=False)
    def test_returns_openh264_args_when_nvenc_unavailable(self, _: MagicMock) -> None:
        args = video.get_h264_ffmpeg_args()
        self.assertIn("libopenh264", args)
        self.assertNotIn("h264_nvenc", args)

    @patch("checks.utils.video.is_nvenc_available", return_value=True)
    def test_include_audio_adds_aac(self, _: MagicMock) -> None:
        args = video.get_h264_ffmpeg_args(include_audio=True)
        self.assertIn("-c:a", args)
        self.assertIn("aac", args)

    @patch("checks.utils.video.is_nvenc_available", return_value=True)
    def test_no_audio_by_default(self, _: MagicMock) -> None:
        args = video.get_h264_ffmpeg_args()
        self.assertNotIn("-c:a", args)


class TestConvertVideoFFmpeg(unittest.TestCase):
    """Test cases for convert_video_ffmpeg function."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        # Create temporary directory for test files
        self.test_dir = Path(tempfile.mkdtemp())
        self.input_video = self.test_dir / "test_input.mp4"
        self.output_video = self.test_dir / "test_output.mp4"

        # Create a dummy input video file
        self.input_video.write_text("dummy video content")

        # Sample ffmpeg arguments
        self.sample_ffmpeg_args = ["-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", "-preset", "p4"]

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        # Remove temporary directory and all contents
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    def test_convert_video_with_explicit_output_path_success(self) -> None:
        """Test successful video conversion with explicit output path."""
        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()

            # Create output file to simulate ffmpeg success
            self.output_video.write_text("converted video content")

            result = video.convert_video_ffmpeg(
                input_video_path=self.input_video,
                ffmpeg_args=self.sample_ffmpeg_args,
                output_video_path=self.output_video,
            )

            # Verify result
            self.assertEqual(result, self.output_video)

            # Verify subprocess was called with correct arguments
            expected_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(self.input_video),
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "p4",
                str(self.output_video),
            ]
            mock_run.assert_called_once_with(expected_cmd, capture_output=False, text=True, check=True)

    @patch("tempfile.mkdtemp")
    def test_convert_video_replace_original_success(self, mock_mkdtemp: MagicMock) -> None:
        """Test successful video conversion that replaces original file."""
        # Setup mock temp directory
        temp_dir = self.test_dir / "temp_conversion"
        temp_dir.mkdir()
        mock_mkdtemp.return_value = str(temp_dir)

        temp_output = temp_dir / "test_input.compatible.mp4"

        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()

            # Create temp output file to simulate ffmpeg success
            temp_output.write_text("converted video content")

            result = video.convert_video_ffmpeg(
                input_video_path=self.input_video, ffmpeg_args=self.sample_ffmpeg_args, output_video_path=None
            )

            # Verify result - should return the original path (after replacement)
            self.assertEqual(result, self.input_video)

            # Verify temp directory was created in parent of input
            mock_mkdtemp.assert_called_once_with(dir=self.input_video.parent)

            # Verify subprocess was called with correct temp path
            expected_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(self.input_video),
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "p4",
                str(temp_output),
            ]
            mock_run.assert_called_once_with(expected_cmd, capture_output=False, text=True, check=True)

    def test_convert_video_input_not_exists(self) -> None:
        """Test conversion with non-existent input file."""
        non_existent_input = self.test_dir / "non_existent.mp4"

        with patch("checks.utils.video.logger") as mock_logger:
            result = video.convert_video_ffmpeg(
                input_video_path=non_existent_input,
                ffmpeg_args=self.sample_ffmpeg_args,
                output_video_path=self.output_video,
            )

            # Verify function returns None
            self.assertIsNone(result)

            # Verify error was logged
            mock_logger.error.assert_called_once_with(f"Input video not found: {non_existent_input}")

    def test_convert_video_subprocess_error(self) -> None:
        """Test conversion when subprocess fails."""
        with patch("subprocess.run") as mock_run:
            # Mock subprocess failure
            error = subprocess.CalledProcessError(returncode=1, cmd="ffmpeg", stderr="ffmpeg error message")
            mock_run.side_effect = error

            with patch("checks.utils.video.logger") as mock_logger:
                result = video.convert_video_ffmpeg(
                    input_video_path=self.input_video,
                    ffmpeg_args=self.sample_ffmpeg_args,
                    output_video_path=self.output_video,
                )

                # Verify function returns None
                self.assertIsNone(result)

                # Verify error was logged
                mock_logger.error.assert_called_once_with("ffmpeg conversion failed: %s", "ffmpeg error message")

    def test_convert_video_output_file_not_created(self) -> None:
        """Test conversion when ffmpeg succeeds but output file isn't created."""
        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()
            # Don't create output file to simulate this edge case

            with patch("checks.utils.video.logger") as mock_logger:
                result = video.convert_video_ffmpeg(
                    input_video_path=self.input_video,
                    ffmpeg_args=self.sample_ffmpeg_args,
                    output_video_path=self.output_video,
                )

                # Verify function returns None
                self.assertIsNone(result)

                # Verify error was logged
                mock_logger.error.assert_called_once_with("ffmpeg conversion completed but output file not found")

    def test_convert_video_general_exception(self) -> None:
        """Test conversion when an unexpected exception occurs."""
        with patch("subprocess.run") as mock_run:
            # Mock unexpected exception
            mock_run.side_effect = OSError("Unexpected OS error")

            with patch("checks.utils.video.logger") as mock_logger:
                result = video.convert_video_ffmpeg(
                    input_video_path=self.input_video,
                    ffmpeg_args=self.sample_ffmpeg_args,
                    output_video_path=self.output_video,
                )

                # Verify function returns None
                self.assertIsNone(result)

                # Verify error was logged (lazy formatting: format string + exception arg)
                mock_logger.error.assert_called_once()
                error_args = mock_logger.error.call_args.args
                self.assertEqual(error_args[0], "Error during video conversion: %s")
                self.assertIsInstance(error_args[1], OSError)
                self.assertEqual(str(error_args[1]), "Unexpected OS error")

    def test_convert_video_empty_ffmpeg_args(self) -> None:
        """Test conversion with empty ffmpeg arguments."""
        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()

            # Create output file to simulate ffmpeg success
            self.output_video.write_text("converted video content")

            result = video.convert_video_ffmpeg(
                input_video_path=self.input_video,
                ffmpeg_args=[],  # Empty args
                output_video_path=self.output_video,
            )

            # Verify result
            self.assertEqual(result, self.output_video)

            # Verify subprocess was called with minimal arguments
            expected_cmd = ["ffmpeg", "-y", "-i", str(self.input_video), str(self.output_video)]
            mock_run.assert_called_once_with(expected_cmd, capture_output=False, text=True, check=True)

    def test_convert_video_complex_ffmpeg_args(self) -> None:
        """Test conversion with complex ffmpeg arguments."""
        complex_args = [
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
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-movflags",
            "+faststart",
        ]

        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()

            # Create output file to simulate ffmpeg success
            self.output_video.write_text("converted video content")

            result = video.convert_video_ffmpeg(
                input_video_path=self.input_video, ffmpeg_args=complex_args, output_video_path=self.output_video
            )

            # Verify result
            self.assertEqual(result, self.output_video)

            # Verify subprocess was called with all arguments
            expected_cmd = ["ffmpeg", "-y", "-i", str(self.input_video), *complex_args, str(self.output_video)]
            mock_run.assert_called_once_with(expected_cmd, capture_output=False, text=True, check=True)

    @patch("checks.utils.video.logger")
    def test_convert_video_logging_success_with_output_path(self, mock_logger: MagicMock) -> None:
        """Test that success logging works correctly with explicit output path."""
        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()

            # Create output file to simulate ffmpeg success
            self.output_video.write_text("converted video content")

            video.convert_video_ffmpeg(
                input_video_path=self.input_video,
                ffmpeg_args=self.sample_ffmpeg_args,
                output_video_path=self.output_video,
            )

            # Verify logging calls
            expected_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(self.input_video),
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "p4",
                str(self.output_video),
            ]
            expected_calls = [
                call("Converting video with ffmpeg: %s", expected_cmd),
                call("Successfully converted video: %s", self.output_video),
            ]
            mock_logger.info.assert_has_calls(expected_calls)

    @patch("tempfile.mkdtemp")
    @patch("checks.utils.video.logger")
    def test_convert_video_logging_success_replace_original(
        self, mock_logger: MagicMock, mock_mkdtemp: MagicMock
    ) -> None:
        """Test that success logging works correctly when replacing original."""
        # Setup mock temp directory
        temp_dir = self.test_dir / "temp_conversion"
        temp_dir.mkdir()
        mock_mkdtemp.return_value = str(temp_dir)

        temp_output = temp_dir / "test_input.compatible.mp4"

        with patch("subprocess.run") as mock_run:
            # Mock successful subprocess execution
            mock_run.return_value = MagicMock()

            # Create temp output file to simulate ffmpeg success
            temp_output.write_text("converted video content")

            video.convert_video_ffmpeg(
                input_video_path=self.input_video, ffmpeg_args=self.sample_ffmpeg_args, output_video_path=None
            )

            # Verify logging calls
            expected_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                str(self.input_video),
                "-c:v",
                "h264_nvenc",
                "-pix_fmt",
                "yuv420p",
                "-preset",
                "p4",
                str(temp_output),
            ]
            expected_calls = [
                call("Converting video with ffmpeg: %s", expected_cmd),
                call("Successfully converted video: %s", self.input_video),
            ]
            mock_logger.info.assert_has_calls(expected_calls)

    def test_convert_video_hide_output_true(self) -> None:
        """Test that hide_output=True sets capture_output=True."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock()
            self.output_video.write_text("converted video content")

            video.convert_video_ffmpeg(
                input_video_path=self.input_video,
                ffmpeg_args=self.sample_ffmpeg_args,
                output_video_path=self.output_video,
                hide_output=True,
            )

            # Verify capture_output=True when hide_output=True
            mock_run.assert_called_once()
            _args, kwargs = mock_run.call_args
            self.assertTrue(kwargs["capture_output"])


def _ffprobe_result(stdout: str, returncode: int = 0, stderr: str = "") -> MagicMock:
    """Build a mock subprocess.run result mimicking an ffprobe JSON invocation."""
    return MagicMock(returncode=returncode, stdout=stdout, stderr=stderr)


class TestGetVideoFPS(unittest.TestCase):
    @patch("checks.utils.video.subprocess.run")
    def test_success_returns_fps(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _ffprobe_result('{"streams": [{"r_frame_rate": "30000/1001"}]}')

        fps = video.get_video_fps("/path/to/video.mp4")

        assert fps is not None
        self.assertAlmostEqual(fps, 30000.0 / 1001.0, places=4)
        # ffprobe (not cv2) is used for metadata now.
        self.assertEqual(mock_run.call_args.args[0][0], "ffprobe")

    @patch("checks.utils.video.subprocess.run")
    def test_integer_rate_returns_fps(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _ffprobe_result('{"streams": [{"r_frame_rate": "24/1"}]}')
        self.assertEqual(video.get_video_fps("/v.mp4"), 24.0)

    @patch("checks.utils.video.subprocess.run")
    def test_returns_none_when_fps_zero(self, mock_run: MagicMock) -> None:
        """Test that get_video_fps returns None when FPS is zero or invalid."""
        mock_run.return_value = _ffprobe_result('{"streams": [{"r_frame_rate": "0/0"}]}')
        self.assertIsNone(video.get_video_fps("/v.mp4"))

    @patch("checks.utils.video.subprocess.run")
    def test_failed_probe_returns_none_and_logs(self, mock_run: MagicMock) -> None:
        """Test that get_video_fps returns None and logs error when ffprobe fails."""
        mock_run.return_value = _ffprobe_result("", returncode=1, stderr="bad input")

        with patch("checks.utils.video.logger") as mock_logger:
            fps = video.get_video_fps("/bad/video.mp4")
            self.assertIsNone(fps)
            mock_logger.error.assert_called_once()


class TestGetVideoFrameCount(unittest.TestCase):
    @patch("checks.utils.video.subprocess.run")
    def test_uses_nb_frames_fast_path(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _ffprobe_result('{"streams": [{"nb_frames": "120"}]}')
        self.assertEqual(video.get_video_frame_count("/v.mp4"), 120)
        mock_run.assert_called_once()

    @patch("checks.utils.video.subprocess.run")
    def test_falls_back_to_count_frames(self, mock_run: MagicMock) -> None:
        mock_run.side_effect = [
            _ffprobe_result('{"streams": [{}]}'),  # nb_frames missing
            _ffprobe_result('{"streams": [{"nb_read_frames": "97"}]}'),  # exact count
        ]
        self.assertEqual(video.get_video_frame_count("/v.mp4"), 97)
        self.assertEqual(mock_run.call_count, 2)

    @patch("checks.utils.video.subprocess.run")
    def test_returns_none_when_unprobeable(self, mock_run: MagicMock) -> None:
        mock_run.return_value = _ffprobe_result("", returncode=1, stderr="bad")
        self.assertIsNone(video.get_video_frame_count("/v.mp4"))


class TestVideoOverlayHelper(unittest.TestCase):
    """Tests for VideoOverlayHelper class."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = self.temp_dir / "out"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)

    @patch("checks.utils.overlay_video_helper.VideoWriter")
    @patch("checks.utils.overlay_video_helper.get_video_frame_count", return_value=100)
    def test_initialize_video_writer_success(self, _mock_count: MagicMock, mock_writer_cls: MagicMock) -> None:
        writer = MagicMock()
        writer.open.return_value = True
        mock_writer_cls.return_value = writer

        helper = OverlayVideoHelper(clip_id="clip1", output_dir=str(self.output_dir))
        ok = helper.initialize_video_writer(
            video_path="/path/to/input.mp4",
            naming_suffix="renamed_suffix",
            target_width=320,
            target_height=240,
            fps=12.5,
        )

        self.assertTrue(ok)
        self.assertEqual(helper.frame_width, 320)
        self.assertEqual(helper.frame_height, 240)
        self.assertEqual(helper.fps, 12.5)
        self.assertEqual(helper.original_video_path, "/path/to/input.mp4")
        self.assertEqual(helper.get_frame_count(), 100)
        self.assertTrue(str(helper.video_output_path).endswith("clip1.renamed_suffix.mp4"))
        mock_writer_cls.assert_called_once()
        writer.open.assert_called_once()

    @patch("checks.utils.overlay_video_helper.VideoWriter")
    @patch("checks.utils.overlay_video_helper.get_video_frame_count", return_value=0)
    def test_initialize_video_writer_fails_opening_video(
        self, _mock_count: MagicMock, mock_writer_cls: MagicMock
    ) -> None:
        helper = OverlayVideoHelper(clip_id="clip1", output_dir=str(self.output_dir))
        ok = helper.initialize_video_writer(video_path="/bad/input.mp4")
        self.assertFalse(ok)
        mock_writer_cls.assert_not_called()

    @patch("checks.utils.overlay_video_helper.VideoWriter")
    @patch("checks.utils.overlay_video_helper.get_video_frame_count", return_value=100)
    def test_initialize_video_writer_writer_open_fails(
        self, _mock_count: MagicMock, mock_writer_cls: MagicMock
    ) -> None:
        # Writer that never opens
        writer = MagicMock()
        writer.open.return_value = False
        mock_writer_cls.return_value = writer

        helper = OverlayVideoHelper(clip_id="clip1", output_dir=str(self.output_dir))
        ok = helper.initialize_video_writer(video_path="/path/to/input.mp4")
        self.assertFalse(ok)

    @patch("checks.utils.overlay_video_helper.read_video_frame")
    def test_get_original_frame_success(self, mock_read: MagicMock) -> None:
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        helper.frame_width = 64
        helper.frame_height = 48
        helper.original_video_path = "/path/to/input.mp4"

        # Create a blue-ish BGR image 20x30
        bgr = np.zeros((30, 20, 3), dtype=np.uint8)
        bgr[..., 0] = 255
        mock_read.return_value = bgr

        rgb = helper.get_original_frame(frame_idx=5)
        self.assertEqual(rgb.shape, (48, 64, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        mock_read.assert_called_once_with("/path/to/input.mp4", 5)

    @patch("checks.utils.overlay_video_helper.read_video_frame", return_value=None)
    def test_get_original_frame_fallback_gray(self, _mock_read: MagicMock) -> None:
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        helper.frame_width = 32
        helper.frame_height = 24
        helper.original_video_path = "/path/to/input.mp4"

        img = helper.get_original_frame(frame_idx=0)
        self.assertEqual(img.shape, (24, 32, 3))
        self.assertTrue(np.all(img == 128))

    def test_write_frame_delegates_to_writer(self) -> None:
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        helper.frame_width = 50
        helper.frame_height = 40

        frame = np.random.rand(10, 20, 3).astype(np.float32) * 255.0

        # Our VideoWriter handles color/resize internally; the helper just delegates.
        writer = MagicMock()
        writer.write_frame.return_value = True
        helper.video_writer = writer

        ok = helper.write_frame(frame=frame, frame_idx=1)
        self.assertTrue(ok)
        writer.write_frame.assert_called_once_with(frame, 1)

    def test_write_frame_when_writer_missing(self) -> None:
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        helper.frame_width = 10
        helper.frame_height = 10
        helper.video_writer = None

        with patch.object(helper, "logger") as mock_logger:
            ok = helper.write_frame(frame=np.zeros((10, 10, 3), dtype=np.uint8), frame_idx=2)
            self.assertFalse(ok)
            mock_logger.warning.assert_called()

    @patch("cv2.imwrite")
    def test_save_frame_image_success(self, mock_imwrite: MagicMock) -> None:
        mock_imwrite.return_value = True
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        ok = helper.save_frame_image(frame=frame, frame_idx=3)
        self.assertTrue(ok)
        expected_path = self.output_dir / "overlay_frame_0003.png"
        args, _ = mock_imwrite.call_args
        self.assertEqual(Path(args[0]), expected_path)

    @patch("cv2.imwrite")
    def test_save_frame_image_exception(self, mock_imwrite: MagicMock) -> None:
        mock_imwrite.side_effect = RuntimeError("disk error")
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        with patch.object(helper, "logger") as mock_logger:
            ok = helper.save_frame_image(frame=np.zeros((4, 4, 3), dtype=np.uint8), frame_idx=1)
            self.assertFalse(ok)
            mock_logger.error.assert_called()

    def test_release_releases_writer(self) -> None:
        helper = OverlayVideoHelper(clip_id="clipX", output_dir=str(self.output_dir))
        helper.video_output_path = self.output_dir / "clipX.overlay.mp4"

        writer = MagicMock()
        helper.video_writer = writer

        helper.release()

        # The ffmpeg-backed VideoWriter encodes directly; release just finalizes it (no post-conversion pass).
        writer.release.assert_called_once()
        self.assertEqual(helper.video_output_path, self.output_dir / "clipX.overlay.mp4")

    def test_release_without_writer_is_noop(self) -> None:
        helper = OverlayVideoHelper(clip_id="clipY", output_dir=str(self.output_dir))
        helper.video_writer = None
        # Should not raise.
        helper.release()

    def test_add_legend_draws_expected_elements(self) -> None:
        helper = OverlayVideoHelper(clip_id="c", output_dir=str(self.output_dir))
        helper.frame_width = 200
        helper.frame_height = 120

        vis = np.zeros((120, 200, 3), dtype=np.uint8)
        legend = ["Item A", "Item B", "Item C"]

        # Mock OpenCV text sizing and drawing to assert calls/positions
        with (
            patch("cv2.getTextSize") as mock_get_text_size,
            patch("cv2.rectangle") as mock_rectangle,
            patch("cv2.addWeighted") as mock_add_weighted,
            patch("cv2.putText") as mock_put_text,
        ):
            # Return fixed size for any text queried
            mock_get_text_size.return_value = ((100, 12), 3)

            # Make addWeighted return a sentinel object to verify the return value
            blended_sentinel = object()
            mock_add_weighted.return_value = blended_sentinel

            result = helper.add_legend(vis.copy(), frame_idx=7, legend_items=legend)

            # Validate addWeighted called with overlay copy and original image
            self.assertTrue(mock_add_weighted.called)
            aw_args, _aw_kwargs = mock_add_weighted.call_args
            overlay_param = aw_args[0]
            base_param = aw_args[2]
            self.assertIsInstance(overlay_param, np.ndarray)
            self.assertIsNot(overlay_param, vis)
            self.assertEqual(overlay_param.shape, vis.shape)
            self.assertIs(base_param, mock_add_weighted.call_args[0][2])
            self.assertEqual(aw_args[1], 0.65)
            self.assertEqual(aw_args[3], 0.35)
            self.assertEqual(aw_args[4], 0)

            # Rectangle should be drawn around the legend area with expected coords
            # Using fixed text sizes: frame_h=12, margin=14, pad=12, legend_height=3*(12+4)=48
            expected_tl = (14 - 12, (12 + 44) - 12 - 12)  # (2, 32)
            expected_br = (14 + max(100, 100) + 12, (12 + 44) + 48 + 12)  # (126, 116)
            mock_rectangle.assert_called_once_with(overlay_param, expected_tl, expected_br, (24, 28, 32), -1)

            # putText should be called for frame text + each legend item at expected positions
            expected_calls = []
            # Frame text at (14, 56)
            expected_calls.append(
                call(blended_sentinel, "Frame: 7", (14, 56), video.cv2.FONT_HERSHEY_SIMPLEX, 0.6, (250, 240, 230), 2)
            )
            # Legend items starting at y = 56 + 12 + 10 = 78, step = 16
            legend_start_y = 56 + 12 + 10
            for i, item in enumerate(legend):
                expected_calls.append(
                    call(
                        blended_sentinel,
                        item,
                        (14, legend_start_y + i * (12 + 4)),
                        video.cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (250, 240, 230),
                        2,
                    )
                )

            # putText is called in order; verify subset and order
            mock_put_text.assert_has_calls(expected_calls, any_order=False)

            # The returned image is whatever addWeighted returned (then drawn on)
            self.assertIs(result, blended_sentinel)


class TestWriterReaderParity(unittest.TestCase):
    """Round-trip integration: VideoWriter -> ffprobe/ffmpeg readers, using the vendored LGPL ffmpeg binary.

    This is the decode/encode parity guard for the no-bundled-ffmpeg OpenCV cutover: it exercises real
    ffmpeg encode + ffprobe count + ffmpeg single-frame and streaming decode (no mocks).
    """

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.path = self.tmp / "roundtrip.mp4"
        # NVENC-safe resolution: h264_nvenc rejects tiny frames ("Frame Dimension less than minimum").
        self.width, self.height, self.num_frames = 256, 144, 5
        # Distinct solid colors with wide separation so they survive H.264 quantization.
        self.colors = [
            (200, 20, 20),
            (20, 200, 20),
            (20, 20, 200),
            (200, 200, 20),
            (20, 200, 200),
        ]
        writer = video.VideoWriter(self.path, fps=10.0, frame_width=self.width, frame_height=self.height)
        self.assertTrue(writer.open())
        for i, color in enumerate(self.colors):
            frame_rgb = np.full((self.height, self.width, 3), color, dtype=np.uint8)
            self.assertTrue(writer.write_frame(frame_rgb, i))
        writer.release()

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_writer_produces_decodable_file(self) -> None:
        self.assertTrue(self.path.exists())
        self.assertGreater(self.path.stat().st_size, 0)

    def test_frame_count_round_trips(self) -> None:
        self.assertEqual(video.get_video_frame_count(self.path), self.num_frames)

    def test_iter_video_frames_yields_all_frames(self) -> None:
        frames = list(video.iter_video_frames(str(self.path)))
        self.assertEqual(len(frames), self.num_frames)
        for frame in frames:
            self.assertEqual(frame.shape, (self.height, self.width, 3))

    def test_read_video_frame_is_frame_accurate(self) -> None:
        # read_video_frame returns BGR; compare against the BGR-reversed source color for the same index.
        for idx in (0, 2, 4):
            frame = video.read_video_frame(str(self.path), idx)
            self.assertIsNotNone(frame)
            assert frame is not None
            self.assertEqual(frame.shape, (self.height, self.width, 3))
            expected_bgr = np.array(self.colors[idx][::-1], dtype=np.float64)
            mean_bgr = frame.reshape(-1, 3).mean(axis=0)
            # The requested frame must be far closer to its own color than to any other frame's color.
            own_dist = float(np.linalg.norm(mean_bgr - expected_bgr))
            other_dists = [
                float(np.linalg.norm(mean_bgr - np.array(c[::-1], dtype=np.float64)))
                for j, c in enumerate(self.colors)
                if j != idx
            ]
            self.assertLess(own_dist, min(other_dists))


if __name__ == "__main__":
    unittest.main()
