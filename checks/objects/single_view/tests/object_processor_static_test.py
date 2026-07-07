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

"""Unit tests for static objects processor: ObjectProcessorStatic."""

import os
import shutil
import tempfile
from typing import Any, cast
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from checks.objects.single_view.cwip_inference_cache import CwipInferenceCache
from checks.objects.single_view.object_processor_static import ObjectProcessorStatic
from checks.utils.models.cwip.modules.class_mapping import ObjectTypeClassMappingV3


class TestObjectProcessorStatic(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.clip_id = "clip_static"
        self.config = {
            "av.objects_single_view": {
                "overlap_check": {"traffic_light": {}, "traffic_sign": {}},
                "importance_filter": {},
                "cwip": {"sample_method": "uniform"},
            }
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir)

    @patch("checks.objects.single_view.object_processor_static.get_object_type_colors", return_value={})
    @patch(
        "checks.objects.single_view.object_processor_static.get_object_type_class_mapping",
        return_value=ObjectTypeClassMappingV3,
    )
    @patch(
        "checks.objects.single_view.object_processor_static.get_runfiles_path",
        return_value=os.path.join(os.getcwd(), "cwip", "model.safetensors"),
    )
    @patch("checks.objects.single_view.object_processor_static.CWIPInferenceHelper")
    @patch("checks.objects.single_view.object_processor_static.OverlapDetector")
    def test_static_init_components(
        self,
        mock_overlap: MagicMock,
        mock_cwip: MagicMock,
        _mock_runfiles: MagicMock,
        _mock_mapping: MagicMock,
        _mock_colors: MagicMock,
    ) -> None:
        p = ObjectProcessorStatic(
            clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
        )
        mock_cwip.from_hf_format.assert_called()
        mock_overlap.assert_called()
        assert p.vis_helper is not None
        # set_mask_styles should be called with similarity legend
        self.assertTrue(p.vis_helper.mask_colors.get("MATCH") is not None)
        # type mask legend config should also be set
        self.assertIn("type", p.vis_helper._mask_legend_configs)

    @patch("checks.objects.single_view.object_processor_static.get_runfiles_path", return_value=None)
    def test_static_init_missing_model_path(self, _mock_runfiles: MagicMock) -> None:
        with self.assertRaises(RuntimeError):
            ObjectProcessorStatic(
                clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
            )

    @patch("checks.objects.single_view.object_processor_static.get_object_type_colors", return_value={})
    @patch(
        "checks.objects.single_view.object_processor_static.get_object_type_class_mapping",
        return_value=ObjectTypeClassMappingV3,
    )
    @patch(
        "checks.objects.single_view.object_processor_static.get_runfiles_path",
        return_value=os.path.join(os.getcwd(), "cwip", "model.safetensors"),
    )
    @patch("checks.objects.single_view.object_processor_static.CWIPInferenceHelper")
    @patch("checks.objects.single_view.object_processor_static.OverlapDetector")
    @patch("checks.objects.single_view.object_processor_static.get_video_fps", return_value=30.0)
    @patch("checks.objects.single_view.object_processor_static.ObjectProcessorStatic._run_cwip_inference_on_videos")
    @patch("checks.objects.single_view.object_processor_base.RdsDataLoader")
    def test_process_frames_static_and_clip(
        self,
        mock_loader_cls: MagicMock,
        mock_run_cwip: MagicMock,
        _mock_fps: MagicMock,
        _mock_overlap: MagicMock,
        _mock_cwip: MagicMock,
        _mock_runfiles: MagicMock,
        _mock_mapping: MagicMock,
        _mock_colors: MagicMock,
    ) -> None:
        # Mock CWIP outputs: 3 frames of class indices + raw type logits
        pred_similarity = torch.zeros((3, 480, 640), dtype=torch.long)
        pred_type = torch.zeros((3, 480, 640), dtype=torch.long)
        raw_type_logits = torch.zeros((3, 20, 30, 40), dtype=torch.float)
        mock_run_cwip.return_value = ({"num_frames": 3}, pred_similarity, pred_type, raw_type_logits)

        # Mock loader
        loader = MagicMock()
        loader.CAMERA_RESCALED_RESOLUTION_WIDTH = 640
        loader.CAMERA_RESCALED_RESOLUTION_HEIGHT = 480
        loader.object_count = 10
        loader.get_camera_poses.return_value = [np.eye(4) for _ in range(3)]
        loader.get_camera_intrinsics.return_value = MagicMock()
        loader.traffic_cuboids_all_frames = [{}, {}, {}]
        mock_loader_cls.return_value = loader

        processor = ObjectProcessorStatic(
            clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
        )
        processor.vis_helper = MagicMock()
        processor.vis_helper.frame_width = 640
        processor.vis_helper.frame_height = 480
        cast(MagicMock, processor.overlap_detector.process_class).side_effect = [
            ({1: 0.2}, {}, {}),
            ({1: 0.3}, {}, {}),
        ] * 3
        result = processor.process_clip(
            input_data="/data",
            clip_id=self.clip_id,
            camera_name="front",
            camera_video_path="/cam.mp4",
            world_video_path="/world.mp4",
        )
        self.assertIn("processed_frames", result)
        self.assertGreaterEqual(result["processed_frames"], 1)

    @patch("checks.objects.single_view.object_processor_static.get_video_fps", return_value=None)
    @patch("checks.objects.single_view.object_processor_base.RdsDataLoader")
    def test_process_clip_static_raises_when_no_fps(self, _mock_loader: MagicMock, _mock_fps: MagicMock) -> None:
        with self.assertRaises(RuntimeError):
            ObjectProcessorStatic(
                clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
            ).process_clip(
                input_data="/data",
                clip_id="cS",
                camera_name="front",
                camera_video_path="/cam.mp4",
                world_video_path="/world.mp4",
                output_dir=self.temp_dir,
            )


class TestObjectProcessorStaticCache(unittest.TestCase):
    """Tests for CWIP inference caching integration."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.clip_id = "clip_cache"
        self.config = {
            "av.objects_single_view": {
                "overlap_check": {"traffic_light": {}, "traffic_sign": {}},
                "importance_filter": {},
                "cwip": {"sample_method": "uniform"},
            }
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir)

    def _make_processor(self) -> ObjectProcessorStatic:
        with (
            patch("checks.objects.single_view.object_processor_static.get_object_type_colors", return_value={}),
            patch(
                "checks.objects.single_view.object_processor_static.get_object_type_class_mapping",
                return_value=ObjectTypeClassMappingV3,
            ),
            patch(
                "checks.objects.single_view.object_processor_static.get_runfiles_path",
                return_value=os.path.join(os.getcwd(), "cwip", "model.safetensors"),
            ),
            patch("checks.objects.single_view.object_processor_static.CWIPInferenceHelper"),
            patch("checks.objects.single_view.object_processor_static.OverlapDetector"),
        ):
            return ObjectProcessorStatic(
                clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
            )

    def test_process_frames_uses_cached_cwip_result(self) -> None:
        """When a cache hit occurs, _run_cwip_inference_on_videos must not be called."""
        processor = self._make_processor()
        processor.vis_helper = None
        cast(MagicMock, processor.overlap_detector.process_class).return_value = ({}, {}, {})

        pred_similarity = torch.zeros((2, 4, 4), dtype=torch.long)
        pred_type = torch.zeros((2, 4, 4), dtype=torch.long)
        raw_logits = torch.zeros((2, 5, 2, 2), dtype=torch.float)
        cached_summary = {"num_frames": 2}

        mock_cache = MagicMock(spec=CwipInferenceCache)
        mock_cache.load.return_value = (cached_summary, pred_similarity, pred_type, raw_logits)

        loader = MagicMock()
        loader.CAMERA_RESCALED_RESOLUTION_WIDTH = 4
        loader.CAMERA_RESCALED_RESOLUTION_HEIGHT = 4
        loader.object_count = 10
        loader.all_static_objects = {}
        # Per-frame fetch returns dynamic + static for each frame; this test exercises a no-static, no-dynamic path so
        # an empty dict suffices.
        loader.get_object_data_for_frame.return_value = {}

        with patch.object(processor, "_run_cwip_inference_on_videos") as mock_run:
            processor._process_frames_static(
                camera_poses={0: np.eye(4), 1: np.eye(4)},
                camera_model=MagicMock(),
                data_loader=loader,
                target_fps=30.0,
                video_fps=30.0,
                camera_video_path="/cam.mp4",
                world_video_path="/world.mp4",
                trial_frames=None,
                results={"processed_frame_ids": [], "track_ids": set(), "hallucination_detections": {}},
                track_output_agg={},
                cwip_cache=mock_cache,
            )
            mock_run.assert_not_called()
        mock_cache.load.assert_called_once()

    def test_process_frames_saves_on_cache_miss(self) -> None:
        """On a cache miss, _run_cwip_inference_on_videos result must be saved."""
        processor = self._make_processor()
        processor.vis_helper = None
        cast(MagicMock, processor.overlap_detector.process_class).return_value = ({}, {}, {})

        pred_similarity = torch.zeros((2, 4, 4), dtype=torch.long)
        pred_type = torch.zeros((2, 4, 4), dtype=torch.long)
        raw_logits = torch.zeros((2, 5, 2, 2), dtype=torch.float)
        inferred_summary = {"num_frames": 2}

        mock_cache = MagicMock(spec=CwipInferenceCache)
        mock_cache.load.return_value = None  # cache miss

        loader = MagicMock()
        loader.CAMERA_RESCALED_RESOLUTION_WIDTH = 4
        loader.CAMERA_RESCALED_RESOLUTION_HEIGHT = 4
        loader.object_count = 10
        loader.all_static_objects = {}
        # Per-frame fetch returns dynamic + static for each frame; this test exercises a no-static, no-dynamic path so
        # an empty dict suffices.
        loader.get_object_data_for_frame.return_value = {}

        with patch.object(
            processor,
            "_run_cwip_inference_on_videos",
            return_value=(inferred_summary, pred_similarity, pred_type, raw_logits),
        ) as mock_run:
            processor._process_frames_static(
                camera_poses={0: np.eye(4), 1: np.eye(4)},
                camera_model=MagicMock(),
                data_loader=loader,
                target_fps=30.0,
                video_fps=30.0,
                camera_video_path="/cam.mp4",
                world_video_path="/world.mp4",
                trial_frames=None,
                results={"processed_frame_ids": [], "track_ids": set(), "hallucination_detections": {}},
                track_output_agg={},
                cwip_cache=mock_cache,
            )
            mock_run.assert_called_once()
        mock_cache.save.assert_called_once_with(inferred_summary, pred_similarity, pred_type, raw_logits)


class TestObjectProcessorStaticTrialMode(unittest.TestCase):
    """Tests for ``trial_frames`` semantics and per-frame index plumbing.

    These tests cover two related fixes that keep the static check's overlay in sync with the camera image:

    * ``trial_frames`` is interpreted as a count of *camera* frames (matching the dynamic check), so the static check
      inspects the same wall-time slice from the start of the video.
    * The per-output ``frame_idx`` is translated through the ``world_frame_indices`` / ``camera_frame_indices`` returned
      by ``preprocess_world_camera_video_pair`` before computing object/pose lookups and visualization indices.
    """

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.clip_id = "clip_trial"
        self.config = {
            "av.objects_single_view": {
                "overlap_check": {"traffic_light": {}, "traffic_sign": {}},
                "importance_filter": {},
                "cwip": {"sample_method": "uniform"},
            }
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir)

    def _make_processor(self) -> ObjectProcessorStatic:
        with (
            patch("checks.objects.single_view.object_processor_static.get_object_type_colors", return_value={}),
            patch(
                "checks.objects.single_view.object_processor_static.get_object_type_class_mapping",
                return_value=ObjectTypeClassMappingV3,
            ),
            patch(
                "checks.objects.single_view.object_processor_static.get_runfiles_path",
                return_value=os.path.join(os.getcwd(), "cwip", "model.safetensors"),
            ),
            patch("checks.objects.single_view.object_processor_static.CWIPInferenceHelper"),
            patch("checks.objects.single_view.object_processor_static.OverlapDetector"),
        ):
            return ObjectProcessorStatic(
                clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
            )

    def _make_loader(self, n_camera_poses: int = 300) -> MagicMock:
        loader = MagicMock()
        loader.CAMERA_RESCALED_RESOLUTION_WIDTH = 4
        loader.CAMERA_RESCALED_RESOLUTION_HEIGHT = 4
        loader.object_count = 10
        loader.all_static_objects = {}
        loader.get_object_data_for_frame.return_value = {}
        return loader

    def _run_with_trial(
        self,
        *,
        trial_frames: int,
        video_fps: float,
        camera_video_fps: float | None,
        cwip_num_frames: int,
        summary_extra: dict[str, Any] | None = None,
    ) -> tuple[MagicMock, MagicMock]:
        """Run ``_process_frames_static`` in trial mode and return the captured CWIP call args.

        Patches ``_run_cwip_inference_on_videos`` so we can assert what ``num_frames`` and ``sample_method`` were
        forwarded to the underlying preprocessing helper without actually decoding any video.
        """
        processor = self._make_processor()
        processor.vis_helper = None
        cast(MagicMock, processor.overlap_detector.process_class).return_value = ({}, {}, {})

        pred_similarity = torch.zeros((cwip_num_frames, 4, 4), dtype=torch.long)
        pred_type = torch.zeros((cwip_num_frames, 4, 4), dtype=torch.long)
        raw_logits = torch.zeros((cwip_num_frames, 5, 2, 2), dtype=torch.float)
        summary = {"num_frames": cwip_num_frames}
        if summary_extra:
            summary.update(summary_extra)

        loader = self._make_loader()

        # Provide enough poses to cover any plausible mapped_idx the loop might emit for the indices under test.
        camera_poses = {i: np.eye(4) for i in range(300)}

        with patch.object(
            processor,
            "_run_cwip_inference_on_videos",
            return_value=(summary, pred_similarity, pred_type, raw_logits),
        ) as mock_run:
            processor._process_frames_static(
                camera_poses=camera_poses,
                camera_model=MagicMock(),
                data_loader=loader,
                target_fps=30.0,
                video_fps=video_fps,
                camera_video_fps=camera_video_fps,
                camera_video_path="/cam.mp4",
                world_video_path="/world.mp4",
                trial_frames=trial_frames,
                results={"processed_frame_ids": [], "track_ids": set(), "hallucination_detections": {}},
                track_output_agg={},
                cwip_cache=None,
            )
        return mock_run, loader

    def test_trial_uses_first_sampling(self) -> None:
        """``--trial N`` should always force contiguous-from-start sampling."""
        mock_run, _ = self._run_with_trial(trial_frames=10, video_fps=10.0, camera_video_fps=10.0, cwip_num_frames=10)
        kwargs = mock_run.call_args.kwargs
        self.assertEqual(kwargs["sample_method"], "first")

    def test_trial_same_fps_passes_n_directly(self) -> None:
        """When camera_fps == world_fps, num_frames forwarded to CWIP equals trial_frames."""
        mock_run, _ = self._run_with_trial(trial_frames=10, video_fps=10.0, camera_video_fps=10.0, cwip_num_frames=10)
        self.assertEqual(mock_run.call_args.kwargs["num_frames"], 10)

    def test_trial_camera_faster_scales_down(self) -> None:
        """When camera_fps > world_fps, ``trial_frames`` camera frames span fewer world frames; num_frames must scale by
        ``world_fps / camera_fps`` so the static check covers the same wall-time window as dynamic."""
        # 10 camera frames at 30 fps = 0.33 s; world at 10 fps -> 3 logical samples.
        mock_run, _ = self._run_with_trial(trial_frames=10, video_fps=10.0, camera_video_fps=30.0, cwip_num_frames=3)
        self.assertEqual(mock_run.call_args.kwargs["num_frames"], 3)

    def test_trial_camera_slower_uses_n(self) -> None:
        """When camera_fps < world_fps, ``trial_frames`` camera frames already span ``trial_frames`` reference-rate
        samples (camera *is* the reference), so num_frames stays at ``trial_frames``."""
        # 10 camera frames at 10 fps = 1.0 s; world at 30 fps -> still 10 logical samples (taken at the camera's slower
        # rate).
        mock_run, _ = self._run_with_trial(trial_frames=10, video_fps=30.0, camera_video_fps=10.0, cwip_num_frames=10)
        self.assertEqual(mock_run.call_args.kwargs["num_frames"], 10)

    def test_trial_falls_back_when_camera_fps_missing(self) -> None:
        """If the camera FPS is unavailable (``None``), assume it matches the
        world FPS rather than raising or producing zero samples. The resulting
        ratio is 1.0, so num_frames stays at ``trial_frames``.

        ``video_fps`` itself is always populated in production (``process_clip``
        raises if ``get_video_fps`` returns ``None``), so we don't exercise a
        ``video_fps``-missing path here.
        """
        mock_run, _ = self._run_with_trial(
            trial_frames=7,
            video_fps=10.0,
            camera_video_fps=None,
            cwip_num_frames=7,
        )
        self.assertEqual(mock_run.call_args.kwargs["num_frames"], 7)

    def test_per_frame_indices_use_summary_when_present(self) -> None:
        """When the summary carries explicit ``world_frame_indices``, the per-frame
        loop must use them to compute ``mapped_idx`` instead of assuming the
        CWIP output index is contiguous on the source video timeline.
        """
        # Simulate uniform sampling that picks non-contiguous world frames
        # (this is what would happen in a non-trial run with a long video).
        world_frame_indices = [0, 9, 18, 27]
        camera_frame_indices = [0, 27, 54, 81]
        _mock_run, loader = self._run_with_trial(
            trial_frames=4,
            video_fps=10.0,
            camera_video_fps=30.0,
            cwip_num_frames=4,
            summary_extra={
                "world_frame_indices": world_frame_indices,
                "camera_frame_indices": camera_frame_indices,
            },
        )
        # mapped_idx = round(world_frame_idx * target_fps / video_fps)
        # target_fps=30, video_fps=10 -> mapped_idx == world_frame_idx * 3
        expected_mapped_idx = [0, 27, 54, 81]
        actual_mapped_idx = [call.args[0] for call in loader.get_object_data_for_frame.call_args_list]
        self.assertEqual(actual_mapped_idx, expected_mapped_idx)

    def test_per_frame_indices_fall_back_to_legacy_when_missing(self) -> None:
        """Cached results from older runs may not carry ``*_frame_indices``; in
        that case the loop falls back to the legacy contiguous assumption
        (output index == world frame index, scaled to camera fps).
        """
        _mock_run, loader = self._run_with_trial(
            trial_frames=4,
            video_fps=10.0,
            camera_video_fps=30.0,
            cwip_num_frames=4,
            # No frame indices in summary -> legacy fallback path.
        )
        # Legacy fallback: world_frame_idx == frame_idx, so mapped_idx = i * 3.
        expected_mapped_idx = [0, 3, 6, 9]
        actual_mapped_idx = [call.args[0] for call in loader.get_object_data_for_frame.call_args_list]
        self.assertEqual(actual_mapped_idx, expected_mapped_idx)


class TestObjectProcessorStaticVisualizationDisabled(unittest.TestCase):
    """Tests for ObjectProcessorStatic when visualization is disabled."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.mkdtemp()
        self.clip_id = "clip_static_no_vis"
        self.config = {
            "av.objects_single_view": {
                "overlap_check": {"traffic_light": {}, "traffic_sign": {}},
                "importance_filter": {},
                "cwip": {"sample_method": "uniform"},
                "visualization": {"enabled": False},
            }
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir)

    @patch("checks.objects.single_view.object_processor_static.get_object_type_colors", return_value={})
    @patch(
        "checks.objects.single_view.object_processor_static.get_object_type_class_mapping",
        return_value=ObjectTypeClassMappingV3,
    )
    @patch(
        "checks.objects.single_view.object_processor_static.get_runfiles_path",
        return_value=os.path.join(os.getcwd(), "cwip", "model.safetensors"),
    )
    @patch("checks.objects.single_view.object_processor_static.CWIPInferenceHelper")
    @patch("checks.objects.single_view.object_processor_static.OverlapDetector")
    def test_init_succeeds_when_visualization_disabled(
        self,
        mock_overlap: MagicMock,
        mock_cwip: MagicMock,
        _mock_runfiles: MagicMock,
        _mock_mapping: MagicMock,
        _mock_colors: MagicMock,
    ) -> None:
        """Test that ObjectProcessorStatic initializes without error when visualization is disabled.

        This tests the fix for the 'NoneType' object has no attribute 'set_mask_styles' error that occurred when
        visualization was disabled but set_mask_styles was called unconditionally.
        """
        p = ObjectProcessorStatic(
            clip_id=self.clip_id, output_dir=self.temp_dir, config=self.config, model_device="cpu", verbose="INFO"
        )

        self.assertIsNone(p.vis_helper)

        mock_cwip.from_hf_format.assert_called()
        mock_overlap.assert_called()


class TestValidateWorldCameraAspectRatio(unittest.TestCase):
    """Unit tests for the world/camera aspect-ratio guard (rejects e.g. a BEV world video)."""

    def setUp(self) -> None:
        # Bypass __init__ (which would load CWIP/SegFormer models) — the guard only reads the class-level tolerance
        # constant.
        self.processor = object.__new__(ObjectProcessorStatic)

    def test_matching_aspect_ratio_passes(self) -> None:
        """Identical 16:9 camera/world dimensions are accepted."""
        self.processor._validate_world_camera_aspect_ratio(camera_hw=(720, 1280), world_hw=(720, 1280))

    def test_control_vs_camera_scaling_tolerated(self) -> None:
        """The benign 1280x704 control vs 1280x720 camera difference (~2%) is within tolerance."""
        self.processor._validate_world_camera_aspect_ratio(camera_hw=(720, 1280), world_hw=(704, 1280))

    def test_bev_square_world_video_rejected(self) -> None:
        """A square (1:1) BEV world video against a 16:9 camera is rejected with a clear error."""
        with self.assertRaises(ValueError) as ctx:
            self.processor._validate_world_camera_aspect_ratio(camera_hw=(720, 1280), world_hw=(480, 480))
        self.assertIn("aspect ratio", str(ctx.exception))

    def test_zero_dimension_rejected(self) -> None:
        """Non-positive dimensions raise rather than divide-by-zero."""
        with self.assertRaises(ValueError):
            self.processor._validate_world_camera_aspect_ratio(camera_hw=(0, 1280), world_hw=(720, 1280))


if __name__ == "__main__":
    unittest.main()
