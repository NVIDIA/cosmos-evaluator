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

"""Unit tests for api module."""

from typing import Any
import unittest
from unittest.mock import MagicMock, patch

from checks.objects.single_view.api import run_object_processors as run


class TestRunObjectProcessors(unittest.TestCase):
    """Test case for the run_object_processors() function."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.base_args: dict[str, Any] = {
            "input_data": "/path/to/data",
            "clip_id": "test_clip",
            "camera_name": "front_camera",
            "video_path": "/path/to/video.mp4",
            "output_dir": "/path/to/output",
            "model_device": "cpu",
            "verbose": "INFO",
            "trial_frames": 5,
            "target_fps": 30.0,
        }
        self.mock_dynamic_result = {"processed_frames": 10, "mean_score": 0.85}
        self.mock_static_result = {"processed_frames": 10, "mean_score": 0.90}

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_only_dynamic_objects(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that only dynamic processor is run when only dynamic objects are configured."""
        # Config with only dynamic objects (vehicle, pedestrian)
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "vehicle": {"method": "ratio"},
                    "pedestrian": {"method": "cluster"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_instance.process_clip.return_value = self.mock_static_result
        mock_static_cls.return_value = mock_static_instance

        # Call run with world_video_path (but should not matter since no static objects)
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify dynamic processor was created and called
        mock_dynamic_cls.assert_called_once()
        mock_dynamic_instance.process_clip.assert_called_once()

        # Verify static processor was NOT created or called
        mock_static_cls.assert_not_called()
        mock_static_instance.process_clip.assert_not_called()

        # Verify results
        self.assertIn("dynamic", result)
        self.assertNotIn("static", result)
        self.assertEqual(result["dynamic"], self.mock_dynamic_result)

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_only_static_objects(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that only static processor is run when only static objects are configured."""
        # Config with only static objects (traffic_sign, crosswalk)
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "traffic_sign": {"method": "ratio"},
                    "crosswalk": {"method": "ratio"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_instance.process_clip.return_value = self.mock_static_result
        mock_static_cls.return_value = mock_static_instance

        # Call run with world_video_path
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify dynamic processor was NOT created or called
        mock_dynamic_cls.assert_not_called()
        mock_dynamic_instance.process_clip.assert_not_called()

        # Verify static processor was created and called
        mock_static_cls.assert_called_once()
        mock_static_instance.process_clip.assert_called_once()

        # Verify results
        self.assertNotIn("dynamic", result)
        self.assertIn("static", result)
        self.assertEqual(result["static"], self.mock_static_result)

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_both_object_types(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that both processors are run when both types of objects are configured."""
        # Config with both dynamic and static objects
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "vehicle": {"method": "ratio"},
                    "pedestrian": {"method": "cluster"},
                    "traffic_sign": {"method": "ratio"},
                    "crosswalk": {"method": "ratio"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_instance.process_clip.return_value = self.mock_static_result
        mock_static_cls.return_value = mock_static_instance

        # Call run with world_video_path
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify both processors were created and called
        mock_dynamic_cls.assert_called_once()
        mock_dynamic_instance.process_clip.assert_called_once()
        mock_static_cls.assert_called_once()
        mock_static_instance.process_clip.assert_called_once()

        # Verify results contain both
        self.assertIn("dynamic", result)
        self.assertIn("static", result)
        self.assertEqual(result["dynamic"], self.mock_dynamic_result)
        self.assertEqual(result["static"], self.mock_static_result)

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_static_objects_without_world_video_path(
        self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock
    ) -> None:
        """Test that static processor is NOT run when world_video_path is None."""
        # Config with only static objects
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "traffic_sign": {"method": "ratio"},
                    "crosswalk": {"method": "ratio"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance

        # Call run WITHOUT world_video_path
        result = run(config=config, world_video_path=None, **self.base_args)

        # Verify neither processor was created or called
        mock_dynamic_cls.assert_not_called()
        mock_static_cls.assert_not_called()

        # Verify empty results
        self.assertNotIn("dynamic", result)
        self.assertNotIn("static", result)
        self.assertEqual(result, {})

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_empty_overlap_check(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that no processors are run when overlap_check is empty."""
        # Config with empty overlap_check
        config: dict[str, Any] = {"av.objects_single_view": {"overlap_check": {}}}

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance

        # Call run
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify neither processor was created or called
        mock_dynamic_cls.assert_not_called()
        mock_static_cls.assert_not_called()

        # Verify empty results
        self.assertEqual(result, {})

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_missing_config_sections(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that no processors are run when config sections are missing."""
        # Empty config
        config: dict[str, Any] = {}

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance

        # Call run
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify neither processor was created or called
        mock_dynamic_cls.assert_not_called()
        mock_static_cls.assert_not_called()

        # Verify empty results
        self.assertEqual(result, {})

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_all_dynamic_object_types(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test with all dynamic object types: bicycle, motorcycle, pedestrian, vehicle."""
        # Config with all dynamic objects
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "bicycle": {"method": "cluster"},
                    "motorcycle": {"method": "cluster"},
                    "pedestrian": {"method": "cluster"},
                    "vehicle": {"method": "ratio"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance

        # Call run
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify only dynamic processor was called
        mock_dynamic_cls.assert_called_once()
        mock_dynamic_instance.process_clip.assert_called_once()
        mock_static_cls.assert_not_called()

        self.assertIn("dynamic", result)
        self.assertNotIn("static", result)

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_all_static_object_types(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test with all static object types: crosswalk, lane_line, road_boundary, traffic_light, traffic_sign,
        wait_line."""
        # Config with all static objects
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "crosswalk": {"method": "ratio"},
                    "lane_line": {"method": "ratio"},
                    "road_boundary": {"method": "ratio"},
                    "traffic_light": {"method": "ratio"},
                    "traffic_sign": {"method": "ratio"},
                    "wait_line": {"method": "ratio"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_instance.process_clip.return_value = self.mock_static_result
        mock_static_cls.return_value = mock_static_instance

        # Call run
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify only static processor was called
        mock_dynamic_cls.assert_not_called()
        mock_static_cls.assert_called_once()
        mock_static_instance.process_clip.assert_called_once()

        self.assertNotIn("dynamic", result)
        self.assertIn("static", result)

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_with_unknown_objects_only(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that no processors are run when only unknown object types are configured."""
        # Config with unknown object types
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "unknown_object": {"method": "ratio"},
                    "another_unknown": {"method": "cluster"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_cls.return_value = mock_static_instance

        # Call run
        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        # Verify neither processor was created or called
        mock_dynamic_cls.assert_not_called()
        mock_static_cls.assert_not_called()

        # Verify empty results
        self.assertEqual(result, {})

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_static_skipped_on_runtime_error(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that static processing is skipped when ObjectProcessorStatic raises RuntimeError."""
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "vehicle": {"method": "ratio"},
                    "traffic_sign": {"method": "ratio"},
                }
            }
        }

        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_cls.side_effect = RuntimeError("CWIP model path not found")

        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        mock_static_cls.assert_called_once()
        self.assertIn("dynamic", result)
        self.assertNotIn("static", result)
        self.assertEqual(result["dynamic"], self.mock_dynamic_result)

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_static_only_skipped_on_runtime_error(
        self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock
    ) -> None:
        """Test that result is empty when only static objects are configured and init raises RuntimeError."""
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "traffic_sign": {"method": "ratio"},
                }
            }
        }

        mock_static_cls.side_effect = RuntimeError("CWIP model path not found")

        result = run(config=config, world_video_path="/path/to/world.mp4", **self.base_args)

        mock_static_cls.assert_called_once()
        mock_dynamic_cls.assert_not_called()
        self.assertNotIn("static", result)
        self.assertEqual(result, {})

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_run_processor_arguments(self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock) -> None:
        """Test that processors are initialized and called with correct arguments."""
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "vehicle": {"method": "ratio"},
                    "traffic_sign": {"method": "ratio"},
                }
            }
        }

        # Setup mocks
        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_instance.process_clip.return_value = self.mock_static_result
        mock_static_cls.return_value = mock_static_instance

        world_video_path = "/path/to/world.mp4"

        # Call run
        run(config=config, world_video_path=world_video_path, **self.base_args)

        # Verify dynamic processor initialization
        mock_dynamic_cls.assert_called_once_with(
            config=config,
            model_device=self.base_args["model_device"],
            verbose=self.base_args["verbose"],
            clip_id=self.base_args["clip_id"],
            output_dir=self.base_args["output_dir"],
        )

        # Verify dynamic processor process_clip call
        mock_dynamic_instance.process_clip.assert_called_once_with(
            input_data=self.base_args["input_data"],
            clip_id=self.base_args["clip_id"],
            camera_name=self.base_args["camera_name"],
            video_path=self.base_args["video_path"],
            output_dir=self.base_args["output_dir"],
            trial_frames=self.base_args["trial_frames"],
            target_fps=self.base_args["target_fps"],
            mask_cache_dir=None,
            perturbation_spec=None,
        )

        # Verify static processor initialization
        mock_static_cls.assert_called_once_with(
            config=config,
            model_device=self.base_args["model_device"],
            verbose=self.base_args["verbose"],
            clip_id=self.base_args["clip_id"],
            output_dir=self.base_args["output_dir"],
        )

        # Verify static processor process_clip call
        mock_static_instance.process_clip.assert_called_once_with(
            input_data=self.base_args["input_data"],
            clip_id=self.base_args["clip_id"],
            camera_name=self.base_args["camera_name"],
            camera_video_path=self.base_args["video_path"],
            world_video_path=world_video_path,
            output_dir=self.base_args["output_dir"],
            trial_frames=self.base_args["trial_frames"],
            target_fps=self.base_args["target_fps"],
            mask_cache_dir=None,
            perturbation_spec=None,
        )

    @patch("checks.objects.single_view.api.ObjectProcessorStatic")
    @patch("checks.objects.single_view.api.ObjectProcessorDynamic")
    def test_perturbation_spec_forwarded_to_both_processors(
        self, mock_dynamic_cls: MagicMock, mock_static_cls: MagicMock
    ) -> None:
        """Test that a non-None perturbation_spec is forwarded to both process_clip() calls."""
        config = {
            "av.objects_single_view": {
                "overlap_check": {
                    "vehicle": {"method": "ratio"},
                    "traffic_sign": {"method": "ratio"},
                }
            }
        }

        mock_dynamic_instance = MagicMock()
        mock_dynamic_instance.process_clip.return_value = self.mock_dynamic_result
        mock_dynamic_cls.return_value = mock_dynamic_instance

        mock_static_instance = MagicMock()
        mock_static_instance.process_clip.return_value = self.mock_static_result
        mock_static_cls.return_value = mock_static_instance

        mock_spec = MagicMock()

        run(config=config, world_video_path="/path/to/world.mp4", perturbation_spec=mock_spec, **self.base_args)

        _, dynamic_kwargs = mock_dynamic_instance.process_clip.call_args
        self.assertIs(dynamic_kwargs["perturbation_spec"], mock_spec)

        _, static_kwargs = mock_static_instance.process_clip.call_args
        self.assertIs(static_kwargs["perturbation_spec"], mock_spec)


if __name__ == "__main__":
    unittest.main()
