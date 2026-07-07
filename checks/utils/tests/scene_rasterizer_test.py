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

"""Unit tests for scene_rasterizer module."""

import logging
from typing import Any
import unittest
from unittest.mock import MagicMock

import numpy as np
from numpy.testing import assert_array_equal
from third_party.cosmos_drive_dreams_toolkits.utils.camera.base import CameraBase

from checks.utils.rds_geometry import RDSGeometry
from checks.utils.scene_rasterizer import SceneRasterizer


class MockGeometry(RDSGeometry):
    """Mock geometry for testing with configurable mask and depth."""

    def __init__(self, mask: np.ndarray, depth_mask: np.ndarray):
        """Initialize mock geometry with predefined masks."""
        self._mask = mask
        self._depth_mask = depth_mask

    def get_projected_mask(
        self,
        camera_to_world_pose: np.ndarray,
        camera_model: CameraBase,
        image_width: int,
        image_height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        return self._mask.copy(), self._depth_mask.copy()


class TestSceneRasterizer(unittest.TestCase):
    """Test cases for SceneRasterizer class."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.image_width = 100
        self.image_height = 80
        self.camera_pose = np.eye(4)
        self.camera_model = MagicMock()
        self.logger = logging.getLogger("test")

    def _create_rasterizer(self, objects: dict[str, dict[str, Any]], depth_tolerance: float = 0.05) -> SceneRasterizer:
        """Helper to create a SceneRasterizer with standard parameters."""
        return SceneRasterizer(
            objects,
            self.camera_pose,
            self.camera_model,
            self.image_width,
            self.image_height,
            depth_tolerance=depth_tolerance,
            logger=self.logger,
        )

    def test_init_empty_objects(self) -> None:
        """Test initialization with empty objects dict."""
        rasterizer = self._create_rasterizer({})
        self.assertEqual(len(rasterizer.objects), 0)

    def test_init_with_objects(self) -> None:
        """Test initialization with objects."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        objects = {
            "obj1": {"geometry": MockGeometry(mask, depth)},
            "obj2": {"geometry": MockGeometry(mask, depth)},
        }
        rasterizer = self._create_rasterizer(objects)
        self.assertEqual(len(rasterizer.objects), 2)
        self.assertTrue(rasterizer.has_object("obj1"))
        self.assertTrue(rasterizer.has_object("obj2"))

    def test_image_dimensions_properties(self) -> None:
        """Test that image dimensions are accessible via properties."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        objects = {"obj1": {"geometry": MockGeometry(mask, depth)}}
        rasterizer = self._create_rasterizer(objects)
        self.assertEqual(rasterizer.image_width, self.image_width)
        self.assertEqual(rasterizer.image_height, self.image_height)

    def test_single_object_no_occlusion(self) -> None:
        """Test projection of a single object (no occlusion possible)."""
        # Create a mask with some pixels set (24x24, above min_projected_size)
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask[10:34, 10:34] = True

        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth[10:34, 10:34] = 5.0

        objects = {"obj1": {"geometry": MockGeometry(mask, depth)}}
        rasterizer = self._create_rasterizer(objects)

        # Visibility should equal projected mask (no occlusion)
        vis_mask = rasterizer.get_visibility_mask("obj1")
        assert_array_equal(vis_mask, mask)

        # Check visibility ratio
        self.assertEqual(rasterizer.get_visibility_ratio("obj1"), 1.0)

    def test_two_objects_no_overlap(self) -> None:
        """Test two non-overlapping objects."""
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[10:34, 10:34] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[10:34, 10:34] = 5.0

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[40:64, 50:80] = True  # Non-overlapping region
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[40:64, 50:80] = 10.0

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects)

        # Both should be fully visible
        assert_array_equal(rasterizer.get_visibility_mask("obj1"), mask1)
        assert_array_equal(rasterizer.get_visibility_mask("obj2"), mask2)
        self.assertEqual(rasterizer.get_visibility_ratio("obj1"), 1.0)
        self.assertEqual(rasterizer.get_visibility_ratio("obj2"), 1.0)

    def test_two_objects_full_occlusion(self) -> None:
        """Test two overlapping objects where one fully occludes the other."""
        # Both objects cover the same region
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[20:44, 20:60] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[20:44, 20:60] = 5.0  # Closer

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[20:44, 20:60] = True  # Same region
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[20:44, 20:60] = 10.0  # Further away

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects)

        # obj1 should be fully visible (closer)
        assert_array_equal(rasterizer.get_visibility_mask("obj1"), mask1)
        self.assertEqual(rasterizer.get_visibility_ratio("obj1"), 1.0)

        # obj2 should be fully occluded (further away)
        expected_obj2_vis = np.zeros((self.image_height, self.image_width), dtype=bool)
        assert_array_equal(rasterizer.get_visibility_mask("obj2"), expected_obj2_vis)
        self.assertEqual(rasterizer.get_visibility_ratio("obj2"), 0.0)

    def test_two_objects_partial_occlusion(self) -> None:
        """Test two overlapping objects with partial occlusion."""
        # obj1 covers region [20:44, 20:60]
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[20:44, 20:60] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[20:44, 20:60] = 5.0

        # obj2 covers region [30:54, 40:80] - partial overlap at [30:44, 40:60]
        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[30:54, 40:80] = True
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[30:54, 40:80] = 10.0  # Further away

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects)

        # obj1 should be fully visible
        assert_array_equal(rasterizer.get_visibility_mask("obj1"), mask1)
        self.assertEqual(rasterizer.get_visibility_ratio("obj1"), 1.0)

        # obj2 should be partially visible (overlap region occluded)
        vis2 = rasterizer.get_visibility_mask("obj2")
        # The overlap region [30:44, 40:60] should be occluded
        overlap_region = mask1 & mask2
        expected_vis2 = mask2 & ~overlap_region
        assert_array_equal(vis2, expected_vis2)

        # Visibility ratio should be < 1.0
        self.assertLess(rasterizer.get_visibility_ratio("obj2"), 1.0)
        self.assertGreater(rasterizer.get_visibility_ratio("obj2"), 0.0)

    def test_depth_tolerance(self) -> None:
        """Test that depth tolerance allows nearly-equal depths to be visible."""
        # Two objects at nearly the same depth
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[20:44, 20:60] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[20:44, 20:60] = 5.0

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[20:44, 20:60] = True
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[20:44, 20:60] = 5.02  # Within default tolerance of 0.05

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects, depth_tolerance=0.05)

        # Both should be visible due to tolerance
        assert_array_equal(rasterizer.get_visibility_mask("obj1"), mask1)
        assert_array_equal(rasterizer.get_visibility_mask("obj2"), mask2)

    def test_depth_tolerance_exceeded(self) -> None:
        """Test that objects beyond depth tolerance are occluded."""
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[20:44, 20:60] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[20:44, 20:60] = 5.0

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[20:44, 20:60] = True
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[20:44, 20:60] = 5.1  # Beyond tolerance of 0.05

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects, depth_tolerance=0.05)

        # obj1 visible, obj2 occluded
        assert_array_equal(rasterizer.get_visibility_mask("obj1"), mask1)
        self.assertEqual(rasterizer.get_visibility_ratio("obj2"), 0.0)

    def test_object_without_geometry(self) -> None:
        """Test handling of objects without geometry key."""
        objects = {
            "obj_no_geom": {"other_key": "value"},  # No geometry key
        }
        rasterizer = self._create_rasterizer(objects)

        # Should create empty masks for objects without geometry
        vis_mask = rasterizer.get_visibility_mask("obj_no_geom")
        self.assertEqual(vis_mask.shape, (self.image_height, self.image_width))
        self.assertFalse(np.any(vis_mask))

    def test_get_all_visibility_masks(self) -> None:
        """Test getting all visibility masks at once."""
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[10:34, 10:34] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[10:34, 10:34] = 5.0

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[40:64, 50:80] = True
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[40:64, 50:80] = 10.0

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects)

        all_masks = rasterizer.get_all_visibility_masks()
        self.assertIn("obj1", all_masks)
        self.assertIn("obj2", all_masks)
        assert_array_equal(all_masks["obj1"], mask1)
        assert_array_equal(all_masks["obj2"], mask2)

    def test_get_scene_depth_buffer(self) -> None:
        """Test getting the composited scene depth buffer."""
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[20:40, 20:60] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[20:40, 20:60] = 5.0

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[30:50, 40:80] = True
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[30:50, 40:80] = 10.0

        objects = {
            "obj1": {"geometry": MockGeometry(mask1, depth1)},
            "obj2": {"geometry": MockGeometry(mask2, depth2)},
        }
        rasterizer = self._create_rasterizer(objects)

        depth_buffer = rasterizer.get_scene_depth_buffer()

        # Check that minimum depth is used at each pixel
        # obj1-only region [20:30, 20:40] should have depth 5.0
        self.assertTrue(np.all(depth_buffer[20:30, 20:40] == 5.0))

        # obj2-only region [40:50, 60:80] should have depth 10.0
        self.assertTrue(np.all(depth_buffer[40:50, 60:80] == 10.0))

        # Overlap region [30:40, 40:60] should have depth 5.0 (minimum)
        self.assertTrue(np.all(depth_buffer[30:40, 40:60] == 5.0))

        # Uncovered region should be inf
        self.assertTrue(np.isinf(depth_buffer[0, 0]))

    def test_get_visible_pixel_count(self) -> None:
        """Test getting visible pixel count."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask[10:34, 10:34] = True  # 24x24 = 576 pixels
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth[10:34, 10:34] = 5.0

        objects = {"obj1": {"geometry": MockGeometry(mask, depth)}}
        rasterizer = self._create_rasterizer(objects)

        self.assertEqual(rasterizer.get_visible_pixel_count("obj1"), 576)

    def test_invalid_object_id(self) -> None:
        """Test error handling for invalid object IDs."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        objects = {"obj1": {"geometry": MockGeometry(mask, depth)}}
        rasterizer = self._create_rasterizer(objects)

        with self.assertRaises(KeyError):
            rasterizer.get_visibility_mask("nonexistent")

        with self.assertRaises(KeyError):
            rasterizer.get_projected_mask("nonexistent")

        with self.assertRaises(KeyError):
            rasterizer.get_depth_mask("nonexistent")

    def test_empty_mask_visibility_ratio(self) -> None:
        """Test visibility ratio for object with no projected pixels."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)

        objects = {"obj1": {"geometry": MockGeometry(mask, depth)}}
        rasterizer = self._create_rasterizer(objects)

        # Visibility ratio should be 0.0 when no pixels are projected
        self.assertEqual(rasterizer.get_visibility_ratio("obj1"), 0.0)

    def test_three_objects_layered_occlusion(self) -> None:
        """Test three objects at different depths with layered occlusion."""
        # All three cover the same region
        mask1 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask1[20:50, 20:70] = True
        depth1 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth1[20:50, 20:70] = 5.0  # Front

        mask2 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask2[20:50, 20:70] = True
        depth2 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth2[20:50, 20:70] = 10.0  # Middle

        mask3 = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask3[20:50, 20:70] = True
        depth3 = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth3[20:50, 20:70] = 15.0  # Back

        objects = {
            "front": {"geometry": MockGeometry(mask1, depth1)},
            "middle": {"geometry": MockGeometry(mask2, depth2)},
            "back": {"geometry": MockGeometry(mask3, depth3)},
        }
        rasterizer = self._create_rasterizer(objects)

        # Only front object should be visible
        self.assertEqual(rasterizer.get_visibility_ratio("front"), 1.0)
        self.assertEqual(rasterizer.get_visibility_ratio("middle"), 0.0)
        self.assertEqual(rasterizer.get_visibility_ratio("back"), 0.0)


class TestProjectionMetadata(unittest.TestCase):
    """Tests for get_projection_metadata and small-projection handling."""

    def setUp(self) -> None:
        self.image_width = 100
        self.image_height = 80
        self.camera_pose = np.eye(4)
        self.camera_model = MagicMock()
        self.logger = logging.getLogger("test")

    def _create_rasterizer(self, objects: dict[str, dict[str, Any]]) -> SceneRasterizer:
        return SceneRasterizer(
            objects,
            self.camera_pose,
            self.camera_model,
            self.image_width,
            self.image_height,
            logger=self.logger,
        )

    def test_small_projection_object_is_scored(self) -> None:
        """Small-projection objects (previously filtered) now have non-empty visibility masks."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask[10:15, 10:16] = True  # 5h x 6w: would have been filtered under old threshold=16
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth[10:15, 10:16] = 5.0

        rasterizer = self._create_rasterizer({"obj1": {"geometry": MockGeometry(mask, depth)}})
        assert_array_equal(rasterizer.get_visibility_mask("obj1"), mask)

    def test_projection_metadata_reports_correct_bbox(self) -> None:
        """get_projection_metadata returns the exact visibility bbox dimensions and pixel count."""
        mask = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask[20:30, 40:55] = True  # 10h x 15w = 150px
        depth = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth[20:30, 40:55] = 5.0

        rasterizer = self._create_rasterizer({"obj1": {"geometry": MockGeometry(mask, depth)}})
        meta = rasterizer.get_projection_metadata("obj1")
        self.assertEqual(meta["bbox_width"], 15)
        self.assertEqual(meta["bbox_height"], 10)
        self.assertEqual(meta["visible_area_px"], 150)

    def test_projection_metadata_zero_for_fully_occluded_object(self) -> None:
        """An object fully occluded by a closer object has zero-area projection metadata."""
        mask_front = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask_front[20:50, 20:50] = True
        depth_front = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth_front[20:50, 20:50] = 1.0

        mask_back = np.zeros((self.image_height, self.image_width), dtype=bool)
        mask_back[25:45, 25:45] = True  # entirely inside front
        depth_back = np.full((self.image_height, self.image_width), np.inf, dtype=np.float32)
        depth_back[25:45, 25:45] = 10.0

        rasterizer = self._create_rasterizer(
            {
                "front": {"geometry": MockGeometry(mask_front, depth_front)},
                "back": {"geometry": MockGeometry(mask_back, depth_back)},
            }
        )
        meta = rasterizer.get_projection_metadata("back")
        self.assertEqual(meta["bbox_width"], 0)
        self.assertEqual(meta["bbox_height"], 0)
        self.assertEqual(meta["visible_area_px"], 0)

    def test_projection_metadata_for_object_with_no_geometry(self) -> None:
        """Objects without valid geometry still have a metadata entry with zero values."""
        rasterizer = self._create_rasterizer({"obj_noeg": {"geometry": None}})
        meta = rasterizer.get_projection_metadata("obj_noeg")
        self.assertEqual(meta, {"bbox_width": 0, "bbox_height": 0, "visible_area_px": 0})

    def test_projection_metadata_key_error_for_unknown_object(self) -> None:
        """Querying an unknown object id raises KeyError."""
        rasterizer = self._create_rasterizer({})
        with self.assertRaises(KeyError):
            rasterizer.get_projection_metadata("does_not_exist")


if __name__ == "__main__":
    unittest.main()
