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

"""Unit tests for checks.objects.single_view.overlap_detector."""

import logging
from typing import Any, ClassVar, cast
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from checks.objects.single_view.overlap_detector import OverlapDetector


class TestScoreRatio(unittest.TestCase):
    def test_full_overlap(self) -> None:
        m = np.ones((3, 3), dtype=bool)
        self.assertEqual(OverlapDetector._score_ratio(m, m), 1.0)

    def test_half_overlap(self) -> None:
        class_m = np.zeros((4, 4), dtype=bool)
        class_m[:2, :] = True
        proj = np.ones((4, 4), dtype=bool)
        score = OverlapDetector._score_ratio(class_m, proj)
        self.assertAlmostEqual(score, 0.5, places=5)

    def test_none_projected(self) -> None:
        self.assertEqual(OverlapDetector._score_ratio(np.ones((2, 2), dtype=bool), cast(np.ndarray, None)), 0.0)

    def test_empty_projected(self) -> None:
        z = np.zeros((2, 2), dtype=bool)
        self.assertEqual(OverlapDetector._score_ratio(np.ones((2, 2), dtype=bool), z), 0.0)


class TestScoreCluster(unittest.TestCase):
    def test_returns_zero_without_labels(self) -> None:
        proj = np.ones((2, 2), dtype=bool)
        self.assertEqual(OverlapDetector._score_cluster(np.ones((2, 2), dtype=bool), proj, None, None), 0.0)

    def test_happy_path(self) -> None:
        labels = np.zeros((4, 4), dtype=np.int32)
        labels[1:3, 1:3] = 1
        proj = np.zeros((4, 4), dtype=bool)
        proj[1:3, 1:3] = True
        stats = np.zeros((2, 5), dtype=np.int32)
        stats[1, cv2.CC_STAT_AREA] = 4
        score = OverlapDetector._score_cluster(np.ones((4, 4), dtype=bool), proj, labels, stats)
        self.assertEqual(score, 1.0)

    def test_no_seed_labels(self) -> None:
        labels = np.zeros((3, 3), dtype=np.int32)
        proj = np.eye(3, dtype=bool)
        stats = np.zeros((1, 5), dtype=np.int32)
        self.assertEqual(OverlapDetector._score_cluster(np.ones((3, 3), dtype=bool), proj, labels, stats), 0.0)


class TestScoreObject(unittest.TestCase):
    log: ClassVar[logging.Logger]

    @classmethod
    def setUpClass(cls) -> None:
        cls.log = logging.getLogger("overlap_test")
        if not any(isinstance(h, logging.NullHandler) for h in cls.log.handlers):
            cls.log.addHandler(logging.NullHandler())

    def setUp(self) -> None:
        self.seg = MagicMock()
        self.det = OverlapDetector(oc_config={}, seg_model=self.seg, logger=self.log)
        self.det.importance_filter = MagicMock()
        self.det.importance_filter.should_process_object.return_value = (True, "")

    def test_invalid_method_logs_and_returns_none(self) -> None:
        geom = MagicMock()
        geom.get_projected_mask.return_value = (np.ones((2, 2), dtype=bool), np.zeros((2, 2), dtype=np.float32))
        obj = {"geometry": geom, "object_type": "Car"}
        score = self.det._score_object(
            1,
            obj,
            np.ones((2, 2), dtype=np.uint8),
            np.eye(4),
            MagicMock(),
            2,
            2,
            "not_a_method",
        )
        self.assertIsNone(score)

    def test_ratio_branch(self) -> None:
        geom = MagicMock()
        geom.get_projected_mask.return_value = (np.ones((2, 2), dtype=bool), np.zeros((2, 2), dtype=np.float32))
        obj = {"geometry": geom, "object_type": "Car"}
        mask = np.ones((2, 2), dtype=np.uint8) * 255
        s = self.det._score_object(1, obj, mask, np.eye(4), MagicMock(), 2, 2, "ratio")
        self.assertIsNotNone(s)
        assert s is not None
        self.assertAlmostEqual(s, 1.0, places=5)


class TestProcessClass(unittest.TestCase):
    def setUp(self) -> None:
        self.log = logging.getLogger("overlap_proc")
        self.log.addHandler(logging.NullHandler())

    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class", return_value={})
    def test_no_objects_returns_empty(self, _mock_gobc: MagicMock) -> None:
        det = OverlapDetector({}, MagicMock(), self.log)
        scores, filtered, dbg = det.process_class(
            "vehicle",
            None,
            {},
            np.eye(4),
            MagicMock(),
            10,
            10,
            {},
            0,
        )
        self.assertEqual(scores, {})
        self.assertEqual(filtered, {})
        self.assertIsNone(dbg)

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.75)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_unimportant_still_scored(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        """Importance is tracked for logging; unimportant objects are still scored (not in filtered)."""
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0  # fully in-frame: not gated by the in-frame gate
        mock_gobc.return_value = {1: {"geometry": geom, "object_type": "Car"}}
        det = OverlapDetector({}, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.config = {"distance_threshold_m": 100.0, "relevant_lanes": []}
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "n/a",
            "is_oncoming": False,
            "distance_m": 999.0,
            "is_important": False,
        }
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        scores, filtered, _ = det.process_class(
            "vehicle",
            MagicMock(),
            cast(dict[str, Any], {1: {}}),
            np.eye(4),
            MagicMock(),
            4,
            4,
            {},
            0,
        )
        # Scoring still runs; filtered_objects is not used for importance in current workflow
        self.assertNotIn(1, filtered)
        self.assertEqual(cast(dict[int, float], scores)[1], 0.75)
        det.importance_filter.get_importance_attributes.assert_called()

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=None)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_debug_bbox_populated(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        """Debug bboxes are recorded when scoring fails (e.g. occluded) and debug is enabled."""
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0  # fully in-frame: gate doesn't fire before the (mocked) None score
        mask = np.zeros((5, 5), dtype=bool)
        mask[1:4, 1:4] = True
        geom.get_projected_mask.return_value = (mask, np.full((5, 5), 1.0, dtype=np.float32))
        mock_gobc.return_value = {9: {"geometry": geom, "object_type": "Car", "object_type_index": 3}}
        det = OverlapDetector({}, MagicMock(), self.log, debug_enabled=True)
        det.importance_filter = MagicMock()
        det.importance_filter.config = {"distance_threshold_m": 100.0, "relevant_lanes": []}
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "n/a",
            "is_oncoming": False,
            "distance_m": 0.0,
            "is_important": True,
        }
        det.seg_model.get_class_mask.return_value = np.ones((5, 5), dtype=np.uint8)
        scores, _f, dbg = det.process_class(
            "vehicle",
            MagicMock(),
            cast(dict[str, Any], {9: {}}),
            np.eye(4),
            MagicMock(),
            5,
            5,
            {},
            2,
        )
        self.assertIsNotNone(dbg)
        assert dbg is not None
        self.assertGreater(len(dbg["frame_boxes"]), 0)
        self.assertTrue(np.isnan(cast(dict[int, float], scores)[9]))


class TestProjectionAreaGate(unittest.TestCase):
    """Per-frame projection-area gate skips scoring for tracks whose visible projection is below ``min_projection_area``
    for that frame."""

    def setUp(self) -> None:
        self.log = logging.getLogger("overlap_gate")
        self.log.addHandler(logging.NullHandler())

    def _make_rasterizer(self, area_by_id: dict) -> MagicMock:
        ras = MagicMock()
        ras.has_object.side_effect = lambda tid: tid in area_by_id
        ras.get_projection_metadata.side_effect = lambda tid: {
            "bbox_width": 0,
            "bbox_height": 0,
            "visible_area_px": int(area_by_id[tid]),
        }
        ras.get_visibility_mask.side_effect = lambda tid: np.ones((4, 4), dtype=bool)
        return ras

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.5)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_below_threshold_skips_scoring(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        """Track with visible_area_px below threshold yields NaN score and no projection_attrs."""
        mock_gobc.return_value = {7: {"geometry": MagicMock(), "object_type": "TrafficLight"}}
        cfg = {"overlap_check": {"traffic_light": {"method": "ratio", "min_projection_area": 200}}}
        det = OverlapDetector(cfg, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "n/a",
            "is_oncoming": False,
            "distance_m": 30.0,
            "is_important": True,
        }
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        track_agg: dict = {}
        ras = self._make_rasterizer({"7": 50})  # below 200
        scores, _, _ = det.process_class(
            "traffic_light",
            MagicMock(),
            cast(dict[str, Any], {7: {}}),
            np.eye(4),
            MagicMock(),
            4,
            4,
            track_agg,
            5,
            scene_rasterizer=ras,
        )
        self.assertTrue(np.isnan(cast(dict[int, float], scores)[7]))
        self.assertNotIn(7, track_agg)  # gate happened before any aggregation

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.9)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_above_threshold_is_scored(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        """Track passing threshold is scored normally."""
        mock_gobc.return_value = {7: {"geometry": MagicMock(), "object_type": "TrafficLight"}}
        cfg = {"overlap_check": {"traffic_light": {"method": "ratio", "min_projection_area": 200}}}
        det = OverlapDetector(cfg, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "n/a",
            "is_oncoming": False,
            "distance_m": 30.0,
            "is_important": True,
        }
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        track_agg: dict = {}
        ras = self._make_rasterizer({"7": 350})  # above 200
        scores, _, _ = det.process_class(
            "traffic_light",
            MagicMock(),
            cast(dict[str, Any], {7: {}}),
            np.eye(4),
            MagicMock(),
            4,
            4,
            track_agg,
            5,
            scene_rasterizer=ras,
        )
        self.assertEqual(cast(dict[int, float], scores)[7], 0.9)
        # Track was aggregated normally (importance attrs recorded).
        self.assertIn(7, track_agg)
        self.assertEqual(len(track_agg[7].get("importance_attrs", [])), 1)

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.6)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_no_threshold_does_not_gate(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        """Classes without ``min_projection_area`` (dynamic types) are not gated."""
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0  # fully in-frame: not gated by the in-frame gate
        mock_gobc.return_value = {3: {"geometry": geom, "object_type": "Car"}}
        cfg = {"overlap_check": {"vehicle": {"method": "ratio"}}}  # no min_projection_area
        det = OverlapDetector(cfg, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "ego",
            "is_oncoming": False,
            "distance_m": 10.0,
            "is_important": True,
        }
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        track_agg: dict = {}
        ras = self._make_rasterizer({"3": 5})  # tiny — would be gated if threshold applied
        scores, _, _ = det.process_class(
            "vehicle",
            MagicMock(),
            cast(dict[str, Any], {3: {}}),
            np.eye(4),
            MagicMock(),
            4,
            4,
            track_agg,
            0,
            scene_rasterizer=ras,
        )
        self.assertEqual(cast(dict[int, float], scores)[3], 0.6)


class TestProcessClassStaticSkipsImportance(unittest.TestCase):
    """``is_static=True`` skips importance attribute computation and recording.

    Static tracks would otherwise carry a constant placeholder
    (``{"lane": "n/a", "distance_m": 0.0, "is_important": True}``) which propagates through cross-view as a misleading
    per-track ``importance`` dict.
    """

    def setUp(self) -> None:
        self.log = logging.getLogger("overlap_static")
        self.log.addHandler(logging.NullHandler())

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.7)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_static_skip_no_importance_attrs(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        mock_gobc.return_value = {5: {"geometry": MagicMock(), "object_type": "TrafficLight"}}
        det = OverlapDetector({}, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        track_agg: dict = {}

        scores, _filtered, _dbg = det.process_class(
            "traffic_light",
            MagicMock(),
            cast(dict[str, Any], {5: {}}),
            np.eye(4),
            MagicMock(),
            4,
            4,
            track_agg,
            0,
            is_static=True,
        )

        self.assertEqual(cast(dict[int, float], scores)[5], 0.7)
        # Importance was never computed for the static track.
        det.importance_filter.get_importance_attributes.assert_not_called()
        # Track is still aggregated (via _aggregate_output) but carries no
        # importance_attrs, so _finalize_and_summarize will omit the
        # ``importance`` key on the resulting track entry.
        self.assertIn(5, track_agg)
        self.assertNotIn("importance_attrs", track_agg[5])

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.7)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_dynamic_default_records_importance(self, mock_gobc: MagicMock, _mock_score: MagicMock) -> None:
        """Default ``is_static=False`` (dynamic) still records importance attrs."""
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0  # fully in-frame: not gated by the in-frame gate
        mock_gobc.return_value = {3: {"geometry": geom, "object_type": "Car"}}
        det = OverlapDetector({}, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.config = {"distance_threshold_m": 100.0, "relevant_lanes": []}
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "ego",
            "is_oncoming": False,
            "distance_m": 10.0,
            "is_important": True,
        }
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        track_agg: dict = {}

        det.process_class(
            "vehicle",
            MagicMock(),
            cast(dict[str, Any], {3: {}}),
            np.eye(4),
            MagicMock(),
            4,
            4,
            track_agg,
            0,
        )

        det.importance_filter.get_importance_attributes.assert_called_once()
        self.assertEqual(len(track_agg[3].get("importance_attrs", [])), 1)


class TestInFrameGate(unittest.TestCase):
    """Dynamic in-frame gate: a GT object whose projected bbox is mostly outside the frame is left NaN (treated like
    outside-FOV) so frame-edge slivers cannot create false 'missing' verdicts. Pedestrians/motorcycles must be fully
    in-frame; vehicles need >= 0.5. Strict ``<`` so vehicles score at exactly 0.5 and ped/moto at 1.0."""

    def setUp(self) -> None:
        self.log = logging.getLogger("overlap_inframe")
        self.log.addHandler(logging.NullHandler())

    def _run_gate(
        self,
        class_name: str,
        object_type: str,
        fraction: float,
        is_static: bool = False,
        track_id: int = 11,
        score_value: float = 0.8,
    ) -> tuple[dict, dict]:
        """Run process_class for one dynamic object whose ``in_frame_fraction`` is mocked to ``fraction``;
        ``_score_object`` is mocked to ``score_value`` so a non-gated object is scored. Returns
        ``(scores, track_output_agg)``."""
        det = OverlapDetector({}, MagicMock(), self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.config = {"distance_threshold_m": 100.0, "relevant_lanes": []}
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "ego",
            "is_oncoming": False,
            "distance_m": 10.0,
            "is_important": True,
        }
        det.seg_model.get_class_mask.return_value = np.ones((4, 4), dtype=np.uint8)
        geom = MagicMock()
        geom.in_frame_fraction.return_value = fraction
        track_agg: dict = {}
        with (
            patch.object(OverlapDetector, "_score_object", return_value=score_value),
            patch(
                "checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class",
                return_value={track_id: {"geometry": geom, "object_type": object_type}},
            ),
        ):
            scores, _filtered, _dbg = det.process_class(
                class_name,
                MagicMock(),
                cast(dict[str, Any], {track_id: {}}),
                np.eye(4),
                MagicMock(),
                4,
                4,
                track_agg,
                0,
                is_static=is_static,
            )
        return scores, track_agg

    def test_vehicle_below_half_gated_and_aggregated(self) -> None:
        """Vehicle < 0.5 in-frame: score NaN, with edge_truncated count, object_type, and
        importance attrs preserved (track stays in results, just not scored)."""
        scores, agg = self._run_gate("vehicle", "Car", 0.4, track_id=11)
        self.assertTrue(np.isnan(scores[11]))
        self.assertEqual(agg[11]["output_counts"].get("edge_truncated"), 1)
        self.assertIn("Car", agg[11]["object_types"])
        self.assertEqual(len(agg[11].get("importance_attrs", [])), 1)

    def test_vehicle_exactly_half_is_scored(self) -> None:
        """Strict ``<``: a vehicle at exactly 0.5 is scored (not gated)."""
        scores, agg = self._run_gate("vehicle", "Car", 0.5, track_id=11)
        self.assertEqual(scores[11], 0.8)
        self.assertNotIn("edge_truncated", agg[11]["output_counts"])

    def test_vehicle_just_below_half_gated(self) -> None:
        scores, agg = self._run_gate("vehicle", "Car", 0.5 - 1e-6, track_id=11)
        self.assertTrue(np.isnan(scores[11]))
        self.assertEqual(agg[11]["output_counts"].get("edge_truncated"), 1)

    def test_pedestrian_fully_in_is_scored(self) -> None:
        scores, agg = self._run_gate("pedestrian", "Pedestrian", 1.0, track_id=11)
        self.assertEqual(scores[11], 0.8)
        self.assertNotIn("edge_truncated", agg[11]["output_counts"])

    def test_pedestrian_just_below_one_gated(self) -> None:
        """Pedestrians require full containment: any clamping (< 1.0) gates the frame."""
        scores, agg = self._run_gate("pedestrian", "Pedestrian", 1.0 - 1e-6, track_id=11)
        self.assertTrue(np.isnan(scores[11]))
        self.assertEqual(agg[11]["output_counts"].get("edge_truncated"), 1)

    def test_motorcycle_requires_full_containment(self) -> None:
        scores, _agg = self._run_gate("motorcycle", "Motorcycle", 0.95, track_id=11)
        self.assertTrue(np.isnan(scores[11]))

    def test_is_static_skips_in_frame_gate(self) -> None:
        """The in-frame gate is dynamic-only: with is_static=True even a tiny fraction is
        not gated (static types rely on the projection-area gate instead)."""
        scores, _agg = self._run_gate("vehicle", "Car", 0.1, is_static=True, track_id=11)
        self.assertEqual(scores[11], 0.8)


class TestBackgroundOccluderGate(unittest.TestCase):
    """Background-occlusion gate: a cuboid dominated by a generated static-background class (building, wall,
    vegetation, fence, pole) is left NaN and aggregated as ``background_occluded`` instead of being scored,
    since Cosmos renders that background freely from the prompt with no ground truth to depth-test against."""

    def setUp(self) -> None:
        self.log = logging.getLogger("overlap_occluder")
        self.log.addHandler(logging.NullHandler())

    def _make_det(self, occluder_mask: np.ndarray | None) -> OverlapDetector:
        spec = ["get_class_mask", "get_background_occluder_mask"] if occluder_mask is not None else ["get_class_mask"]
        seg = MagicMock(spec=spec)
        seg.get_class_mask.return_value = np.zeros((4, 4), dtype=bool)
        if occluder_mask is not None:
            seg.get_background_occluder_mask.return_value = occluder_mask
        det = OverlapDetector({}, seg, self.log)
        det.importance_filter = MagicMock()
        det.importance_filter.config = {"distance_threshold_m": 100.0, "relevant_lanes": []}
        det.importance_filter.get_importance_attributes.return_value = {
            "lane": "n/a",
            "is_oncoming": False,
            "distance_m": 10.0,
            "is_important": True,
        }
        return det

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.9)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_dominant_occluder_skips_scoring(self, mock_gobc: MagicMock, mock_score: MagicMock) -> None:
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0
        proj = np.zeros((4, 4), dtype=bool)
        proj[1:3, 1:3] = True  # 4 projected pixels
        geom.get_projected_mask.return_value = (proj, np.ones((4, 4), dtype=np.float32))
        mock_gobc.return_value = {5: {"geometry": geom, "object_type": "Car"}}

        occluder_mask = np.zeros((4, 4), dtype=bool)
        occluder_mask[1:3, 1:3] = True  # fully covers the projected region
        det = self._make_det(occluder_mask)

        track_agg: dict = {}
        scores, _filtered, _dbg = det.process_class(
            "vehicle", MagicMock(), cast(dict[str, Any], {5: {}}), np.eye(4), MagicMock(), 4, 4, track_agg, 0
        )

        self.assertTrue(np.isnan(cast(dict[int, float], scores)[5]))
        self.assertEqual(track_agg[5]["output_counts"].get("background_occluded"), 1)
        mock_score.assert_not_called()

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.9)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_partial_occluder_below_threshold_is_scored(self, mock_gobc: MagicMock, mock_score: MagicMock) -> None:
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0
        proj = np.ones((4, 4), dtype=bool)  # 16 projected pixels
        geom.get_projected_mask.return_value = (proj, np.ones((4, 4), dtype=np.float32))
        mock_gobc.return_value = {6: {"geometry": geom, "object_type": "Car"}}

        occluder_mask = np.zeros((4, 4), dtype=bool)
        occluder_mask[0:1, 0:4] = True  # 4/16 = 0.25, below the 0.5 threshold
        det = self._make_det(occluder_mask)

        track_agg: dict = {}
        scores, _filtered, _dbg = det.process_class(
            "vehicle", MagicMock(), cast(dict[str, Any], {6: {}}), np.eye(4), MagicMock(), 4, 4, track_agg, 0
        )

        self.assertEqual(cast(dict[int, float], scores)[6], 0.9)
        mock_score.assert_called_once()

    @patch("checks.objects.single_view.overlap_detector.OverlapDetector._score_object", return_value=0.9)
    @patch("checks.objects.single_view.overlap_detector.RdsDataLoader.get_objects_by_class")
    def test_gate_inert_when_seg_model_lacks_occluder_mask(self, mock_gobc: MagicMock, mock_score: MagicMock) -> None:
        """The CWIP-based static seg_model has no get_background_occluder_mask; the gate must not fire."""
        geom = MagicMock()
        geom.in_frame_fraction.return_value = 1.0
        proj = np.ones((4, 4), dtype=bool)
        geom.get_projected_mask.return_value = (proj, np.ones((4, 4), dtype=np.float32))
        mock_gobc.return_value = {7: {"geometry": geom, "object_type": "Car"}}

        det = self._make_det(occluder_mask=None)

        track_agg: dict = {}
        scores, _filtered, _dbg = det.process_class(
            "vehicle", MagicMock(), cast(dict[str, Any], {7: {}}), np.eye(4), MagicMock(), 4, 4, track_agg, 0
        )

        self.assertEqual(cast(dict[int, float], scores)[7], 0.9)
        mock_score.assert_called_once()


if __name__ == "__main__":
    unittest.main()
