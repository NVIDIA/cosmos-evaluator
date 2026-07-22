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

import os
import sys
import tempfile
import unittest

from checks.utils.perturbation_schema import (
    AddObjectPerturbation,
    CuboidGeometry,
    DeleteObjectPerturbation,
    PolylineGeometry,
    SurfaceGeometry,
    load_perturbation_file,
    parse_perturbation_spec,
)


def _write_yaml(content: str) -> str:
    """Write YAML content to a temp file and return its path."""
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(content)
    return path


class TestLoadPerturbationFileValid(unittest.TestCase):
    def test_empty_perturbations(self) -> None:
        path = _write_yaml("clip_id: abc_100\nperturbations: []\n")
        spec = load_perturbation_file(path)
        self.assertEqual(spec.clip_id, "abc_100")
        self.assertEqual(spec.perturbations, [])

    def test_delete_object_no_frame_range(self) -> None:
        path = _write_yaml("clip_id: abc_100\nperturbations:\n  - type: delete_object\n    track_id: '42'\n")
        spec = load_perturbation_file(path)
        self.assertEqual(len(spec.perturbations), 1)
        p = spec.perturbations[0]
        self.assertIsInstance(p, DeleteObjectPerturbation)
        assert isinstance(p, DeleteObjectPerturbation)
        self.assertEqual(p.track_id, "42")
        self.assertIsNone(p.frame_range)

    def test_delete_object_with_frame_range(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: delete_object\n"
            "    track_id: '7'\n"
            "    frame_range:\n"
            "      start: 10\n"
            "      end: 30\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        self.assertIsInstance(p, DeleteObjectPerturbation)
        assert isinstance(p, DeleteObjectPerturbation)
        self.assertIsNotNone(p.frame_range)
        assert p.frame_range is not None
        self.assertEqual(p.frame_range.start, 10)
        self.assertEqual(p.frame_range.end, 30)

    def test_delete_object_frame_range_defaults(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\nperturbations:\n  - type: delete_object\n    track_id: '7'\n    frame_range: {}\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        assert isinstance(p, DeleteObjectPerturbation)
        fr = p.frame_range
        assert fr is not None
        self.assertEqual(fr.start, 0)
        self.assertEqual(fr.end, sys.maxsize)

    def test_add_object_dynamic_car(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.5, 2.0, 1.6]\n"
            "    track:\n"
            "      - frame_index: 5\n"
            "        position: [15.0, -3.5, 0.0]\n"
            "        rotation_yaw_deg: 180.0\n"
            "      - frame_index: 6\n"
            "        position: [14.8, -3.5, 0.0]\n"
            "        rotation_yaw_deg: 180.0\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        self.assertIsInstance(p, AddObjectPerturbation)
        assert isinstance(p, AddObjectPerturbation)
        self.assertEqual(p.track_id, "kpi_add_0")
        self.assertEqual(p.object_type, "Car")
        self.assertIsInstance(p.geometry, CuboidGeometry)
        assert isinstance(p.geometry, CuboidGeometry)
        self.assertAlmostEqual(p.geometry.lwh[0], 4.5)
        self.assertIsNotNone(p.track)
        assert p.track is not None
        self.assertEqual(len(p.track), 2)
        self.assertEqual(p.track[0].frame_index, 5)
        self.assertAlmostEqual(p.track[0].position[0], 15.0)
        self.assertAlmostEqual(p.track[0].rotation_yaw_deg, 180.0)

    def test_add_object_static_laneline(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_1\n"
            "    object_type: LaneLine\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [10.0, -2.0, 0.0]\n"
            "        - [20.0, -2.1, 0.0]\n"
            "      half_width_meters: 0.10\n"
            "    attributes:\n"
            "      colors: [white, white]\n"
            "      styles: [solid, solid]\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        self.assertIsInstance(p, AddObjectPerturbation)
        assert isinstance(p, AddObjectPerturbation)
        self.assertIsInstance(p.geometry, PolylineGeometry)
        assert isinstance(p.geometry, PolylineGeometry)
        self.assertAlmostEqual(p.geometry.half_width_meters, 0.10)
        self.assertEqual(len(p.geometry.vertices_world), 2)
        self.assertEqual(p.attributes, {"colors": ["white", "white"], "styles": ["solid", "solid"]})
        self.assertIsNone(p.track)

    def test_add_object_static_crosswalk(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_2\n"
            "    object_type: Crosswalk\n"
            "    geometry:\n"
            "      type: surface\n"
            "      vertices_world:\n"
            "        - [5.0, -3.0, 0.0]\n"
            "        - [5.0, 3.0, 0.0]\n"
            "        - [7.0, 3.0, 0.0]\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        self.assertIsInstance(p, AddObjectPerturbation)
        assert isinstance(p, AddObjectPerturbation)
        self.assertIsInstance(p.geometry, SurfaceGeometry)
        assert isinstance(p.geometry, SurfaceGeometry)
        self.assertEqual(len(p.geometry.vertices_world), 3)

    def test_add_object_static_traffic_light(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_3\n"
            "    object_type: TrafficLight\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      position: [15.0, 2.0, 3.5]\n"
            "      rotation_yaw_deg: 270.0\n"
            "      lwh: [0.4, 0.4, 1.0]\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        self.assertIsInstance(p, AddObjectPerturbation)
        assert isinstance(p, AddObjectPerturbation)
        self.assertIsInstance(p.geometry, CuboidGeometry)
        assert isinstance(p.geometry, CuboidGeometry)
        assert p.geometry.position is not None
        assert p.geometry.rotation_yaw_deg is not None
        self.assertAlmostEqual(p.geometry.position[0], 15.0)
        self.assertAlmostEqual(p.geometry.rotation_yaw_deg, 270.0)

    def test_polyline_geometry_defaults(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: RoadBoundary\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [1.0, 0.0, 0.0]\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        assert isinstance(p, AddObjectPerturbation)
        assert isinstance(p.geometry, PolylineGeometry)
        geom = p.geometry
        self.assertAlmostEqual(geom.half_width_meters, 0.20)
        self.assertAlmostEqual(geom.min_cutoff_distance, 3.0)
        self.assertAlmostEqual(geom.max_cutoff_distance, 50.0)

    def test_clip_id_as_integer_coerced_to_string(self) -> None:
        path = _write_yaml("clip_id: 12345\nperturbations: []\n")
        spec = load_perturbation_file(path)
        self.assertEqual(spec.clip_id, "12345")

    def test_file_not_found(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_perturbation_file("/nonexistent/path/file.yaml")

    def test_multiple_perturbation_types(self) -> None:
        path = _write_yaml(
            "clip_id: clip_99\n"
            "perturbations:\n"
            "  - type: delete_object\n"
            "    track_id: '7'\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Pedestrian\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [0.5, 0.5, 1.75]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [5.0, 2.0, 0.0]\n"
            "        rotation_yaw_deg: 90.0\n"
        )
        spec = load_perturbation_file(path)
        self.assertEqual(len(spec.perturbations), 2)
        self.assertIsInstance(spec.perturbations[0], DeleteObjectPerturbation)
        self.assertIsInstance(spec.perturbations[1], AddObjectPerturbation)


class TestLoadPerturbationFileInvalid(unittest.TestCase):
    def test_missing_clip_id(self) -> None:
        path = _write_yaml("perturbations: []\n")
        with self.assertRaises(ValueError, msg="clip_id is required"):
            load_perturbation_file(path)

    def test_missing_perturbations_key(self) -> None:
        path = _write_yaml("clip_id: abc_100\n")
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_perturbations_not_a_list(self) -> None:
        path = _write_yaml("clip_id: abc_100\nperturbations: foo\n")
        with self.assertRaises(TypeError):
            load_perturbation_file(path)

    def test_unknown_perturbation_type(self) -> None:
        path = _write_yaml("clip_id: abc_100\nperturbations:\n  - type: modify_object\n    track_id: '1'\n")
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_delete_missing_track_id(self) -> None:
        path = _write_yaml("clip_id: abc_100\nperturbations:\n  - type: delete_object\n")
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_frame_range_start_greater_than_end(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: delete_object\n"
            "    track_id: '1'\n"
            "    frame_range:\n"
            "      start: 50\n"
            "      end: 10\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_add_missing_object_type(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [1.0, 1.0, 1.0]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_add_unrecognized_object_type(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Helicopter\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [1.0, 1.0, 1.0]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_dynamic_object_wrong_geometry_type(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [1.0, 0.0, 0.0]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_dynamic_object_missing_track(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.0, 2.0, 1.5]\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_static_object_with_track(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: LaneLine\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [1.0, 0.0, 0.0]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_static_geometry_type_mismatch(self) -> None:
        # LaneLine requires polyline, not surface
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: LaneLine\n"
            "    geometry:\n"
            "      type: surface\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [1.0, 0.0, 0.0]\n"
            "        - [1.0, 1.0, 0.0]\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_polyline_too_few_vertices(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: LaneLine\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_surface_too_few_vertices(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Crosswalk\n"
            "    geometry:\n"
            "      type: surface\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [1.0, 0.0, 0.0]\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_cuboid_lwh_non_positive(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.0, 0.0, 1.5]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_duplicate_frame_index_in_track(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.0, 2.0, 1.5]\n"
            "    track:\n"
            "      - frame_index: 5\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
            "      - frame_index: 5\n"
            "        position: [1.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_duplicate_add_object_track_ids(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.0, 2.0, 1.5]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Pedestrian\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [0.5, 0.5, 1.75]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [5.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_attributes_length_mismatch(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: LaneLine\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [1.0, 0.0, 0.0]\n"
            "    attributes:\n"
            "      colors: [white]\n"  # only 1 value for 2 vertices
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_static_cuboid_missing_position(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: TrafficLight\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [0.4, 0.4, 1.0]\n"
            "      rotation_yaw_deg: 0.0\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_static_cuboid_missing_rotation(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: TrafficSign\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [0.3, 0.1, 0.3]\n"
            "      position: [10.0, 2.0, 2.0]\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)

    def test_dynamic_object_with_attributes_raises(self) -> None:
        path = _write_yaml(
            "clip_id: abc_100\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.0, 2.0, 1.5]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
            "    attributes:\n"
            "      foo: [bar]\n"
        )
        with self.assertRaises(ValueError):
            load_perturbation_file(path)


class TestCameraName(unittest.TestCase):
    """Tests for spec-level and per-entry coordinate_frame_camera parsing."""

    def test_spec_coordinate_frame_camera_default_is_none(self) -> None:
        """Spec without coordinate_frame_camera defaults to None (world-frame coordinates)."""
        path = _write_yaml("clip_id: abc_1700000000000\nperturbations: []\n")
        spec = load_perturbation_file(path)
        self.assertIsNone(spec.coordinate_frame_camera)

    def test_spec_coordinate_frame_camera_parsed(self) -> None:
        """Spec-level coordinate_frame_camera is parsed and stored on PerturbationSpec."""
        path = _write_yaml(
            "clip_id: abc_1700000000000\ncoordinate_frame_camera: camera_rear_narrow_30fov\nperturbations: []\n"
        )
        spec = load_perturbation_file(path)
        self.assertEqual(spec.coordinate_frame_camera, "camera_rear_narrow_30fov")

    def test_entry_coordinate_frame_camera_absent_is_none(self) -> None:
        """add_object entry without coordinate_frame_camera has coordinate_frame_camera=None (inherits spec)."""
        path = _write_yaml(
            "clip_id: abc_1700000000000\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.5, 2.0, 1.6]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        assert isinstance(p, AddObjectPerturbation)
        self.assertIsNone(p.coordinate_frame_camera)

    def test_entry_coordinate_frame_camera_parsed(self) -> None:
        """add_object entry with coordinate_frame_camera stores the value."""
        path = _write_yaml(
            "clip_id: abc_1700000000000\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: Car\n"
            "    coordinate_frame_camera: camera_rear_narrow_30fov\n"
            "    geometry:\n"
            "      type: cuboid\n"
            "      lwh: [4.5, 2.0, 1.6]\n"
            "    track:\n"
            "      - frame_index: 0\n"
            "        position: [0.0, 0.0, 0.0]\n"
            "        rotation_yaw_deg: 0.0\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        assert isinstance(p, AddObjectPerturbation)
        self.assertEqual(p.coordinate_frame_camera, "camera_rear_narrow_30fov")

    def test_static_entry_coordinate_frame_camera_parsed(self) -> None:
        """Static add_object entry with coordinate_frame_camera stores the value."""
        path = _write_yaml(
            "clip_id: abc_1700000000000\n"
            "perturbations:\n"
            "  - type: add_object\n"
            "    track_id: kpi_add_0\n"
            "    object_type: LaneLine\n"
            "    coordinate_frame_camera: camera_rear_narrow_30fov\n"
            "    geometry:\n"
            "      type: polyline\n"
            "      vertices_world:\n"
            "        - [0.0, 0.0, 0.0]\n"
            "        - [5.0, 0.0, 0.0]\n"
        )
        spec = load_perturbation_file(path)
        p = spec.perturbations[0]
        assert isinstance(p, AddObjectPerturbation)
        self.assertEqual(p.coordinate_frame_camera, "camera_rear_narrow_30fov")


class TestParsePerturbationSpec(unittest.TestCase):
    """Direct tests for the dict-based entry point used by the KPI runner."""

    def test_parses_valid_mapping(self) -> None:
        raw = {
            "clip_id": "abc_100",
            "perturbations": [
                {"type": "delete_object", "track_id": "5"},
            ],
        }
        spec = parse_perturbation_spec(raw)
        self.assertEqual(spec.clip_id, "abc_100")
        self.assertEqual(len(spec.perturbations), 1)
        self.assertIsInstance(spec.perturbations[0], DeleteObjectPerturbation)

    def test_preserves_coordinate_frame_camera(self) -> None:
        raw = {
            "clip_id": "abc_100",
            "coordinate_frame_camera": "camera_front_wide_120fov",
            "perturbations": [],
        }
        spec = parse_perturbation_spec(raw)
        self.assertEqual(spec.coordinate_frame_camera, "camera_front_wide_120fov")

    def test_rejects_non_mapping(self) -> None:
        with self.assertRaisesRegex(TypeError, "must be a mapping"):
            parse_perturbation_spec(["not", "a", "mapping"])

    def test_rejects_missing_clip_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "clip_id is required"):
            parse_perturbation_spec({"perturbations": []})

    def test_rejects_missing_perturbations(self) -> None:
        with self.assertRaisesRegex(ValueError, "perturbations list is required"):
            parse_perturbation_spec({"clip_id": "abc_100"})

    def test_rejects_duplicate_add_object_track_ids(self) -> None:
        raw = {
            "clip_id": "abc_100",
            "perturbations": [
                {
                    "type": "add_object",
                    "track_id": "dup",
                    "object_type": "Car",
                    "geometry": {"type": "cuboid", "lwh": [4.5, 2.0, 1.6]},
                    "track": [{"frame_index": 0, "position": [0, 0, 0], "rotation_yaw_deg": 0.0}],
                },
                {
                    "type": "add_object",
                    "track_id": "dup",
                    "object_type": "Car",
                    "geometry": {"type": "cuboid", "lwh": [4.5, 2.0, 1.6]},
                    "track": [{"frame_index": 0, "position": [0, 0, 0], "rotation_yaw_deg": 0.0}],
                },
            ],
        }
        with self.assertRaisesRegex(ValueError, "Duplicate track_id 'dup'"):
            parse_perturbation_spec(raw)


if __name__ == "__main__":
    unittest.main()
