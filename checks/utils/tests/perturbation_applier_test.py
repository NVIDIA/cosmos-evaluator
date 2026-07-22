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

import math
import types
from typing import cast
import unittest

import numpy as np

from checks.utils.perturbation_schema import (
    AddObjectPerturbation,
    CuboidGeometry,
    DeleteObjectPerturbation,
    FrameRange,
    PerturbationSpec,
    PolylineGeometry,
    SurfaceGeometry,
    TrackPose,
)
from checks.utils.rds_data_loader import RdsDataLoader, _build_pose


def _flu_to_rdf(flu: np.ndarray) -> np.ndarray:
    """Inverse of _rdf_to_flu: convert a FLU pose to RDF for test mocks.

    FLU → RDF column mapping:
        RDF X (right)   = -FLU Y (col 1)
        RDF Y (down)    = -FLU Z (col 2)
        RDF Z (forward) =  FLU X (col 0)
        translation     = unchanged (col 3)
    """
    return np.concatenate(
        [-flu[:, 1:2], -flu[:, 2:3], flu[:, 0:1], flu[:, 3:]],
        axis=1,
    )


def _make_data_loader(
    clip_id: str = "abc_1700000000000",
    dynamic_objects: dict | None = None,
    static_objects: dict | None = None,
    object_count: int = 10,
    camera_flu_poses: dict[str, np.ndarray] | None = None,
) -> RdsDataLoader:
    """Build a minimal duck-typed stand-in for RdsDataLoader.

    ``camera_flu_poses`` maps camera name → 4×4 FLU ego-to-world pose used to
    back-construct the RDF camera pose returned by ``get_camera_poses``.

    - ``None`` (default): identity pose for every camera name.
    - ``{}``: no poses found for any camera (triggers ValueError on clip_start use).
    - ``{"cam": flu}``: identity for unlisted cameras, ``flu`` for ``"cam"``.
    """
    poses = camera_flu_poses  # None means "identity for all"

    def get_camera_poses(coordinate_frame_camera: str) -> dict[int, np.ndarray]:
        if poses is None:
            return {0: _flu_to_rdf(np.eye(4, dtype=np.float64))}
        flu = poses.get(coordinate_frame_camera)
        if flu is None:
            return {}
        return {0: _flu_to_rdf(flu)}

    dyn = dynamic_objects if dynamic_objects is not None else {}

    # Mirror the production frame axis without depending on dynamic-object
    # content: we use the dynamic-frame keys here purely as a stand-in for the
    # all_object_info tar's structural keys, since these synthetic fixtures
    # have no tar.
    def _get_canonical_static_frame_axis() -> list[int]:
        return sorted(dyn.keys())

    return cast(
        RdsDataLoader,
        types.SimpleNamespace(
            clip_id=clip_id,
            all_dynamic_objects=dyn,
            all_static_objects=static_objects if static_objects is not None else {},
            object_count=object_count,
            get_camera_poses=get_camera_poses,
            _get_canonical_static_frame_axis=_get_canonical_static_frame_axis,
        ),
    )


def _make_dynamic_frame(track_ids: list[str]) -> dict:
    """Create a frame dict with stub objects for each track_id."""
    return {tid: {"object_type": "Car", "is_static": False} for tid in track_ids}


class TestDeleteDynamic(unittest.TestCase):
    def test_delete_from_all_frames_no_range(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={
                0: _make_dynamic_frame(["1", "2"]),
                1: _make_dynamic_frame(["1", "3"]),
                2: _make_dynamic_frame(["1"]),
            }
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="1")],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertNotIn("1", dl.all_dynamic_objects[0])
        self.assertNotIn("1", dl.all_dynamic_objects[1])
        self.assertNotIn("1", dl.all_dynamic_objects[2])
        # Other objects untouched
        self.assertIn("2", dl.all_dynamic_objects[0])
        self.assertIn("3", dl.all_dynamic_objects[1])

    def test_delete_with_frame_range(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={
                0: _make_dynamic_frame(["5"]),
                5: _make_dynamic_frame(["5"]),
                10: _make_dynamic_frame(["5"]),
                15: _make_dynamic_frame(["5"]),
            }
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="5", frame_range=FrameRange(start=5, end=10))],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertIn("5", dl.all_dynamic_objects[0])  # outside range → kept
        self.assertNotIn("5", dl.all_dynamic_objects[5])  # in range → removed
        self.assertNotIn("5", dl.all_dynamic_objects[10])  # in range → removed
        self.assertIn("5", dl.all_dynamic_objects[15])  # outside range → kept

    def test_delete_with_only_start(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={
                0: _make_dynamic_frame(["3"]),
                5: _make_dynamic_frame(["3"]),
                20: _make_dynamic_frame(["3"]),
            }
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="3", frame_range=FrameRange(start=5))],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertIn("3", dl.all_dynamic_objects[0])
        self.assertNotIn("3", dl.all_dynamic_objects[5])
        self.assertNotIn("3", dl.all_dynamic_objects[20])

    def test_delete_track_only_in_some_frames(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={
                0: _make_dynamic_frame(["1"]),
                1: {},  # track 1 absent from frame 1
                2: _make_dynamic_frame(["1"]),
            }
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="1")],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertNotIn("1", dl.all_dynamic_objects[0])
        self.assertNotIn("1", dl.all_dynamic_objects[2])


class TestDeleteStatic(unittest.TestCase):
    def test_delete_static_object(self) -> None:
        dl = _make_data_loader(
            static_objects={"10": {"object_type": "LaneLine"}, "11": {"object_type": "Crosswalk"}},
            dynamic_objects={0: _make_dynamic_frame(["1"])},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="10")],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertNotIn("10", dl.all_static_objects)
        self.assertIn("11", dl.all_static_objects)

    def test_delete_static_ignores_frame_range(self) -> None:
        """frame_range on a static delete_object should not raise — it just warns."""
        dl = _make_data_loader(
            static_objects={"10": {"object_type": "LaneLine"}},
            dynamic_objects={0: _make_dynamic_frame(["1"])},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="10", frame_range=FrameRange(start=0, end=5))],
        )
        # Should not raise
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertNotIn("10", dl.all_static_objects)


class TestAddDynamic(unittest.TestCase):
    def test_add_dynamic_car(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={5: _make_dynamic_frame(["1"]), 6: _make_dynamic_frame(["1"])},
            object_count=50,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.5, 2.0, 1.6]),
                    track=[
                        TrackPose(frame_index=5, position=[15.0, -3.5, 0.0], rotation_yaw_deg=180.0),
                        TrackPose(frame_index=6, position=[14.8, -3.5, 0.0], rotation_yaw_deg=180.0),
                    ],
                )
            ],
        )
        mapping = RdsDataLoader.apply_perturbations(dl, spec)
        self.assertIn("kpi_add_0", mapping)
        assigned_id = mapping["kpi_add_0"]
        self.assertEqual(assigned_id, "50")
        self.assertEqual(dl.object_count, 51)

        # Verify object injected in both frames
        self.assertIn(assigned_id, dl.all_dynamic_objects[5])
        self.assertIn(assigned_id, dl.all_dynamic_objects[6])
        obj5 = dl.all_dynamic_objects[5][assigned_id]
        self.assertEqual(obj5["object_type"], "Car")
        self.assertFalse(obj5["is_static"])
        self.assertIsNotNone(obj5["geometry"])
        self.assertEqual(type(obj5["geometry"]).__name__, "Cuboid")
        # object_to_world and object_lwh populated
        self.assertIn("object_to_world", obj5)
        self.assertIn("object_lwh", obj5)

    def test_add_dynamic_creates_new_frame_if_absent(self) -> None:
        dl = _make_data_loader(dynamic_objects={}, object_count=0)
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Pedestrian",
                    geometry=CuboidGeometry(lwh=[0.5, 0.5, 1.75]),
                    track=[TrackPose(frame_index=3, position=[8.0, 2.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        self.assertIn(3, dl.all_dynamic_objects)
        self.assertIn("0", dl.all_dynamic_objects[3])

    def test_add_dynamic_lwh_stored_correctly(self) -> None:
        dl = _make_data_loader(object_count=0)
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.5, 2.0, 1.6]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]

        np.testing.assert_array_almost_equal(obj["object_lwh"], [4.5, 2.0, 1.6])


class TestAddStatic(unittest.TestCase):
    def test_add_static_polyline(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=5,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="LaneLine",
                    geometry=PolylineGeometry(
                        vertices_world=[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]],
                        half_width_meters=0.10,
                    ),
                    attributes={"colors": ["white", "white"], "styles": ["solid", "solid"]},
                )
            ],
        )
        mapping = RdsDataLoader.apply_perturbations(dl, spec)
        self.assertEqual(mapping["kpi_add_0"], "5")
        self.assertIn("5", dl.all_static_objects)
        obj = dl.all_static_objects["5"]
        self.assertEqual(obj["object_type"], "LaneLine")
        self.assertTrue(obj["is_static"])
        # Canonical (frame-independent) fields carry the perturbation payload.
        self.assertEqual(type(obj["geometry"]).__name__, "Polyline")
        self.assertEqual(obj["attributes"], {"colors": ["white", "white"], "styles": ["solid", "solid"]})
        # Per-frame layout: same canonical instance replicated across the
        # canonical frame axis (here = sorted dynamic-frame keys = [0]).
        self.assertEqual(set(obj["geometry_per_frame"].keys()), {0})
        self.assertIs(obj["geometry_per_frame"][0], obj["geometry"])
        self.assertIs(obj["attributes_per_frame"][0], obj["attributes"])

    def test_add_static_surface(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=8,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Crosswalk",
                    geometry=SurfaceGeometry(
                        vertices_world=[
                            [5.0, -3.0, 0.0],
                            [5.0, 3.0, 0.0],
                            [7.0, 3.0, 0.0],
                            [7.0, -3.0, 0.0],
                        ]
                    ),
                )
            ],
        )
        mapping = RdsDataLoader.apply_perturbations(dl, spec)
        self.assertEqual(mapping["kpi_add_0"], "8")
        obj = dl.all_static_objects["8"]
        self.assertEqual(obj["object_type"], "Crosswalk")
        self.assertEqual(type(obj["geometry"]).__name__, "Surface")
        self.assertEqual(type(obj["geometry_per_frame"][0]).__name__, "Surface")
        self.assertNotIn("attributes", obj)
        self.assertNotIn("attributes_per_frame", obj)

    def test_add_static_cuboid_traffic_light(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=20,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="TrafficLight",
                    geometry=CuboidGeometry(
                        lwh=[0.4, 0.4, 1.0],
                        position=[15.0, 2.0, 3.5],
                        rotation_yaw_deg=270.0,
                    ),
                )
            ],
        )
        mapping = RdsDataLoader.apply_perturbations(dl, spec)
        self.assertEqual(mapping["kpi_add_0"], "20")
        obj = dl.all_static_objects["20"]
        self.assertEqual(obj["object_type"], "TrafficLight")
        self.assertEqual(type(obj["geometry"]).__name__, "Cuboid")
        self.assertEqual(type(obj["geometry_per_frame"][0]).__name__, "Cuboid")

    def test_add_static_no_attributes(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=0,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="RoadBoundary",
                    geometry=PolylineGeometry(vertices_world=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
                    attributes=None,
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_static_objects["0"]
        self.assertNotIn("attributes", obj)
        self.assertNotIn("attributes_per_frame", obj)


class TestTrackIdMapping(unittest.TestCase):
    def test_multiple_adds_mapping(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=100,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                ),
                AddObjectPerturbation(
                    track_id="kpi_add_1",
                    object_type="LaneLine",
                    geometry=PolylineGeometry(vertices_world=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                ),
            ],
        )
        mapping = RdsDataLoader.apply_perturbations(dl, spec)
        self.assertEqual(mapping["kpi_add_0"], "100")
        self.assertEqual(mapping["kpi_add_1"], "101")
        self.assertEqual(dl.object_count, 102)

    def test_delete_only_returns_empty_mapping(self) -> None:
        dl = _make_data_loader(dynamic_objects={0: _make_dynamic_frame(["1"])})
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="1")],
        )
        mapping = RdsDataLoader.apply_perturbations(dl, spec)
        self.assertEqual(mapping, {})


class TestValidationErrors(unittest.TestCase):
    def test_clip_id_mismatch(self) -> None:
        dl = _make_data_loader(clip_id="abc_1700000000000")
        spec = PerturbationSpec(clip_id="different_999", perturbations=[])
        with self.assertRaises(ValueError, msg="clip_id mismatch"):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_delete_unknown_dynamic_track_id(self) -> None:
        dl = _make_data_loader(dynamic_objects={0: _make_dynamic_frame(["1"])})
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="999")],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_delete_unknown_static_track_id(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={"10": {"object_type": "LaneLine"}},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[DeleteObjectPerturbation(track_id="999")],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_add_collides_with_dynamic_track(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["5"])},
            object_count=10,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="5",  # collides with existing dynamic track "5"
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_add_collides_with_static_track(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={"20": {"object_type": "LaneLine"}},
            object_count=30,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="20",  # collides with existing static ID
                    object_type="LaneLine",
                    geometry=PolylineGeometry(vertices_world=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
                )
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_add_collides_within_spec(self) -> None:
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            object_count=50,
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                ),
                AddObjectPerturbation(
                    track_id="kpi_add_0",  # duplicate within spec
                    object_type="Pedestrian",
                    geometry=CuboidGeometry(lwh=[0.5, 0.5, 1.75]),
                    track=[TrackPose(frame_index=1, position=[5.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                ),
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_no_mutations_on_validation_failure(self) -> None:
        """Validation failure must not partially mutate the data loader."""
        dl = _make_data_loader(dynamic_objects={0: _make_dynamic_frame(["1"])})
        original_count = dl.object_count
        spec = PerturbationSpec(
            clip_id="wrong_clip",  # mismatch → validation error
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)
        self.assertEqual(dl.object_count, original_count)


class TestPoseConstruction(unittest.TestCase):
    def test_yaw_zero_aligns_with_x_axis(self) -> None:
        """Yaw=0 means object faces world +X; rotation matrix should be identity."""

        pose = _build_pose([0.0, 0.0, 0.0], 0.0)
        np.testing.assert_array_almost_equal(pose[:3, :3], np.eye(3))

    def test_yaw_90_rotates_x_to_y(self) -> None:
        """Yaw=90° CCW rotates forward (X) to left (Y)."""

        pose = _build_pose([0.0, 0.0, 0.0], 90.0)
        # Column 0 of rotation (local X → world): should point toward world Y
        np.testing.assert_array_almost_equal(pose[:3, 0], [0.0, 1.0, 0.0])

    def test_translation_set_correctly(self) -> None:

        pose = _build_pose([3.0, 4.0, 5.0], 0.0)
        np.testing.assert_array_almost_equal(pose[:3, 3], [3.0, 4.0, 5.0])


class TestCameraFrameTransform(unittest.TestCase):
    """Tests for camera-relative (clip_start) coordinate frame support via coordinate_frame_camera."""

    def _pure_translation(self, dx: float, dy: float, dz: float) -> np.ndarray:
        t = np.eye(4, dtype=np.float64)
        t[0, 3] = dx
        t[1, 3] = dy
        t[2, 3] = dz
        return t

    def _pure_yaw_rotation(self, yaw_deg: float) -> np.ndarray:
        yaw_rad = math.radians(yaw_deg)
        t: np.ndarray = np.eye(4, dtype=np.float64)
        t[0, 0] = math.cos(yaw_rad)
        t[0, 1] = -math.sin(yaw_rad)
        t[1, 0] = math.sin(yaw_rad)
        t[1, 1] = math.cos(yaw_rad)
        return t

    def test_coordinate_frame_camera_missing_from_loader_raises(self) -> None:
        """coordinate_frame_camera set but camera not found in data loader should raise ValueError."""
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            camera_flu_poses={},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_no_coordinate_frame_camera_uses_world_frame(self) -> None:
        """No coordinate_frame_camera on spec or entry: positions are world-frame and ego pose is ignored."""

        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(1000.0, 1000.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[5.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # Position should be [5, 0, 0] — the ego pose was ignored
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [5.0, 0.0, 0.0])

    def test_pure_translation_shifts_position(self) -> None:

        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(100.0, 200.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        # Ego is at world [100, 200, 0], facing forward (yaw=0)
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # [10, 0, 0] relative to ego at [100, 200, 0] → [110, 200, 0]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [110.0, 200.0, 0.0])

    def test_pure_rotation_adjusts_yaw(self) -> None:
        """Ego facing world Y (yaw=90°): object at yaw=0 relative to ego → yaw=90° in world."""

        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_yaw_rotation(90.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # Rotation column 0 (local X) should point toward world Y after 90° CCW rotation
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 0], [0.0, 1.0, 0.0], decimal=5)

    def test_rotation_shifts_position(self) -> None:
        """Ego facing world Y (yaw=90°): object 10m ahead relative to ego → 10m in world Y."""

        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_yaw_rotation(90.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        # Ego at world origin, facing world +Y (yaw=90°)
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # [10, 0, 0] rotated 90° CCW → [0, 10, 0]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [0.0, 10.0, 0.0], decimal=5)

    def test_polyline_vertices_transformed(self) -> None:

        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(10.0, 20.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="LaneLine",
                    geometry=PolylineGeometry(vertices_world=[[0.0, 1.0, 0.0], [5.0, 1.0, 0.0]]),
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        geom = dl.all_static_objects["0"]["geometry_per_frame"][0]
        # vertices should be shifted by [10, 20, 0]
        np.testing.assert_array_almost_equal(geom.vertices_world[0], [10.0, 21.0, 0.0])
        np.testing.assert_array_almost_equal(geom.vertices_world[1], [15.0, 21.0, 0.0])

    def test_surface_vertices_transformed(self) -> None:

        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(5.0, 5.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Crosswalk",
                    geometry=SurfaceGeometry(vertices_world=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]),
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        geom = dl.all_static_objects["0"]["geometry_per_frame"][0]
        np.testing.assert_array_almost_equal(geom.vertices_world[0], [5.0, 5.0, 0.0])
        np.testing.assert_array_almost_equal(geom.vertices_world[2], [6.0, 6.0, 0.0])

    def test_identity_camera_matches_world_frame(self) -> None:
        """coordinate_frame_camera with an identity ego pose gives the same result as no coordinate_frame_camera."""

        def _make_spec(use_camera: bool) -> tuple[RdsDataLoader, PerturbationSpec]:
            dl = _make_data_loader(object_count=10)  # identity ego pose by default
            spec = PerturbationSpec(
                clip_id="abc_1700000000000",
                coordinate_frame_camera="camera_front_wide_120fov" if use_camera else None,
                perturbations=[
                    AddObjectPerturbation(
                        track_id="kpi_add_0",
                        object_type="Car",
                        geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                        track=[TrackPose(frame_index=0, position=[7.0, 3.0, 0.0], rotation_yaw_deg=45.0)],
                    )
                ],
            )
            return dl, spec

        dl_world, spec_world = _make_spec(use_camera=False)
        dl_cs, spec_cs = _make_spec(use_camera=True)

        RdsDataLoader.apply_perturbations(dl_world, spec_world)
        RdsDataLoader.apply_perturbations(dl_cs, spec_cs)

        pose_world = dl_world.all_dynamic_objects[0]["10"]["object_to_world"]
        pose_cs = dl_cs.all_dynamic_objects[0]["10"]["object_to_world"]
        np.testing.assert_array_almost_equal(pose_world, pose_cs)


class TestPerEntryCameraName(unittest.TestCase):
    """Tests for per-entry coordinate_frame_camera override on add_object entries."""

    def _pure_translation(self, dx: float, dy: float, dz: float) -> np.ndarray:
        t = np.eye(4, dtype=np.float64)
        t[0, 3] = dx
        t[1, 3] = dy
        t[2, 3] = dz
        return t

    def test_entry_coordinate_frame_camera_applies_ego_pose_when_spec_has_none(self) -> None:
        """Entry coordinate_frame_camera applies the camera's ego pose even when spec has no coordinate_frame_camera."""
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(100.0, 200.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            # no spec-level coordinate_frame_camera → world frame by default
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera="camera_front_wide_120fov",  # entry-level: use this camera
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # [10, 0, 0] relative to ego at [100, 200, 0] → [110, 200, 0]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [110.0, 200.0, 0.0])

    def test_mixed_entries_camera_and_world(self) -> None:
        """One entry with coordinate_frame_camera, one without — each obeys its own camera setting."""
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(100.0, 0.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            # no spec-level coordinate_frame_camera → world frame default
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera="camera_front_wide_120fov",  # use camera ego
                ),
                AddObjectPerturbation(
                    track_id="kpi_add_1",
                    object_type="Pedestrian",
                    geometry=CuboidGeometry(lwh=[0.5, 0.5, 1.75]),
                    track=[TrackPose(frame_index=0, position=[3.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    # no coordinate_frame_camera → world frame
                ),
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        # kpi_add_0 used camera ego → [10, 0, 0] + [100, 0, 0] = [110, 0, 0]
        obj0 = dl.all_dynamic_objects[0]["0"]
        np.testing.assert_array_almost_equal(obj0["object_to_world"][:3, 3], [110.0, 0.0, 0.0])
        # kpi_add_1 world frame → [3, 0, 0] unchanged
        obj1 = dl.all_dynamic_objects[0]["1"]
        np.testing.assert_array_almost_equal(obj1["object_to_world"][:3, 3], [3.0, 0.0, 0.0])

    def test_entry_camera_not_found_raises(self) -> None:
        """Entry-level coordinate_frame_camera with empty camera poses raises ValueError."""
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            camera_flu_poses={},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera="camera_front_wide_120fov",
                )
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_entry_none_coordinate_frame_camera_inherits_spec(self) -> None:
        """Entry with coordinate_frame_camera=None inherits the spec-level coordinate_frame_camera."""
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(50.0, 0.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",  # spec-level camera
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera=None,  # inherit from spec
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # [10, 0, 0] + ego [50, 0, 0] = [60, 0, 0]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [60.0, 0.0, 0.0])

    def test_static_entry_coordinate_frame_camera_applies_ego_pose(self) -> None:
        """Static entry with coordinate_frame_camera gets the camera ego pose applied to its vertices."""
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            static_objects={},
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": self._pure_translation(20.0, 30.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="LaneLine",
                    geometry=PolylineGeometry(vertices_world=[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]),
                    coordinate_frame_camera="camera_front_wide_120fov",
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        geom = dl.all_static_objects["0"]["geometry_per_frame"][0]
        # [0, 0, 0] + [20, 30, 0] = [20, 30, 0]
        np.testing.assert_array_almost_equal(geom.vertices_world[0], [20.0, 30.0, 0.0])
        # [5, 0, 0] + [20, 30, 0] = [25, 30, 0]
        np.testing.assert_array_almost_equal(geom.vertices_world[1], [25.0, 30.0, 0.0])


class TestCameraNameResolution(unittest.TestCase):
    """Tests for spec-level and per-entry coordinate_frame_camera fields."""

    def _translation(self, dx: float, dy: float) -> np.ndarray:
        t = np.eye(4, dtype=np.float64)
        t[0, 3] = dx
        t[1, 3] = dy
        return t

    def test_spec_coordinate_frame_camera_used_when_no_entry_override(self) -> None:
        """Spec-level coordinate_frame_camera is used when the entry has no override."""
        rear_flu = self._translation(50.0, 0.0)
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_rear": rear_flu},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_rear",  # spec-level override
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    # coordinate_frame_camera=None → inherits spec "camera_rear"
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # [10, 0, 0] + rear ego at [50, 0, 0] = [60, 0, 0]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [60.0, 0.0, 0.0])

    def test_entry_coordinate_frame_camera_overrides_spec(self) -> None:
        """Per-entry coordinate_frame_camera overrides the spec-level coordinate_frame_camera."""
        front_flu = self._translation(100.0, 0.0)
        rear_flu = self._translation(50.0, 0.0)
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": front_flu, "camera_rear": rear_flu},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",  # spec default
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[10.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera="camera_rear",  # entry-level override
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        # Entry uses camera_rear (ego at [50, 0, 0]), not camera_front (ego at [100, 0, 0])
        # [10, 0, 0] + [50, 0, 0] = [60, 0, 0]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [60.0, 0.0, 0.0])

    def test_two_entries_use_two_different_cameras(self) -> None:
        """Two entries with different coordinate_frame_camera values each use their own camera's ego pose."""
        front_flu = self._translation(100.0, 0.0)
        rear_flu = self._translation(50.0, 0.0)
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={"camera_front_wide_120fov": front_flu, "camera_rear": rear_flu},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            coordinate_frame_camera="camera_front_wide_120fov",  # spec default
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[5.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    # inherits spec camera: camera_front_wide_120fov → ego at [100, 0, 0]
                ),
                AddObjectPerturbation(
                    track_id="kpi_add_1",
                    object_type="Pedestrian",
                    geometry=CuboidGeometry(lwh=[0.5, 0.5, 1.75]),
                    track=[TrackPose(frame_index=0, position=[5.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera="camera_rear",  # override → ego at [50, 0, 0]
                ),
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj0 = dl.all_dynamic_objects[0]["0"]
        obj1 = dl.all_dynamic_objects[0]["1"]
        # kpi_add_0: [5, 0, 0] + front ego [100, 0, 0] = [105, 0, 0]
        np.testing.assert_array_almost_equal(obj0["object_to_world"][:3, 3], [105.0, 0.0, 0.0])
        # kpi_add_1: [5, 0, 0] + rear ego [50, 0, 0] = [55, 0, 0]
        np.testing.assert_array_almost_equal(obj1["object_to_world"][:3, 3], [55.0, 0.0, 0.0])

    def test_entry_camera_not_in_data_loader_raises(self) -> None:
        """Entry referencing a camera not present in the data loader should raise ValueError."""
        dl = _make_data_loader(
            dynamic_objects={0: _make_dynamic_frame(["1"])},
            camera_flu_poses={"camera_front_wide_120fov": self._translation(0.0, 0.0)},
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[0.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                    coordinate_frame_camera="camera_does_not_exist",
                )
            ],
        )
        with self.assertRaises(ValueError):
            RdsDataLoader.apply_perturbations(dl, spec)

    def test_no_coordinate_frame_camera_uses_world_frame(self) -> None:
        """No coordinate_frame_camera on spec or entry: no pose is fetched and positions are world-frame."""
        # No cameras in the loader — if any pose fetch were attempted it would raise.
        dl = _make_data_loader(
            object_count=0,
            camera_flu_poses={},  # no cameras available
        )
        spec = PerturbationSpec(
            clip_id="abc_1700000000000",
            # no coordinate_frame_camera at spec or entry level
            perturbations=[
                AddObjectPerturbation(
                    track_id="kpi_add_0",
                    object_type="Car",
                    geometry=CuboidGeometry(lwh=[4.0, 2.0, 1.5]),
                    track=[TrackPose(frame_index=0, position=[7.0, 0.0, 0.0], rotation_yaw_deg=0.0)],
                )
            ],
        )
        RdsDataLoader.apply_perturbations(dl, spec)
        obj = dl.all_dynamic_objects[0]["0"]
        np.testing.assert_array_almost_equal(obj["object_to_world"][:3, 3], [7.0, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
