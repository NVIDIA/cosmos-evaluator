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

"""Perturbation YAML schema and loader for world model modifications.

Loads and validates perturbation specification files that define world model modifications (object deletions and
injections). The resulting ``PerturbationSpec`` is passed to ``RdsDataLoader.apply_perturbations`` for cross-reference
validation and in-memory mutation.

See kpi/av/object_check/perturbation_schema_spec.md for the full schema specification.
"""

from dataclasses import dataclass, field
import logging
from pathlib import Path
import sys
from typing import Any

import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Recognized object types
# ---------------------------------------------------------------------------

_DYNAMIC_OBJECT_TYPES: frozenset[str] = frozenset(
    {
        "Car",
        "Automobile",
        "Truck",
        "Vehicle",
        "Bus",
        "Train",
        "Pedestrian",
        "Person",
        "Motorcycle",
        "Rider",
        "Cyclist",
        "Bicycle",
    }
)

_STATIC_OBJECT_TYPES: frozenset[str] = frozenset(
    {
        "LaneLine",
        "RoadBoundary",
        "WaitLine",
        "Crosswalk",
        "TrafficLight",
        "TrafficSign",
    }
)

# Expected geometry.type for each static object type
_STATIC_EXPECTED_GEOMETRY: dict[str, str] = {
    "LaneLine": "polyline",
    "RoadBoundary": "polyline",
    "WaitLine": "polyline",
    "Crosswalk": "surface",
    "TrafficLight": "cuboid",
    "TrafficSign": "cuboid",
}

ALL_RECOGNIZED_OBJECT_TYPES: frozenset[str] = _DYNAMIC_OBJECT_TYPES | _STATIC_OBJECT_TYPES


def is_dynamic_object_type(object_type: str) -> bool:
    """Return True if object_type is a dynamic (per-frame) RDS label."""
    return object_type in _DYNAMIC_OBJECT_TYPES


def is_static_object_type(object_type: str) -> bool:
    """Return True if object_type is a static (clip-level) RDS label."""
    return object_type in _STATIC_OBJECT_TYPES


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FrameRange:
    """Inclusive object-data frame index range for dynamic object deletions."""

    start: int = 0
    end: int = field(default_factory=lambda: sys.maxsize)


@dataclass
class TrackPose:
    """Per-frame pose entry for a dynamic added object."""

    frame_index: int
    position: list[float]  # [x, y, z] in world FLU coordinates (meters)
    rotation_yaw_deg: float  # CCW degrees from world X axis in XY plane


@dataclass
class CuboidGeometry:
    """Cuboid geometry.

    Used for dynamic objects (position and rotation come from the ``track`` list) and for static ``TrafficLight`` /
    ``TrafficSign`` objects (position and rotation_yaw_deg are defined here at clip level).
    """

    lwh: list[float]  # [length, width, height] in meters (all positive)
    position: list[float] | None = None  # Static cuboid only: object center [x, y, z]
    rotation_yaw_deg: float | None = None  # Static cuboid only: yaw in degrees


@dataclass
class PolylineGeometry:
    """Polyline ribbon geometry for LaneLine, RoadBoundary, and WaitLine."""

    vertices_world: list[list[float]]  # (N≥2) world FLU vertices [x, y, z]
    half_width_meters: float = 0.20
    min_cutoff_distance: float = 3.0
    max_cutoff_distance: float = 50.0


@dataclass
class SurfaceGeometry:
    """Planar polygon geometry for Crosswalk."""

    vertices_world: list[list[float]]  # (N≥3) world FLU vertices [x, y, z]
    min_cutoff_distance: float = 3.0
    max_cutoff_distance: float = 50.0


AnyGeometry = CuboidGeometry | PolylineGeometry | SurfaceGeometry


@dataclass
class DeleteObjectPerturbation:
    """Remove an existing tracked object from some or all frames.

    The object check will detect it as a hallucination in any frame it is absent from.
    """

    track_id: str
    frame_range: FrameRange | None = None  # Dynamic only; None means all frames


@dataclass
class AddObjectPerturbation:
    """Inject a new tracked object into the world model.

    The object check will detect it as missing (in WM but not in the video).
    """

    track_id: str
    object_type: str
    geometry: AnyGeometry
    track: list[TrackPose] | None = None  # Dynamic objects only
    attributes: dict[str, Any] | None = None  # Static objects only
    coordinate_frame_camera: str | None = None  # If None, inherits the spec-level coordinate_frame_camera


AnyPerturbation = DeleteObjectPerturbation | AddObjectPerturbation


@dataclass
class PerturbationSpec:
    """Top-level perturbation specification for a single clip.

    ``coordinate_frame_camera`` specifies which camera's initial pose defines the coordinate frame for ``add_object``
    position coordinates.  When set, positions are interpreted relative to that camera's ego pose at the start of the
    clip (frame 0).  When ``None`` (default), positions are in absolute world FLU coordinates.

    ``coordinate_frame_camera`` can be set at two levels:

    - **Spec-level** — applies to all ``add_object`` entries that do not specify their own ``coordinate_frame_camera``.
    - **Entry-level** — overrides the spec-level value for that entry only.

    A ``None`` spec-level and ``None`` entry-level means world-frame coordinates (no camera pose transformation
    applied).
    """

    clip_id: str
    coordinate_frame_camera: str | None = None
    perturbations: list[AnyPerturbation] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------


def _parse_frame_range(raw: Any) -> FrameRange | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError(f"frame_range must be a mapping, got {type(raw).__name__}")
    start = raw.get("start", 0)
    end = raw.get("end", sys.maxsize)
    if not isinstance(start, int):
        raise TypeError(f"frame_range.start must be an int, got {type(start).__name__}: {start!r}")
    if not isinstance(end, int):
        raise TypeError(f"frame_range.end must be an int, got {type(end).__name__}: {end!r}")
    if start > end:
        raise ValueError(f"frame_range.start ({start}) must be <= frame_range.end ({end})")
    return FrameRange(start=start, end=end)


def _parse_cuboid_geometry(raw: dict, entry_index: int) -> CuboidGeometry:
    lwh_raw = raw.get("lwh")
    if lwh_raw is None:
        raise ValueError(f"perturbations[{entry_index}]: geometry.lwh is required for cuboid geometry")
    try:
        lwh = [float(v) for v in lwh_raw]
    except (TypeError, ValueError) as e:
        raise ValueError(f"perturbations[{entry_index}]: geometry.lwh values must be numeric: {e}") from e
    if len(lwh) != 3:
        raise ValueError(
            f"perturbations[{entry_index}]: geometry.lwh must have exactly 3 values [l, w, h], got {len(lwh)}"
        )
    if any(v <= 0 for v in lwh):
        raise ValueError(f"perturbations[{entry_index}]: all geometry.lwh values must be positive, got {lwh}")
    position_raw = raw.get("position")
    rot_raw = raw.get("rotation_yaw_deg")
    position: list[float] | None = None
    if position_raw is not None:
        try:
            position = [float(c) for c in position_raw]
        except (TypeError, ValueError) as e:
            raise ValueError(f"perturbations[{entry_index}]: geometry.position values must be numeric: {e}") from e
        if len(position) != 3:
            raise ValueError(
                f"perturbations[{entry_index}]: geometry.position must have 3 values [x, y, z], got {len(position)}"
            )
    rotation_yaw_deg = float(rot_raw) if rot_raw is not None else None
    return CuboidGeometry(lwh=lwh, position=position, rotation_yaw_deg=rotation_yaw_deg)


def _parse_polyline_geometry(raw: dict, entry_index: int) -> PolylineGeometry:
    vertices_raw = raw.get("vertices_world")
    if vertices_raw is None:
        raise ValueError(f"perturbations[{entry_index}]: geometry.vertices_world is required for polyline geometry")
    try:
        vertices = [[float(c) for c in v] for v in vertices_raw]
    except (TypeError, ValueError) as e:
        raise ValueError(f"perturbations[{entry_index}]: geometry.vertices_world values must be numeric: {e}") from e
    if len(vertices) < 2:
        raise ValueError(
            f"perturbations[{entry_index}]: polyline geometry requires at least 2 vertices, got {len(vertices)}"
        )
    return PolylineGeometry(
        vertices_world=vertices,
        half_width_meters=float(raw.get("half_width_meters", 0.20)),
        min_cutoff_distance=float(raw.get("min_cutoff_distance", 3.0)),
        max_cutoff_distance=float(raw.get("max_cutoff_distance", 50.0)),
    )


def _parse_surface_geometry(raw: dict, entry_index: int) -> SurfaceGeometry:
    vertices_raw = raw.get("vertices_world")
    if vertices_raw is None:
        raise ValueError(f"perturbations[{entry_index}]: geometry.vertices_world is required for surface geometry")
    try:
        vertices = [[float(c) for c in v] for v in vertices_raw]
    except (TypeError, ValueError) as e:
        raise ValueError(f"perturbations[{entry_index}]: geometry.vertices_world values must be numeric: {e}") from e
    if len(vertices) < 3:
        raise ValueError(
            f"perturbations[{entry_index}]: surface geometry requires at least 3 vertices, got {len(vertices)}"
        )
    return SurfaceGeometry(
        vertices_world=vertices,
        min_cutoff_distance=float(raw.get("min_cutoff_distance", 3.0)),
        max_cutoff_distance=float(raw.get("max_cutoff_distance", 50.0)),
    )


def _parse_geometry(raw: Any, object_type: str, entry_index: int) -> AnyGeometry:
    if not isinstance(raw, dict):
        raise TypeError(f"perturbations[{entry_index}]: geometry must be a mapping, got {type(raw).__name__}")
    geom_type = raw.get("type")
    if geom_type is None:
        raise ValueError(f"perturbations[{entry_index}]: geometry.type is required")

    if is_static_object_type(object_type):
        expected = _STATIC_EXPECTED_GEOMETRY[object_type]
        if geom_type != expected:
            raise ValueError(
                f"perturbations[{entry_index}]: object_type '{object_type}' requires "
                f"geometry.type '{expected}', got '{geom_type}'"
            )

    if geom_type == "cuboid":
        return _parse_cuboid_geometry(raw, entry_index)
    elif geom_type == "polyline":
        return _parse_polyline_geometry(raw, entry_index)
    elif geom_type == "surface":
        return _parse_surface_geometry(raw, entry_index)
    else:
        raise ValueError(
            f"perturbations[{entry_index}]: unknown geometry.type '{geom_type}'. "
            f"Must be one of: cuboid, polyline, surface"
        )


def _parse_track(raw: Any, entry_index: int) -> list[TrackPose]:
    if not isinstance(raw, list):
        raise TypeError(f"perturbations[{entry_index}]: track must be a list, got {type(raw).__name__}")
    if not raw:
        raise ValueError(f"perturbations[{entry_index}]: track must have at least one entry")
    poses: list[TrackPose] = []
    seen_frame_indices: set[int] = set()
    for i, entry in enumerate(raw):
        if not isinstance(entry, dict):
            raise TypeError(f"perturbations[{entry_index}].track[{i}] must be a mapping, got {type(entry).__name__}")
        frame_index = entry.get("frame_index")
        position_raw = entry.get("position")
        rotation_yaw_deg_raw = entry.get("rotation_yaw_deg")
        if frame_index is None:
            raise ValueError(f"perturbations[{entry_index}].track[{i}].frame_index is required")
        if position_raw is None:
            raise ValueError(f"perturbations[{entry_index}].track[{i}].position is required")
        if rotation_yaw_deg_raw is None:
            raise ValueError(f"perturbations[{entry_index}].track[{i}].rotation_yaw_deg is required")
        if not isinstance(frame_index, int):
            raise TypeError(
                f"perturbations[{entry_index}].track[{i}].frame_index must be an int, "
                f"got {type(frame_index).__name__}: {frame_index!r}"
            )
        if frame_index in seen_frame_indices:
            raise ValueError(f"perturbations[{entry_index}]: duplicate frame_index {frame_index} in track")
        seen_frame_indices.add(frame_index)
        try:
            position = [float(c) for c in position_raw]
        except (TypeError, ValueError) as e:
            raise ValueError(f"perturbations[{entry_index}].track[{i}].position values must be numeric: {e}") from e
        if len(position) != 3:
            raise ValueError(
                f"perturbations[{entry_index}].track[{i}].position must have 3 values [x, y, z], got {len(position)}"
            )
        poses.append(
            TrackPose(
                frame_index=frame_index,
                position=position,
                rotation_yaw_deg=float(rotation_yaw_deg_raw),
            )
        )
    return poses


def _parse_attributes(raw: Any, vertices_world: list[list[float]], entry_index: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise TypeError(f"perturbations[{entry_index}]: attributes must be a mapping, got {type(raw).__name__}")
    n_vertices = len(vertices_world)
    for key, values in raw.items():
        if not isinstance(values, list):
            raise TypeError(
                f"perturbations[{entry_index}]: attributes.{key} must be a list, got {type(values).__name__}"
            )
        if len(values) != n_vertices:
            raise ValueError(
                f"perturbations[{entry_index}]: attributes.{key} has {len(values)} values "
                f"but vertices_world has {n_vertices} vertices — lengths must match"
            )
    return dict(raw)


def _parse_add_object(raw: dict, entry_index: int) -> AddObjectPerturbation:
    track_id = raw.get("track_id")
    object_type = raw.get("object_type")
    geometry_raw = raw.get("geometry")

    if track_id is None:
        raise ValueError(f"perturbations[{entry_index}].track_id is required")
    if object_type is None:
        raise ValueError(f"perturbations[{entry_index}].object_type is required")
    if geometry_raw is None:
        raise ValueError(f"perturbations[{entry_index}].geometry is required")

    coordinate_frame_camera: str | None = None
    coordinate_frame_camera_raw = raw.get("coordinate_frame_camera")
    if coordinate_frame_camera_raw is not None:
        coordinate_frame_camera = str(coordinate_frame_camera_raw)

    object_type = str(object_type)
    if object_type not in ALL_RECOGNIZED_OBJECT_TYPES:
        raise ValueError(
            f"perturbations[{entry_index}].object_type '{object_type}' is not recognized. "
            f"Must be one of: {sorted(ALL_RECOGNIZED_OBJECT_TYPES)}"
        )

    geometry = _parse_geometry(geometry_raw, object_type, entry_index)

    if is_dynamic_object_type(object_type):
        if not isinstance(geometry, CuboidGeometry):
            raise ValueError(
                f"perturbations[{entry_index}]: dynamic object_type '{object_type}' requires geometry.type 'cuboid'"
            )
        track_raw = raw.get("track")
        if track_raw is None:
            raise ValueError(
                f"perturbations[{entry_index}]: dynamic object_type '{object_type}' requires a 'track' list"
            )
        if "attributes" in raw:
            raise ValueError(f"perturbations[{entry_index}]: 'attributes' field is not valid for dynamic objects")
        track = _parse_track(track_raw, entry_index)
        return AddObjectPerturbation(
            track_id=str(track_id),
            object_type=object_type,
            geometry=geometry,
            track=track,
            attributes=None,
            coordinate_frame_camera=coordinate_frame_camera,
        )
    else:
        # Static object
        if "track" in raw:
            raise ValueError(
                f"perturbations[{entry_index}]: static object_type '{object_type}' must not have a 'track' field"
            )
        if isinstance(geometry, CuboidGeometry):
            if geometry.position is None:
                raise ValueError(f"perturbations[{entry_index}]: static cuboid geometry requires 'position'")
            if geometry.rotation_yaw_deg is None:
                raise ValueError(f"perturbations[{entry_index}]: static cuboid geometry requires 'rotation_yaw_deg'")
        attributes: dict[str, Any] | None = None
        attributes_raw = raw.get("attributes")
        if attributes_raw is not None:
            if isinstance(geometry, (PolylineGeometry, SurfaceGeometry)):
                attributes = _parse_attributes(attributes_raw, geometry.vertices_world, entry_index)
            else:
                attributes = _parse_attributes(attributes_raw, [], entry_index)
        return AddObjectPerturbation(
            track_id=str(track_id),
            object_type=object_type,
            geometry=geometry,
            track=None,
            attributes=attributes,
            coordinate_frame_camera=coordinate_frame_camera,
        )


def _parse_perturbation_entry(raw: Any, index: int) -> AnyPerturbation:
    if not isinstance(raw, dict):
        raise TypeError(f"perturbations[{index}] must be a mapping, got {type(raw).__name__}")
    entry_type = raw.get("type")
    if entry_type is None:
        raise ValueError(f"perturbations[{index}].type is required")

    if entry_type == "delete_object":
        track_id = raw.get("track_id")
        if track_id is None:
            raise ValueError(f"perturbations[{index}].track_id is required")
        return DeleteObjectPerturbation(
            track_id=str(track_id),
            frame_range=_parse_frame_range(raw.get("frame_range")),
        )
    elif entry_type == "add_object":
        return _parse_add_object(raw, index)
    else:
        raise ValueError(
            f"perturbations[{index}].type '{entry_type}' is not recognized. Must be 'delete_object' or 'add_object'"
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_perturbation_spec(raw: Any) -> PerturbationSpec:
    """Parse and validate a perturbation spec from an in-memory mapping.

    Performs the same schema validation as :func:`load_perturbation_file` (required fields, types, geometry
    constraints, frame range ordering, duplicate add_object track ids, etc.) but takes the already-deserialized
    body so callers that source the spec from a database row, REST response, or other in-memory representation
    can skip the YAML round-trip.

    Does not validate cross-references against loaded RDS data — pass the returned ``PerturbationSpec`` to
    ``RdsDataLoader.apply_perturbations`` for that.

    Args:
        raw: The deserialized perturbation body. Must be a mapping.

    Returns:
        A validated ``PerturbationSpec`` instance.

    Raises:
        ValueError: If ``raw`` is not a mapping, is missing required fields, or has any value that fails schema
            validation.
    """
    if not isinstance(raw, dict):
        raise TypeError(f"Perturbation spec must be a mapping, got {type(raw).__name__}")

    clip_id = raw.get("clip_id")
    if clip_id is None:
        raise ValueError("clip_id is required")

    coordinate_frame_camera_raw = raw.get("coordinate_frame_camera")
    coordinate_frame_camera: str | None = (
        str(coordinate_frame_camera_raw) if coordinate_frame_camera_raw is not None else None
    )

    perturbations_raw = raw.get("perturbations")
    if perturbations_raw is None:
        raise ValueError("perturbations list is required")
    if not isinstance(perturbations_raw, list):
        raise TypeError(f"perturbations must be a list, got {type(perturbations_raw).__name__}")

    perturbations: list[AnyPerturbation] = [
        _parse_perturbation_entry(entry, i) for i, entry in enumerate(perturbations_raw)
    ]

    # Check for duplicate add_object track_ids within this spec.
    seen_add_ids: set[str] = set()
    for p in perturbations:
        if isinstance(p, AddObjectPerturbation):
            if p.track_id in seen_add_ids:
                raise ValueError(f"Duplicate track_id '{p.track_id}' in add_object entries")
            seen_add_ids.add(p.track_id)

    return PerturbationSpec(
        clip_id=str(clip_id),
        coordinate_frame_camera=coordinate_frame_camera,
        perturbations=perturbations,
    )


def load_perturbation_file(path: str | Path) -> PerturbationSpec:
    """Load and validate a perturbation YAML file.

    Thin wrapper around :func:`parse_perturbation_spec` that reads the file from disk first. See that function for the
    validation rules.

    Args:
        path: Path to a ``<clip_id>.perturbations.yaml`` file (or ``<clip_id>.perturbations.<variant>.yaml``).

    Returns:
        A validated ``PerturbationSpec`` instance.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file fails schema validation.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Perturbation file not found: {path}")

    logger.debug("Loading perturbation file: %s", path)
    with path.open("r") as f:
        raw = yaml.safe_load(f)

    spec = parse_perturbation_spec(raw)
    logger.debug(
        "Loaded %d perturbation(s) for clip '%s' from '%s' (coordinate_frame_camera=%s)",
        len(spec.perturbations),
        spec.clip_id,
        path.name,
        spec.coordinate_frame_camera,
    )
    return spec
