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

"""
Static-object tracker.

Assigns clip-stable track IDs to per-frame static-object detections, using a
canonical set of objects (one per physical static object known to the dataset
producer) as the seed for stable enumeration. Per-frame detections that don't
match any canonical produce new synthesized tracks so the clip's full
geometry is still represented even when the canonical undercovers it.

The tracker operates entirely in world coordinates -- per-frame and canonical
geometries are both stored that way already -- so no pose handling is needed.
Matching uses each geometry's ``world_distance`` method, gated by its
``MATCH_GATE_METERS`` class constant.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

# Finite placeholder substituted for +inf when feeding the cost matrix to
# linear_sum_assignment, which doesn't accept infs. Any value larger than the
# largest plausible gate works -- post-hoc filtering on the original cost
# matrix removes spurious assignments created by this padding.
_INFEASIBLE_COST = 1e9


def assign_static_track_ids(
    canonical_objects: list[dict[str, Any]],
    per_frame_objects: dict[int, list[dict[str, Any]]],
    id_allocator: Callable[[], str],
) -> dict[int, dict[str, dict[str, Any]]]:
    """
    Assign clip-stable track IDs to per-frame static-object detections.

    Each input ``object_dict`` (canonical or per-frame) must contain at least:
        - ``object_type``: str -- used to partition matching by type.
        - ``geometry``: an :class:`RDSGeometry` instance whose
          ``world_distance(other)`` and ``MATCH_GATE_METERS`` drive matching.

    Algorithm:
        1. Allocate IDs for every canonical object first, in canonical-list
           order, before any per-frame matching begins. The first
           ``len(canonical_objects)`` IDs returned by ``id_allocator`` belong
           to canonical tracks. This invariant lets perturbation YAMLs (which
           reference numerical static IDs) survive a re-load as long as the
           canonical doesn't change.
        2. Iterate frames in ascending order. For each frame, partition both
           detections and active tracks by ``object_type`` and run a Hungarian
           assignment per type using ``world_distance`` as the cost, gated by
           the detection's ``MATCH_GATE_METERS``.
        3. Detections that don't match any active track create new tracks via
           ``id_allocator``; these tracks join the active set immediately so
           subsequent frames can match against them.
        4. A track's "active geometry" is the most recent matched detection's
           geometry (or the canonical's geometry for canonical tracks that
           haven't yet been matched). World coordinates make this stable
           without a staleness heuristic: a track left behind in the world
           naturally falls outside the gate for later frames.

    Args:
        canonical_objects: Authoritative static-object set defining stable IDs.
            May be empty.
        per_frame_objects: Frame index -> list of per-frame detection dicts.
            Frames may have empty detection lists.
        id_allocator: Zero-arg callable returning a fresh string ID. Called
            ``len(canonical_objects)`` times up front, then once per
            unmatched per-frame detection.

    Returns:
        Frame index -> {track_id -> object_dict}. Each frame_idx in
        ``per_frame_objects`` appears in the result (possibly empty);
        canonical tracks that were never matched in any frame do not appear
        anywhere in the output (their IDs were still allocated).

    The function is deterministic for fixed inputs (and a deterministic
    allocator). Cross-type matches are forbidden by partitioning, and
    additionally by ``world_distance`` returning ``+inf`` for incompatible
    geometry types.
    """
    # Step 1: Allocate canonical IDs first, in canonical-list order.
    active: dict[str, dict[str, Any]] = {}  # track_id -> {"object_type", "geometry"}
    for obj in canonical_objects:
        track_id = id_allocator()
        active[track_id] = {"object_type": obj["object_type"], "geometry": obj["geometry"]}

    # Track ID order matters for deterministic Hungarian column assignment.
    active_track_ids: list[str] = list(active.keys())

    result: dict[int, dict[str, dict[str, Any]]] = {}

    # Step 2: Iterate frames in ascending order.
    for frame_idx in sorted(per_frame_objects.keys()):
        detections = per_frame_objects[frame_idx]
        frame_static: dict[str, dict[str, Any]] = {}
        used_dets: set[int] = set()

        # Partition detections and tracks by object_type so cross-type
        # candidates never enter the same cost matrix.
        det_types = {d["object_type"] for d in detections}
        for obj_type in sorted(det_types):
            type_dets = [(i, d) for i, d in enumerate(detections) if d["object_type"] == obj_type]
            type_tracks = [tid for tid in active_track_ids if active[tid]["object_type"] == obj_type]
            if not type_tracks:
                continue  # all type_dets fall through to the new-track loop below

            cost = _build_cost_matrix(type_dets, type_tracks, active)
            cost_for_hungarian = np.where(np.isinf(cost), _INFEASIBLE_COST, cost)
            row_ind, col_ind = linear_sum_assignment(cost_for_hungarian)
            for r, c in zip(row_ind, col_ind):
                if not np.isfinite(cost[r, c]):
                    continue  # original cost was +inf (above gate); not a real match
                det_idx, detection = type_dets[r]
                track_id = type_tracks[c]
                used_dets.add(det_idx)
                frame_static[track_id] = detection
                active[track_id]["geometry"] = detection["geometry"]

        # Step 3: Unmatched detections create new tracks.
        for i, detection in enumerate(detections):
            if i in used_dets:
                continue
            new_tid = id_allocator()
            active[new_tid] = {"object_type": detection["object_type"], "geometry": detection["geometry"]}
            active_track_ids.append(new_tid)
            frame_static[new_tid] = detection

        result[frame_idx] = frame_static

    return result


def _build_cost_matrix(
    type_dets: list[tuple[int, dict[str, Any]]],
    type_tracks: list[str],
    active: dict[str, dict[str, Any]],
) -> np.ndarray:
    """
    Build the (n_dets, n_tracks) cost matrix for one (frame, object_type)
    cell. Pairs above the detection's gate are marked as ``+inf`` so the
    caller can filter spurious assignments produced by Hungarian padding.
    """
    n_dets = len(type_dets)
    n_tracks = len(type_tracks)
    cost = np.full((n_dets, n_tracks), np.inf, dtype=np.float64)
    for i, (_, det) in enumerate(type_dets):
        det_geom = det["geometry"]
        gate = det_geom.MATCH_GATE_METERS
        for j, tid in enumerate(type_tracks):
            d = det_geom.world_distance(active[tid]["geometry"])
            if d <= gate:
                cost[i, j] = d
    return cost
