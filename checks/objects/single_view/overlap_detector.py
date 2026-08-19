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
Overlap detection for objects.

This module owns the per-class processing pipeline that determines how well tracked 3D objects correspond to
segmentation results in each frame.

Responsibilities
----------------
1) Importance filtering: decide if an object should be evaluated (distance, lanes, etc.).
2) Occlusion detection: skip objects whose projected cuboid is dominated by a generated static-background
   class (building/wall/vegetation/fence/pole) that Cosmos rendered freely from the prompt with no
   ground-truth position of its own -- indistinguishable from real occlusion, so left NaN rather than
   scored 0.0. (Occlusion by dynamic/tracked objects is not modeled.)
3) Scoring: compute a per-object correspondence score via one of two methods:
   - "ratio"  : overlap_pixels / projected_cuboid_pixels (identical to legacy implementation).
   - "cluster": find all segmentation connected components intersecting the projected cuboid
                and compute inside / total_cluster_area. This reduces over-scoring caused by
                large components that spill far outside the cuboid.

Notes
-----
- The class-to-SegFormer label mapping and object-type mapping are centralized in SegHelper.
- For the cluster method, connected components are computed once per class per frame and reused for all objects to
  avoid redundant work.
"""

from contextlib import suppress
import logging
from typing import Any, ClassVar

import cv2
import numpy as np

from checks.objects.single_view.importance_filter import ImportanceFilter
from checks.utils.rds_data_loader import RdsDataLoader
from checks.utils.scene_rasterizer import SceneRasterizer


class OverlapDetector:
    # Minimum in-frame projected-bbox fraction required to score a dynamic object in a frame. Objects below the
    # threshold are treated as outside-FOV (score left NaN) to avoid false "missing" verdicts from frame-edge
    # slivers that segmentation cannot match. Pedestrians/motorcycles must be fully in-frame (any frame-edge
    # clamping skips); vehicles need >= 50%. Hardcoded by design (no config knob) until a tuning need is evident.
    # Classes absent from this map are never gated.
    _DYNAMIC_MIN_IN_FRAME_FRACTION: ClassVar[dict[str, float]] = {
        "pedestrian": 1.0,
        "motorcycle": 1.0,
        "vehicle": 0.5,
    }

    # Fraction of a projected cuboid's pixels that must fall on static-background classes (building, wall,
    # vegetation, fence, pole; see SegHelper.get_background_occluder_mask) for the cuboid to be treated as
    # occluded rather than scored. Cosmos renders background freely from the prompt with no ground-truth
    # position to depth-test against, so a generated building/tree/fence covering most of the cuboid region
    # is indistinguishable from a real occluder; scoring it as a 0.0 "object missing" is a false negative.
    # Hardcoded by design (no config knob) until a tuning need is evident, matching
    # _DYNAMIC_MIN_IN_FRAME_FRACTION above. Only fires when seg_model exposes background-occluder masks
    # (the SegFormer-based dynamic path); inert for the CWIP-based static path.
    _BACKGROUND_OCCLUDER_DOMINANCE_THRESHOLD: ClassVar[float] = 0.5

    def __init__(
        self,
        oc_config: dict[str, Any],
        seg_model: Any,
        logger: logging.Logger,
        debug_enabled: bool = False,
    ) -> None:
        """Initialize the overlap detector and supporting components.

        Args:
            oc_config: Objects configuration subtree (includes overlap_check, filters, etc.)
            seg_model: SegHelper or CWIPInference instance for mask extraction
            logger: Logger for diagnostics
            debug_enabled: If True, collect extra per-frame debug metadata
        """
        self.seg_model = seg_model
        self.logger = logger
        self.debug_enabled = debug_enabled
        # Store objects config
        self.oc_config = oc_config or {}
        # Build filters from objects config
        self.importance_filter = ImportanceFilter(self.oc_config.get("importance_filter", {}), logger)

    def process_class(
        self,
        class_name: str,
        resized_masks: Any,
        frame_objects: dict[str, Any],
        camera_pose: np.ndarray,
        camera_model: Any,
        image_width: int,
        image_height: int,
        track_output_agg: dict[int, dict[str, Any]],
        frame_idx: int,
        scene_rasterizer: SceneRasterizer | None = None,
        ego_pose: np.ndarray | None = None,
        is_static: bool = False,
    ) -> tuple[dict[str, float], dict[str, dict[str, Any]], dict[str, Any] | None]:
        """Process a single class for one frame: filter, score, and (optionally) debug.

        Workflow:
            1) Read scoring method for class from config (ratio|cluster)
            2) Extract class mask from segmentation
            3) If cluster method, compute connected components once on class mask
            4) Iterate class objects → importance filter → occlusion filter → score
            5) Aggregate scores, filtered reasons, and optional debug bboxes

        Args:
            class_name: High-level class (vehicle, pedestrian, ...)
            resized_masks: Segmentation masks (resized to target)
            frame_objects: Mapping of track_id → object dict for current frame
            camera_pose: 4x4 camera-to-world pose
            camera_model: Camera model used for projection
            image_width: Target image width
            image_height: Target image height
            track_output_agg: Accumulator for per-track output labels/stats
            frame_idx: Current frame index (object timeline)
            scene_rasterizer: Optional pre-computed SceneRasterizer with visibility masks.
                              If provided, uses cached masks for efficient O(1) lookup.
                              If None, computes masks directly.
            is_static: True when the caller is the static processor. Static tracks
                       skip importance attribute computation and recording — the
                       importance filter only emits a constant placeholder for
                       them, and downstream consumers don't read it (see
                       ``ag_static_objects.py``).

        Returns:
            scores: track_id → score
            filtered_objects: track_id → {reason, type}
            debug_info: Optional visualization info if debug_enabled
        """
        scores: dict[str, float] = {}
        filtered_objects: dict[str, dict[str, Any]] = {}
        debug_info: dict[str, Any] | None = {"frame_boxes": [], "object_categories": {}} if self.debug_enabled else None
        importance_filtered_count = 0
        occlusion_filtered_count = 0
        importance_filter_reasons: dict[str, int] = {}

        # Determine method and per-class projection threshold from config. ``min_projection_area`` (pixels²) gates
        # per-frame scoring: tracks whose post-occlusion visibility area is below the threshold in a given frame
        # are not scored that frame. Configured for static types only; absence (or 0) disables the gate.
        method = "ratio"
        min_projection_area = 0
        try:
            class_cfg = None
            try:
                overlap_cfg = self.oc_config.get("overlap_check", {}) or {}
                class_cfg = overlap_cfg.get(class_name, {})
            except Exception as exc:  # noqa: BLE001 - missing/invalid config falls back to defaults
                self.logger.debug("Could not read overlap_check config for %s: %s", class_name, exc)
                class_cfg = {}
            if isinstance(class_cfg, dict):
                method = str(class_cfg.get("method", method)).lower()
                with suppress(Exception):
                    min_projection_area = int(class_cfg.get("min_projection_area", 0) or 0)
        except Exception as exc:  # noqa: BLE001 - scoring-method resolution falls back to ratio
            self.logger.debug("Could not determine scoring method for %s, defaulting to ratio: %s", class_name, exc)
            method = "ratio"
            min_projection_area = 0

        # Extract binary segmentation mask for the high-level class from SegHelper.
        class_mask = self.seg_model.get_class_mask(resized_masks, class_name)

        # Background-occluder mask (building/wall/vegetation/fence/pole), used below to distinguish a cuboid
        # hidden behind a generated static object from a genuinely missing/failed-to-render object. Not every
        # seg_model exposes this (the CWIP-based static path does not) -- absent it, the gate is inert.
        get_occluder_mask = getattr(self.seg_model, "get_background_occluder_mask", None)
        occluder_mask = get_occluder_mask(resized_masks) if callable(get_occluder_mask) else None

        # If scoring method is cluster, precompute connected components once on the full class mask to obtain
        # per-pixel labels and per-component stats (bbox, area, centroid). This is reused for every object of this
        # class in the current frame.
        labels = None
        stats = None
        if method == "cluster" and class_mask is not None:
            try:
                _, labels, stats, _ = cv2.connectedComponentsWithStats(class_mask.astype(np.uint8), connectivity=8)
            except Exception as exc:  # noqa: BLE001 - connected-components failure disables cluster method
                self.logger.debug("Connected components failed for %s, disabling cluster method: %s", class_name, exc)
                labels, stats = None, None

        # Objects for this class
        class_objects = RdsDataLoader.get_objects_by_class(frame_objects, class_name)
        total_objects = len(class_objects)
        if total_objects == 0:
            return scores, filtered_objects, debug_info

        for track_id, tracked_object in class_objects.items():
            scores[track_id] = np.nan

            # Per-frame projection-area gate (static types only; threshold==0 disables). Skip scoring frames where
            # the visible projection is too small to score reliably — those frames stay NaN and are excluded from
            # per-track means. The processor builds the per-frame projection_area_matrix directly from the
            # rasterizer (using its own local frame index), so no per-frame projection metadata is recorded here.
            # Class-agnostic (kept out of the ``not is_static`` block — static thresholds still depend on it) and
            # left before the importance block so its existing semantics are unchanged.
            if min_projection_area > 0:
                track_id_str = str(track_id)
                visible_area = 0
                if scene_rasterizer is not None and scene_rasterizer.has_object(track_id_str):
                    visible_area = int(scene_rasterizer.get_projection_metadata(track_id_str).get("visible_area_px", 0))
                if visible_area < min_projection_area:
                    continue

            # Compute importance attributes (ego-frame based). Static tracks skip
            # this block entirely: the filter would just return a constant
            # placeholder ({"lane": "n/a", "distance_m": 0.0, "is_important": True}),
            # and the resulting per-track ``importance`` dict is misleading
            # (e.g. ``min_distance_m: 0.0`` reads as "at 0 m" but means "never
            # computed") and is not consumed by the static decision-tree logic.
            # Runs before the in-frame gate below so a gated dynamic track still
            # records its importance attributes and stays present in results.
            if not is_static:
                importance_pose = ego_pose if ego_pose is not None else camera_pose
                importance_attrs = self.importance_filter.get_importance_attributes(
                    tracked_object, importance_pose, track_id
                )

                # Record importance attributes for per-track aggregation (use int key
                # to match _aggregate_output which also uses int(track_id))
                t_id = int(track_id)
                if t_id not in track_output_agg:
                    track_output_agg[t_id] = {"object_types": set(), "output_counts": {}}
                track_output_agg[t_id].setdefault("importance_attrs", []).append(importance_attrs)

                if not importance_attrs["is_important"]:
                    # Still record as filtered for logging, but do NOT skip scoring
                    importance_filtered_count += 1
                    filter_reason = (
                        f"distance_threshold_m ({self.importance_filter.config.get('distance_threshold_m')}m)"
                        if importance_attrs["distance_m"]
                        > self.importance_filter.config.get("distance_threshold_m", float("inf"))
                        else "skip_oncoming_obstacles (enabled)"
                        if importance_attrs["is_oncoming"]
                        else f"relevant_lanes ({self.importance_filter.config.get('relevant_lanes', [])})"
                    )
                    with suppress(Exception):
                        importance_filter_reasons[str(filter_reason)] = (
                            int(importance_filter_reasons.get(str(filter_reason), 0)) + 1
                        )

            # Per-frame in-frame gate for dynamic objects (frame-edge truncation).
            # A GT object whose projected bbox is mostly outside the frame has too
            # little in-frame signal to match segmentation reliably; scoring its
            # sliver as ~0 would create false "missing" verdicts downstream. Skip such
            # frames (leave score NaN, exactly like outside-FOV) using a hardcoded
            # per-class threshold (pedestrian/motorcycle fully in-frame, vehicle >= 50%).
            # Strict ``<`` so vehicles score at exactly 0.5 and ped/moto at exactly 1.0.
            if not is_static:
                min_in_frame_fraction = self._DYNAMIC_MIN_IN_FRAME_FRACTION.get(class_name)
                geometry = tracked_object.get("geometry")
                if (
                    min_in_frame_fraction is not None
                    and geometry is not None
                    and geometry.in_frame_fraction(camera_pose, camera_model, image_width, image_height)
                    < min_in_frame_fraction
                ):
                    # Mandatory aggregate (not just importance): populates object_types / object_type_index and the
                    # edge_truncated count, so a track gated in every frame still carries the correct object_type
                    # and output counts.
                    self._aggregate_output(track_output_agg, track_id, tracked_object, "edge_truncated")
                    continue

            # Background-occlusion gate: if a static background class that Cosmos generated with no
            # ground-truth position (building/wall/vegetation/fence/pole) covers most of the cuboid's
            # projected region, the object is not scoreable as "missing" -- it's indistinguishable from
            # occlusion by a real object. Leave the score NaN (matching the existing occluded-object
            # outcome) rather than 0.0. Best-effort: any failure here falls through to normal scoring.
            if occluder_mask is not None:
                try:
                    projected_mask = self._resolve_projected_mask(
                        track_id, tracked_object, camera_pose, camera_model, image_width, image_height, scene_rasterizer
                    )
                    if projected_mask is not None and projected_mask.sum() > 0:
                        proj_bool = projected_mask.astype(bool)
                        denom = int(np.count_nonzero(proj_bool))
                        occluder_overlap = int(np.count_nonzero(occluder_mask.astype(bool) & proj_bool))
                        if denom > 0 and (occluder_overlap / denom) >= self._BACKGROUND_OCCLUDER_DOMINANCE_THRESHOLD:
                            occlusion_filtered_count += 1
                            self._aggregate_output(track_output_agg, track_id, tracked_object, "background_occluded")
                            continue
                except Exception as exc:  # noqa: BLE001 - best-effort gate; on failure, fall through to scoring
                    self.logger.debug("Background-occluder gate failed for track %s: %s", track_id, exc)

            # Score
            # Score each object using the selected method. For cluster, pass the precomputed CC.
            score = self._score_object(
                track_id,
                tracked_object,
                class_mask,
                camera_pose,
                camera_model,
                image_width,
                image_height,
                method,
                labels,
                stats,
                scene_rasterizer,
            )
            if score is not None:
                scores[track_id] = score
                self._aggregate_output(track_output_agg, track_id, tracked_object, "scored")
            else:
                # Object not scoreable (no projection, occluded, etc.) — still record in tracks
                self._aggregate_output(track_output_agg, track_id, tracked_object, "occluded")

                # Debug bbox
                if self.debug_enabled and debug_info is not None:
                    try:
                        projected_mask = self._resolve_projected_mask(
                            track_id, tracked_object, camera_pose, camera_model, image_width, image_height,
                            scene_rasterizer,
                        )
                        ys, xs = np.where(projected_mask)
                        if xs.size > 0 and ys.size > 0:
                            x_min = int(xs.min())
                            y_min = int(ys.min())
                            x_max = int(xs.max()) + 1
                            y_max = int(ys.max()) + 1
                            x0 = max(0, min(x_min, image_width))
                            y0 = max(0, min(y_min, image_height))
                            x1 = max(0, min(x_max, image_width))
                            y1 = max(0, min(y_max, image_height))
                            w = x1 - x0
                            h = y1 - y0
                            if w > 0 and h > 0:
                                debug_info["object_categories"].setdefault(int(track_id), str(class_name))
                                debug_info["frame_boxes"].append(
                                    {"object_id": int(track_id), "bbox_xywh": [int(x0), int(y0), int(w), int(h)]}
                                )
                    except Exception as exc:  # noqa: BLE001 - best-effort debug bbox build
                        self.logger.debug("Ignoring error building debug bbox for track %s: %s", track_id, exc)

        # Logging summary for this class
        try:
            processed_count = sum(1 for s in scores.values() if not np.isnan(s))
            self.logger.info("Frame %s class=%s filtering summary:", frame_idx, class_name)
            self.logger.info("  - Total objects: %s", total_objects)
            self.logger.info("  - Importance filtered: %s", importance_filtered_count)
            if importance_filter_reasons:
                for reason, count in importance_filter_reasons.items():
                    self.logger.info("    * %s: %s", reason, count)
            self.logger.info("  - Occlusion filtered: %s", occlusion_filtered_count)
            self.logger.info("  - Processed: %s", processed_count)
            if total_objects > 0:
                self.logger.info(
                    "  - Filtering rates: %.1f%% importance, %.1f%% occlusion",
                    importance_filtered_count / total_objects * 100,
                    occlusion_filtered_count / total_objects * 100,
                )
        except Exception as exc:  # noqa: BLE001 - best-effort summary logging
            self.logger.debug("Ignoring error in filtering summary log: %s", exc)

        return scores, filtered_objects, debug_info

    @staticmethod
    def _resolve_projected_mask(
        track_id: Any,
        tracked_object: dict[str, Any],
        camera_pose: np.ndarray,
        camera_model: Any,
        image_width: int,
        image_height: int,
        scene_rasterizer: SceneRasterizer | None,
    ) -> np.ndarray:
        """Resolve a track's projected/visibility mask, preferring the SceneRasterizer cache."""
        track_id_str = str(track_id)
        if scene_rasterizer is not None and scene_rasterizer.has_object(track_id_str):
            return scene_rasterizer.get_visibility_mask(track_id_str)
        geometry = tracked_object["geometry"]
        projected_mask, _ = geometry.get_projected_mask(camera_pose, camera_model, image_width, image_height)
        return projected_mask

    def _score_object(
        self,
        track_id: Any,
        tracked_object: dict[str, Any],
        class_mask: np.ndarray,
        camera_pose: np.ndarray,
        camera_model: Any,
        image_width: int,
        image_height: int,
        scoring_method: str,
        labels: np.ndarray | None = None,
        stats: np.ndarray | None = None,
        scene_rasterizer: SceneRasterizer | None = None,
    ) -> float | None:
        """Score one object using the configured method.

        Args:
            track_id: Track ID of the object
            tracked_object: Object dict with at least object_to_world and object_lwh
            class_mask: Binary mask for the object's class
            camera_pose: 4x4 camera-to-world pose
            camera_model: Camera model used for projection
            image_width: Image width for projection
            image_height: Image height for projection
            scoring_method: "ratio" or "cluster"
            labels: Connected component labels for class_mask (if cluster)
            stats: Connected component stats for class_mask (if cluster)
            scene_rasterizer: Optional pre-computed SceneRasterizer for efficient mask lookup

        Returns:
            Score in [0,1] or None if not scorable (e.g., empty projection)
        """
        try:
            projected_mask = self._resolve_projected_mask(
                track_id, tracked_object, camera_pose, camera_model, image_width, image_height, scene_rasterizer
            )
            if projected_mask.sum() == 0:
                return None
            method = scoring_method.lower() if isinstance(scoring_method, str) else "ratio"
            if method == "ratio":
                # Legacy ratio metric: overlap / cuboid_area.
                return float(self._score_ratio(class_mask, projected_mask))
            elif method == "cluster":
                # New cluster metric: inside / total_area_of_intersecting_components.
                return float(self._score_cluster(class_mask, projected_mask, labels, stats))
            else:
                self.logger.warning("Invalid scoring method: %s", scoring_method)
                return None
        except Exception as e:  # noqa: BLE001 - per-object scoring failure returns None
            self.logger.warning("Error processing object: %s", e)
            return None

    @staticmethod
    def _score_ratio(class_mask: np.ndarray, projected_cuboid_mask: np.ndarray) -> float:
        """
        Ratio-based score: overlap pixels divided by projected cuboid area.

        This implementation is kept identical to the previous behavior to preserve historical results.
        """
        if projected_cuboid_mask is None or projected_cuboid_mask.sum() == 0:
            return 0.0
        masked = (class_mask.astype(bool) if class_mask is not None else False) & projected_cuboid_mask.astype(bool)
        num_overlap = int(np.count_nonzero(masked))
        denom = int(np.count_nonzero(projected_cuboid_mask))
        if denom <= 0:
            return 0.0
        return float(num_overlap / denom)

    @staticmethod
    def _score_cluster(
        class_mask: np.ndarray,
        projected_cuboid_mask: np.ndarray,
        labels: np.ndarray | None,
        stats: np.ndarray | None,
    ) -> float:
        """
        Cluster-based score: For components intersecting the cuboid, score = inside / total_cluster_area.

        Rationale
        ---------
        The previous cluster metric was biased by large components that extend outside the cuboid. By normalizing the
        overlap pixels by the true area of the intersecting components (from CC), the score better reflects the
        fraction of relevant segment(s) actually covered by the cuboid.

        Algorithm
        ---------
        - CC is computed once per class mask upstream; this function reuses labels and stats.
        - Identify all labels (>0) that intersect the projected cuboid (via labels[proj]).
        - total_cluster_area = sum(stats[label, AREA]) across these labels (not double-counting overlaps).
        - inside = count of pixels where (labels in those labels) AND projected cuboid.
        - Score = inside / total_cluster_area (0.0 if no intersecting labels or zero area).
        """
        if (
            class_mask is None
            or projected_cuboid_mask is None
            or not projected_cuboid_mask.any()
            or labels is None
            or stats is None
        ):
            return 0.0

        proj_bool = projected_cuboid_mask.astype(bool)
        # Intersecting labels (>0): labels that appear within the projected cuboid region
        try:
            seed_labels = np.unique(labels[proj_bool])
            seed_labels = seed_labels[seed_labels > 0]
        except Exception:  # noqa: BLE001 - degenerate label data scores 0.0
            return 0.0
        if seed_labels.size == 0:
            return 0.0

        # Build mask for union of intersecting components and count pixels inside the cuboid
        union_mask = np.isin(labels, seed_labels)
        inside = int(np.count_nonzero(union_mask & proj_bool))
        # Sum areas from stats to avoid recounting due to overlaps between components
        try:
            total_area = int(sum(int(stats[int(lab), cv2.CC_STAT_AREA]) for lab in seed_labels))
        except Exception:  # noqa: BLE001 - malformed stats fall back to union pixel count
            # Fallback to pixel count of union if stats are malformed
            total_area = int(np.count_nonzero(union_mask))

        if total_area <= 0:
            return 0.0
        return float(inside / total_area)

    def _aggregate_output(
        self,
        track_output_agg: dict[int, dict[str, Any]],
        track_id: int | str,
        tracked_object: dict[str, Any],
        label: str,
    ) -> None:
        """Accumulate per-track metadata for final reporting.

        Increments the count for an output label (e.g., "scored", "occluded", filter reason) and tracks encountered
        object types per track id.
        """
        try:
            t_id = int(track_id)
            entry = track_output_agg.get(t_id)
            if entry is None:
                entry = {"object_types": set(), "output_counts": {}}
                track_output_agg[t_id] = entry
            obj_type = tracked_object.get("object_type")
            if obj_type is not None:
                entry["object_types"].add(str(obj_type))
            obj_type_index = tracked_object.get("object_type_index")
            if obj_type_index is not None:
                entry["object_type_index"] = int(obj_type_index)
            entry["output_counts"][str(label)] = int(entry["output_counts"].get(str(label), 0)) + 1
        except Exception as e:  # noqa: BLE001 - best-effort per-track aggregation
            self.logger.warning("Failed to aggregate output for track %s: %s", track_id, e)
