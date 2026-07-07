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
Abstract base class for RDS geometry types with projection capabilities.

This module defines the RDSGeometry abstract base class that unifies
Cuboid, Polyline, and Surface geometry classes by requiring a common
get_projected_mask() interface.
"""

from abc import ABC, abstractmethod

import numpy as np
from third_party.cosmos_drive_dreams_toolkits.utils.camera.base import CameraBase


class RDSGeometry(ABC):
    """
    Abstract base class for 3D geometry objects with projection capabilities.

    All RDS geometry types (Cuboid, Polyline, Surface) inherit from this class
    and must implement the get_projected_mask() method for projecting the
    geometry into image space.

    Subclasses also expose a ``world_distance(other)`` method used by the static
    object tracker to associate per-frame detections with canonical or
    previously-seen tracks. The default implementation returns ``+inf`` so
    cross-type comparisons never match; each concrete subclass overrides
    ``world_distance`` for instances of its own type and falls back to ``+inf``
    otherwise. Each subclass also exposes ``MATCH_GATE_METERS`` as the default
    upper bound for a match in tracking.
    """

    MATCH_GATE_METERS: float = float("inf")

    @abstractmethod
    def get_projected_mask(
        self,
        camera_to_world_pose: np.ndarray,
        camera_model: CameraBase,
        image_width: int,
        image_height: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute a binary mask and depth mask of the projected geometry in image space.

        Args:
            camera_to_world_pose: 4x4 camera-to-world pose matrix.
            camera_model: Camera model with .ray2pixel_np(points_cam) method.
            image_width: Output image width.
            image_height: Output image height.

        Returns:
            Tuple of:
                - Binary mask of shape (image_height, image_width), dtype=bool.
                - Depth mask of shape (image_height, image_width), dtype=float32,
                  containing per-pixel depth in camera space (z coordinate).
                  Pixels outside the mask have value inf.
        """
        raise NotImplementedError("Subclasses must implement get_projected_mask()")

    def world_distance(self, other: "RDSGeometry") -> float:
        """
        Compute a scalar distance between two geometries in world coordinates,
        used to associate static detections across frames.

        The default implementation returns ``+inf`` so cross-type comparisons do
        not match. Each concrete subclass overrides this for instances of its
        own type, returning a finite value when the geometries are comparable
        and falling back to ``+inf`` otherwise.

        Args:
            other: Another geometry to compare against.

        Returns:
            A non-negative distance, or ``+inf`` for incompatible types.
        """
        return float("inf")

    def in_frame_fraction(
        self,
        camera_to_world_pose: np.ndarray,
        camera_model: CameraBase,
        image_width: int,
        image_height: int,
    ) -> float:
        """
        Fraction of the projected geometry's bounding box inside the image frame.

        Returns the share of the projected bounding box that lies within
        ``[0, W-1] x [0, H-1]`` — ``1.0`` when fully in-frame, smaller when truncated by
        the frame edge, ``0.0`` when it does not project. This is a
        projected-bounding-box fraction, not a visible-surface fraction.

        The base implementation returns ``1.0`` so geometries without a meaningful
        frame-edge concept are never gated; only concrete types that can be truncated
        (e.g. :class:`Cuboid`) override it.
        """
        return 1.0
