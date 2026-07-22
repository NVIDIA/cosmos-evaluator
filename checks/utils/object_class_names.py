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

"""Canonical object class names shared by object checks and decision-tree logic."""

OBJECT_CLASS_TO_RDS_TYPES: dict[str, tuple[str, ...]] = {
    "vehicle": ("Automobile", "Car", "Truck", "Vehicle", "Bus", "Train"),
    "pedestrian": ("Pedestrian", "Person"),
    "motorcycle": ("Motorcycle", "Rider", "Cyclist"),
    "bicycle": ("Bicycle", "Rider", "Cyclist"),
    "traffic_light": ("TrafficLight",),
    "traffic_sign": ("TrafficSign",),
    "lane_line": ("LaneLine",),
    "road_boundary": ("RoadBoundary",),
    "wait_line": ("WaitLine",),
    "crosswalk": ("Crosswalk",),
}


def class_name_to_rds_label(class_name: str) -> str:
    """Convert a snake_case check class name to its canonical PascalCase RDS label."""
    return "".join(word.capitalize() for word in class_name.split("_"))
