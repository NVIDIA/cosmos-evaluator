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

load("@pypi//:requirements.bzl", "requirement")
load("@rules_python//python:defs.bzl", "py_test")

py_test(
    name = "config_manager_test",
    srcs = ["config_manager_test.py"],
    deps = [
        "//checks/utils:config_manager",
        requirement("pyyaml"),
    ],
)

py_test(
    name = "multistorage_test",
    srcs = ["multistorage_test.py"],
    deps = ["//checks/utils:multistorage"],
)

py_test(
    name = "utils_types_test",
    srcs = ["utils_types_test.py"],
    deps = [
        "//checks/utils:types",
        requirement("pydantic"),
    ],
)

py_test(
    name = "frame_processing_test",
    srcs = ["frame_processing_test.py"],
    deps = [
        "//checks/utils:frame_processing",
        requirement("numpy"),
    ],
)

py_test(
    name = "cli_common_test",
    srcs = ["cli_common_test.py"],
    deps = ["//checks/utils:cli_common"],
)

py_test(
    name = "cuboid_test",
    srcs = ["cuboid_test.py"],
    deps = [
        "//checks/utils:cuboid",
        "//checks/utils:polyline",
        requirement("numpy"),
    ],
)

py_test(
    name = "polyline_test",
    srcs = ["polyline_test.py"],
    deps = [
        "//checks/utils:polyline",
        "//checks/utils:surface",
        requirement("numpy"),
    ],
)

py_test(
    name = "surface_test",
    srcs = ["surface_test.py"],
    deps = [
        "//checks/utils:cuboid",
        "//checks/utils:surface",
        requirement("numpy"),
    ],
)

py_test(
    name = "static_object_tracker_test",
    srcs = ["static_object_tracker_test.py"],
    deps = [
        "//checks/utils:cuboid",
        "//checks/utils:polyline",
        "//checks/utils:static_object_tracker",
        requirement("numpy"),
    ],
)

py_test(
    name = "scene_rasterizer_test",
    srcs = ["scene_rasterizer_test.py"],
    deps = [
        "//checks/utils:rds_geometry",
        "//checks/utils:scene_rasterizer",
        requirement("numpy"),
    ],
)

py_test(
    name = "rasterization_test",
    srcs = ["rasterization_test.py"],
    deps = [
        "//checks/utils:coord_transforms",
        "//checks/utils:rasterization",
        requirement("numpy"),
    ],
)

py_test(
    name = "coord_transforms_test",
    srcs = ["coord_transforms_test.py"],
    deps = [
        "//checks/utils:coord_transforms",
        "//checks/utils:cuboid",
        requirement("numpy"),
    ],
)

py_test(
    name = "cv2_video_dataset_test",
    srcs = ["cv2_video_dataset_test.py"],
    deps = [
        "//checks/utils:cv2_video_dataset",
        "//checks/utils:video",
        "@opencv_python_headless",
        requirement("numpy"),
        requirement("torch"),
    ],
)

py_test(
    name = "video_helper_test",
    srcs = ["video_helper_test.py"],
    deps = [
        "//checks/utils:overlay_video_helper",
        "//checks/utils:video",
    ],
)

py_test(
    name = "onnx_test",
    srcs = ["onnx_test.py"],
    deps = [
        "//checks/utils:onnx",
        requirement("onnxruntime_gpu"),
    ],
)

py_test(
    name = "profiler_test",
    srcs = ["profiler_test.py"],
    deps = [
        "//checks/utils:profiler",
    ],
)

py_test(
    name = "object_class_names_test",
    srcs = ["object_class_names_test.py"],
    deps = ["//checks/utils:object_class_names"],
)

py_test(
    name = "rds_data_loader_test",
    srcs = ["rds_data_loader_test.py"],
    deps = [
        "//checks/utils:rds_data_loader",
        requirement("numpy"),
    ],
)

py_test(
    name = "segformer_test",
    srcs = ["segformer_test.py"],
    deps = [
        "//checks/utils:segformer",
        requirement("numpy"),
        requirement("torch"),
    ],
)

py_test(
    name = "utils_rds_geometry_test",
    srcs = ["utils_rds_geometry_test.py"],
    deps = [
        "//checks/utils:rds_geometry",
        "@cosmos_drive_dreams_toolkits//:camera_base",
        requirement("numpy"),
    ],
)

py_test(
    name = "video_keyframes_writer_test",
    srcs = ["video_keyframes_writer_test.py"],
    deps = [
        "//checks/utils:video",
        requirement("numpy"),
        "@opencv_python_headless",
    ],
)

py_test(
    name = "overlay_video_helper_extra_test",
    srcs = ["overlay_video_helper_extra_test.py"],
    deps = [
        "//checks/utils:overlay_video_helper",
        requirement("numpy"),
        "@opencv_python_headless",
    ],
)

py_test(
    name = "perturbation_loader_test",
    srcs = ["perturbation_loader_test.py"],
    deps = ["//checks/utils:perturbation_schema"],
)

py_test(
    name = "perturbation_applier_test",
    srcs = ["perturbation_applier_test.py"],
    deps = [
        "//checks/utils:rds_data_loader",
        requirement("numpy"),
    ],
)
