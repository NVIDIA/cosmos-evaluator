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
load("@rules_python//python:defs.bzl", "py_library")

py_library(
    name = "class_mapping",
    srcs = ["class_mapping.py"],
    visibility = [
        "//checks/objects:__pkg__",
        "//checks/objects/single_view:__pkg__",
        "//checks/objects/single_view/tests:__pkg__",
        "//checks/utils/models/cwip:__pkg__",
        "//checks/utils/models/cwip/modules:__pkg__",
        "//checks/utils/models/cwip/modules/configs/defaults/tests:__pkg__",
        "//checks/utils/models/cwip/modules/tests:__pkg__",
        "//checks/utils/models/cwip/tests:__pkg__",
        "//checks/utils/models/cwip/visualization:__pkg__",
        "//checks/utils/models/cwip/visualization/tests:__pkg__",
    ],
)

py_library(
    name = "hf_integration",
    srcs = ["hf_integration.py"],
    visibility = [
        "//checks/utils/models/cwip:__pkg__",
        "//checks/utils/models/cwip/modules/tests:__pkg__",
        "//checks/utils/models/cwip/tests:__pkg__",
        "//checks/utils/models/cwip/tools:__pkg__",
    ],
    deps = [
        "//checks/utils/models/cwip/modules/configs/defaults:configs",
        "@perception_models//:vision_encoder",
        requirement("huggingface_hub"),
        requirement("torch"),
        requirement("transformers"),
    ],
)

py_library(
    name = "modules",
    srcs = [
        "attention.py",
        "parallel_patchformer.py",
        "parallel_pe.py",
        "parallelism.py",
    ],
    visibility = [
        "//checks/utils/models/cwip:__pkg__",
        "//checks/utils/models/cwip/modules/configs/defaults/tests:__pkg__",
        "//checks/utils/models/cwip/modules/tests:__pkg__",
        "//checks/utils/models/cwip/visualization/tests:__pkg__",
    ],
    deps = [
        ":class_mapping",
        "//checks/utils/models/cwip/modules/configs/defaults:configs",
        "//checks/utils/models/cwip/visualization:patch_vis_utils",
        "//checks/utils/models/cwip/visualization:world_model_utils",
        "@perception_models//:vision_encoder",
        requirement("attrs"),
        requirement("einops"),
        requirement("torch"),
        requirement("timm"),
    ],
)
