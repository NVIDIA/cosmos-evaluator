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
load("@rules_python//python:py_library.bzl", "py_library")

py_library(
    name = "auth",
    srcs = ["auth.py"],
    visibility = ["//visibility:public"],
    deps = [
        requirement("fastapi"),
        requirement("starlette"),
    ],
)

py_library(
    name = "concurrency",
    srcs = ["concurrency.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "streaming",
    srcs = ["streaming.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "service_base",
    srcs = ["service_base.py"],
    visibility = ["//visibility:public"],
)
