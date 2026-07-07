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
load("@rules_python//python:py_test.bzl", "py_test")

py_test(
    name = "auth_test",
    srcs = ["auth_test.py"],
    deps = [
        "//services/framework:auth",
        requirement("fastapi"),
        requirement("httpx"),
        requirement("pytest"),
    ],
)

py_test(
    name = "streaming_test",
    srcs = ["streaming_test.py"],
    deps = [
        "//services/framework:streaming",
        requirement("pytest"),
        requirement("pytest-asyncio"),
    ],
)

py_test(
    name = "concurrency_test",
    srcs = ["concurrency_test.py"],
    deps = [
        "//services/framework:concurrency",
        requirement("pytest"),
        requirement("pytest-asyncio"),
    ],
)

py_test(
    name = "service_base_test",
    srcs = ["service_base_test.py"],
    deps = [
        "//services/framework:service_base",
        requirement("pytest"),
        requirement("pytest-asyncio"),
    ],
)
