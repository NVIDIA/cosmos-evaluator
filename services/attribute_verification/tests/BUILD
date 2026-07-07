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
load("@rules_oci//oci:defs.bzl", "oci_load")
load("@rules_python//python:py_test.bzl", "py_test")
load("//services:local_ports.bzl", "LOCAL_PORTS")
load("//services/attribute_verification:version.bzl", "VERSION")

# Test-only image load using image_base (without git_sha) to avoid invalidating
# the Bazel test cache on every commit.
oci_load(
    name = "test_image_load",
    testonly = True,
    image = "//services/attribute_verification:image_base",
    repo_tags = ["attribute-verification-checker:" + VERSION],
    tags = ["manual"],
)

py_test(
    name = "image_test",
    timeout = "long",
    srcs = ["image_test.py"],
    data = [":test_image_load"],
    env = {"UVICORN_PORT": str(LOCAL_PORTS["attribute_verification"])},
    tags = [
        "exclusive",  # Run in isolation to avoid resource contention
        "no-coverage",  # No meaningful Python coverage is collected so exclude from coverage CI job to improve runtime
    ],
    deps = [
        "//utils:bazel",
        requirement("testcontainers"),
    ],
)

py_test(
    name = "attribute_verification_service_test",
    srcs = ["attribute_verification_service_test.py"],
    deps = ["//services/attribute_verification:attribute_verification_service"],
)

py_test(
    name = "rest_api_test",
    srcs = ["rest_api_test.py"],
    deps = [
        "//services:utils",
        "//services/attribute_verification:rest_api",
        requirement("fastapi"),
        requirement("httpx"),
    ],
)

py_test(
    name = "settings_test",
    srcs = ["settings_test.py"],
    deps = [
        "//services:settings_base",
        "//services/attribute_verification:settings",
        "//utils:environment",
        requirement("pydantic"),
    ],
)
