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

# Client-agnostic Arbitrator service. Orchestrates only the objects/single_view checker and records orchestration rows
# through the cosmos_eval ApiClient + Database REST API. The standalone cosmos_eval release ships a self-contained
# image built from this package's own py_binary (not a thin wrapper).

load("@pypi//:requirements.bzl", "requirement")
load("@rules_multirun//:defs.bzl", "command")
load("@rules_oci//oci:defs.bzl", "oci_image", "oci_load", "oci_push")
load("@rules_pkg//pkg:tar.bzl", "pkg_tar")
load("@rules_python//python:defs.bzl", "py_binary", "py_library")
load("//services:local_ports.bzl", "LOCAL_PORTS")
load(":version.bzl", "VERSION")

# ======================================
# Application packages
# ======================================

# Generate version.txt from version.bzl for runtime access.
genrule(
    name = "generate_version_txt",
    outs = ["version.txt"],
    cmd = "echo '" + VERSION + "' > $@",
    visibility = ["//visibility:public"],
)

py_library(
    name = "checker_queue",
    srcs = ["checker_queue.py"],
    visibility = ["//visibility:public"],
)

py_library(
    name = "dependency_graph",
    srcs = ["dependency_graph.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":checker_queue",
    ],
)

py_library(
    name = "waiting_room_queue",
    srcs = ["waiting_room_queue.py"],
    visibility = ["//visibility:public"],
    deps = [
        ":checker_queue",
        "//services/arbitrator/records:checker_execution_record",
        "//services/arbitrator/records:execution_record",
        requirement("httpx"),
    ],
)

py_library(
    name = "settings",
    srcs = ["settings.py"],
    data = [
        "//checks:config",
    ],
    visibility = ["//visibility:public"],
    deps = [
        ":dependency_graph",
        "//services:settings_base",
        "//services:utils",
        "//utils:environment",
        requirement("pydantic"),
        requirement("pydantic-settings"),
        requirement("pyyaml"),
    ],
)

py_library(
    name = "rest_api_common",
    srcs = ["rest_api_common.py"],
    data = [":generate_version_txt"],
    visibility = ["//visibility:public"],
    deps = [
        ":checker_queue",
        ":settings",
        ":waiting_room_queue",
        "//database:api_client",
        "//services:settings_base",
        "//services:utils",
        "//services/arbitrator/records:checker_execution_record",
        "//services/arbitrator/records:execution_record",
        "//services/attribute_verification:models",
        "//services/framework:auth",
        "//services/framework/response_formatters:json_response_formatter",
        "//services/framework/url:expiry",
        "//services/hallucination:models",
        "//services/objects/single_view:models",
        "//utils:environment",
        requirement("fastapi"),
        requirement("httpx"),
        requirement("uvicorn"),
    ],
)

py_binary(
    name = "rest_api",
    srcs = ["rest_api.py"],
    data = ["//utils:git_sha"],
    visibility = ["//services/arbitrator/tests:__pkg__"],
    deps = [
        ":rest_api_common",
        ":settings",
        "//services:settings_base",
        "//services:utils",
        requirement("uvicorn"),
    ],
)

# Run the Rest API command with the local port + required checker-endpoints env set so the standalone cosmos_eval stack
# boots without an external env
command(
    name = "rest_api_command",
    command = ":rest_api",
    environment = {
        "UVICORN_PORT": str(LOCAL_PORTS["arbitrator"]),
        "COSMOS_EVALUATOR_CHECKER_ENDPOINTS": json.encode({
            "av.objects_single_view": "http://localhost:" + str(LOCAL_PORTS["objects_single_view"]),
            "metropolis.hallucination": "http://localhost:" + str(LOCAL_PORTS["hallucination"]),
            "metropolis.attribute_verification": "http://localhost:" + str(LOCAL_PORTS["attribute_verification"]),
        }),
        "COSMOS_EVALUATOR_DATABASE_API_URL": "http://localhost:" + str(LOCAL_PORTS["database"]),
    },
    visibility = ["//visibility:public"],
)

# Deployment variant of the rest_api py_binary. Omits //utils:git_sha from data so the app_layer cache is not
# invalidated on every commit; the running service reads the SHA from /app/git_sha.txt supplied by
# //services:git_sha_layer.
py_binary(
    name = "rest_api_deployment",
    srcs = ["rest_api.py"],
    data = [":generate_version_txt"],
    main = "rest_api.py",
    tags = ["manual"],
    deps = [
        ":rest_api_common",
        ":settings",
        "//services:settings_base",
        "//services:utils",
        requirement("uvicorn"),
    ],
)

# ======================================
# Container Image Build
# ======================================

# Startup script that creates a non-root user and launches the Bazel py_binary.
genrule(
    name = "startup_script",
    outs = ["startup.sh"],
    cmd = """
cat > $@ << 'EOF'
#!/bin/bash
set -e

# Create non-root user for running the application
useradd --create-home --shell /bin/bash --uid 1001 appuser

# Ensure /tmp is world-writable (base images may not set this)
chmod 1777 /tmp

# Switch to non-root user and run the application
cd /app
exec su appuser -c "./rest_api_deployment --host $${UVICORN_HOST:-0.0.0.0} --port $${UVICORN_PORT:-8000}"
EOF
""",
)

pkg_tar(
    name = "startup_layer",
    srcs = [":startup_script"],
    mode = "0755",
    package_dir = "/usr/local/bin",
    tags = ["manual"],
)

# App layer bundles the python executable with all its runfiles. owner/group are set to 1001 (appuser) at build time
# to avoid an expensive chown -R at startup.
pkg_tar(
    name = "app_layer",
    srcs = [":rest_api_deployment"],
    include_runfiles = True,
    owner = "1001.1001",
    ownername = "appuser.appuser",
    package_dir = "/app",
    tags = ["manual"],
)

# License layer adds the third party notices and license files to the container image
pkg_tar(
    name = "license_layer",
    srcs = ["//services/arbitrator:THIRD-PARTY-NOTICES.txt"],
    owner = "1001.1001",
    ownername = "appuser.appuser",
    package_dir = "/app",
    tags = ["manual"],
)

# Base image without git_sha layer/labels. Used directly by image tests to avoid invalidating the Bazel test cache on
# every commit.
oci_image(
    name = "image_base",
    base = "@ubuntu_22_04_image",
    entrypoint = ["/usr/local/bin/startup.sh"],
    env = {
        "DEBIAN_FRONTEND": "noninteractive",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    },
    exposed_ports = ["8000"],
    tags = ["manual"],
    tars = [
        ":startup_layer",
        ":app_layer",
        ":license_layer",
    ],
    visibility = ["//services/arbitrator/tests:__pkg__"],
    workdir = "/app",
)

oci_image(
    name = "image",
    base = ":image_base",
    labels = "//utils:git_sha",
    tags = ["manual"],
    tars = ["//services:git_sha_layer"],
)

# ======================================
# Container Image Publishing and Testing
# ======================================

oci_push(
    name = "image_push",
    image = ":image",
    remote_tags = [],
    tags = ["manual"],
    visibility = ["//visibility:public"],
)

# Load the container image for local inspection.
oci_load(
    name = "image_load",
    image = ":image",
    repo_tags = ["arbitrator:" + VERSION],
    tags = ["manual"],
)
