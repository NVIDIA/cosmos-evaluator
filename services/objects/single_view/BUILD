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
load("@rules_distroless//distroless:defs.bzl", "flatten")
load("@rules_multirun//:defs.bzl", "command")
load("@rules_oci//oci:defs.bzl", "oci_image", "oci_load", "oci_push")
load("@rules_pkg//pkg:tar.bzl", "pkg_tar")
load("@rules_python//python:defs.bzl", "py_binary", "py_library")
load("//services:image_layers.bzl", "py_image_layers")
load("//services:local_ports.bzl", "LOCAL_PORTS")
load(":version.bzl", "VERSION")

py_library(
    name = "models",
    srcs = ["models.py"],
    visibility = ["//visibility:public"],
    deps = [requirement("pydantic")],
)

py_library(
    name = "service",
    srcs = ["service.py"],
    visibility = ["//services/objects/single_view/tests:__pkg__"],
    deps = [
        ":models",
        "//checks/objects/single_view:api",
        "//services/framework:service_base",
    ],
)

py_library(
    name = "settings",
    srcs = ["settings.py"],
    visibility = ["//visibility:public"],
    deps = [
        "//services:settings_base",
        "//utils:environment",
        requirement("pydantic-settings"),
    ],
)

# Generate version.txt from version.bzl for runtime access
genrule(
    name = "generate_version_txt",
    outs = ["version.txt"],
    cmd = "echo '" + VERSION + "' > $@",
    visibility = ["//visibility:public"],
)

py_library(
    name = "rest_api_common",
    srcs = ["rest_api_common.py"],
    data = [":generate_version_txt"],
    visibility = ["//services/objects/single_view/tests:__pkg__"],
    deps = [
        ":models",
        ":service",
        ":settings",
        "//services:settings_base",
        "//services:utils",
        "//services/framework:auth",
        "//services/framework:concurrency",
        "//services/framework:streaming",
        "//services/framework/protocols:storage_provider",
        "//services/framework/request_handlers:json_request_handler",
        "//services/framework/response_formatters:json_response_formatter",
        "//services/framework/response_formatters:streaming_response_formatter",
        "//services/framework/storage_providers:factory",
        "//utils:environment",
        requirement("fastapi"),
        requirement("uvicorn"),
    ],
)

py_binary(
    name = "rest_api",
    srcs = ["rest_api.py"],
    data = ["//utils:git_sha"],
    visibility = ["//services/objects/single_view/tests:__pkg__"],
    deps = [":rest_api_common"],
)

# Public so consumer modules can include this in their local "run all services" multirun.
command(
    name = "rest_api_command",
    command = ":rest_api",
    environment = {"UVICORN_PORT": str(LOCAL_PORTS["objects_single_view"])},
    visibility = ["//visibility:public"],
)

# //utils:git_sha excluded from the deployed rest_api to avoid invalidating the cache for app_layer on every commit
py_binary(
    name = "rest_api_deployment",
    srcs = ["rest_api.py"],
    main = "rest_api.py",
    tags = ["manual"],
    visibility = ["//visibility:public"],
    deps = [":rest_api_common"],
)

# Create a startup script that installs packages and starts the app:
# - System packages are pre-installed via the @objects_packages deb layer
# - NVIDIA CUDA .deb files are pre-downloaded at build time and installed via dpkg -i
#   to avoid apt-get update/install network overhead at container startup
genrule(
    name = "startup_script",
    outs = ["startup.sh"],
    cmd = """
cat > $@ << 'EOF'
#!/bin/bash
set -e

dpkg -i /tmp/cuda-debs/*.deb

# Create symlinks that are normally set up by postinst scripts (via update-alternatives)
# but aren't created by rules_distroless since it only extracts package files.
ln -sf /usr/lib/x86_64-linux-gnu/blas/libblas.so.3 /usr/lib/x86_64-linux-gnu/libblas.so.3
ln -sf /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3 /usr/lib/x86_64-linux-gnu/liblapack.so.3

# Register libnvshmem (installed to non-standard path) with the dynamic linker.
echo "/usr/lib/x86_64-linux-gnu/nvshmem/12" > /etc/ld.so.conf.d/nvshmem-cuda-12.conf
ldconfig

# Remove CUDA compat libraries to disable forward compatibility when host system
# has an older version of CUDA installed because this container already pins the
# CUDA version to 12.8.1
if ls /usr/local/cuda*/compat 1> /dev/null 2>&1; then rm -rf /usr/local/cuda*/compat; fi

# Create non-root user for running the application
useradd --create-home --shell /bin/bash --uid 1001 appuser

# Ensure /tmp is world-writable (distroless base images may not set this)
chmod 1777 /tmp

# Start NVIDIA MPS (Multi-Process Service) control daemon. MPS merges CUDA contexts from cooperating processes into one
# so kernels from different processes execute in parallel on free SMs instead of time-slicing the GPU, which is the
# canonical fix for many-process GPU underutilization.
# Started as root so clients running as appuser can connect to the same MPS server.
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log
mkdir -p "$$CUDA_MPS_PIPE_DIRECTORY" "$$CUDA_MPS_LOG_DIRECTORY"
chmod 1777 "$$CUDA_MPS_PIPE_DIRECTORY" "$$CUDA_MPS_LOG_DIRECTORY"
if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
  nvidia-cuda-mps-control -d \
    || echo "WARN: failed to start nvidia-cuda-mps-control daemon; continuing without MPS"
else
  echo "WARN: nvidia-cuda-mps-control not found; skipping MPS startup"
fi

# Switch to non-root user and run the application. CUDA_MPS_* env vars are
# explicitly forwarded so client CUDA processes connect to the daemon above.
cd /app
exec su appuser -c "CUDA_MPS_PIPE_DIRECTORY='$$CUDA_MPS_PIPE_DIRECTORY' CUDA_MPS_LOG_DIRECTORY='$$CUDA_MPS_LOG_DIRECTORY' ./rest_api_deployment --host $${UVICORN_HOST:-0.0.0.0} --port $${UVICORN_PORT:-8000}"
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

# Split the Python binary into separate GPU deps, pip deps, app source, and model layers. GPU pip packages
# (~5-6 GiB, torch/CUDA/triton — very stable) are separated from other pip packages (~1-2 GiB) and app source
# (~100-300 MB, changes frequently) to improve build cache hit rates and docker load times. The CWIP model weights
# (~180 MB) are split into a dedicated model layer solely for caching and layer-size isolation; the build produces a
# single image that includes the weights.
py_image_layers(
    name = "app",
    binary = ":rest_api_deployment",
    model_file_pattern = "model\\.safetensors",
)

# Merge overlay package metadata into the base image's /var/lib/dpkg/status. This ensures dpkg -l and security scanners
# (e.g. nSpect) see all packages — both from the base image and from packages.yaml — in a single database.
genrule(
    name = "dpkg_status_merged",
    srcs = [
        "@cuda_cudnn_image_linux_amd64",
        "@objects_packages//:dpkg_status",
    ],
    outs = ["dpkg_status_merged.tar"],
    cmd = "$(execpath //services:merge_dpkg_status) $(location @cuda_cudnn_image_linux_amd64//:cuda_cudnn_image_linux_amd64) $(location @objects_packages//:dpkg_status) $@",
    tags = ["manual"],
    tools = ["//services:merge_dpkg_status"],
)

# License layer adds the third party notices and license files to the container image
pkg_tar(
    name = "license_layer",
    srcs = ["//services/objects/single_view:THIRD-PARTY-NOTICES.txt"],
    owner = "1001.1001",
    ownername = "appuser.appuser",
    package_dir = "/app",
    tags = ["manual"],
)

flatten(
    name = "system_packages_layer",
    deduplicate = True,
    tags = ["manual"],
    tars = [
        "@objects_packages//:packages",
        ":dpkg_status_merged",
    ],
)

# Base image with CWIP model weights, without git_sha layer/labels. Used directly by image tests to avoid invalidating
# the Bazel test cache on every commit.
oci_image(
    name = "image_base",
    base = "@cuda_cudnn_image",
    entrypoint = ["/usr/local/bin/startup.sh"],
    env = {
        "DEBIAN_FRONTEND": "noninteractive",
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_COMPAT_DISABLED": "1",
        # Bound glibc per-thread malloc arenas. The service offloads CPU-heavy work onto a thread pool, and each thread
        # otherwise gets its own arena (default 8 * ncpu) that retains freed memory, producing a steady RSS climb across
        # requests. Capping at 4 keeps freed memory consolidated so malloc_trim() can return it to the OS.
        "MALLOC_ARENA_MAX": "4",
    },
    exposed_ports = ["8000"],
    tags = ["manual"],
    tars = [
        ":system_packages_layer",
        "//services:cuda_debs_layer",
        "//services:ffmpeg_layer",
        ":startup_layer",
        "//services:gpu_core_layer",
        ":app_pip_gpu_extras_layer",
        ":app_pip_other_deps_layer",
        ":license_layer",
        ":app_source_layer",
        ":app_model_layer",
    ],
    visibility = ["//visibility:public"],
    workdir = "/app",
)

oci_image(
    name = "image",
    base = ":image_base",
    labels = "//utils:git_sha",
    tags = ["manual"],
    tars = ["//services:git_sha_layer"],
)

oci_push(
    name = "image_push",
    image = ":image",
    remote_tags = [],
    tags = ["manual"],
    visibility = ["//visibility:public"],
)

oci_load(
    name = "image_load",
    image = ":image",
    repo_tags = ["objects-checker:" + VERSION],
    tags = ["manual"],
)
