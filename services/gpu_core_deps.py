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

"""Anchor binary for the shared GPU core OCI layer.

This module is never executed. It exists only so that the //services:gpu_core_deps py_binary depends on torch, which
materializes the byte-identical torch/triton/CUDA wheel closure in its runfiles. //services:gpu_core (gpu_core_layer)
then packages that closure into the shared gpu_core_layer reused across every GPU image.
"""

from __future__ import annotations


def main() -> None:
    """No-op; the binary is only a build-time runfiles anchor and is never run."""


if __name__ == "__main__":
    main()
