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

filegroup(
    name = "augmented_mp4",
    srcs = ["augmented.mp4"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "original_mp4",
    srcs = ["original.mp4"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "rds_hq_data_zip",
    srcs = ["rds_hq_data.zip"],
    visibility = ["//visibility:public"],
)

# Flat, single-clip RDS-HQ archive (clip 0d21d408-...189000) suitable for the Objects REST /process path, which
# auto-derives clip_id from the archive and expects the layer folders at the top level. Pairs with the 0d21d408 world
# (_0.mp4) and augmented (_rgb.mp4) sample videos.
filegroup(
    name = "rds_hq_single_clip_zip",
    srcs = ["rds_hq_single_clip.zip"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "camera_front_wide_120fov_mp4",
    srcs = ["camera_front_wide_120fov.mp4"],
    visibility = ["//visibility:public"],
)

# H.264 variant of the above (same content, re-encoded to H.264). Used by the video stream-copy tests to
# exercise the stream-copy path (H.264 input is passed through untouched), while the AV1 .mp4 above exercises the
# non-H.264 NVENC re-encode path. This is deliberately the only H.264 fixture left: the vendored ffmpeg carries no
# software AVC decoder, so any test that decodes it needs NVDEC and must be tagged "gpu".
filegroup(
    name = "camera_front_wide_120fov_h264_mp4",
    srcs = ["camera_front_wide_120fov.h264.mp4"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "0d21d408_ceca_4af6_9c4b_4f6f78ee7459_1727936028200000_0_mp4",
    srcs = ["0d21d408-ceca-4af6-9c4b-4f6f78ee7459_1727936028200000_0.mp4"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "0d21d408_ceca_4af6_9c4b_4f6f78ee7459_1727936028200000_rgb_mp4",
    srcs = ["0d21d408-ceca-4af6-9c4b-4f6f78ee7459_1727936028200000_rgb.mp4"],
    visibility = ["//visibility:public"],
)

# Codec-probe fixtures: one second of synthetic testsrc2 at 192x144, kilobytes each. They carry no content anyone
# looks at and exist purely so the decode selector in checks/utils/video.py can be tested against a real file of each
# codec -- MPEG-4 and HEVC are outside the vendored ffmpeg's allow-list and must be rejected rather than half-decoded,
# while VP9 resolves to vp9_cuvid or the native software decoder.
#
# 192x144 is not arbitrary. NVDEC refuses anything narrower than 144 pixels, so a smaller fixture fails a cuvid decode
# with a dimension error instead of exercising the codec path under test.
filegroup(
    name = "codec_probe_mpeg4_mp4",
    srcs = ["codec_probe_mpeg4.mp4"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "codec_probe_hevc_mp4",
    srcs = ["codec_probe_hevc.mp4"],
    visibility = ["//visibility:public"],
)

filegroup(
    name = "codec_probe_vp9_mp4",
    srcs = ["codec_probe_vp9.mp4"],
    visibility = ["//visibility:public"],
)
