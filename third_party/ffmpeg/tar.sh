#!/usr/bin/env bash
# Builds FFmpeg from source with LGPL licensing, NVENC/CUVID hardware acceleration, and OpenH264
# CPU-based H.264 encoding.
#
# Produces a tarball structured as an OCI image layer (files at usr/local/...) committed to the repo via Git LFS and
# consumed directly by the baseline Dockerfile (see cosmos_eval/third_party/ffmpeg/BUILD :ffmpeg_lgpl_tar).
#
# The archive step is fully deterministic (mtime derived from SOURCE_DATE_EPOCH, zeroed ownership, sorted entries,
# no gzip header timestamp), so identical input files always yield a byte-identical .tar.gz. The build step is made
# best-effort reproducible via SOURCE_DATE_EPOCH, build-path normalization, a removed ELF build-id, and symbol
# stripping. Two sources of residual nondeterminism remain and require operator action for a true bit-for-bit rebuild:
#   - Base image: pin CUDA_IMAGE to an immutable @sha256:... digest (see below).
#   - apt toolchain: `apt-get install` pulls whatever gcc/binutils the base repos currently serve; pin via a snapshot
#     mirror for full reproducibility.
#
# Supply-chain integrity: version pinning alone is NOT authenticity verification — git tags are mutable and a release
# URL can serve different bytes over time. Each of the three pinned upstream downloads is therefore checked against
# an expected digest, and the build aborts on mismatch:
#   - nv-codec-headers: cloned tag is verified to resolve to NV_CODEC_HEADERS_COMMIT (git commit hashes are
#     content-addressed, so this pins the exact tree).
#   - OpenH264 source tarball: verified against OPENH264_SHA256 via `sha256sum -c`.
#   - FFmpeg source tarball: verified against FFMPEG_SHA256 via `sha256sum -c` (this digest was authenticated
#     out-of-band against the FFmpeg release signing key's detached GPG signature).
# When bumping any *_VERSION, refresh the matching digest below from an authenticated source.
#
# Usage:
#   ./cosmos_eval/third_party/ffmpeg/tar.sh             # build the tarball; commit the result via Git LFS
#
# Requirements:
#   - Docker with access to nvcr.io/nvidia/cuda images
#
# Environment overrides:
#   - CUDA_IMAGE: base image (default below); set to a "...@sha256:<digest>" pin for reproducibility.

set -euo pipefail

FFMPEG_VERSION="${FFMPEG_VERSION:-8.1.2}"
NV_CODEC_HEADERS_VERSION="${NV_CODEC_HEADERS_VERSION:-n13.0.19.0}"
OPENH264_VERSION="${OPENH264_VERSION:-2.6.0}"

# Expected integrity digests for the pinned downloads above (see "Supply-chain integrity" note). Refresh these whenever
# the corresponding *_VERSION changes, sourcing them from an authenticated channel (signed release, GPG-verified
# tarball, or a trusted git host over TLS).
NV_CODEC_HEADERS_COMMIT="${NV_CODEC_HEADERS_COMMIT:-e844e5b26f46bb77479f063029595293aa8f812d}"
OPENH264_SHA256="${OPENH264_SHA256:-558544ad358283a7ab2930d69a9ceddf913f4a51ee9bf1bfb9e377322af81a69}"
FFMPEG_SHA256="${FFMPEG_SHA256:-464beb5e7bf0c311e68b45ae2f04e9cc2af88851abb4082231742a74d97b524c}"

# Base build image. Pin to an immutable digest (e.g. "<image>@sha256:<digest>") for a reproducible toolchain.
CUDA_IMAGE="${CUDA_IMAGE:-nvcr.io/nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04}"

# Fixed timestamp for both compiler-embedded dates (SOURCE_DATE_EPOCH) and tar mtimes; the tar --mtime below derives
# its value from this variable so the two never drift. 1577836800 == 2020-01-01T00:00:00Z.
SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH:-1577836800}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TARBALL="ffmpeg-${FFMPEG_VERSION}-lgpl-nvenc-openh264-linux-amd64.tar.gz"
OUTPUT="${SCRIPT_DIR}/${TARBALL}"

echo "==> Building FFmpeg ${FFMPEG_VERSION} with NVENC/CUVID + OpenH264 (LGPL)..."
docker run --rm -v "${SCRIPT_DIR}:/output" \
  -e SOURCE_DATE_EPOCH="${SOURCE_DATE_EPOCH}" \
  "${CUDA_IMAGE}" bash -c "
    set -euxo pipefail

    # Best-effort build reproducibility: normalize embedded build paths (/tmp -> .) and drop the ELF build-id (its
    # default value hashes nondeterministic inputs). SOURCE_DATE_EPOCH is honored by the compiler for __DATE__/__TIME__
    # and is exported into the container above.
    export CFLAGS=\"-ffile-prefix-map=/tmp=. -g0\"
    export LDFLAGS=\"-Wl,--build-id=none\"

    apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake curl git meson nasm pkg-config xz-utils

    # nv-codec-headers (MIT-licensed) for NVENC/CUVID support
    git clone --depth 1 --branch ${NV_CODEC_HEADERS_VERSION} \
      https://github.com/FFmpeg/nv-codec-headers.git /tmp/nv-codec-headers
    # Integrity: tags are mutable, so verify the clone resolved to the expected immutable commit.
    actual_commit=\$(git -C /tmp/nv-codec-headers rev-parse HEAD)
    if [ \"\$actual_commit\" != \"${NV_CODEC_HEADERS_COMMIT}\" ]; then
      echo \"nv-codec-headers commit mismatch: expected ${NV_CODEC_HEADERS_COMMIT}, got \$actual_commit\" >&2
      exit 1
    fi
    make -C /tmp/nv-codec-headers -j\$(nproc)
    make -C /tmp/nv-codec-headers install

    # OpenH264 (BSD-2-Clause) for CPU-based H.264 encoding
    curl -fsSL -o /tmp/openh264.tar.gz \
      https://github.com/cisco/openh264/archive/refs/tags/v${OPENH264_VERSION}.tar.gz
    # Integrity: verify before extracting so a tampered tarball stops the build immediately.
    echo \"${OPENH264_SHA256}  /tmp/openh264.tar.gz\" | sha256sum -c -
    tar -xzf /tmp/openh264.tar.gz -C /tmp
    cd /tmp/openh264-${OPENH264_VERSION}
    meson setup builddir --prefix=/usr/local --default-library=shared --buildtype=release
    meson compile -C builddir
    meson install -C builddir
    ldconfig

    # Download and build FFmpeg
    curl -fsSL -o /tmp/ffmpeg.tar.xz https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz
    # Integrity: verify before extracting so a tampered tarball stops the build immediately.
    echo \"${FFMPEG_SHA256}  /tmp/ffmpeg.tar.xz\" | sha256sum -c -
    tar -xJf /tmp/ffmpeg.tar.xz -C /tmp
    cd /tmp/ffmpeg-${FFMPEG_VERSION}

    ./configure \
      --prefix=/opt/ffmpeg \
      --disable-debug \
      --disable-doc \
      --disable-static \
      --enable-shared \
      --enable-pic \
      --disable-nonfree \
      --disable-gpl \
      --disable-vulkan \
      --disable-cuda-nvcc \
      --enable-cuvid \
      --enable-nvenc \
      --enable-libopenh264 \
      --extra-cflags=\"-ffile-prefix-map=/tmp=. -g0\" \
      --extra-ldflags=\"-Wl,--build-id=none\"

    make -j\$(nproc)
    make install

    # Bundle the OpenH264 shared library alongside FFmpeg's own libs
    cp /usr/local/lib/x86_64-linux-gnu/libopenh264.so* /opt/ffmpeg/lib/ 2>/dev/null \
      || cp /usr/local/lib/libopenh264.so* /opt/ffmpeg/lib/

    # Strip symbol tables (their content/ordering can vary build-to-build) for a more stable payload.
    strip --strip-unneeded /opt/ffmpeg/lib/*.so* 2>/dev/null || true
    strip /opt/ffmpeg/bin/ffmpeg /opt/ffmpeg/bin/ffprobe 2>/dev/null || true

    # Package runtime files as a reproducible OCI layer tar (paths prefixed with usr/local/).
    # Determinism: --sort + sorted find => stable entry order; --mtime (from SOURCE_DATE_EPOCH) and zeroed numeric
    # ownership => no build-time metadata; --pax-option drops atime/ctime; gzip -n omits the gzip header
    # timestamp/filename. Identical inputs therefore produce a byte-identical archive. The 'S' flag on --transform
    # restricts the rewrite to member names only: GNU tar otherwise also rewrites symlink *targets*, which would
    # turn the same-dir relative links (libavcodec.so -> libavcodec.so.62.11.100) into broken 'usr/local/...' targets.
    cd /opt/ffmpeg
    tar --sort=name \
        --mtime=\"@\$SOURCE_DATE_EPOCH\" \
        --owner=0 --group=0 --numeric-owner \
        --pax-option='exthdr.name=%d/PaxHeaders/%f,delete=atime,delete=ctime' \
        --transform='s,^,usr/local/,S' \
        -cf - \
        bin/ffmpeg bin/ffprobe \
        \$(find lib -maxdepth 1 -name '*.so*' \\( -type f -o -type l \\) | sort) \
      | gzip -n > /output/${TARBALL}
  "

echo "==> Built: ${OUTPUT}"
sha256sum "${OUTPUT}"
echo "==> Commit this file to Git (tracked by LFS via .gitattributes)."
