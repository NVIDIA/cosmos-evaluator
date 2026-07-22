#!/usr/bin/env bash
# Builds opencv-python-headless from source with the bundled FFmpeg support disabled (-DWITH_FFMPEG=OFF).
#
# Stock opencv-python(-headless) PyPI wheels hard-link an old LGPL FFmpeg (libav*) into cv2's extension module via
# RUNPATH, which there is no supported way to swap at runtime. For strict LGPL compliance (and to avoid shipping a
# second, stale FFmpeg next to the repo's vendored LGPL FFmpeg 8.1.2) we rebuild the wheel with WITH_FFMPEG=OFF. The
# result keeps every cv2 image op (imread/imwrite/imencode/cvtColor/resize/morphology/...) and loses only the
# VideoCapture/VideoWriter FFmpeg backend, which callers route through the vendored ffmpeg binary instead
# (see cosmos_eval/checks/utils/video.py).
#
# The wheel is committed to the repo via Git LFS and consumed as a Bazel py_library through the local_wheel module
# extension (see cosmos_eval/third_party/local_wheel.bzl + opencv/BUILD.opencv), mirroring how the vendored FFmpeg
# tarball is consumed (see cosmos_eval/third_party/ffmpeg/tar.sh).
#
# Supply-chain integrity: the build clones opencv/opencv-python at a pinned git tag and verifies the clone resolved
# to the expected immutable commit (git commit hashes are content-addressed). opencv-python recursively pins the
# opencv source submodule, so this transitively pins the OpenCV C++ sources. When bumping OPENCV_PYTHON_TAG, refresh
# OPENCV_PYTHON_COMMIT below from an authenticated source.
#
# Usage:
#   ./cosmos_eval/third_party/opencv/build_wheel.sh    # build the wheel; commit the result via Git LFS
#
# Requirements:
#   - Docker with access to the manylinux build image
#
# Environment overrides:
#   - MANYLINUX_IMAGE: base build image (default below); set to a "...@sha256:<digest>" pin for reproducibility.
#   - OPENCV_PYTHON_TAG / OPENCV_PYTHON_COMMIT: upstream opencv-python tag and its expected commit.

set -euo pipefail

# opencv-python release. The git tag is the package build number; the resulting version string is
# <opencv_version>.<build_number> (e.g. 4.13.0.92). Keep this in sync with the opencv-python-headless version that
# was previously resolved from PyPI in requirements.txt.
OPENCV_PYTHON_TAG="${OPENCV_PYTHON_TAG:-92}"
OPENCV_PYTHON_VERSION="${OPENCV_PYTHON_VERSION:-4.13.0.92}"

# Expected immutable commit for OPENCV_PYTHON_TAG (tags are mutable; commit hashes are content-addressed). This is a
# REQUIRED pin: without it the integrity check below has nothing to verify against and could be silently skipped, which
# would defeat the supply-chain guarantee. Refresh from an authenticated source whenever OPENCV_PYTHON_TAG changes.
if [[ -z "${OPENCV_PYTHON_COMMIT:-}" ]]; then
  echo "ERROR: OPENCV_PYTHON_COMMIT must be set to the expected immutable commit for tag ${OPENCV_PYTHON_TAG}." >&2
  echo "       Tags are mutable; pinning the commit is what makes the supply-chain integrity check meaningful." >&2
  exit 1
fi

# CPython ABI to build for. Must match the rules_python python-build-standalone interpreter (CPython 3.13) so the
# resulting cp313 extension loads under it. The manylinux image ships this interpreter at /opt/python/cp313-cp313.
PYTHON_TAG="${PYTHON_TAG:-cp313-cp313}"

# manylinux build image. glibc 2.28 baseline => the wheel runs on glibc >= 2.28, including the ubuntu jammy (glibc
# 2.35) dazel image and service images. Pin to an immutable digest for a reproducible toolchain.
MANYLINUX_IMAGE="${MANYLINUX_IMAGE:-quay.io/pypa/manylinux_2_28_x86_64}"

# Local version label appended to the committed wheel filename for provenance. The wheel's internal metadata version
# stays OPENCV_PYTHON_VERSION; this label only annotates the on-disk artifact (we bypass pip, so the filename is not
# used for resolution).
LOCAL_LABEL="${LOCAL_LABEL:-noffmpeg}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WHEEL_NAME="opencv_python_headless-${OPENCV_PYTHON_VERSION}+${LOCAL_LABEL}-${PYTHON_TAG}-manylinux_2_28_x86_64.whl"
OUTPUT="${SCRIPT_DIR}/${WHEEL_NAME}"

echo "==> Building opencv-python-headless ${OPENCV_PYTHON_VERSION} with WITH_FFMPEG=OFF (${PYTHON_TAG})..."
docker run --rm -v "${SCRIPT_DIR}:/output" \
  -e OPENCV_PYTHON_TAG="${OPENCV_PYTHON_TAG}" \
  -e OPENCV_PYTHON_COMMIT="${OPENCV_PYTHON_COMMIT}" \
  -e OPENCV_PYTHON_VERSION="${OPENCV_PYTHON_VERSION}" \
  -e PYTHON_TAG="${PYTHON_TAG}" \
  -e WHEEL_NAME="${WHEEL_NAME}" \
  "${MANYLINUX_IMAGE}" bash -c '
    set -euxo pipefail

    PYBIN="/opt/python/${PYTHON_TAG}/bin"

    # Headless main-modules build with FFmpeg disabled. ENABLE_HEADLESS=1 selects the headless package
    # (opencv-python-headless: no GUI/HighGUI). CMAKE_ARGS disables the libav backend so no libav* is linked/bundled.
    export ENABLE_HEADLESS=1
    export ENABLE_CONTRIB=0
    export CMAKE_ARGS="-DWITH_FFMPEG=OFF"

    git clone --recursive https://github.com/opencv/opencv-python.git /tmp/opencv-python
    cd /tmp/opencv-python
    git checkout "${OPENCV_PYTHON_TAG}"
    git submodule update --init --recursive

    # Integrity: tags are mutable, so verify the clone resolved to the expected immutable commit (required pin,
    # validated as non-empty on the host before this container ran).
    actual_commit="$(git rev-parse HEAD)"
    if [ "${actual_commit}" != "${OPENCV_PYTHON_COMMIT}" ]; then
      echo "opencv-python commit mismatch: expected ${OPENCV_PYTHON_COMMIT}, got ${actual_commit}" >&2
      exit 1
    fi
    echo "opencv-python tag ${OPENCV_PYTHON_TAG} resolved to commit ${actual_commit}"

    "${PYBIN}/pip" install --upgrade pip
    "${PYBIN}/pip" wheel . --verbose -w /tmp/dist

    # Repair to a manylinux_2_28 wheel: bundles the non-system shared libs cv2 links into opencv_python_headless.libs/
    # and rewrites RUNPATHs. With FFmpeg off, no libav* should be pulled in.
    "${PYBIN}/pip" install auditwheel
    "${PYBIN}/python" -m auditwheel repair /tmp/dist/opencv_python_headless-*.whl \
      --plat manylinux_2_28_x86_64 -w /tmp/repaired

    repaired_wheel="$(ls /tmp/repaired/opencv_python_headless-*.whl)"

    # --- Gating verification: the rebuilt wheel must contain no FFmpeg/libav payload ---
    echo "==> Verifying no libav* is bundled in the wheel zip..."
    if "${PYBIN}/python" -m zipfile -l "${repaired_wheel}" | grep -i "libav"; then
      echo "ERROR: rebuilt wheel still bundles libav* (FFmpeg). WITH_FFMPEG=OFF did not take effect." >&2
      exit 1
    fi

    echo "==> Verifying cv2 extension has no libav* in its DT_NEEDED entries..."
    workdir="$(mktemp -d)"
    "${PYBIN}/python" -m zipfile -e "${repaired_wheel}" "${workdir}"
    for so in "${workdir}"/cv2/*.so; do
      if readelf -d "${so}" | grep -i "libav"; then
        echo "ERROR: ${so} still links libav* (FFmpeg)." >&2
        exit 1
      fi
    done
    echo "OK: no libav* found in wheel payload or cv2 NEEDED entries."

    cp "${repaired_wheel}" "/output/${WHEEL_NAME}"
  '

echo "==> Built: ${OUTPUT}"
sha256sum "${OUTPUT}"
echo "==> Commit this file to Git (tracked by LFS via .gitattributes)."
