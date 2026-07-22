# Third-Party Dependencies

This directory contains external third-party repositories and libraries used by Cosmos Evaluator, along with the
`http_archive` module extension that fetches them.

## Fetched archives

These are pulled at build time by the `http_archive` extension declared in [`MODULE.bazel`](../MODULE.bazel); each has a
corresponding `BUILD.<name>` file in this directory that exposes the relevant subset of the upstream code as Bazel
targets. `Version` is the upstream commit pinned in `MODULE.bazel`.

| Name | Source | Version | Description |
|------|--------|---------|-------------|
| **cosmos_drive_dreams_toolkits** | [nv-tlabs/Cosmos-Drive-Dreams](https://github.com/nv-tlabs/Cosmos-Drive-Dreams/tree/main/cosmos-drive-dreams-toolkits) | `908ba8f6` | Toolkits for Cosmos-Drive-Dreams, Cosmos-Transfer1, and Cosmos-Transfer2, working with RDS-HQ format data |
| **detectron2** | [facebookresearch/detectron2](https://github.com/facebookresearch/detectron2/tree/a1ce2f956a1d2212ad672e3c47d53405c2fe4312) | `a1ce2f95` | Subset of Detectron2 used by the object check — lazy/instantiate config helpers (`config/`) and the `file_io` + `registry` utilities (`utils/`) |
| **perception_models** | [facebookresearch/perception_models](https://github.com/facebookresearch/perception_models/tree/430a0121bd30e92df635bd59f724b2c52aa5bdd7) | `430a0121` | Perception Encoder (PE) vision encoder (`core/vision_encoder`: `config.py`, `pe.py`, `rope.py`) used by the CWIP model |

## Vendored archives

Unlike the entries above, these are checked into the repository directly rather than fetched by `http_archive`.

| Path | Source | Version | Description |
|------|--------|---------|-------------|
| [`ffmpeg/`](ffmpeg/) | Prebuilt FFmpeg (LGPL build with NVENC + OpenH264) | `8.1.2` (linux/amd64) | `ffmpeg-8.1.2-lgpl-nvenc-openh264-linux-amd64.tar.gz`, exposed via the `ffmpeg_lgpl_tar` filegroup; `tar.sh` is a helper `sh_binary` for repackaging |
| [`opencv/`](opencv/) | Custom-built `opencv-python-headless` (`-DWITH_FFMPEG=OFF`) | `4.13.0.92+noffmpeg` (cp313, linux/amd64) | `opencv_python_headless-4.13.0.92+noffmpeg-cp313-cp313-manylinux_2_28_x86_64.whl`, extracted into the `@opencv_python_headless` repo by the `local_wheel` extension and exposed as the `opencv_python_headless` `py_library` via `BUILD.opencv`; `build_wheel.sh` rebuilds it. Strips the bundled FFmpeg from `cv2` (keeps all image ops; `VideoCapture`/`VideoWriter` lose the FFmpeg backend — callers use the vendored ffmpeg binary instead) |

## `http_archive.bzl`

Module extension that wraps Bazel's stock `http_archive` repository rule with one extra capability: the `netrc`
attribute is resolved at fetch time, expanding `~` to the user's home directory. This is needed for archives whose
download URL requires netrc-based auth from a credentials file under `$HOME` (e.g. private GitLab archives).

## Conventions

1. Add an `http_archive.archive(...)` entry under the `http_archive` extension in [`MODULE.bazel`](../MODULE.bazel).
   * Set [`strip_prefix`](https://bazel.build/rules/lib/repo/http#http_archive-strip_prefix) to the deepest directory in
     the upstream archive that contains all the code we need (so we only pull the minimum subset).
   * Set [`add_prefix`](https://bazel.build/rules/lib/repo/http#http_archive-add_prefix) to
     `third_party/<repo_name>/path/to/deepest/directory`. If `<repo_name>` is redundant with the name of a root-level
     subdirectory in the upstream archive (e.g. `detectron2/detectron2`), drop it from `add_prefix`.
2. Author a `BUILD.<repo_name>` file in this directory exposing the third-party code as Bazel targets.
3. Set the [`imports`](https://bazel.build/reference/be/python#py_library.imports) attribute on `py_library` targets so
   internal `import` statements inside the third-party code resolve correctly.
