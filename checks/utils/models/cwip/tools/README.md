# CWIP - Tools
Contains command line tools for working with the CWIP model.

The CWIP model weights (`config.json` + `model.safetensors`) live in-tree at
`checks/utils/models/cwip/checkpoints/` and are tracked via Git LFS. Run `git lfs pull` after cloning to
materialize `model.safetensors` locally. There is no longer a download-from-registry step.

## `inference.py`
Load a CWIP model saved in HuggingFace format and optionally run inference on a camera/world video pair or on dummy inputs. Supports two loader backends (`--use_hf` selects between them) and opt-in multi-GPU + memory-layout accelerators.

```bash
usage: inference.py [--model_path MODEL_PATH] [--device DEVICE]
                    [--test_inference]
                    [--camera_video_path CAMERA_VIDEO_PATH]
                    [--world_video_path WORLD_VIDEO_PATH]
                    [--output_dir OUTPUT_DIR]
                    [--batch_size BATCH_SIZE]
                    [--tp_size TP_SIZE] [--fp_size FP_SIZE]
                    [--true_cp_size TRUE_CP_SIZE] [--sequence_parallel]
                    [--channels_last] [--use_hf]
```

Arguments:
- `--model_path`: Path to the HuggingFace-format model directory (e.g., `checks/utils/models/cwip/checkpoints`); if omitted, uses the in-tree Git LFS checkpoint resolved from Bazel runfiles.
- `--device`: Device to load the model on (`cuda` by default).
- `--test_inference`: Run a quick forward pass on dummy data (if no videos provided).
- `--camera_video_path`: Path to camera video for real inference (optional).
- `--world_video_path`: Path to world video for real inference (optional).
- `--output_dir`: Directory to write visualizations from inference (optional).
- `--batch_size`: Batch size for inference to avoid OOM; reduce if running out of GPU memory (default: 10).
- `--tp_size`: Tensor-parallel world size; requires a multi-process launcher with `tp_size` ranks (default: 1).
- `--fp_size`: Frame-parallel size — scatter/gather frames across GPUs (default: 1).
- `--true_cp_size`: True context-parallel degree (Megatron CP = `fp_size × true_cp_size`); if unset, read from `config.json`.
- `--sequence_parallel`: Enable Megatron sequence parallelism; requires `--tp_size > 1`.
- `--channels_last`: Convert the loaded model + image inputs to `torch.channels_last`. Shape-independent; helps conv-heavy encoder stems on Ampere+ GPUs by ~5–15%. CUDA only.
- `--use_hf`: Load via `transformers.PreTrainedModel.from_pretrained` instead of the legacy custom loader. Requires the `transformers` package (already declared as a Bazel dep of the `cwip` py_library). Both backends consume the same on-disk layout (`config.json` + `model.safetensors`).

Make sure to source the `tools/env_setup.sh` script to setup the build environment before running the inference script:
```bash
. tools/env_setup.sh  # Note the whitespace between the . and the filepath
```
For details on environment setup, please refer to the [Getting Started Guide](../../../../../docs/getting_started.md). NOTE that you may need to restart docker to make some changes to take effect.
```bash
docker stop cosmos_eval && docker rm cosmos_eval
```

Examples (Bazel):
- Use the in-tree Git LFS checkpoint (resolved automatically from runfiles):
```bash
dazel run //checks/utils/models/cwip/tools:inference -- \
  --device cuda \
  --test_inference
```

- Point at an explicit checkpoint directory:
```bash
dazel run //checks/utils/models/cwip/tools:inference -- \
  --model_path checks/utils/models/cwip/checkpoints \
  --device cuda \
  --test_inference
```

- Run on a video pair:
```bash
cd /path/to/cosmos_evaluator/repository
PATH_TO_REPO=$(pwd)
dazel run //checks/utils/models/cwip/tools:inference -- \
  --model_path ${PATH_TO_REPO}/checks/utils/models/cwip/checkpoints \
  --device cuda \
  --world_video_path ${PATH_TO_REPO}/checks/sample_data/0d21d408-ceca-4af6-9c4b-4f6f78ee7459_1727936028200000_0.mp4 \
  --camera_video_path ${PATH_TO_REPO}/checks/sample_data/0d21d408-ceca-4af6-9c4b-4f6f78ee7459_1727936028200000_rgb.mp4 \
  --output_dir $(pwd)/tmp/cwip_inference
```

- **HuggingFace `transformers` loader** (`--use_hf`): route the load through `CWIPInference.from_pretrained` (which calls `transformers.PreTrainedModel.from_pretrained` under the hood) instead of the legacy custom loader. Useful for smoke-testing the HF integration path that ships when the model is published to the Hub.
```bash
dazel run //checks/utils/models/cwip/tools:inference -- \
  --device cuda \
  --test_inference \
  --use_hf
```

- **`channels_last` memory-layout accelerator**: opt-in, CUDA-only, shape-independent. Stacks with `--use_hf`.
```bash
dazel run //checks/utils/models/cwip/tools:inference -- \
  --device cuda \
  --test_inference \
  --channels_last
```

- **Multi-GPU inference** (TP, FP, true CP) needs a multi-process launcher that sets distributed environment variables (`RANK`, `WORLD_SIZE`, `LOCAL_RANK`, etc.). The examples in `inference.py` use `torchrun --nproc_per_node=N`; `dazel run` typically starts a single process, so prefer `torchrun` (on host or in Docker) or another launcher (e.g. Slurm) that wires the same env. Flags: `--tp_size`, `--fp_size`, `--true_cp_size`, `--sequence_parallel`.

Behavior:
- Loads the CWIP model from `--model_path` (or the in-tree Git LFS checkpoint resolved from runfiles when omitted), prints model information and a detailed model summary.
- Loader backend: by default uses `CWIPInference.from_hf_format` (legacy custom loader; reads `config.json` + `model.safetensors` directly, no `transformers` import). Pass `--use_hf` to route through `CWIPInference.from_pretrained` (thin wrapper around `transformers.PreTrainedModel.from_pretrained`).
- TF32 fast path for residual fp32 matmuls is enabled unconditionally at startup via `torch.set_float32_matmul_precision("high")` (shape-independent and lossless for the bf16/fp16 model).
- If `--channels_last` is set on CUDA, converts the model to channels-last memory format and reshapes forward-pass image inputs to match. No-op on CPU.
- If videos are provided, preprocesses them, runs a forward pass, and writes visualizations to `--output_dir`.
- If `--test_inference` is set and no videos are provided, performs a dummy forward pass to verify the setup.

Visualization outputs (`--output_dir`, video mode only):

When both `--camera_video_path` and `--world_video_path` are passed, `inference.py` calls `CWIPInference.create_inference_visualizations(..., similarity_plots="radial", save_patch_data_dumps=False)` and writes seven files into `--output_dir`. The `_iter_NNNNNN` suffix is the iteration index (`000000` for one-shot CLI runs). Video encoding uses NVIDIA NVENC when available and falls back to CPU otherwise.

| File | Format | Layout |
|---|---|---|
| `similarity_radial_iter_*.png` | 10×10 inch polar plot | One point per frame pair on a circle (angle = frame index, radius = `cos_sim + 1` so it stays in `[0, 2]`). Points colored by raw cosine similarity on a `coolwarm` colormap, connected by a line and filled to the centre. Diagonal `(camera_i, world_i)` only — the off-diagonal similarity matrix is not rendered when `similarity_plots="radial"`. |
| `tiled_video_iter_*.mp4` | 2×2 grid video (3×2 when `camera_patch_features` is present) | Top row: camera frame, world frame. Bottom row: PCA-colorized last-layer spatial features for camera and world streams. The 3×2 variant adds a third row showing camera patch-classifier features. |
| `combined_patch_vis_iter_*.mp4` | 3×3 grid video (when both similarity and object-type heads ran; otherwise 2×3 or 2×2) | Rows 1–2 follow the 2×3 schema: row 1 = (camera, camera + similarity overlay, camera + object-type overlay); row 2 = (world, similarity prediction RGB, object-type prediction RGB). Row 3 is the **mask trio**: (camera × `MATCH+EXTRA` mask, the mask itself in grayscale, object-type prediction × mask) — "what type lives in each predicted-object pixel, weighted by confidence". |
| `class_percentage_radial_iter_*.png` | 12×12 inch polar plot | One closed curve per similarity class (`DONT_CARE`, `MATCH`, `WRONG`, `EXTRA`, `MISSING`); angle = frame index, radius = class percentage for that frame. Each class colored per `PatchSimilarityType2Color`. Average percentage shown in the legend. |
| `class_pixel_count_radial_iter_*.png` | 12×12 inch polar plot | Same radial layout as the percentage plot, but radius is the absolute per-class pixel count per frame (axis upper bound rounded up to the next hundred). |
| `detailed_patch_similarity_vis_iter_*.mp4` | 3×3 grid video | One subplot per similarity class (5 classes) plus camera/world reference frames, each showing the per-pixel probability map (sigmoid by default) over time. Subplot resolution defaults to 1280×720, dialed down to 640×360 when the layout would otherwise exceed NVENC's 4096×2160 limit. |
| `detailed_patch_type_vis_iter_*.mp4` | 5×6 grid video (30 tiles, fixed) | Row 1 = (camera, world, argmax overlay, class-0 prob, class-1 prob, class-2 prob); rows 2–5 = remaining per-class probability maps and empty padding. The exact class count is `patch_type_logits.shape[1]`, which depends on `object_type_class_mapping`: **18 for `v4`** (the bundled v1.0.1 checkpoint). Padding tiles are blank when the model has fewer than 23 classes. To stay within NVENC's 4096×2160 limit at this grid size, the per-subplot resolution is fixed at 640×360. |

Notes:
- GPU (`cuda`) is recommended and used by default when available.
- When `--model_path` is omitted, the in-tree Git LFS checkpoint at `checks/utils/models/cwip/checkpoints/` is used (resolved from Bazel runfiles). Run `git lfs pull` after cloning to ensure `model.safetensors` is materialized.
- When using `--model_path`, you can point to any local HuggingFace-format checkpoint directory.
