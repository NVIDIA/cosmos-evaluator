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

"""
CWIP Model Inference Script

This script loads a CWIP model from HuggingFace format and runs inference on either
dummy data or real camera/world video pairs.

Example Usage:

1. Load model and run test inference with dummy data:
   python checks/utils/models/cwip/tools/inference.py \
       --model_path /path/to/hf_model \
       --device cuda \
       --test_inference

2. Run inference on actual camera and world videos:
   python checks/utils/models/cwip/tools/inference.py \
       --model_path /path/to/hf_model \
       --device cuda \
       --camera_video_path /path/to/camera_video.mp4 \
       --world_video_path /path/to/world_video.mp4 \
       --output_dir /path/to/output

3. Use default model path from Bazel runfiles (in-tree Git LFS checkpoint):
   python checks/utils/models/cwip/tools/inference.py \
       --device cuda \
       --test_inference

4. Load model on CPU:
   python checks/utils/models/cwip/tools/inference.py \
       --model_path /path/to/hf_model \
       --device cpu \
       --test_inference

5. Multi-GPU inference with tensor parallelism (TP=2):
   torchrun --nproc_per_node=2 checks/utils/models/cwip/tools/inference.py \
       --model_path /path/to/hf_model \
       --tp_size 2 \
       --test_inference

6. Multi-GPU inference with TP=4 and frame parallelism (FP=2):
   torchrun --nproc_per_node=8 checks/utils/models/cwip/tools/inference.py \
       --model_path /path/to/hf_model \
       --tp_size 4 \
       --fp_size 2 \
       --test_inference

7. Multi-GPU inference with FP=4 and true CP=2 (Megatron CP = FP x CP; PatchFormer shards patches + gather attention):
   torchrun --nproc_per_node=8 checks/utils/models/cwip/tools/inference.py \
       --model_path /path/to/hf_model \
       --fp_size 4 \
       --true_cp_size 2 \
       --test_inference
"""

import argparse
from collections.abc import Callable
import json
import logging
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Any

import torch
import torch.distributed as dist
from torchinfo import summary

from checks.utils.models.cwip.cwip import CWIPInference
from checks.utils.models.cwip.modules import parallelism as parallelism_module
from checks.utils.models.cwip.modules.parallelism import initialize_model_parallel
from checks.utils.models.cwip.tools.batch_utils import merge_batch_outputs
from checks.utils.models.cwip.visualization import image_video_utils

_get_runfiles_path: Callable[..., Any] | None = None
try:
    from utils.bazel import get_runfiles_path as _get_runfiles_path
except ImportError:
    pass

get_runfiles_path = _get_runfiles_path

logger = logging.getLogger(__name__)


def _print_inference_success_summary(output_batch: dict, *, label: str) -> None:
    """Log a success banner and key tensor shapes from a forward output dictionary.

    Args:
        output_batch: Mapping from :meth:`~checks.utils.models.cwip.cwip.CWIPInference.forward` (after any batch merge).
            Must include ``camera_global_features``, ``world_global_features``, ``camera_spatial_features_list``, and
            ``world_spatial_features_list``. Optionally includes ``patch_similarity_logits`` or ``patch_type_logits``
            when present.
        label: Text inserted after the checkmark (e.g. ``\"Inference\"`` or ``\"Test inference\"``).

    Returns:
        ``None``. Side effect: writes INFO lines via :mod:`logging`.
    """
    logger.info("\n✅ %s successful!", label)
    logger.info("  Camera global features shape: %s", output_batch["camera_global_features"].shape)
    logger.info("  World global features shape: %s", output_batch["world_global_features"].shape)
    logger.info(
        "  Camera spatial list last element shape: %s",
        output_batch["camera_spatial_features_list"][-1].shape,
    )
    logger.info(
        "  World spatial list last element shape: %s",
        output_batch["world_spatial_features_list"][-1].shape,
    )
    if output_batch.get("patch_similarity_logits") is not None:
        logger.info("  Patch logits shape: %s", output_batch["patch_similarity_logits"].shape)
    elif output_batch.get("patch_type_logits") is not None:
        logger.info("  Patch logits shape: %s", output_batch["patch_type_logits"].shape)


def _print_gpu_memory_usage(label: str = "after first batch") -> None:
    """Log GPU memory stats if CUDA is available.

    Args:
        label: Descriptive context string inserted into the output header (e.g. ``\"after first batch\"``).

    Returns:
        ``None``. Side effect: INFO logs for allocated, reserved, and max allocated memory (MB)
        when ``torch.cuda.is_available()``; otherwise no-op.
    """
    if not torch.cuda.is_available():
        return
    torch.cuda.synchronize()
    allocated_mb = torch.cuda.memory_allocated() / 1024**2
    reserved_mb = torch.cuda.memory_reserved() / 1024**2
    max_allocated_mb = torch.cuda.max_memory_allocated() / 1024**2
    logger.info("\nGPU Memory Usage (%s):", label)
    logger.info("  Allocated: %.2f MB", allocated_mb)
    logger.info("  Reserved:  %.2f MB", reserved_mb)
    logger.info("  Max Allocated: %.2f MB", max_allocated_mb)


def run_loaded_model_inference(
    model: CWIPInference,
    *,
    test_inference: bool = False,
    camera_video_path: str | None = None,
    world_video_path: str | None = None,
    output_dir: str | None = None,
    batch_size: int = 4,
    fp_size: int = 1,
) -> None:
    """Run inference on real video pairs or on synthetic tensors (test mode).

    Uses the device of ``model`` parameters (e.g. ``cuda:{local_rank}`` under ``torchrun``). When frame parallelism is
    active (``fp_world > 1``), each batch splits inputs with
    :func:`~checks.utils.models.cwip.modules.parallelism.split_tensor_for_fp`, runs
    :meth:`~checks.utils.models.cwip.cwip.CWIPInference.forward`, gathers with
    :func:`~checks.utils.models.cwip.modules.parallelism.gather_features_from_fp`, then trims FP padding. Video mode
    runs rank-0 visualization when distributed.

    Args:
        model: Loaded :class:`~checks.utils.models.cwip.cwip.CWIPInference` instance.
        test_inference: If True and no video paths are set, run one forward on random tensors sized to
            ``model.image_size``.
        camera_video_path: Path to the camera RGB (or equivalent) video; paired with ``world_video_path`` for video
            mode. Both must be set to enable video mode.
        world_video_path: Path to the world/scene video.
        output_dir: Directory for :meth:`~checks.utils.models.cwip.cwip.CWIPInference.create_inference_visualizations`
            (video mode, rank 0).
        batch_size: Number of frames per forward in video mode (chunked to limit memory).
        fp_size: CLI frame-parallel degree (must be ``>= 1``); used as dummy batch size in test mode (at least one frame
            per FP rank when ``fp_world > 1``).

    Returns:
        ``None``. Side effects: prints logs; may write files under ``output_dir`` on rank 0.
    """
    if fp_size < 1:
        raise ValueError(f"fp_size must be >= 1, got {fp_size}")
    device = str(next(model.parameters()).device)
    is_distributed = dist.is_initialized() and dist.get_world_size() > 1
    try:
        fp_world = parallelism_module.get_frame_parallel_world_size()
        fp_rank = parallelism_module.get_frame_parallel_rank()
    except (RuntimeError, AttributeError):
        fp_world, fp_rank = 1, 0

    if camera_video_path and world_video_path:
        print("\nRunning inference on provided videos...")
        print(f"  Camera video: {camera_video_path}")
        print(f"  World video: {world_video_path}")
        model.eval()

        # Preprocess videos
        print("\nPreprocessing videos...")
        video_data = image_video_utils.preprocess_world_camera_video_pair(
            world_video_path=world_video_path,
            camera_video_path=camera_video_path,
            num_frames=-1,  # Use all frames
            transform=None,  # Model will apply its own transform
            sample_method="uniform",
            verbose=True,
        )

        camera_video = video_data["camera_video"].to(device)  # (N, C, H, W)
        world_video = video_data["world_video"].to(device)  # (N, C, H, W)
        num_frames = video_data["num_frames"]

        # Full video on device for visualization (merged outputs are full-sequence on this rank)
        data_batch = {
            "camera_image": camera_video,
            "world_image": world_video,
        }

        print(f"\nProcessed {num_frames} frames")
        print(f"  Camera video shape: {camera_video.shape}")
        print(f"  World video shape: {world_video.shape}")

        # Run inference in batches to avoid OOM
        print(f"\nRunning inference on {num_frames} frames (batch_size={batch_size})...")
        if fp_world > 1:
            print(
                f"  Frame parallelism: FP world_size={fp_world}, this FP rank={fp_rank}. "
                f"Each rank runs the same loop but forwards only a 1/{fp_world} slice per batch "
                f"(see 'local forward' below); duplicate lines are one per GPU process."
            )

        with torch.no_grad():
            inference_start_time = time.time()

            # Process frames in batches
            all_outputs = []
            for i in range(0, num_frames, batch_size):
                end_idx = min(i + batch_size, num_frames)
                chunk_n = end_idx - i
                cam_chunk = camera_video[i:end_idx]
                world_chunk = world_video[i:end_idx]
                if fp_world > 1:
                    cam_chunk, real_start, real_end = parallelism_module.split_tensor_for_fp(
                        cam_chunk, return_indices=True
                    )
                    world_chunk_split = parallelism_module.split_tensor_for_fp(world_chunk)
                    assert isinstance(world_chunk_split, torch.Tensor)
                    world_chunk = world_chunk_split
                batch_output = model.forward(camera_image=cam_chunk, world_image=world_chunk)
                if fp_world > 1:
                    batch_output = parallelism_module.gather_features_from_fp(batch_output)
                model.trim_output_to_num_frames(batch_output, chunk_n)
                all_outputs.append(batch_output)
                local_n = int(cam_chunk.shape[0])
                if fp_world > 1:
                    if real_start < real_end:
                        g0, g1 = i + real_start, i + real_end - 1
                        idx_part = f"real global frame indices on this rank: {g0}-{g1}"
                    else:
                        idx_part = "FP padding only on this rank (no real frames)"
                    print(
                        f"  [FP rank {fp_rank}/{fp_world}] window {i}-{end_idx - 1} ({chunk_n} real frames); "
                        f"forward batch rows: {local_n}; {idx_part}"
                    )
                else:
                    print(f"  Processed frames {i}-{end_idx - 1} ({chunk_n} frames)")

                # Log GPU memory usage after first batch (no-op if CUDA unavailable)
                if i == 0:
                    _print_gpu_memory_usage("after first batch")

            # Merge all batch outputs from this rank
            output_batch = merge_batch_outputs(all_outputs)

            inference_time = time.time() - inference_start_time
            print(f"Model inference time: {inference_time:.3f}s")

            # Sync before rank-0-only work: avoids NCCL peers diverging while one rank runs long CPU/GPU visualization,
            # and ensures non-zero ranks do not exit and tear down the process group early.
            if is_distributed:
                dist.barrier()

            # Only rank 0 creates visualizations.
            # HF inference is a deployment artifact; we only emit the 7 outputs
            # the user opted into:
            #   - similarity_radial_iter_*.png            (Step 1, radial-only)
            #   - tiled_video_iter_*.mp4                  (Step 2)
            #   - combined_patch_vis_iter_*.mp4           (Step 3)
            #   - class_percentage_radial_iter_*.png      (Step 3)
            #   - class_pixel_count_radial_iter_*.png     (Step 3)
            #   - detailed_patch_similarity_vis_iter_*.mp4 (Step 4)
            #   - detailed_patch_type_vis_iter_*.mp4       (Step 4)
            if not is_distributed or dist.get_rank() == 0:
                model.create_inference_visualizations(
                    output_batch=output_batch,
                    data_batch=data_batch,
                    output_dir=output_dir or "",
                    iteration=0,
                    similarity_plots="radial",
                    save_patch_data_dumps=False,
                )

            if is_distributed:
                dist.barrier()

        _print_inference_success_summary(output_batch, label="Inference")

    elif test_inference:
        print("\nRunning test inference on dummy data...")
        model.eval()

        # Create dummy inputs — use fp_size frames so each rank gets at least 1
        test_batch_size = fp_size
        # model.image_size is always normalized to an (H, W) tuple in CWIPInference.__init__.
        img_h, img_w = model.image_size

        dummy_camera = torch.randn(test_batch_size, 3, img_h, img_w, dtype=model.precision, device=device)
        dummy_world = torch.randn(test_batch_size, 3, img_h, img_w, dtype=model.precision, device=device)
        if fp_world > 1:
            dummy_camera_split = parallelism_module.split_tensor_for_fp(dummy_camera)
            assert isinstance(dummy_camera_split, torch.Tensor)
            dummy_camera = dummy_camera_split
            dummy_world_split = parallelism_module.split_tensor_for_fp(dummy_world)
            assert isinstance(dummy_world_split, torch.Tensor)
            dummy_world = dummy_world_split

        with torch.no_grad():
            inference_start_time = time.time()
            output_batch = model.forward(camera_image=dummy_camera, world_image=dummy_world)
            if fp_world > 1:
                output_batch = parallelism_module.gather_features_from_fp(output_batch)
            model.trim_output_to_num_frames(output_batch, test_batch_size)

            inference_time = time.time() - inference_start_time
            print(f"Model inference time: {inference_time:.3f}s")

            # Log GPU memory usage after first batch (no-op if CUDA unavailable)
            _print_gpu_memory_usage("after first batch")

        _print_inference_success_summary(output_batch, label="Test inference")


def load_from_hf_format(
    model_path: str | Path | None = None,
    device: str = "cuda",
    tp_size: int = 1,
    fp_size: int = 1,
    true_cp_size: int | None = None,
    sequence_parallel: bool = False,
    channels_last: bool = False,
    use_hf: bool = False,
) -> CWIPInference:
    """Load a :class:`~checks.utils.models.cwip.cwip.CWIPInference` checkpoint from HuggingFace layout.

    Portable path: reads ``config.json`` and ``model.safetensors`` (or sharded index) under ``model_path`` without
    Hydra. When ``tp_size``, ``fp_size``, or ``true_cp_size`` imply multi-GPU use, initializes ``torch.distributed`` and
    Megatron parallel state before loading.

    Always-on accelerator: TF32 fast path for residual fp32 matmuls is enabled via
    ``torch.set_float32_matmul_precision("high")`` -- shape-independent and lossless for the bf16 model. The
    ``channels_last`` flag is opt-in and also shape-independent (no recompile cost when the input ``(H, W)`` changes).

    Args:
        model_path: Directory containing ``config.json`` and weights. If ``None`` or blank, resolves the in-tree
            Git LFS checkpoint from Bazel runfiles (requires Bazel test utils helper).
        device: Requested device (``\"cuda\"``, ``\"cpu\"``, or ``\"cuda:N\"``). Under multi-GPU init, overridden to
            ``cuda:{LOCAL_RANK}``.
        tp_size: Tensor-parallel world size (Megatron TP). Checkpoint tensors are sharded per rank when ``tp_size > 1``.
        fp_size: Frame-parallel size (scatter/gather frames along the FP process group).
        true_cp_size: True context-parallel degree (PatchFormer patch-token sharding). Megatron
            ``context_parallel_size`` is ``fp_size * true_cp_size``. If ``None``, reads ``true_context_parallel_size``
            from ``config.json`` (default ``1``).
        sequence_parallel: Enables Megatron sequence parallelism when ``tp_size > 1``.
        channels_last: If True, convert the loaded model to ``torch.channels_last`` memory format and have ``forward``
            reshape its 4-D image inputs to match. Typically helps conv-heavy image-encoder stems on Ampere+ by 5--15%.
            Works with any input shape.
        use_hf: If True, load via :meth:`CWIPInference.from_pretrained` -- the thin wrapper around
            :meth:`transformers.PreTrainedModel.from_pretrained` (HF Hub repo IDs, ``revision``, ``cache_dir``,
            ``device_map``, etc. all supported). If False (default), use the legacy :meth:`CWIPInference.from_hf_format`
            custom loader, which does not require ``transformers`` to be installed. Both loaders consume the same
            on-disk layout (``config.json`` + ``model.safetensors``).

    Returns:
        A :class:`~checks.utils.models.cwip.cwip.CWIPInference` module with weights loaded on the resolved device. Also
        prints memory, architecture info, and an optional ``torchinfo`` summary on single-process runs.
    """
    if fp_size < 1:
        raise ValueError(f"fp_size must be >= 1, got {fp_size}")

    # TF32 is shape-independent and lossless for bf16/fp16 inference. Apply unconditionally before any matmul-heavy work
    # (model construction below touches Linear init / Xavier init, which run in fp32).
    torch.set_float32_matmul_precision("high")

    # Resolve the model path first, before reading ``config.json`` below, so that an unset ``--model_path`` (which
    # falls back to the in-tree Git LFS checkpoint) still contributes ``true_context_parallel_size`` to the parallelism
    # setup instead of being silently forced to 1.
    if model_path is None or not str(model_path).strip():
        if get_runfiles_path is None:
            raise FileNotFoundError(
                "No --model_path provided and Bazel runfiles helper not available. Please pass --model_path explicitly."
            )
        # The CWIP model weights live in-tree at ``checks/utils/models/cwip/checkpoints/`` (tracked via Git LFS) and
        # are exposed through the ``//checks/utils/models/cwip/checkpoints:cwip_model`` filegroup, mirroring the
        # SegFormer pattern. This matches the sibling lookup in
        # ``checks/objects/single_view/object_processor_static.py``.
        cwip_model = get_runfiles_path("checks/utils/models/cwip/checkpoints/model.safetensors")
        if cwip_model is None:
            raise FileNotFoundError(
                "Could not resolve model.safetensors in Bazel runfiles. Please pass --model_path explicitly."
            )

        model_path = Path(cwip_model).parent
    else:
        # Resolve relative paths - try multiple strategies
        model_path_str = str(model_path)
        if not os.path.isabs(model_path_str):
            # Strategy 1: Try resolving through runfiles
            try:
                resolved = get_runfiles_path(model_path_str) if get_runfiles_path else None
                if resolved and os.path.exists(resolved):
                    model_path = Path(resolved)
                else:
                    # Strategy 2: Try relative to workspace root (BUILD_WORKSPACE_DIRECTORY env var)
                    workspace_root = os.environ.get("BUILD_WORKSPACE_DIRECTORY")
                    if workspace_root:
                        abs_path = os.path.join(workspace_root, model_path_str)
                        if os.path.exists(abs_path):
                            model_path = Path(abs_path)
                        else:
                            # Strategy 3: Try as absolute path from current working directory
                            model_path = Path(model_path_str).resolve()
                    else:
                        # Strategy 4: Try as absolute path from current working directory
                        model_path = Path(model_path_str).resolve()
            except (OSError, TypeError, ValueError) as exc:
                # Fallback: resolve relative to current directory (path / runfiles edge cases)
                logger.warning(
                    "Relative model path resolution failed; using workspace/cwd fallback: %s",
                    exc,
                )
                workspace_root = os.environ.get("BUILD_WORKSPACE_DIRECTORY") or os.getcwd()
                abs_path = os.path.join(workspace_root, model_path_str)
                if os.path.exists(abs_path):
                    model_path = Path(abs_path)
                else:
                    model_path = Path(model_path_str).resolve()
        else:
            model_path = Path(model_path_str)

    # Resolve true_cp_size from config.json if not explicitly provided
    if true_cp_size is None and model_path is not None:
        config_json_path = Path(model_path) / "config.json"
        if config_json_path.exists():
            with open(config_json_path, "r") as f:
                saved_config = json.load(f)
            true_cp_size = saved_config.get("true_context_parallel_size", 1)
    if true_cp_size is None:
        true_cp_size = 1

    # Megatron's context_parallel_size = FP x true_CP
    megatron_cp_size = fp_size * true_cp_size

    # Initialize multi-GPU parallelism if requested
    if tp_size > 1 or fp_size > 1 or true_cp_size > 1 or sequence_parallel:
        # Fail fast with a clear message when parallelism is requested but CUDA is unavailable or the user asked for
        # CPU. ``dist.init_process_group(backend="nccl")`` and ``torch.cuda.set_device(...)`` below would otherwise
        # raise opaque NCCL/CUDA errors.
        if device == "cpu" or not torch.cuda.is_available():
            raise RuntimeError(
                "Multi-GPU parallelism was requested "
                f"(tp_size={tp_size}, fp_size={fp_size}, true_cp_size={true_cp_size}, "
                f"sequence_parallel={sequence_parallel}) but "
                + ("--device=cpu was specified" if device == "cpu" else "CUDA is not available")
                + ". Enable CUDA or set all parallelism sizes to 1 (and sequence_parallel=False)."
            )
        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        global_rank = dist.get_rank()
        # Prefer torchrun's LOCAL_RANK so each process binds to the correct GPU when global rank ordering differs from
        # local device index (multi-node / some launchers).
        local_rank = int(os.environ.get("LOCAL_RANK", str(global_rank)))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"

        initialize_model_parallel(
            tensor_model_parallel_size=tp_size,
            context_parallel_size=megatron_cp_size,
            sequence_parallel=sequence_parallel,
        )
        parallelism_module.sync_from_megatron(
            frame_parallel_size=fp_size,
            true_context_parallel_size=true_cp_size,
        )
        print(
            f"[Rank {global_rank} local {local_rank}] Initialized parallelism: TP={tp_size}, FP={fp_size}, "
            f"True CP={true_cp_size} (Megatron CP; PatchFormer token shard + gather), SP={sequence_parallel}"
        )

    if use_hf:
        if not hasattr(CWIPInference, "from_pretrained"):
            raise RuntimeError(
                "--use_hf requires the `transformers` library to be importable. "
                "Run via Bazel (the cwip py_library lists transformers as a dep) "
                "or `pip install transformers` in your environment."
            )
        print(f"Loading CWIP model via transformers.PreTrainedModel.from_pretrained: {model_path}")
        # `low_cpu_mem_usage=False` so HF instantiates real (non-meta) modules under the active Megatron parallel state.
        # `channels_last` is applied below, after `.to(device)`, so we don't pass it to `from_pretrained`.
        model = CWIPInference.from_pretrained(str(model_path), low_cpu_mem_usage=False)
        model = model.to(device)
    else:
        print(f"Loading CWIP model from HuggingFace format: {model_path}")
        # Custom loader: reads config.json + safetensors directly; no `transformers` import.
        model = CWIPInference.from_hf_format(model_path=str(model_path), device=device)

    # Check if model is bfloat16 and GPU doesn't support it - convert to float16
    if device.startswith("cuda") and model.precision == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        print("⚠️  Model is bfloat16 but GPU does not support BF16. Converting to float16...")
        model = model.half()
        print(f"  Converted model precision: {model.precision}")

    # Opt-in accelerator: channels_last is a pure memory-layout change on the existing parameter tensors.
    # Shape-independent; safe under dynamic shapes.
    if channels_last:
        if not device.startswith("cuda"):
            print("⚠️  --channels_last requested but device is not CUDA; skipping.")
        else:
            model.to(memory_format=torch.channels_last)
            model._use_channels_last = True

    print(f"✅ Successfully loaded model from: {model_path}")

    # Print GPU memory usage after loading
    if device.startswith("cuda"):
        _print_gpu_memory_usage("after model load")

    # Print model info
    print("\nModel information:")
    print(f"  Precision: {model.precision}")

    # Handle image_size as either int or tuple/list
    if isinstance(model.image_size, (tuple, list)):
        img_h, img_w = model.image_size
    else:
        img_h = img_w = model.image_size
    print(f"  Image size: {img_h}x{img_w}")

    print(f"  Camera encoder output dim: {model.camera.output_dim}")
    print(f"  World encoder output dim: {model.world.output_dim}")
    if model.patch_classifier:
        print("  Patch classifier: Present")

    # Print model summary (skip for multi-GPU — torchinfo runs a forward pass that conflicts with distributed process
    # groups)
    is_distributed = dist.is_initialized() and dist.get_world_size() > 1
    if not is_distributed:
        print("\nModel Summary:")
        print("-" * 80)
        try:
            print(
                summary(
                    model,
                    input_data=[
                        torch.randn(1, 3, img_h, img_w, dtype=model.precision, device=device),
                        torch.randn(1, 3, img_h, img_w, dtype=model.precision, device=device),
                    ],
                    depth=5,
                    col_names=["output_size", "num_params", "trainable"],
                    row_settings=["var_names"],
                    verbose=0,
                )
            )
        except Exception as e:  # noqa: BLE001 - torchinfo summary is cosmetic; log and continue
            print(f"Could not print model summary: {e}")
    else:
        print("\nModel Summary: skipped (multi-GPU mode)")
        print(f"  Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    return model


class CustomFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter):
    """``argparse`` help formatter: show argument defaults and keep the epilog (examples) verbatim."""


def main() -> None:
    """CLI entrypoint: parse arguments, call :func:`load_from_hf_format`, then :func:`run_loaded_model_inference`.

    On uncaught exceptions, prints the traceback and exits with status 1. Destroys the process group in ``finally`` when
    distributed was initialized.

    Returns:
        ``None`` (process exit code conveys success or failure).
    """
    if not logging.root.handlers:
        logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="Loads CWIP model from HuggingFace format and runs inference",
        formatter_class=CustomFormatter,
        epilog=__doc__,
    )

    parser.add_argument(
        "--model_path",
        type=str,
        required=False,
        default=None,
        help="Path to HuggingFace format model directory (uses in-tree Git LFS checkpoint runfiles if not provided)",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device to load model on")
    parser.add_argument(
        "--test_inference",
        action="store_true",
        help="Run test inference after loading (uses dummy data if no videos provided)",
    )
    parser.add_argument("--camera_video_path", type=str, default=None, help="Path to camera video file")
    parser.add_argument("--world_video_path", type=str, default=None, help="Path to world video file")
    parser.add_argument("--output_dir", type=str, default=None, help="Path to output directory")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=10,
        help="Batch size for inference to avoid OOM (reduce if running out of GPU memory)",
    )
    parser.add_argument(
        "--tp_size",
        type=int,
        default=1,
        help="Tensor parallelism size (use with torchrun --nproc_per_node=N)",
    )
    parser.add_argument(
        "--fp_size",
        type=int,
        default=1,
        help="Frame parallelism size — scatter/gather frames across GPUs (use with torchrun --nproc_per_node=N)",
    )
    parser.add_argument(
        "--true_cp_size",
        type=int,
        default=None,
        help=(
            "True context-parallel degree (Megatron CP = fp_size x this). "
            "PatchFormer shards patch tokens and uses gather+SDPA attention. "
            "If not set, reads from config.json."
        ),
    )
    parser.add_argument(
        "--sequence_parallel",
        action="store_true",
        help="Enable sequence parallelism (requires TP > 1)",
    )
    parser.add_argument(
        "--channels_last",
        action="store_true",
        help=(
            "Convert model and image inputs to channels_last memory format. "
            "Helps conv-heavy image-encoder stems on Ampere+ GPUs (~5-15%); "
            "shape-independent and safe under CWIP's dynamic-shape regime."
        ),
    )
    parser.add_argument(
        "--use_hf",
        action="store_true",
        help=(
            "Load the model via transformers.PreTrainedModel.from_pretrained instead of "
            "the legacy custom loader. Requires `transformers` to be installed. The two "
            "paths consume the same on-disk format (config.json + model.safetensors)."
        ),
    )

    args = parser.parse_args()

    if args.fp_size < 1:
        parser.error(f"--fp_size must be >= 1, got {args.fp_size}")

    try:
        model = load_from_hf_format(
            model_path=args.model_path,
            device=args.device,
            tp_size=args.tp_size,
            fp_size=args.fp_size,
            true_cp_size=args.true_cp_size,
            sequence_parallel=args.sequence_parallel,
            channels_last=args.channels_last,
            use_hf=args.use_hf,
        )
        run_loaded_model_inference(
            model,
            test_inference=args.test_inference,
            camera_video_path=args.camera_video_path,
            world_video_path=args.world_video_path,
            output_dir=args.output_dir,
            batch_size=args.batch_size,
            fp_size=args.fp_size,
        )
    except Exception as e:  # noqa: BLE001 - CLI top-level handler prints traceback and exits non-zero
        print(f"❌ Error: {e}")
        traceback.print_exc()
        sys.exit(1)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
