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
Unified entry point for object processing.

This module provides a single `run()` function that executes both dynamic (SegFormer-based) and static (CWIP-based)
object processors sequentially, combining their results.
"""

import logging
from typing import Any

from checks.objects.single_view.object_processor_base import ObjectProcessorBase
from checks.objects.single_view.object_processor_dynamic import ObjectProcessorDynamic
from checks.objects.single_view.object_processor_static import ObjectProcessorStatic
from checks.utils.onnx import clear_gpu_memory
from checks.utils.perturbation_schema import PerturbationSpec

logger = logging.getLogger(__name__)


def run_object_processors(
    config: dict[str, Any],
    input_data: str,
    clip_id: str,
    camera_name: str,
    video_path: str,
    output_dir: str,
    world_video_path: str | None = None,
    model_device: str = "cuda",
    verbose: str = "INFO",
    trial_frames: int | None = None,
    target_fps: float = 30.0,
    mask_cache_dir: str | None = None,
    perturbation_spec: PerturbationSpec | None = None,
) -> dict[str, Any]:
    """Run both dynamic and static objects processors sequentially.

    This function acts as the single entry point for object processing. It conditionally runs the dynamic processor (if
    any dynamic objects are configured in overlap_check) and the static processor (if any static objects are configured
    and world_video_path is provided), returning combined results.

    Args:
        config: Configuration dictionary (expects key 'av.objects_single_view').
        input_data: Path to the dataset root or run directory.
        clip_id: Clip identifier.
        camera_name: Camera stream name for poses/intrinsics.
        video_path: Path to the camera video file.
        output_dir: Output directory for results, logs, and visualizations.
        world_video_path: Path to the world video file (required for static processing).
            If None, static processing is skipped.
        model_device: Device to run models on ('cuda' or 'cpu'). Defaults to 'cuda'.
        verbose: Logging verbosity level ('DEBUG', 'INFO', 'WARNING', 'ERROR').
            Defaults to 'INFO'.
        trial_frames: If provided, process at most this many frames (useful for debugging).
        target_fps: Target FPS of object/pose timeline. Defaults to 30.0.
        mask_cache_dir: Directory for caching inference outputs. When provided:
            - **Dynamic processor**: per-frame SegFormer masks are cached under
              ``<mask_cache_dir>/<video_hash>/frame_<N>.pt`` and reused on subsequent
              runs with the same camera video path.
            - **Static processor**: the full CWIP inference result (similarity indices,
              type indices, and raw type logits) is cached under
              ``<mask_cache_dir>/<pair_hash>/inference.pt`` and reused on subsequent
              runs with the same camera/world video path pair.
            Useful for KPI runs that re-process the same video with different world model perturbations. Has no effect
            if the corresponding processor is not configured.
        perturbation_spec: If provided, apply world model perturbations to the loaded data before processing.
            Perturbations mutate the in-memory object stores only; image-analysis caches (SegFormer masks, CWIP
            inference) are keyed on video paths and remain valid across perturbed runs.

    Returns:
        Dict[str, Any]: Combined results dictionary with keys:
            - 'dynamic': Results from the dynamic (SegFormer) processor (if run).
            - 'static': Results from the static (CWIP) processor (if run).
    """
    results: dict[str, Any] = {}

    # Extract overlap_check config to determine which processors to run
    oc_config = config.get("av.objects_single_view", {})
    overlap_check = oc_config.get("overlap_check", {})
    configured_objects = set(overlap_check.keys())

    # Check if any dynamic objects are configured
    has_dynamic_objects = bool(configured_objects & set(ObjectProcessorBase.DYNAMIC_OBJECTS))

    # Check if any static objects are configured
    has_static_objects = bool(configured_objects & set(ObjectProcessorBase.STATIC_OBJECTS))

    # Run dynamic processor if any dynamic objects are configured
    if has_dynamic_objects:
        dynamic_processor = ObjectProcessorDynamic(
            clip_id=clip_id,
            output_dir=output_dir,
            config=config,
            model_device=model_device,
            verbose=verbose,
        )
        results["dynamic"] = dynamic_processor.process_clip(
            input_data=input_data,
            clip_id=clip_id,
            camera_name=camera_name,
            video_path=video_path,
            output_dir=output_dir,
            trial_frames=trial_frames,
            target_fps=target_fps,
            mask_cache_dir=mask_cache_dir,
            perturbation_spec=perturbation_spec,
        )

        # Delete the dynamic processor to release its per-request GPU tensors/IOBinding. The underlying
        # ONNX session is cached at the process level (checks.utils.segformer) and is intentionally NOT
        # released here so later calls skip reloading it. Still critical before running CWIP to avoid
        # GPU OOM from per-request buffers.
        del dynamic_processor

    # Clear GPU memory between processors to reduce fragmentation and prevent OOM errors
    # This is especially important when switching between different models (SegFormer -> CWIP)
    if has_dynamic_objects and has_static_objects and world_video_path is not None:
        clear_gpu_memory()

    # Run static processor if any static objects are configured and world_video_path is provided
    if has_static_objects and world_video_path is not None:
        try:
            static_processor = ObjectProcessorStatic(
                clip_id=clip_id,
                output_dir=output_dir,
                config=config,
                model_device=model_device,
                verbose=verbose,
            )
        except RuntimeError:
            logger.warning("Failed to initialize static object processor, skipping static object check", exc_info=True)
        else:
            try:
                results["static"] = static_processor.process_clip(
                    input_data=input_data,
                    clip_id=clip_id,
                    camera_name=camera_name,
                    camera_video_path=video_path,
                    world_video_path=world_video_path,
                    output_dir=output_dir,
                    trial_frames=trial_frames,
                    target_fps=target_fps,
                    mask_cache_dir=mask_cache_dir,
                    perturbation_spec=perturbation_spec,
                )
            finally:
                # Release CWIP model + caches so back-to-back callers (e.g. KPI runner)
                # don't accumulate GPU memory across invocations.
                del static_processor
                clear_gpu_memory()

    return results


def get_default_config() -> dict[str, Any]:
    """Load the default configuration from cosmos_evaluator.yaml.

    Returns:
        Dict[str, Any]: Dict with key 'av.objects_single_view' containing objects config.
    """
    return ObjectProcessorBase.get_default_config()
