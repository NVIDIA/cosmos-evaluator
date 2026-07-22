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
Static objects processor for CWIP-based video-pair processing.

This module implements the static (CWIP-based) objects processor, which processes produces segmentation masks from the
CWIP model and checks the results against projected static world model objects.
"""

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from checks.objects.single_view.cwip_helper import CWIPInferenceHelper, resize_index_map
from checks.objects.single_view.cwip_inference_cache import CwipInferenceCache
from checks.objects.single_view.hallucination_detector import HallucinationDetector
from checks.objects.single_view.hallucination_tracking import track_hallucinations
from checks.objects.single_view.object_processor_base import ObjectProcessorBase
from checks.objects.single_view.overlap_detector import OverlapDetector
from checks.objects.single_view.traffic_light_state_checker import TrafficLightStateChecker
from checks.utils.models.cwip.modules.class_mapping import get_object_type_class_mapping
from checks.utils.models.cwip.tools.batch_utils import merge_batch_outputs
from checks.utils.models.cwip.visualization import image_video_utils as cwip_image_video
from checks.utils.models.cwip.visualization.metrics_utils import compute_patch_predictions_and_percentages
from checks.utils.models.cwip.visualization.world_model_utils import (
    ObjectType,
    PatchSimilarityType,
    PatchSimilarityType2Color,
    get_object_type_colors,
)
from checks.utils.onnx import clear_gpu_memory
from checks.utils.perturbation_schema import PerturbationSpec
from checks.utils.rds_data_loader import RdsDataLoader
from checks.utils.scene_rasterizer import SceneRasterizer
from checks.utils.video import get_video_fps
from utils.bazel import get_runfiles_path


class ObjectProcessorStatic(ObjectProcessorBase):
    """Implements static (CWIP-based) video-pair processing."""

    # Maximum allowed relative difference between the camera and world (control) video aspect ratios. The legitimate
    # control video matches the camera view (e.g. 1280x704 ~ 1.82 vs camera 1280x720 ~ 1.78, a ~2% difference), while
    # a top-down BEV is square (1.0, a ~44% difference), so a 10% tolerance cleanly separates a valid control video
    # from a wrong-view one.
    _MAX_WORLD_CAMERA_ASPECT_RATIO_DIFF = 0.10

    # The only CWIP ``forward`` outputs the static pipeline consumes downstream are the patch-resolution logits. The
    # encoder spatial-feature maps and per-layer feature lists (``camera/world_spatial_features[_list]``, 768-channel
    # tensors over the full patch grid for every frame) are also returned but unused here; accumulating them across all
    # batches of a long clip is tens of GB and is what OOMs CPU memory. Keep only these keys per batch.
    _CWIP_OUTPUT_KEYS_USED = ("patch_similarity_logits", "patch_type_logits")

    def __init__(
        self,
        clip_id: str,
        output_dir: str,
        config: dict[str, Any] | None = None,
        model_device: str = "cuda",
        verbose: str = "INFO",
    ) -> None:
        """Initialize static (CWIP-based) processing components.

        Args:
            clip_id: Clip identifier for logging/visualization file names.
            output_dir: Directory where outputs (logs, videos) are written.
            config: Processor configuration dictionary.
            model_device: Device for models, e.g. 'cuda' or 'cpu'.
            verbose: Logging verbosity level.
        """
        super().__init__(clip_id, output_dir, config, model_device, verbose)
        self._init_static_components()

    def _init_static_components(self) -> None:
        """Initialize CWIP model, overlap detector, hallucination detector, and visualization styles."""
        self.naming_suffix = "static"
        self.setup_logging()
        cwip_model_path = get_runfiles_path("checks/utils/models/cwip/checkpoints/model.safetensors")
        if cwip_model_path is None:
            raise RuntimeError("CWIP model path not found")
        load_path = Path(cwip_model_path).parent
        self.seg_model = CWIPInferenceHelper.from_hf_format(model_path=str(load_path), device=self.model_device)
        self.logger.info(
            "Loaded CWIP model: precision=%s, image_size=%sx%s",
            getattr(self.seg_model, "precision", "unknown"),
            getattr(self.seg_model, "image_size", ("?", "?"))[0],
            getattr(self.seg_model, "image_size", ("?", "?"))[1],
        )
        self.overlap_detector = OverlapDetector(
            self.oc_config, self.seg_model, self.logger, debug_enabled=(self.verbose == "DEBUG")
        )

        # Initialize hallucination detector if enabled, filtered to static object types only
        self.hallucination_detector = None
        halluc_cfg = self.oc_config.get("hallucination_detector", {})
        if isinstance(halluc_cfg, dict) and bool(halluc_cfg.get("enabled", False)):
            try:
                filtered_classes = {k: v for k, v in halluc_cfg.get("classes", {}).items() if k in self.STATIC_OBJECTS}
                filtered_cfg = {**halluc_cfg, "classes": filtered_classes}
                self._hallucination_classes = filtered_classes
                self.hallucination_detector = HallucinationDetector(filtered_cfg, self.seg_model, self.logger)
                self.logger.info("Hallucination detector enabled")
                self._hallucination_frames: list[Any] = []
                self._hallucination_summary: dict[str, Any] = {}
            except Exception as e:  # noqa: BLE001 - detector init is best-effort; log and disable
                self.logger.warning("Failed to initialize HallucinationDetector: %s", e)
                self.hallucination_detector = None

        self.class_colors = []
        for similarity_type in PatchSimilarityType:
            rgb = PatchSimilarityType2Color[similarity_type]
            self.class_colors.append((int(rgb[0] * 255), int(rgb[1] * 255), int(rgb[2] * 255)))
        class_names = [similarity_type.name for similarity_type in PatchSimilarityType]
        color_map = {name: color for name, color in zip(class_names, self.class_colors)}
        legend_items = list(zip(class_names, self.class_colors))
        if self.vis_helper:
            self.vis_helper.set_mask_styles(mask_colors=color_map, legend_items=legend_items, mask_name="similarity")

        self._init_type_mask_colors()

    def _init_type_mask_colors(self) -> None:
        """Build a color LUT for type mask visualization from the model's class mapping."""
        mapping_cls = get_object_type_class_mapping(getattr(self.seg_model.config, "object_type_class_mapping", None))
        obj_type_colors_float = get_object_type_colors()

        type_class_colors: dict[int, tuple[int, int, int]] = {}
        type_legend_items: list[tuple[str, tuple[int, int, int]]] = []

        # get_object_type_class_mapping always returns a class (defaults for None, raises on unknown), so mapping_cls is
        # never None here.
        for model_idx, obj_type in sorted(mapping_cls.MODEL_CLASS_TO_OBJECT_TYPE.items()):
            rgb_f = obj_type_colors_float.get(obj_type, [0.5, 0.5, 0.5])
            rgb = (int(rgb_f[0] * 255), int(rgb_f[1] * 255), int(rgb_f[2] * 255))
            type_class_colors[model_idx] = rgb
            if obj_type != ObjectType.BACKGROUND:
                type_legend_items.append((obj_type.name, rgb))

        max_idx = max(type_class_colors.keys(), default=0) + 1
        self.type_color_lut = np.zeros((max_idx, 3), dtype=np.uint8)
        for idx, color in type_class_colors.items():
            self.type_color_lut[idx] = color

        if self.vis_helper:
            self.vis_helper.set_mask_styles(legend_items=type_legend_items, mask_name="type")
            self.vis_helper.set_mask_styles(legend_items=type_legend_items, mask_name="type_filtered")

    def _build_type_mask_frame(
        self,
        pred_type_indices: torch.Tensor,
        frame_idx: int,
        pred_similarity_indices: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Render a single frame of the type mask as an RGB image using the precomputed LUT.

        When *pred_similarity_indices* is provided, only pixels whose similarity is MATCH, WRONG, or EXTRA are
        coloured; all other pixels stay black.
        """
        type_indices_np = pred_type_indices[frame_idx].numpy()
        clamped = np.clip(type_indices_np, 0, self.type_color_lut.shape[0] - 1)
        rgb = self.type_color_lut[clamped]

        if pred_similarity_indices is not None:
            sim_np = pred_similarity_indices[frame_idx].numpy()
            keep = (
                (sim_np == PatchSimilarityType.MATCH.value)
                | (sim_np == PatchSimilarityType.WRONG.value)
                | (sim_np == PatchSimilarityType.EXTRA.value)
            )
            rgb[~keep] = 0

        return rgb

    @classmethod
    def _extract_used_cwip_outputs(cls, output_batch: dict[str, Any]) -> dict[str, Any]:
        """Keep only the downstream-consumed CWIP outputs, moved to CPU.

        The static pipeline reads only the patch-resolution similarity/type logits (:attr:`_CWIP_OUTPUT_KEYS_USED`). The
        encoder spatial-feature maps and per-layer feature lists returned by ``forward`` are large (768-channel tensors
        at the full patch grid, for every frame) and unused here; accumulating them across every batch of a long clip
        exhausts CPU memory. Dropping them keeps only a few MB/frame of logits. Keys are preserved (with their original
        value, including ``None``) so downstream membership and ``.get(...)`` checks behave identically to the full
        output.

        Args:
            output_batch: A single batch's ``forward`` output dict.

        Returns:
            A new dict containing only the used keys, with tensors moved to CPU.
        """
        pruned: dict[str, Any] = {}
        for key in cls._CWIP_OUTPUT_KEYS_USED:
            value = output_batch.get(key)
            pruned[key] = value.cpu() if isinstance(value, torch.Tensor) else value
        return pruned

    def _validate_world_camera_aspect_ratio(self, camera_hw: tuple[int, int], world_hw: tuple[int, int]) -> None:
        """Reject a world-model (control) video whose aspect ratio doesn't match the camera.

        CWIP compares the camera and world videos as the same perspective view; a mismatched-view world video
        (most notably the top-down BEV) silently yields no MATCH and ~0 static scores. Raises ``ValueError`` when
        the relative aspect-ratio difference exceeds :attr:`_MAX_WORLD_CAMERA_ASPECT_RATIO_DIFF` (REST maps this to
        422, CLI exits 1).

        Args:
            camera_hw: ``(height, width)`` of the camera (augmented) video.
            world_hw: ``(height, width)`` of the world-model (control) video.
        """
        cam_h, cam_w = camera_hw
        world_h, world_w = world_hw
        if min(cam_h, cam_w, world_h, world_w) <= 0:
            raise ValueError(f"Invalid video dimensions: camera={camera_hw}, world={world_hw}")
        cam_ar = cam_w / cam_h
        world_ar = world_w / world_h
        if abs(cam_ar - world_ar) / cam_ar > self._MAX_WORLD_CAMERA_ASPECT_RATIO_DIFF:
            raise ValueError(
                f"World/control video aspect ratio {world_ar:.3f} ({world_w}x{world_h}) does not match camera aspect "
                f"ratio {cam_ar:.3f} ({cam_w}x{cam_h}). The world-model (control) video must be the same perspective "
                f"view as the camera; this looks like a top-down BEV or otherwise wrong video, which would cause CWIP "
                f"to find no match and collapse all static scores to ~0."
            )

    def _run_cwip_inference_on_videos(
        self,
        camera_video_path: str,
        world_video_path: str,
        num_frames: int = -1,
        sample_method: str = "uniform",
    ) -> tuple[dict[str, Any], torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Run CWIP inference on a camera/world video pair and summarize outputs.

        Args:
            camera_video_path (str): Path to the camera-facing video.
            world_video_path (str): Path to the outward/world video.
            num_frames (int): Number of frames to sample. Defaults to -1 (all frames).
            sample_method (str): Frame sampling method (e.g. 'uniform').

        Returns:
            Tuple of ``(summary, pred_similarity_indices, pred_type_indices, raw_type_logits)``.  ``raw_type_logits``
            is the patch-resolution type logits tensor (N, C, Hp, Wp) on CPU, or None.
        """
        self.seg_model.eval()

        self.logger.info("Preprocessing world/camera videos for CWIP inference (all frames)...")
        video_data = cwip_image_video.preprocess_world_camera_video_pair(
            world_video_path=world_video_path,
            camera_video_path=camera_video_path,
            num_frames=num_frames,
            transform=None,
            sample_method=sample_method,
            verbose=(self.verbose == "DEBUG"),
        )

        camera_video = video_data["camera_video"]
        world_video = video_data["world_video"]
        num_frames = int(video_data["num_frames"])

        self.logger.info(
            "CWIP input prepared: camera=%s, world=%s, frames=%d",
            tuple(camera_video.shape),
            tuple(world_video.shape),
            num_frames,
        )

        # Get batch size from config, default to 4 to avoid OOM on large videos
        cwip_cfg = self.oc_config.get("cwip", {}) if isinstance(self.oc_config, dict) else {}
        batch_size = int(cwip_cfg.get("batch_size", 4))
        if batch_size <= 0:
            self.logger.warning("Invalid CWIP batch_size=%d; defaulting to 4", batch_size)
            batch_size = 4

        with torch.no_grad():
            start = time.time()

            # Process frames in batches to avoid GPU OOM
            if num_frames <= batch_size:
                # Small enough to process in one batch
                data_batch = {
                    "camera_image": camera_video.to(self.model_device),
                    "world_image": world_video.to(self.model_device),
                }
                output_batch = self.seg_model.forward(**data_batch)
            else:
                # Process in smaller batches and merge results
                self.logger.info("Processing %s frames in batches of %s...", num_frames, batch_size)
                all_outputs = []
                for i in range(0, num_frames, batch_size):
                    end_idx = min(i + batch_size, num_frames)
                    mini_batch = {
                        "camera_image": camera_video[i:end_idx].to(self.model_device),
                        "world_image": world_video[i:end_idx].to(self.model_device),
                    }
                    batch_output = self.seg_model.forward(**mini_batch)
                    # Keep only the logits consumed downstream and move them to CPU. The large encoder spatial-feature
                    # maps/lists are unused here; accumulating them across every batch is what OOMs CPU memory on long
                    # clips (see _extract_used_cwip_outputs).
                    batch_output = self._extract_used_cwip_outputs(batch_output)
                    all_outputs.append(batch_output)

                    # Clear GPU memory after each batch
                    del mini_batch
                    clear_gpu_memory()

                # Merge all batch outputs
                output_batch = merge_batch_outputs(all_outputs)

            elapsed = time.time() - start
            self.logger.info(
                "CWIP inference completed in %.3fs (%.3f ms/frame)", elapsed, (elapsed / max(num_frames, 1)) * 1000.0
            )

        # Capture the actual frame indices that CWIP consumed, so that the caller can map per-output frame_idx back
        # to the underlying world/camera video frames. This is required for trial-mode runs (where N frames are
        # *uniformly sampled* across the entire video) and for any pair where camera_fps != world_fps (where world i
        # and camera i refer to different source frames). Without this, downstream visualization fetches the wrong
        # base camera frame and per-frame object/pose lookups index the wrong row, causing world-model overlays to
        # drift relative to the camera image.
        summary = {
            "num_frames": num_frames,
            "camera_video_shape": tuple(camera_video.shape),
            "world_video_shape": tuple(world_video.shape),
            "has_patch_logits": bool("patch_similarity_logits" in (output_batch or {})),
            "has_patch_type_logits": bool("patch_type_logits" in (output_batch or {})),
            "camera_frame_indices": list(video_data.get("camera_frame_indices", [])),
            "world_frame_indices": list(video_data.get("world_frame_indices", [])),
            "world_fps": video_data.get("world_fps"),
            "camera_fps": video_data.get("camera_fps"),
        }
        raw_type_logits: torch.Tensor | None = None
        try:
            world_video_shape: Any = summary["world_video_shape"]
            native_size = (world_video_shape[2], world_video_shape[3])

            logits_patch = output_batch.get("patch_similarity_logits", None)
            if logits_patch is not None:
                patch_results = compute_patch_predictions_and_percentages(logits_patch, treat_wrong_type_as_match=True)
                pred_similarity_indices = resize_index_map(patch_results["pred_class_indices"], native_size).cpu()

            type_logits = output_batch.get("patch_type_logits", None)
            if type_logits is not None:
                pred_type_indices = torch.sigmoid(type_logits).argmax(dim=1)
                pred_type_indices = resize_index_map(pred_type_indices, native_size).cpu()
                raw_type_logits = type_logits.float().cpu()
        except Exception as e:  # noqa: BLE001 - CWIP logit conversion failure surface is broad; log and skip
            self.logger.warning("Exception getting logits_patch and converting to pred_class_indices: %s", e)
            pred_similarity_indices = None
            pred_type_indices = None
        return summary, pred_similarity_indices, pred_type_indices, raw_type_logits

    def _process_frames_static(
        self,
        camera_poses: dict[int, np.ndarray],
        camera_model: Any,
        data_loader: RdsDataLoader,
        target_fps: float,
        video_fps: float,
        camera_video_path: str,
        world_video_path: str,
        trial_frames: int | None,
        results: dict[str, Any],
        track_output_agg: dict[int, dict[str, Any]],
        camera_video_fps: float | None = None,
        cwip_cache: CwipInferenceCache | None = None,
        ego_poses: dict[int, Any] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Process frames using CWIP outputs to compute overlap scores and visualization.

        Returns:
            Tuple[np.ndarray, np.ndarray, int]: ``(score_matrix, projection_area_matrix, skipped_frames)``.
            ``projection_area_matrix`` is a (frames, tracks) float matrix of per-frame visible projection area in
            pixels², NaN where the track was not scored.
        """
        cwip_cfg = self.oc_config.get("cwip", {}) if isinstance(self.oc_config, dict) else {}
        sample_method = cwip_cfg.get("sample_method", "uniform")

        num_frames = -1
        if trial_frames is not None:
            # Match the dynamic check's ``--trial N`` semantics, which iterates the camera dataloader sequentially and
            # stops after N *camera* frames, i.e. covers the first ``N / camera_fps`` seconds.
            #
            # ``preprocess_world_camera_video_pair`` builds a shared logical timeline at ``min(world_fps,
            # camera_fps)`` and asks for a number of logical samples. To cover the same wall-time window as N camera
            # frames, we need ``N * ref_fps / camera_fps`` logical samples (which equals N when camera_fps
            # <= world_fps, and is smaller when the camera is faster than the world video).
            #
            # ``sample_method="first"`` then anchors that window at the start of the clip so the chosen camera frame
            # indices are exactly ``[0, 1, …, N-1]`` (when camera_fps == ref_fps) or a subset thereof (otherwise)
            # — matching what dynamic actually iterates.
            sample_method = "first"
            cam_fps = camera_video_fps if camera_video_fps and camera_video_fps > 0 else video_fps
            if cam_fps and video_fps and cam_fps > 0 and video_fps > 0:
                ref_fps = min(video_fps, cam_fps)
                num_frames = max(1, round(trial_frames * ref_fps / cam_fps))
            else:
                num_frames = trial_frames
            if num_frames != trial_frames:
                self.logger.info(
                    "Trial mode: requested %d camera frames at %.1f fps; sampling %d "
                    "world-paired frames at the shared %.1f fps to cover the same window",
                    trial_frames,
                    cam_fps or 0.0,
                    num_frames,
                    min(video_fps or 0.0, cam_fps or 0.0),
                )

        # CWIP inference (load from cache when available, otherwise run inference and cache)
        self.profiler.start("segmentation")
        cached_result = cwip_cache.load() if cwip_cache is not None else None
        if cached_result is not None:
            self.logger.info("CWIP inference: loaded from cache, skipping model inference")
            summary, pred_similarity_indices, pred_type_indices, raw_type_logits = cached_result
        else:
            summary, pred_similarity_indices, pred_type_indices, raw_type_logits = self._run_cwip_inference_on_videos(
                camera_video_path=camera_video_path,
                world_video_path=world_video_path,
                num_frames=num_frames,
                sample_method=sample_method,
            )
            if cwip_cache is not None:
                cwip_cache.save(summary, pred_similarity_indices, pred_type_indices, raw_type_logits)
        self.profiler.end()

        # Guard against a mismatched world-model (control) video, on both the cache-hit and fresh-inference paths (which
        # converge here on ``summary``). CWIP is resolution-flexible:  on a shape mismatch it silently resizes the
        # camera image to the world image's shape and adapts its positional embeddings
        # (see checks/utils/models/cwip/cwip.py). Feeding it a top-down BEV world video for a forward-facing camera
        # therefore produces no MATCH and collapses every static score to ~0 with no error. The world (control) video
        # must be the same *perspective* view as the camera, so require matching aspect ratios; this rejects the BEV
        # (square 1:1) while tolerating the benign control-vs-camera scaling (1280x704 vs 1280x720).
        camera_shape = summary.get("camera_video_shape")
        world_shape = summary.get("world_video_shape")
        if camera_shape and world_shape:
            self._validate_world_camera_aspect_ratio(
                camera_hw=(int(camera_shape[2]), int(camera_shape[3])),
                world_hw=(int(world_shape[2]), int(world_shape[3])),
            )

        num_frames = int(summary.get("num_frames", 0))
        if num_frames <= 0 or pred_similarity_indices is None:
            self.logger.warning("CWIP returned zero frames; producing empty score matrix")
            # Match the 3-tuple shape the caller unpacks (score_matrix, projection_area_matrix, skipped_frames). Both
            # matrices mirror the normal-path dtype/ndim (float64 2-D) so downstream code can index them safely;
            # ``skipped_frames`` is 0 because we never entered the per-frame loop.
            empty_matrix = np.full((0, 0), np.nan)
            return empty_matrix, empty_matrix, 0

        # Per-output frame -> source video frame index. ``preprocess_world_camera_video_pair`` may sample frames
        # non-contiguously (uniformly spread across the full video in trial mode, or at different cadences for camera vs
        # world when the FPS differ). Without these explicit lookups, downstream calls would assume CWIP output
        # index == video frame index and silently desynchronize the world-model overlay from the camera frame. Cached
        # results from older runs (and some test fixtures) may not carry these lists; in that case fall back to the
        # legacy contiguous assumption where output index i corresponds to camera frame
        # ``i * camera_fps / world_fps`` and world frame ``i``.
        world_frame_indices = list(summary.get("world_frame_indices") or [])
        camera_frame_indices = list(summary.get("camera_frame_indices") or [])
        if len(world_frame_indices) < num_frames or len(camera_frame_indices) < num_frames:
            cam_world_fps_ratio_legacy = (camera_video_fps / video_fps) if (camera_video_fps and video_fps > 0) else 1.0
            world_frame_indices = list(range(num_frames))
            camera_frame_indices = [round(i * cam_world_fps_ratio_legacy) for i in range(num_frames)]

        # The camera model is calibrated for CAMERA_RESCALED_RESOLUTION (typically 1280x720), but the world model
        # control video is sometimes at a different, scaled resolution (e.g. 1280x704). The world model control video
        # resolution determines the CWIP mask output resolution, so we need to resize the CWIP masks to the camera model
        # resolution so projected masks align correctly.
        cam_h = data_loader.CAMERA_RESCALED_RESOLUTION_HEIGHT
        cam_w = data_loader.CAMERA_RESCALED_RESOLUTION_WIDTH
        cam_size = (cam_h, cam_w)
        cwip_h, cwip_w = pred_similarity_indices.shape[1], pred_similarity_indices.shape[2]
        if cwip_h != cam_h or cwip_w != cam_w:
            self.logger.info(
                "Resizing CWIP output from %dx%d to camera resolution %dx%d",
                cwip_w,
                cwip_h,
                cam_w,
                cam_h,
            )
            pred_similarity_indices = resize_index_map(pred_similarity_indices, cam_size)
            if pred_type_indices is not None:
                pred_type_indices = resize_index_map(pred_type_indices, cam_size)

        max_track_id = max(data_loader.object_count, 1)
        score_matrix = np.full((num_frames, max_track_id + 1), np.nan)
        score_matrix[:, 0] = 0.0
        # Per-frame visible projection area (pixels²) for each scored (frame, track). Parallel to score_matrix;
        # NaN where the track was not scored that frame. Used downstream by the cross-view aggregator for
        # evidence-strength weighting.
        projection_area_matrix = np.full((num_frames, max_track_id + 1), np.nan)

        num_vis_frames = min(num_frames, pred_similarity_indices.shape[0])
        for frame_idx in range(num_vis_frames):
            # Translate this CWIP output index back to the actual source-video frame indices (see derivation of
            # *_frame_indices above) before mapping to the object/pose timeline or fetching the camera image.
            world_video_frame_idx = world_frame_indices[frame_idx]
            camera_frame_idx = camera_frame_indices[frame_idx]
            mapped_idx = round((world_video_frame_idx * target_fps) / max(video_fps, 1e-6))

            mask_frame = np.zeros(
                (pred_similarity_indices.shape[1], pred_similarity_indices.shape[2], 3), dtype=np.uint8
            )
            for cls_id, _ in enumerate(PatchSimilarityType):
                cls_mask = pred_similarity_indices[frame_idx] == cls_id
                mask_frame[cls_mask] = np.array(self.class_colors[cls_id], dtype=np.uint8)

            # Per-frame fetch: static objects' geometry/attributes are now selected for ``mapped_idx`` rather than
            # coming from a clip-level snapshot. Reuse the same dict for the SceneRasterizer and the downstream
            # class-by-class scoring loop so they see a consistent view of this frame.
            frame_objects = data_loader.get_object_data_for_frame(mapped_idx, include_static=True)

            # Create SceneRasterizer for this frame - computes visibility masks in constructor
            self.profiler.start("scene_rasterization")
            scene_rasterizer = SceneRasterizer(
                frame_objects,
                camera_poses[mapped_idx],
                camera_model,
                pred_similarity_indices.shape[2],
                pred_similarity_indices.shape[1],
                logger=self.logger,
            )
            self.profiler.end()

            frame_scores = {}

            frame_similarity_pred = pred_similarity_indices[frame_idx]
            if pred_type_indices is None:
                raise RuntimeError(f"pred_type_indices is None while scoring static frame_idx={frame_idx}")
            frame_type_pred = pred_type_indices[frame_idx]
            match_class_indices = torch.zeros(
                (2, frame_similarity_pred.shape[0], frame_similarity_pred.shape[1]), dtype=torch.long
            )
            hallucination_class_indices = match_class_indices.clone()
            match_mask = (frame_similarity_pred == PatchSimilarityType.MATCH.value).to(frame_similarity_pred.dtype)
            extra_mask = (frame_similarity_pred == PatchSimilarityType.EXTRA.value).to(frame_similarity_pred.dtype)
            match_class_indices[0, :, :] = match_mask
            match_class_indices[1, :, :] = frame_type_pred
            hallucination_class_indices[0, :, :] = extra_mask
            hallucination_class_indices[1, :, :] = frame_type_pred

            self.profiler.start("processing")
            for class_name in self.oc_config.get("overlap_check", {}):
                if class_name not in self.STATIC_OBJECTS:
                    continue
                ego_pose = ego_poses[mapped_idx] if ego_poses and mapped_idx < len(ego_poses) else None
                cls_scores, _cls_filtered, _debug_info = self.overlap_detector.process_class(
                    class_name,
                    match_class_indices,
                    frame_objects,
                    camera_poses[mapped_idx],
                    camera_model,
                    match_class_indices.shape[2],
                    match_class_indices.shape[1],
                    track_output_agg,
                    mapped_idx,
                    scene_rasterizer=scene_rasterizer,
                    ego_pose=ego_pose,
                    is_static=True,
                )
                frame_scores.update(cls_scores)
            self.profiler.end()

            # Traffic light state check (requires per-class type probabilities)
            tl_results = {}
            if raw_type_logits is not None:
                self.profiler.start("traffic_light_state")
                try:
                    if pred_type_indices is None:
                        raise RuntimeError(
                            f"pred_type_indices is None during traffic-light check for frame_idx={frame_idx}"
                        )
                    native_h, native_w = pred_type_indices.shape[1], pred_type_indices.shape[2]
                    frame_logits = raw_type_logits[frame_idx : frame_idx + 1]
                    frame_logits_native = torch.nn.functional.interpolate(
                        frame_logits, size=(native_h, native_w), mode="bilinear", align_corners=False
                    )
                    frame_type_probs = torch.sigmoid(frame_logits_native).squeeze(0)
                    tl_checker = TrafficLightStateChecker(self.seg_model, scene_rasterizer, logger=self.logger)
                    tl_results = tl_checker.check_frame(
                        frame_type_probs,
                        frame_objects,
                        mapped_idx,
                        frame_similarity=frame_similarity_pred,
                    )
                    for track_id_str, tl_result in tl_results.items():
                        tl_agg = results.setdefault("traffic_light_state", {})
                        tl_track = tl_agg.setdefault(track_id_str, [])
                        tl_track.append(
                            {
                                "frame_idx": frame_idx,
                                "traffic_light_state_score": tl_result.traffic_light_state_score,
                                "traffic_light_multi_color_score": tl_result.traffic_light_multi_color_score,
                                "traffic_light_state_confidence": tl_result.confidence,
                            }
                        )
                except Exception as e:  # noqa: BLE001 - per-frame traffic-light check must not abort the run
                    self.logger.warning("Traffic light state check failed for frame %d: %s", frame_idx, e)
                self.profiler.end()

            # Hallucination detection
            halluc_det = None
            if self.hallucination_detector is not None:
                self.profiler.start("hallucination_detection")
                try:
                    halluc_det = self.hallucination_detector.detect(
                        frame_idx=frame_idx,
                        resized_masks=hallucination_class_indices,
                        frame_objects=frame_objects,
                        camera_pose=camera_poses[mapped_idx],
                        camera_model=camera_model,
                        image_width=hallucination_class_indices.shape[2],
                        image_height=hallucination_class_indices.shape[1],
                    )
                    if halluc_det:
                        start_indices = {}
                        for cls_name, recs in halluc_det.items():
                            bucket = results.get("hallucination_detections", {}).get(cls_name, None)
                            if bucket is not None and isinstance(recs, list):
                                start_indices[cls_name] = len(bucket)
                                bucket.extend(recs)
                        if any(len(v or []) > 0 for v in halluc_det.values()):
                            try:
                                track_hallucinations(results=results, start_indices=start_indices, road_mask=None)
                            except Exception as _te:  # noqa: BLE001 - per-frame tracking must not abort the run
                                self.logger.warning("Hallucination tracking failed for frame %s: %s", frame_idx, _te)
                        counts = {k: len(v or []) for k, v in (halluc_det or {}).items()}
                        self.logger.info("Frame %s: hallucinations %s", frame_idx, counts)
                except Exception as _e:  # noqa: BLE001 - per-frame detection must not abort the run
                    self.logger.warning("Hallucination detection failed for frame %s: %s", frame_idx, _e)
                finally:
                    self.profiler.end()

            # Mirror the dynamic processor's filter: only count this frame as "processed" - and only render its
            # visualization - when at least one static-object track actually scored here. Without this gate,
            # ``--trial N`` produces a visualization that includes every CWIP output frame regardless of whether any
            # world-model geometry projected into it, which makes the static viz video much longer than the dynamic
            # one and not aligned with processed_frame_ids.
            if not frame_scores:
                continue

            for track_id, score in frame_scores.items():
                track_id_int = int(track_id)
                results["track_ids"].add(track_id_int)
                score_matrix[frame_idx, track_id_int] = score
                if not np.isnan(score) and scene_rasterizer.has_object(str(track_id_int)):
                    projection_area_matrix[frame_idx, track_id_int] = float(
                        scene_rasterizer.get_projection_metadata(str(track_id_int)).get("visible_area_px", 0)
                    )
            results["processed_frame_ids"].append(frame_idx)

            if self.vis_helper:
                self.profiler.start("visualization")
                type_mask_frame_filtered = (
                    self._build_type_mask_frame(pred_type_indices, frame_idx, pred_similarity_indices)
                    if pred_type_indices is not None
                    else None
                )
                type_mask_frame_full = (
                    self._build_type_mask_frame(pred_type_indices, frame_idx)
                    if pred_type_indices is not None and self.debug_enabled
                    else None
                )
                if self.debug_enabled:
                    self.vis_helper.write_mask_frame(mask_frame, frame_idx, self.naming_suffix, mask_name="similarity")
                    if type_mask_frame_filtered is not None:
                        self.vis_helper.write_mask_frame(
                            type_mask_frame_filtered, frame_idx, self.naming_suffix, mask_name="type_filtered"
                        )
                    if type_mask_frame_full is not None:
                        self.vis_helper.write_mask_frame(
                            type_mask_frame_full, frame_idx, self.naming_suffix, mask_name="type"
                        )
                if self.verbose:
                    vis_mask = type_mask_frame_filtered if type_mask_frame_filtered is not None else mask_frame
                    self._create_frame_visualization(
                        camera_frame_idx,
                        vis_mask,
                        frame_scores,
                        camera_poses[mapped_idx],
                        camera_model,
                        frame_objects,
                        {},
                        halluc_det,
                        scene_rasterizer=scene_rasterizer,
                        traffic_light_state_results=tl_results or None,
                    )
                self.profiler.end()

        skipped_frames = 0
        return score_matrix, projection_area_matrix, skipped_frames

    def process_clip(
        self,
        input_data: str,
        clip_id: str,
        camera_name: str,
        camera_video_path: str,
        world_video_path: str,
        output_dir: str | None = None,
        trial_frames: int | None = None,
        target_fps: float = 30.0,
        mask_cache_dir: str | None = None,
        perturbation_spec: PerturbationSpec | None = None,
    ) -> dict[str, Any]:
        """Run the static (CWIP-based) objects pipeline for a clip.

        Args:
            input_data (str): Path to the dataset root or run directory.
            clip_id (str): Clip identifier.
            camera_name (str): Camera stream name for intrinsics.
            camera_video_path (str): Path to the camera video.
            world_video_path (str): Path to the world video.
            output_dir (str | None): Optional output directory for artifacts.
            trial_frames (int | None): If provided, process at most this many frames.
            target_fps (float): Desired processing FPS (defaults to 30.0).
            mask_cache_dir (str | None): Directory for caching CWIP inference outputs.
                When provided, the full CWIP inference result (similarity indices, type indices, and raw type logits)
                is written on the first run and reloaded on subsequent runs with the same camera/world video pair,
                skipping model inference entirely.
            perturbation_spec (PerturbationSpec | None): If provided, apply world model
                perturbations to the loaded data before processing.

        Returns:
            Dict[str, Any]: Aggregated results including score matrix and statistics.
        """
        self.profiler.start("total_processing")

        data_loader = self._init_data_loader(input_data, clip_id, perturbation_spec)
        camera_poses, camera_model = self._load_camera_data(data_loader, camera_name)
        ego_poses = self._load_ego_poses(data_loader)
        video_fps = get_video_fps(world_video_path)
        if video_fps is None:
            raise RuntimeError(f"Failed to get video FPS from world video path: {world_video_path}")
        camera_video_fps = get_video_fps(camera_video_path)
        if camera_video_fps is not None and camera_video_fps != video_fps:
            self.logger.info(
                "Camera video FPS (%.1f) differs from world video FPS (%.1f); "
                "visualization will sample every %d-th camera frame",
                camera_video_fps,
                video_fps,
                round(camera_video_fps / video_fps),
            )

        self._maybe_init_visualization(camera_video_path, data_loader)

        cwip_cache = (
            CwipInferenceCache(mask_cache_dir, camera_video_path, world_video_path)
            if mask_cache_dir is not None
            else None
        )

        # Prepare results and run static processing
        results = self._init_results_container(0)
        track_output_agg: dict[int, dict[str, Any]] = {}
        score_matrix, projection_area_matrix, skipped_frames = self._process_frames_static(
            camera_poses=camera_poses,
            camera_model=camera_model,
            data_loader=data_loader,
            camera_video_path=camera_video_path,
            world_video_path=world_video_path,
            target_fps=target_fps,
            video_fps=video_fps,
            trial_frames=trial_frames,
            results=results,
            track_output_agg=track_output_agg,
            camera_video_fps=camera_video_fps,
            cwip_cache=cwip_cache,
            ego_poses=ego_poses,
        )

        # Finalization (no data_loader context required for summary)
        total_frames = int(score_matrix.shape[0]) if isinstance(score_matrix, np.ndarray) else 0
        self._finalize_and_summarize(
            results,
            score_matrix,
            track_output_agg=track_output_agg,
            skipped_frames=skipped_frames,
            total_video_frames=total_frames,
            projection_area_matrix=projection_area_matrix,
        )

        self.profiler.end()
        self.profiler.print_summary(self.logger)
        self.logger.info("Static processing complete. Frames: %s", results["processed_frames"])
        return results


# End of module
