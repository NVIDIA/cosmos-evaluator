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

"""Tests for the client-agnostic DependencyGraph.

The module's graph supports a single per-camera checker (``av.objects_single_view``); every other checker becomes a
plain job carrying its declared dependencies.
"""

import pytest

from services.arbitrator.checker_queue import JobState
from services.arbitrator.dependency_graph import (
    DependencyGraph,
    DependencyGraphError,
    parameterized_name,
    single_view_job_name,
)

_SINGLE_VIEW = "av.objects_single_view"
_HALLUCINATION = "metropolis.hallucination"
_ATTRIBUTE_VERIFICATION = "metropolis.attribute_verification"

_CONFIG = {
    _SINGLE_VIEW: {"enabled": True, "deps": []},
    _HALLUCINATION: {"enabled": True, "deps": []},
    _ATTRIBUTE_VERIFICATION: {"enabled": True, "deps": []},
}


def _graph(config: dict) -> DependencyGraph:
    g = DependencyGraph(config)
    g.validate()
    return g


# ---------------------------------------------------------------------------
# Construction and validation
# ---------------------------------------------------------------------------


def test_checker_without_deps_field_defaults_to_empty() -> None:
    g = DependencyGraph({_SINGLE_VIEW: {"enabled": True}})
    assert g.get_all_deps()[_SINGLE_VIEW] == []


def test_non_dict_checker_config_defaults_to_empty_deps() -> None:
    g = DependencyGraph({_SINGLE_VIEW: None})
    assert g.get_all_deps()[_SINGLE_VIEW] == []


def test_self_dependency_raises() -> None:
    g = DependencyGraph({"a": {"deps": ["a"]}})
    with pytest.raises(DependencyGraphError, match="depends on itself"):
        g.validate()


def test_unknown_dependency_raises() -> None:
    g = DependencyGraph({"a": {"deps": ["b"]}})
    with pytest.raises(DependencyGraphError, match="unknown checker"):
        g.validate()


def test_cycle_raises() -> None:
    g = DependencyGraph({"a": {"deps": ["b"]}, "b": {"deps": ["a"]}})
    with pytest.raises(DependencyGraphError, match="Cycle detected"):
        g.validate()


# ---------------------------------------------------------------------------
# Priorities
# ---------------------------------------------------------------------------


def test_compute_priority_no_deps_is_zero() -> None:
    g = _graph(_CONFIG)
    assert g.compute_priority(_SINGLE_VIEW) == 0


def test_compute_priority_increments_with_depth() -> None:
    g = _graph({"a": {"deps": []}, "b": {"deps": ["a"]}, "c": {"deps": ["b"]}})
    assert g.compute_priority("a") == 0
    assert g.compute_priority("b") == 1
    assert g.compute_priority("c") == 2


# ---------------------------------------------------------------------------
# build_queue: single-view per-camera fan-out
# ---------------------------------------------------------------------------


def test_single_view_fans_out_per_camera() -> None:
    g = _graph(_CONFIG)
    queue = g.build_queue(
        [_SINGLE_VIEW],
        augmented_video_urls={"cam_a": "s3://a.mp4", "cam_b": "s3://b.mp4"},
        world_model_video_urls={"cam_a": "s3://ca.mp4", "cam_b": "s3://cb.mp4"},
    )
    names = {job.name for job in queue.iter_jobs()}
    assert single_view_job_name("cam_a") in names
    assert single_view_job_name("cam_b") in names


def test_single_view_missing_world_model_is_skipped() -> None:
    g = _graph(_CONFIG)
    queue = g.build_queue(
        [_SINGLE_VIEW],
        augmented_video_urls={"cam_a": "s3://a.mp4", "cam_b": "s3://b.mp4"},
        world_model_video_urls={"cam_a": "s3://ca.mp4"},  # cam_b missing
    )
    skipped = queue.get_job(single_view_job_name("cam_b"))
    assert skipped.state == JobState.SKIPPED
    running = queue.get_job(single_view_job_name("cam_a"))
    assert running.state != JobState.SKIPPED


# ---------------------------------------------------------------------------
# build_queue: hallucination per-camera fan-out
# ---------------------------------------------------------------------------


def test_hallucination_fans_out_per_camera() -> None:
    g = _graph(_CONFIG)
    queue = g.build_queue(
        [_HALLUCINATION],
        augmented_video_urls={"cam_a": "s3://a.mp4", "cam_b": "s3://b.mp4"},
        original_video_urls={"cam_a": "s3://oa.mp4", "cam_b": "s3://ob.mp4"},
    )
    by_name = {job.name: job for job in queue.iter_jobs()}
    assert parameterized_name(_HALLUCINATION, "cam_a") in by_name
    assert parameterized_name(_HALLUCINATION, "cam_b") in by_name
    # Each hallucination job carries its per-camera augmented + original video.
    job_a = by_name[parameterized_name(_HALLUCINATION, "cam_a")]
    assert job_a.params["augmented_video_url"] == "s3://a.mp4"
    assert job_a.params["original_video_url"] == "s3://oa.mp4"
    assert job_a.state != JobState.SKIPPED


def test_hallucination_missing_original_video_is_skipped() -> None:
    g = _graph(_CONFIG)
    queue = g.build_queue(
        [_HALLUCINATION],
        augmented_video_urls={"cam_a": "s3://a.mp4", "cam_b": "s3://b.mp4"},
        original_video_urls={"cam_a": "s3://oa.mp4"},  # cam_b missing
    )
    skipped = queue.get_job(parameterized_name(_HALLUCINATION, "cam_b"))
    assert skipped.state == JobState.SKIPPED
    assert "original" in (skipped.error or "")
    running = queue.get_job(parameterized_name(_HALLUCINATION, "cam_a"))
    assert running.state != JobState.SKIPPED


def test_hallucination_without_original_urls_skips_every_camera() -> None:
    g = _graph(_CONFIG)
    queue = g.build_queue(
        [_HALLUCINATION],
        augmented_video_urls={"cam_a": "s3://a.mp4", "cam_b": "s3://b.mp4"},
    )
    for cam in ("cam_a", "cam_b"):
        assert queue.get_job(parameterized_name(_HALLUCINATION, cam)).state == JobState.SKIPPED


# ---------------------------------------------------------------------------
# build_queue: attribute_verification per-camera fan-out
# ---------------------------------------------------------------------------


def test_attribute_verification_fans_out_per_camera_without_extra_videos() -> None:
    g = _graph(_CONFIG)
    queue = g.build_queue(
        [_ATTRIBUTE_VERIFICATION],
        augmented_video_urls={"cam_a": "s3://a.mp4", "cam_b": "s3://b.mp4"},
    )
    by_name = {job.name: job for job in queue.iter_jobs()}
    job_a = by_name[parameterized_name(_ATTRIBUTE_VERIFICATION, "cam_a")]
    job_b = by_name[parameterized_name(_ATTRIBUTE_VERIFICATION, "cam_b")]
    # Attribute verification only needs the augmented video; no original/world-model video and never SKIPPED for that.
    assert job_a.params["augmented_video_url"] == "s3://a.mp4"
    assert "original_video_url" not in job_a.params
    assert "world_model_video_url" not in job_a.params
    assert job_a.state != JobState.SKIPPED
    assert job_b.state != JobState.SKIPPED


def test_non_per_camera_checker_is_a_plain_job() -> None:
    """A non-per-camera checker becomes a single plain job carrying its raw config deps (no aggregator fan-out).

    The base has no cross-camera aggregator concept: a checker that merely declares a dependency on the per-camera
    single-view checker is scheduled as one ordinary job, and its single-view dependency is auto-included and fanned
    out per camera.
    """
    g = _graph({_SINGLE_VIEW: {"deps": []}, "report.summary": {"deps": [_SINGLE_VIEW]}})
    queue = g.build_queue(
        ["report.summary"],
        augmented_video_urls={"cam_a": "s3://a.mp4"},
        world_model_video_urls={"cam_a": "s3://ca.mp4"},
    )
    summary_jobs = [job for job in queue.iter_jobs() if job.base_name == "report.summary"]
    assert len(summary_jobs) == 1
    # Plain (unparameterized) job name and raw config deps -> no per-camera aggregator wiring.
    assert summary_jobs[0].name == "report.summary"
    assert summary_jobs[0].deps == {_SINGLE_VIEW}
    # The single-view dependency was auto-included and fanned out per camera.
    assert single_view_job_name("cam_a") in {job.name for job in queue.iter_jobs()}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
