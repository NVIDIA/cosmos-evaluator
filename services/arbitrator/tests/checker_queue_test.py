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

import sys

import pytest

from services.arbitrator.checker_queue import CheckerJob, CheckerQueue, JobState

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _job(name: str, priority: int = 0, deps: set[str] | None = None) -> CheckerJob:
    return CheckerJob(name=name, priority=priority, deps=deps or set())


def _ready_queue(*names: str) -> CheckerQueue:
    """Queue of independent jobs (no deps) — all start READY."""
    return CheckerQueue([_job(n) for n in names])


def _dispatch(q: CheckerQueue, name: str) -> None:
    q.mark_dispatched(name)


def _accept(q: CheckerQueue, name: str) -> None:
    q.mark_dispatched(name)
    q.mark_accepted(name)


def _complete(q: CheckerQueue, name: str, result: object = None) -> None:
    _accept(q, name)
    q.mark_completed(name, result)


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------


def test_jobs_without_deps_start_ready() -> None:
    q = _ready_queue("a", "b")
    assert q.get_job("a").state == JobState.READY
    assert q.get_job("b").state == JobState.READY


def test_jobs_with_deps_start_pending() -> None:
    q = CheckerQueue([_job("a"), _job("b", deps={"a"})])
    assert q.get_job("a").state == JobState.READY
    assert q.get_job("b").state == JobState.PENDING


# ---------------------------------------------------------------------------
# Happy-path state transitions
# ---------------------------------------------------------------------------


def test_happy_path_state_transitions() -> None:
    q = _ready_queue("a")
    assert q.get_job("a").state == JobState.READY

    q.mark_dispatched("a")
    assert q.get_job("a").state == JobState.DISPATCHED

    q.mark_accepted("a")
    assert q.get_job("a").state == JobState.ACCEPTED

    q.mark_completed("a", result={"score": 1.0})
    assert q.get_job("a").state == JobState.COMPLETED
    assert q.get_job("a").result == {"score": 1.0}


def test_mark_dispatched_increments_attempt() -> None:
    q = _ready_queue("a")
    assert q.get_job("a").attempt == 0
    q.mark_dispatched("a")
    assert q.get_job("a").attempt == 1


# ---------------------------------------------------------------------------
# Rejection: pure state flip (DISPATCHED -> READY)
#
# All retry pacing now lives in the waiting room's per-checker CheckerGate; the
# CheckerQueue only owns the per-job state machine. ``mark_rejected`` is a pure
# DISPATCHED -> READY flip, with no backoff timestamps, no surrender threshold,
# and no jitter.
# ---------------------------------------------------------------------------


def test_rejection_returns_job_to_ready() -> None:
    q = _ready_queue("a")
    q.mark_dispatched("a")
    q.mark_rejected("a", error="HTTP 503")
    assert q.get_job("a").state == JobState.READY


def test_rejection_appears_in_get_ready_jobs_immediately() -> None:
    """A rejected job is immediately READY again — pacing is the gate's job, not the queue's."""
    q = _ready_queue("a")
    q.mark_dispatched("a")
    q.mark_rejected("a", error="HTTP 503")
    ready = {j.name for j in q.get_ready_jobs()}
    assert ready == {"a"}


def test_rejection_records_error_on_job() -> None:
    q = _ready_queue("a")
    q.mark_dispatched("a")
    q.mark_rejected("a", error="HTTP 503")
    assert q.get_job("a").error == "HTTP 503"


def test_repeated_rejection_keeps_requeueing() -> None:
    """No surrender path: as many 503 rebounds as the gate produces are tolerated."""
    q = _ready_queue("a")
    for _ in range(50):
        q.mark_dispatched("a")
        q.mark_rejected("a", "busy")
    assert q.get_job("a").state == JobState.READY


# ---------------------------------------------------------------------------
# Failure and cascade
# ---------------------------------------------------------------------------


def test_accepted_job_can_be_failed() -> None:
    q = _ready_queue("a")
    _accept(q, "a")
    q.mark_failed("a", error="CUDA OOM")
    assert q.get_job("a").state == JobState.FAILED
    assert q.get_job("a").error == "CUDA OOM"


def test_dispatched_job_can_be_failed() -> None:
    """mark_failed is valid from DISPATCHED (e.g. NotImplementedError before HTTP call)."""
    q = _ready_queue("a")
    q.mark_dispatched("a")
    q.mark_failed("a", error="Not implemented")
    assert q.get_job("a").state == JobState.FAILED


def test_failure_cascades_to_direct_dependent() -> None:
    q = CheckerQueue([_job("a"), _job("b", deps={"a"})])
    _accept(q, "a")
    q.mark_failed("a", "error")
    assert q.get_job("b").state == JobState.SKIPPED


def test_failure_cascades_transitively() -> None:
    # a -> b -> c
    q = CheckerQueue([_job("a"), _job("b", deps={"a"}), _job("c", deps={"b"})])
    _accept(q, "a")
    q.mark_failed("a", "error")
    assert q.get_job("b").state == JobState.SKIPPED
    assert q.get_job("c").state == JobState.SKIPPED


def test_cascade_does_not_overwrite_already_completed_job() -> None:
    # a -> c, b -> c; a completes, b fails — c was never dispatched so still PENDING
    q = CheckerQueue([_job("a"), _job("b"), _job("c", deps={"a", "b"})])
    _complete(q, "a")
    # c is still PENDING (b not done yet)
    _accept(q, "b")
    q.mark_failed("b", "error")
    # c should be SKIPPED, not COMPLETED
    assert q.get_job("c").state == JobState.SKIPPED


# ---------------------------------------------------------------------------
# Dependency unblocking
# ---------------------------------------------------------------------------


def test_dependent_becomes_ready_when_dep_completes() -> None:
    q = CheckerQueue([_job("a"), _job("b", deps={"a"})])
    assert q.get_job("b").state == JobState.PENDING
    _complete(q, "a")
    assert q.get_job("b").state == JobState.READY


def test_dependent_with_two_deps_waits_for_both() -> None:
    q = CheckerQueue([_job("a"), _job("b"), _job("c", deps={"a", "b"})])
    _complete(q, "a")
    assert q.get_job("c").state == JobState.PENDING  # still waiting for b
    _complete(q, "b")
    assert q.get_job("c").state == JobState.READY


def test_diamond_dependency() -> None:
    # a -> b, a -> c, b -> d, c -> d
    q = CheckerQueue(
        [
            _job("a"),
            _job("b", deps={"a"}),
            _job("c", deps={"a"}),
            _job("d", deps={"b", "c"}),
        ]
    )
    _complete(q, "a")
    assert q.get_job("b").state == JobState.READY
    assert q.get_job("c").state == JobState.READY
    assert q.get_job("d").state == JobState.PENDING

    _complete(q, "b")
    assert q.get_job("d").state == JobState.PENDING  # c not done yet

    _complete(q, "c")
    assert q.get_job("d").state == JobState.READY


# ---------------------------------------------------------------------------
# Priority ordering
# ---------------------------------------------------------------------------


def test_get_ready_jobs_sorted_by_priority() -> None:
    q = CheckerQueue(
        [
            _job("high", priority=0),
            _job("low", priority=2),
            _job("mid", priority=1),
        ]
    )
    names = [j.name for j in q.get_ready_jobs()]
    assert names == ["high", "mid", "low"]


def test_get_ready_jobs_excludes_dispatched_and_pending() -> None:
    q = CheckerQueue([_job("a"), _job("b"), _job("c", deps={"a"})])
    q.mark_dispatched("b")
    ready_names = {j.name for j in q.get_ready_jobs()}
    assert ready_names == {"a"}


# ---------------------------------------------------------------------------
# is_done
# ---------------------------------------------------------------------------


def test_is_done_false_when_active_jobs_exist() -> None:
    q = _ready_queue("a")
    assert not q.is_done()


def test_is_done_true_when_all_terminal() -> None:
    q = _ready_queue("a")
    _complete(q, "a")
    assert q.is_done()


def test_is_done_true_when_mixed_terminal_states() -> None:
    q = CheckerQueue([_job("a"), _job("b", deps={"a"})])
    _accept(q, "a")
    q.mark_failed("a", "error")
    # a=FAILED, b=SKIPPED — both terminal
    assert q.is_done()


# ---------------------------------------------------------------------------
# iter_jobs (used by the waiting room to scan per-checker job state)
# ---------------------------------------------------------------------------


def test_iter_jobs_yields_every_job_exactly_once() -> None:
    q = CheckerQueue([_job("a"), _job("b", deps={"a"}), _job("c")])
    names = sorted(j.name for j in q.iter_jobs())
    assert names == ["a", "b", "c"]


def test_iter_jobs_reflects_post_transition_state() -> None:
    q = _ready_queue("a", "b")
    q.mark_dispatched("a")
    states = {j.name: j.state for j in q.iter_jobs()}
    assert states == {"a": JobState.DISPATCHED, "b": JobState.READY}


# ---------------------------------------------------------------------------
# get_results
# ---------------------------------------------------------------------------


def test_get_results_format() -> None:
    q = _ready_queue("a")
    _complete(q, "a", result={"score": 0.9})
    results = q.get_results()
    assert results["a"]["state"] == "completed"
    assert results["a"]["result"] == {"score": 0.9}
    assert results["a"]["error"] is None
    assert results["a"]["attempts"] == 1


def test_get_results_includes_all_jobs() -> None:
    q = CheckerQueue([_job("a"), _job("b", deps={"a"})])
    results = q.get_results()
    assert set(results.keys()) == {"a", "b"}


# ---------------------------------------------------------------------------
# Flat parallel (no deps)
# ---------------------------------------------------------------------------


def test_all_independent_jobs_start_ready() -> None:
    q = _ready_queue("egomotion", "objects_single_view", "vlm")
    ready = {j.name for j in q.get_ready_jobs()}
    assert ready == {"egomotion", "objects_single_view", "vlm"}


# ---------------------------------------------------------------------------
# add_jobs union-merge semantics and parameterized identity
# ---------------------------------------------------------------------------


def test_add_jobs_union_merge_is_noop_for_duplicate_names() -> None:
    """Adding a job whose name already exists leaves the existing job untouched."""
    q = CheckerQueue([_job("a")])
    _complete(q, "a", result={"score": 1.0})

    # Re-add a job with the same name — existing completed job must be preserved.
    q.add_jobs([_job("a")])
    assert q.get_job("a").state == JobState.COMPLETED
    assert q.get_job("a").result == {"score": 1.0}
    assert len(q.get_results()) == 1


def test_add_jobs_adds_new_jobs_with_correct_initial_state() -> None:
    q = CheckerQueue([_job("a")])
    q.add_jobs([_job("b"), _job("c", deps={"a"})])
    assert q.get_job("b").state == JobState.READY
    assert q.get_job("c").state == JobState.PENDING


def test_add_jobs_wires_dependents_for_unblocking() -> None:
    """After add_jobs, completing an existing job unblocks a newly added dependent."""
    q = CheckerQueue([_job("a")])
    q.add_jobs([_job("b", deps={"a"})])
    assert q.get_job("b").state == JobState.PENDING
    _complete(q, "a")
    assert q.get_job("b").state == JobState.READY


def test_checker_job_base_name_defaults_to_name() -> None:
    """CheckerJob.base_name defaults to the queue-unique name when not set explicitly."""
    job = CheckerJob(name="foo", priority=0, deps=set())
    assert job.base_name == "foo"


def test_checker_job_parameterized_base_name_distinct_from_name() -> None:
    """For parameterized fan-out jobs, base_name and name are different."""
    job = CheckerJob(
        name="av.objects_single_view[camera_front_wide_120fov]",
        base_name="av.objects_single_view",
        priority=0,
        deps=set(),
        params={"camera_name": "camera_front_wide_120fov"},
    )
    assert job.base_name == "av.objects_single_view"
    assert job.name == "av.objects_single_view[camera_front_wide_120fov]"


def test_parameterized_jobs_with_same_base_name_coexist() -> None:
    """Two fan-out jobs with the same base_name but different params are distinct queue entries."""
    q = CheckerQueue(
        [
            CheckerJob(
                name="av.vlm[cam_a]",
                base_name="av.vlm",
                priority=0,
                deps=set(),
                params={"camera_name": "cam_a"},
            ),
            CheckerJob(
                name="av.vlm[cam_b]",
                base_name="av.vlm",
                priority=0,
                deps=set(),
                params={"camera_name": "cam_b"},
            ),
        ]
    )
    assert q.get_job("av.vlm[cam_a]").state == JobState.READY
    assert q.get_job("av.vlm[cam_b]").state == JobState.READY
    assert q.get_job("av.vlm[cam_a]").base_name == "av.vlm"
    assert q.get_job("av.vlm[cam_b]").base_name == "av.vlm"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
