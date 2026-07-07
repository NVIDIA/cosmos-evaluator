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
Per-request checker job lifecycle management for the Arbitrator.

Tracks each checker job through its in-memory state machine, exposes simple iteration helpers used by the
waiting-room scheduler, and cascades dependency failures. Retry pacing for HTTP 503 lives entirely on the
per-checker, per-replica :class:`~services.arbitrator.waiting_room_queue.CheckerGate` — this module no longer
schedules retries itself.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field
import enum
from typing import Any


class JobState(enum.Enum):
    PENDING = "pending"  # has unsatisfied deps
    READY = "ready"  # eligible for dispatch (or retry)
    DISPATCHED = "dispatched"  # HTTP request sent, awaiting accepted event
    ACCEPTED = "accepted"  # checker reserved capacity, processing in progress
    COMPLETED = "completed"  # terminal success
    FAILED = "failed"  # terminal failure (cascades to dependents)
    SKIPPED = "skipped"  # terminal: a dependency failed


_TERMINAL_STATES = frozenset({JobState.COMPLETED, JobState.FAILED, JobState.SKIPPED})


@dataclass
class CheckerJob:
    """A single checker job tracked by the queue.

    ``base_name`` identifies the underlying checker (e.g. ``av.objects_single_view``) and is used for endpoint / health
    lookups. ``name`` is the queue-unique job identity: for per-camera jobs it includes a camera-scoped suffix
    (e.g. ``av.objects_single_view[camera_front_wide_120fov]``) so that fan-out jobs dedupe against each other. For
    aggregator jobs (e.g. multi-view), ``name == base_name`` and ``params`` is empty.
    """

    name: str
    priority: int  # lower number = higher priority; typically topological depth
    deps: set[str]  # names of checker jobs this job depends on
    base_name: str = ""  # Backing checker service name (for endpoint lookups). Defaults to name.
    params: dict[str, str] = field(default_factory=dict)  # Per-job parameters (e.g. camera_name).
    state: JobState = field(default=JobState.PENDING, init=True)
    result: Any = field(default=None, init=False)
    error: str | None = field(default=None, init=False)
    attempt: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if not self.base_name:
            self.base_name = self.name


class CheckerQueue:
    """Manages the lifecycle of all checker jobs for a single Arbitrator request.

    Jobs progress through a state machine:
      PENDING -> READY (when all deps complete)
      READY -> DISPATCHED (on dispatch)
      DISPATCHED -> ACCEPTED (on accepted event)
      DISPATCHED -> READY (on rejection — HTTP 503; retry indefinitely, paced by the per-checker gate)
      ACCEPTED -> COMPLETED (on completed event)
      ACCEPTED -> FAILED (on error event or connection lost)
      FAILED -> cascades SKIPPED to all transitive dependents

    The retry invariant: retries only happen before accepted. Once a checker emits accepted, the job will reach a
    terminal state (COMPLETED or FAILED).
    """

    def __init__(self, jobs: list[CheckerJob] | None = None) -> None:
        self._jobs: dict[str, CheckerJob] = {}

        # Reverse dependency map: name -> set of job names that depend on it
        self._dependents: dict[str, set[str]] = {}

        if jobs:
            self.add_jobs(jobs)

    def add_jobs(self, jobs: list[CheckerJob]) -> None:
        """Add jobs to the queue using union-merge semantics.

        If a job with the same ``name`` is already present, the incoming job is treated as a no-op (existing job is
        preserved). This lets fan-out builders safely emit overlapping parameterized jobs (e.g. single-view jobs
        requested directly plus single-view jobs synthesized as multi-view dependencies) without having to deduplicate
        ahead of time.

        The initial state of a newly added job is set here:
          - PENDING if it has dependencies, READY otherwise.
        Callers that want to inject jobs in a terminal state (e.g. SKIPPED) should mutate the job's ``state`` (and
        ``error``) immediately after calling ``add_jobs``.
        """
        new_jobs: list[CheckerJob] = []
        for job in jobs:
            if job.name in self._jobs:
                continue
            self._jobs[job.name] = job
            self._dependents.setdefault(job.name, set())
            new_jobs.append(job)

        for job in new_jobs:
            for dep in job.deps:
                self._dependents.setdefault(dep, set()).add(job.name)

        for job in new_jobs:
            job.state = JobState.PENDING if job.deps else JobState.READY

    def get_job(self, name: str) -> CheckerJob:
        """Return a job by name."""
        return self._jobs[name]

    def iter_jobs(self) -> Iterator[CheckerJob]:
        """Iterate all jobs in insertion order. Used by the waiting-room scheduler."""
        return iter(self._jobs.values())

    def get_ready_jobs(self) -> list[CheckerJob]:
        """Return all READY jobs, sorted by priority (ascending).

        Retry pacing lives on the per-checker gate, not on the job — so any READY job is immediately
        eligible for the scheduler to consider; the gate decides whether the dispatch fires *now*.
        """
        ready = [j for j in self._jobs.values() if j.state == JobState.READY]
        return sorted(ready, key=lambda j: j.priority)

    def mark_dispatched(self, name: str) -> None:
        """READY -> DISPATCHED. Increments the attempt counter."""
        job = self._jobs[name]
        assert job.state == JobState.READY, f"{name}: expected READY, got {job.state}"
        job.state = JobState.DISPATCHED
        job.attempt += 1

    def mark_accepted(self, name: str) -> None:
        """DISPATCHED -> ACCEPTED. The checker has reserved capacity. Idempotent.

        For streaming dispatchers ``mark_accepted`` fires twice — once when the checker emits the ``accepted``
        NDJSON event, and again from the scheduler's existing 200-branch when the streaming consumer returns.
        Treating the second call as a no-op keeps the dispatch path dispatcher-agnostic.
        """
        job = self._jobs[name]
        if job.state == JobState.ACCEPTED:
            return
        assert job.state == JobState.DISPATCHED, f"{name}: expected DISPATCHED, got {job.state}"
        job.state = JobState.ACCEPTED

    def mark_completed(self, name: str, result: Any) -> None:
        """ACCEPTED -> COMPLETED. Promotes PENDING dependents whose all deps are now done."""
        job = self._jobs[name]
        assert job.state == JobState.ACCEPTED, f"{name}: expected ACCEPTED, got {job.state}"
        job.state = JobState.COMPLETED
        job.result = result

        for dep_name in self._dependents.get(name, set()):
            dep_job = self._jobs[dep_name]
            if dep_job.state == JobState.PENDING and self._all_deps_completed(dep_job):
                dep_job.state = JobState.READY

    def mark_rejected(self, name: str, error: str) -> None:
        """DISPATCHED -> READY. Pure state flip; the per-checker gate paces retries.

        Retries are unbounded (a checker is assumed to never be permanently broken — a 503 is back-pressure,
        not failure). The gate's escalating backoff is the only timer; ``CheckerQueue`` no longer holds any
        per-job retry state.
        """
        job = self._jobs[name]
        assert job.state == JobState.DISPATCHED, f"{name}: expected DISPATCHED, got {job.state}"
        job.state = JobState.READY
        job.error = error

    def mark_failed(self, name: str, error: str) -> None:
        """DISPATCHED/ACCEPTED -> FAILED. Cascades SKIPPED to all transitive dependents."""
        job = self._jobs[name]
        assert job.state in (JobState.DISPATCHED, JobState.ACCEPTED), (
            f"{name}: expected DISPATCHED or ACCEPTED, got {job.state}"
        )
        job.state = JobState.FAILED
        job.error = error
        self._cascade_skip(name)

    def is_done(self) -> bool:
        """True when all jobs are in a terminal state."""
        return all(j.state in _TERMINAL_STATES for j in self._jobs.values())

    def get_results(self) -> dict[str, Any]:
        """Return a summary of all jobs keyed by checker name."""
        return {
            name: {
                "state": job.state.value,
                "result": job.result,
                "error": job.error,
                "attempts": job.attempt,
            }
            for name, job in self._jobs.items()
        }

    def _all_deps_completed(self, job: CheckerJob) -> bool:
        return all(self._jobs[dep].state == JobState.COMPLETED for dep in job.deps if dep in self._jobs)

    def _cascade_skip(self, failed_name: str) -> None:
        """BFS: transitively mark all downstream dependents as SKIPPED."""
        queue = list(self._dependents.get(failed_name, set()))
        visited: set[str] = set()
        while queue:
            dep_name = queue.pop()
            if dep_name in visited:
                continue
            visited.add(dep_name)
            dep_job = self._jobs[dep_name]
            if dep_job.state not in _TERMINAL_STATES:
                dep_job.state = JobState.SKIPPED
                dep_job.error = f"Dependency '{failed_name}' failed"
                queue.extend(self._dependents.get(dep_name, set()))
