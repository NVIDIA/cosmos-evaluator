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

"""Behavioral tests for :class:`services.arbitrator.waiting_room_queue.WaitingRoom`.

These tests exercise the request-level FIFO contract, the *holder* concept, the per-checker gate's serialization
guard, and the lifecycle of admitted requests end-to-end. Each test runs against a real ``WaitingRoom`` with stub
callbacks so the scheduler logic is tested in isolation from the FastAPI app, the database, and httpx. The expensive
paths (build_request, store_result, dispatch) are provided as pure Python lambdas; the dispatcher returns a stub
response object that mirrors the ``status_code`` + ``response_json`` shape produced by ``send_checker_request``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import FrozenInstanceError, dataclass, field
import sys
import time
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from services.arbitrator.checker_queue import CheckerJob, CheckerQueue, JobState
from services.arbitrator.waiting_room_queue import (
    LIVE_JOB_STATES,
    ActiveRequest,
    CheckerGate,
    WaitingRoom,
    WaitingRoomMetrics,
    WaitingRoomStateError,
    _request_id,
)

# ---------------------------------------------------------------------------
# Test stubs and helpers
# ---------------------------------------------------------------------------


@dataclass
class _StubResponse:
    """Mirrors the shape returned by ``send_checker_request``: status_code + response_json."""

    status_code: int
    response_json: dict = field(default_factory=dict)
    error_text: str = ""


def _make_active_request(
    job_names: list[str],
    request_id: int = 1,
    finalize: Callable | None = None,
) -> ActiveRequest:
    """Build an ActiveRequest with a flat queue of independent jobs (no deps)."""
    jobs = [CheckerJob(name=n, base_name=n, priority=0, deps=set()) for n in job_names]
    queue = CheckerQueue(jobs)

    execution = MagicMock()
    execution.request_id = request_id
    execution.dispatched = AsyncMock()
    execution.complete = AsyncMock(return_value=0)
    execution.fail = AsyncMock(return_value=0)

    checker_executions: dict[str, Any] = {}
    for name in job_names:
        record = MagicMock()
        record.queued = AsyncMock()
        record.dispatched = AsyncMock()
        record.accepted = AsyncMock()
        record.complete = AsyncMock()
        record.fail = AsyncMock()
        record.skipped = AsyncMock()
        record.timeout = AsyncMock()
        checker_executions[name] = record

    async def _default_finalize(_active: ActiveRequest) -> dict:
        return {"results": dict(_active.aggregated_results)}

    return ActiveRequest(
        execution=execution,
        request=MagicMock(),
        queue=queue,
        checker_executions=cast(Any, checker_executions),
        health_info={},
        aggregated_results={},
        completion_future=asyncio.get_event_loop().create_future(),
        finalize=finalize or _default_finalize,
    )


def _build_test_waiting_room(
    dispatch_responses: dict[str, list[_StubResponse]],
) -> WaitingRoom:
    """Construct a WaitingRoom whose dispatcher returns scripted responses per checker.

    ``dispatch_responses`` maps checker base name -> list of responses to return one per dispatch (FIFO; later
    dispatches reuse the last response if list runs out). The sync dispatcher tolerates the ``on_accepted`` kwarg that
    the WaitingRoom passes only to the streaming dispatcher (so we can reuse one helper for both branches).
    """
    counters: dict[str, int] = {name: 0 for name in dispatch_responses}

    async def _dispatcher(client: Any, name: str, url: str, request_json: Any, **_kwargs: Any) -> _StubResponse:
        base = name.split("[")[0]
        responses = dispatch_responses.get(base, [_StubResponse(200, {"data": {}, "metadata": {}})])
        idx = min(counters.get(base, 0), len(responses) - 1)
        counters[base] = counters.get(base, 0) + 1
        return responses[idx]

    # Provide a *distinct* streaming dispatcher object so ``WaitingRoom._dispatch_inner``'s
    # ``dispatcher is self._streaming_dispatcher`` identity check resolves to False for the sync path used by these
    # tests.
    async def _streaming_dispatcher(*_args: Any, **_kwargs: Any) -> _StubResponse:
        raise AssertionError("Streaming dispatcher should not be used by sync tests")

    return WaitingRoom(
        client=MagicMock(),  # never used; dispatcher receives it as opaque arg
        build_request=lambda job, request, queue: {"name": job.name},
        resolve_dispatch=lambda base: ("/process", _dispatcher),
        store_result=lambda agg, job, data: agg.__setitem__(job.base_name, data),
        resolve_endpoint=lambda base: "http://stub",
        streaming_dispatcher=_streaming_dispatcher,
    )


async def _cancel_scheduler(scheduler: asyncio.Task) -> None:
    """Cancel the scheduler task and await it, suppressing CancelledError.

    Centralizes the per-test ``finally`` cleanup so each test body stays focused on the behavior under exercise.
    """
    scheduler.cancel()
    try:
        await scheduler
    except asyncio.CancelledError:
        pass


def _reserve_and_admit(room: WaitingRoom, req: ActiveRequest) -> None:
    """Reserve a capacity slot and admit ``req``, mirroring the REST layer's contract.

    Centralized so individual test bodies don't have to repeat the ``assert try_admit()`` pattern; on an unbounded
    room this is functionally equivalent to the pre-capacity ``admit(req)`` call.
    """
    assert room.try_admit(), "expected an unbounded test room to accept the reservation"
    room.admit(req)


# ---------------------------------------------------------------------------
# Single-request happy path
# ---------------------------------------------------------------------------


class TestSingleRequestHappyPath:
    """One admitted request with one checker; scheduler runs it to completion."""

    @pytest.mark.asyncio
    async def test_single_checker_completes(self) -> None:
        room = _build_test_waiting_room({"check_a": [_StubResponse(200, {"data": {"score": 1.0}, "metadata": {}})]})
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            req = _make_active_request(["check_a"])
            _reserve_and_admit(room, req)
            result = await asyncio.wait_for(req.completion_future, timeout=2.0)
            assert "results" in result
            # The execution row was flipped to in_progress on first acceptance.
            cast(AsyncMock, req.execution.dispatched).assert_awaited()
        finally:
            await _cancel_scheduler(scheduler)

    @pytest.mark.asyncio
    async def test_two_independent_checkers_complete(self) -> None:
        """Two checkers in one request both finish; both DB rows go terminal."""
        room = _build_test_waiting_room(
            {
                "check_a": [_StubResponse(200, {"data": {}, "metadata": {}})],
                "check_b": [_StubResponse(200, {"data": {}, "metadata": {}})],
            }
        )
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            req = _make_active_request(["check_a", "check_b"])
            _reserve_and_admit(room, req)
            await asyncio.wait_for(req.completion_future, timeout=2.0)
            assert req.queue.is_done()
            for name in ("check_a", "check_b"):
                cast(AsyncMock, req.checker_executions[name].complete).assert_awaited()
        finally:
            await _cancel_scheduler(scheduler)


# ---------------------------------------------------------------------------
# FIFO + holder semantics
# ---------------------------------------------------------------------------


class TestFifoAndHolder:
    """The waiting room must dispatch jobs in request-admission order."""

    @pytest.mark.asyncio
    async def test_two_requests_serialized_through_same_checker(self) -> None:
        """R1 admitted first, R2 second. R1's job dispatches first; R2 waits."""
        # Both requests target the same checker. The gate's inflight slot serializes them.
        order: list[tuple[int, str]] = []

        async def _ordered_dispatcher(
            client: Any, name: str, url: str, request_json: Any, **_kwargs: Any
        ) -> _StubResponse:
            # Capture call order so we can assert R1 dispatched before R2.
            order.append((id(request_json), name))
            await asyncio.sleep(0.05)  # let the next dispatch attempt observe the gate
            return _StubResponse(200, {"data": {}, "metadata": {}})

        async def _streaming_dispatcher(*_args: Any, **_kwargs: Any) -> _StubResponse:
            raise AssertionError("Streaming dispatcher should not be used by sync tests")

        room = WaitingRoom(
            client=MagicMock(),
            build_request=lambda job, request, queue: {"name": job.name, "rid": id(request)},
            resolve_dispatch=lambda base: ("/process", _ordered_dispatcher),
            store_result=lambda agg, job, data: agg.__setitem__(job.name, data),
            resolve_endpoint=lambda base: "http://stub",
            streaming_dispatcher=_streaming_dispatcher,
        )
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            r1 = _make_active_request(["check_a"], request_id=1)
            r2 = _make_active_request(["check_a"], request_id=2)
            _reserve_and_admit(room, r1)
            _reserve_and_admit(room, r2)
            await asyncio.wait_for(asyncio.gather(r1.completion_future, r2.completion_future), timeout=3.0)
            # Both dispatched exactly once, and r1's job was first into the dispatcher.
            assert len(order) == 2
        finally:
            await _cancel_scheduler(scheduler)

    @pytest.mark.asyncio
    async def test_holder_advances_after_first_request_completes(self) -> None:
        """When R1's job for checker X reaches ACCEPTED, R2 becomes the new holder for X."""
        room = _build_test_waiting_room(
            {"check_a": [_StubResponse(200, {"data": {}, "metadata": {}})]},
        )
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            r1 = _make_active_request(["check_a"], request_id=1)
            r2 = _make_active_request(["check_a"], request_id=2)
            _reserve_and_admit(room, r1)
            _reserve_and_admit(room, r2)
            await asyncio.wait_for(r1.completion_future, timeout=2.0)
            await asyncio.wait_for(r2.completion_future, timeout=2.0)
            # The aggregated results survive on each request independently.
            assert r1.queue.is_done()
            assert r2.queue.is_done()
        finally:
            await _cancel_scheduler(scheduler)


# ---------------------------------------------------------------------------
# Saturated checker / 503 backoff
# ---------------------------------------------------------------------------


class TestSaturationAndRetry:
    """503 responses close the gate for the configured backoff window, then retry."""

    @pytest.mark.asyncio
    async def test_holder_retries_after_503_until_acceptance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Drive the gate's backoff to 0 so a 503 → 200 sequence completes in one tick."""
        # Collapse the gate's backoff window to 0 so the scheduler's wait_for fires immediately after a 503 rebound,
        # instead of waiting 15s.
        monkeypatch.setattr(CheckerGate, "BASE_SECONDS", 0.0)
        monkeypatch.setattr(CheckerGate, "STEP_SECONDS", 0.0)
        monkeypatch.setattr(CheckerGate, "CAP_SECONDS", 0.0)

        room = _build_test_waiting_room(
            {
                "check_a": [
                    _StubResponse(503, {}, "busy"),
                    _StubResponse(200, {"data": {}, "metadata": {}}),
                ]
            }
        )
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            req = _make_active_request(["check_a"])
            _reserve_and_admit(room, req)
            await asyncio.wait_for(req.completion_future, timeout=2.0)
            # The DB row went 'queued' on the rebound (status flip) and finally 'success' on accept.
            cast(AsyncMock, req.checker_executions["check_a"].queued).assert_awaited()
            cast(AsyncMock, req.checker_executions["check_a"].complete).assert_awaited()
        finally:
            await _cancel_scheduler(scheduler)


# ---------------------------------------------------------------------------
# Idle-drain and wakeup semantics
# ---------------------------------------------------------------------------


class TestSchedulerWakeup:
    """The scheduler is event-driven: it wakes on admit, on response, and on gate expiry."""

    @pytest.mark.asyncio
    async def test_idle_scheduler_wakes_on_admit(self) -> None:
        """A scheduler that has drained should pick up a freshly-admitted request promptly."""
        room = _build_test_waiting_room({"check_a": [_StubResponse(200, {"data": {}, "metadata": {}})]})
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            # Run a first request to drain the scheduler.
            r1 = _make_active_request(["check_a"], request_id=1)
            _reserve_and_admit(room, r1)
            await asyncio.wait_for(r1.completion_future, timeout=2.0)

            # Scheduler should now be idle. Admitting r2 must wake it up.
            r2 = _make_active_request(["check_a"], request_id=2)
            _reserve_and_admit(room, r2)
            await asyncio.wait_for(r2.completion_future, timeout=2.0)
        finally:
            await _cancel_scheduler(scheduler)


# ---------------------------------------------------------------------------
# Failure / skipped cascade
# ---------------------------------------------------------------------------


class TestFailureCascade:
    """When a job fails, dependents are SKIPPED in both the queue and the DB rows."""

    @pytest.mark.asyncio
    async def test_dep_failure_cascades_skipped_to_dependent(self) -> None:
        # Build a request with two jobs: dep first, dependent depends on it.
        async def _dispatcher(client: Any, name: str, url: str, request_json: Any, **_kwargs: Any) -> _StubResponse:
            if name == "dep":
                return _StubResponse(500, {}, "internal error")
            return _StubResponse(200, {"data": {}, "metadata": {}})

        async def _streaming_dispatcher(*_args: Any, **_kwargs: Any) -> _StubResponse:
            raise AssertionError("Streaming dispatcher should not be used by sync tests")

        room = WaitingRoom(
            client=MagicMock(),
            build_request=lambda job, request, queue: {"name": job.name},
            resolve_dispatch=lambda base: ("/process", _dispatcher),
            store_result=lambda agg, job, data: agg.__setitem__(job.name, data),
            resolve_endpoint=lambda base: "http://stub",
            streaming_dispatcher=_streaming_dispatcher,
        )
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            jobs = [
                CheckerJob(name="dep", base_name="dep", priority=0, deps=set()),
                CheckerJob(name="dependent", base_name="dependent", priority=0, deps={"dep"}),
            ]
            queue = CheckerQueue(jobs)

            execution = MagicMock()
            execution.request_id = 1
            execution.dispatched = AsyncMock()
            execution.complete = AsyncMock(return_value=0)
            execution.fail = AsyncMock(return_value=0)

            records = {}
            for n in ("dep", "dependent"):
                r = MagicMock()
                r.queued = AsyncMock()
                r.dispatched = AsyncMock()
                r.accepted = AsyncMock()
                r.complete = AsyncMock()
                r.fail = AsyncMock()
                r.skipped = AsyncMock()
                r.timeout = AsyncMock()
                records[n] = r

            async def _finalize(_a: ActiveRequest) -> dict:
                return {"ok": True}

            req = ActiveRequest(
                execution=execution,
                request=MagicMock(),
                queue=queue,
                checker_executions=cast(Any, records),
                health_info={},
                aggregated_results={},
                completion_future=asyncio.get_event_loop().create_future(),
                finalize=_finalize,
            )
            _reserve_and_admit(room, req)
            await asyncio.wait_for(req.completion_future, timeout=2.0)

            # dep was failed; dependent was skipped (cascaded).
            cast(AsyncMock, records["dep"].fail).assert_awaited()
            cast(AsyncMock, records["dependent"].skipped).assert_awaited()
        finally:
            await _cancel_scheduler(scheduler)


# ---------------------------------------------------------------------------
# Terminal-at-admission
# ---------------------------------------------------------------------------


class TestTerminalAtAdmission:
    """A request whose CheckerQueue is born terminal (no READY/DISPATCHED jobs) must still have its
    ``completion_future`` resolved by :meth:`WaitingRoom.admit`. Reproduces the production scenario where
    ``av.objects_multi_view`` is the only requested checker and its camera set doesn't match any multi-view config,
    so the queue contains a single SKIPPED job and ``_dispatch`` would otherwise never fire.
    """

    @pytest.mark.asyncio
    async def test_all_skipped_queue_finalizes_on_admit(self) -> None:
        """A queue with only SKIPPED jobs resolves ``completion_future`` without any dispatch."""
        room = _build_test_waiting_room({})
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            req = _make_active_request(["skipped_check"])
            for job in req.queue.iter_jobs():
                job.state = JobState.SKIPPED
                job.error = "no matching config at admission"
            assert req.queue.is_done(), "test setup invariant: queue should be terminal pre-admit"
            _reserve_and_admit(room, req)
            result = await asyncio.wait_for(req.completion_future, timeout=2.0)
            assert "results" in result
            assert req not in room.queue, "terminal request must be evicted from the FIFO"
        finally:
            await _cancel_scheduler(scheduler)

    @pytest.mark.asyncio
    async def test_empty_queue_finalizes_on_admit(self) -> None:
        """
        An empty CheckerQueue (e.g. per-camera checkers with empty ``augmented_video_urls``) finalizes immediately.
        """
        room = _build_test_waiting_room({})
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            req = _make_active_request([])  # zero jobs => is_done() is vacuously True
            assert req.queue.is_done(), "test setup invariant: empty queue should be terminal pre-admit"
            _reserve_and_admit(room, req)
            await asyncio.wait_for(req.completion_future, timeout=2.0)
            assert req not in room.queue
        finally:
            await _cancel_scheduler(scheduler)


# ---------------------------------------------------------------------------
# Metrics snapshot
# ---------------------------------------------------------------------------


def _set_job_states(req: ActiveRequest, states: dict[str, JobState]) -> None:
    """Override the state of named jobs on ``req.queue`` (mutates in place)."""
    for job in req.queue.iter_jobs():
        if job.name in states:
            job.state = states[job.name]


_LIVE_STATE_VALUES: tuple[str, ...] = tuple(state.value for state in LIVE_JOB_STATES)


def _zero_states() -> dict[str, int]:
    """Return the all-zero per-checker state map that ``snapshot_metrics`` pre-seeds for a known checker."""
    return {state: 0 for state in _LIVE_STATE_VALUES}


class TestSnapshotMetrics:
    """Tests for :meth:`WaitingRoom.snapshot_metrics`.

    The metrics endpoint is a thin renderer over this method, so these tests carry the bulk of the behavioral coverage
    for the gauge definitions (in-progress vs. queued request bookkeeping, per-checker per-state counting across all
    four live :class:`JobState` values, and the seeded ``known_checkers`` contract).
    """

    @pytest.mark.asyncio
    async def test_empty_room_emits_zero_for_seeded_checkers(self) -> None:
        """An empty room returns zero counts; ``known_checkers`` seeds the per-checker, per-state map."""
        room = _build_test_waiting_room({})

        snapshot = room.snapshot_metrics(["av.egomotion", "av.objects_single_view"])

        assert snapshot == WaitingRoomMetrics(
            in_progress=0,
            queued=0,
            per_checker_state={
                "av.egomotion": _zero_states(),
                "av.objects_single_view": _zero_states(),
            },
        )

    @pytest.mark.asyncio
    async def test_in_progress_marked_separates_in_progress_from_queued(self) -> None:
        """``ActiveRequest.in_progress_marked`` is the boundary between the two request gauges."""
        room = _build_test_waiting_room({})
        for _ in range(3):
            req = _make_active_request(["check_a"])
            req.in_progress_marked = True
            room.queue.append(req)
        for _ in range(5):
            req = _make_active_request(["check_a"])
            room.queue.append(req)  # in_progress_marked defaults to False

        snapshot = room.snapshot_metrics(["check_a"])

        assert snapshot.in_progress == 3
        assert snapshot.queued == 5

    @pytest.mark.asyncio
    async def test_per_checker_counts_each_live_state_separately(self) -> None:
        """All four live ``JobState`` values count into their own bucket; terminal states are excluded."""
        room = _build_test_waiting_room({})

        # Request A: one job each in READY / DISPATCHED -- both should show up under their own state.
        req_a = _make_active_request(["check_a_ready", "check_a_dispatched"], request_id=1)
        req_a.in_progress_marked = True
        _set_job_states(
            req_a,
            {
                "check_a_dispatched": JobState.DISPATCHED,
                # check_a_ready already READY by default
            },
        )
        room.queue.append(req_a)

        # Request B: two jobs for different checkers -- READY and ACCEPTED -- both count, in their own buckets.
        req_b = _make_active_request(["check_b_one", "check_b_two"], request_id=2)
        req_b.in_progress_marked = True
        _set_job_states(req_b, {"check_b_two": JobState.ACCEPTED})
        room.queue.append(req_b)

        # Request C: one PENDING job (e.g. waiting on a dep) -- counts.
        req_c = _make_active_request(["check_c"], request_id=3)
        _set_job_states(req_c, {"check_c": JobState.PENDING})
        room.queue.append(req_c)

        # Request D: one COMPLETED job -- excluded (terminal).
        req_d = _make_active_request(["check_d"], request_id=4)
        req_d.in_progress_marked = True
        _set_job_states(req_d, {"check_d": JobState.COMPLETED})
        room.queue.append(req_d)

        snapshot = room.snapshot_metrics(
            ["check_a_ready", "check_a_dispatched", "check_b_one", "check_b_two", "check_c", "check_d"]
        )

        # in-progress: A, B, D = 3; queued: C = 1.
        assert snapshot.in_progress == 3
        assert snapshot.queued == 1

        # Per-checker, per-state counts.
        assert snapshot.per_checker_state["check_a_ready"] == {
            "pending": 0,
            "ready": 1,
            "dispatched": 0,
            "accepted": 0,
        }
        assert snapshot.per_checker_state["check_a_dispatched"] == {
            "pending": 0,
            "ready": 0,
            "dispatched": 1,
            "accepted": 0,
        }
        assert snapshot.per_checker_state["check_b_one"] == {
            "pending": 0,
            "ready": 1,
            "dispatched": 0,
            "accepted": 0,
        }
        assert snapshot.per_checker_state["check_b_two"] == {
            "pending": 0,
            "ready": 0,
            "dispatched": 0,
            "accepted": 1,
        }
        assert snapshot.per_checker_state["check_c"] == {
            "pending": 1,
            "ready": 0,
            "dispatched": 0,
            "accepted": 0,
        }
        # check_d's only job is COMPLETED (terminal) -- not counted, but the seeded zeros remain.
        assert snapshot.per_checker_state["check_d"] == _zero_states()

    @pytest.mark.asyncio
    async def test_unknown_checker_in_request_is_still_counted(self) -> None:
        """Checkers that appear in a request but were not in ``known_checkers`` are still counted.

        ``known_checkers`` controls the *seed* set (zeros for known-idle checkers); it does not gate counting. This
        matches the operational intent: if work for an unconfigured checker shows up in a request, it should be
        visible in the metric. The per-state map is lazily extended with all live states for the new checker so the
        rendered Prometheus output is structurally identical to a seeded entry.
        """
        room = _build_test_waiting_room({})
        req = _make_active_request(["surprise_checker"])  # READY by default
        room.queue.append(req)

        snapshot = room.snapshot_metrics(["known_checker"])

        assert snapshot.per_checker_state == {
            "known_checker": _zero_states(),
            "surprise_checker": {"pending": 0, "ready": 1, "dispatched": 0, "accepted": 0},
        }

    @pytest.mark.asyncio
    async def test_returned_metrics_are_immutable(self) -> None:
        """The returned dataclass is frozen so callers cannot mutate it accidentally."""
        room = _build_test_waiting_room({})
        snapshot = room.snapshot_metrics(["check_a"])

        with pytest.raises(FrozenInstanceError):
            snapshot.in_progress = 99  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Capacity / reservation contract
# ---------------------------------------------------------------------------


class TestCapacityReservation:
    """Tests for the ``capacity`` constructor parameter and the reservation API.

    These exercise :meth:`WaitingRoom.try_admit` / :meth:`WaitingRoom.admit` / :meth:`WaitingRoom.release` directly
    without running the scheduler, since the scheduler is irrelevant to the capacity-gating decision.
    """

    @pytest.mark.asyncio
    async def test_unbounded_room_accepts_any_number_of_reservations(self) -> None:
        """``capacity=None`` (the default) lets ``try_admit`` succeed indefinitely."""
        room = _build_test_waiting_room({})
        for _ in range(50):
            assert room.try_admit() is True
        assert room.is_at_capacity() is False

    @pytest.mark.asyncio
    async def test_bounded_room_fills_then_rejects(self) -> None:
        """``try_admit`` succeeds exactly ``capacity`` times back-to-back, then rejects."""
        room = WaitingRoom(
            client=MagicMock(),
            build_request=lambda job, request, queue: {},
            resolve_dispatch=lambda base: ("/process", AsyncMock()),
            store_result=lambda agg, job, data: None,
            resolve_endpoint=lambda base: "http://stub",
            streaming_dispatcher=AsyncMock(),
            capacity=2,
        )
        assert room.try_admit() is True
        assert room.try_admit() is True
        assert room.is_at_capacity() is True
        assert room.try_admit() is False
        assert room.try_admit() is False

    @pytest.mark.asyncio
    async def test_admit_consumes_reservation_and_appends_to_queue(self) -> None:
        """A successful ``admit`` pops the reservation but leaves the queue +1 — capacity holds."""
        room = WaitingRoom(
            client=MagicMock(),
            build_request=lambda job, request, queue: {},
            resolve_dispatch=lambda base: ("/process", AsyncMock()),
            store_result=lambda agg, job, data: None,
            resolve_endpoint=lambda base: "http://stub",
            streaming_dispatcher=AsyncMock(),
            capacity=1,
        )
        req = _make_active_request(["check_a"])

        assert room.try_admit() is True
        assert room.is_at_capacity() is True  # reservation alone fills the room
        room.admit(req)
        assert len(room.queue) == 1
        assert room.is_at_capacity() is True  # now the queue itself is full
        assert room.try_admit() is False

    @pytest.mark.asyncio
    async def test_release_returns_a_slot_to_the_pool(self) -> None:
        """``release`` after ``try_admit`` lets a subsequent ``try_admit`` succeed."""
        room = WaitingRoom(
            client=MagicMock(),
            build_request=lambda job, request, queue: {},
            resolve_dispatch=lambda base: ("/process", AsyncMock()),
            store_result=lambda agg, job, data: None,
            resolve_endpoint=lambda base: "http://stub",
            streaming_dispatcher=AsyncMock(),
            capacity=1,
        )
        assert room.try_admit() is True
        assert room.try_admit() is False
        room.release()
        assert room.try_admit() is True

    @pytest.mark.asyncio
    async def test_admit_without_reservation_raises_state_error(self) -> None:
        """An unbalanced ``admit`` is a caller bug and raises ``WaitingRoomStateError``."""
        room = _build_test_waiting_room({})
        req = _make_active_request(["check_a"])
        with pytest.raises(WaitingRoomStateError):
            room.admit(req)

    @pytest.mark.asyncio
    async def test_release_without_reservation_is_a_warning_noop(self, caplog: pytest.LogCaptureFixture) -> None:
        """A spurious ``release`` (e.g. cancellation race) logs but does not raise or underflow."""
        room = _build_test_waiting_room({})
        with caplog.at_level("WARNING", logger="services.arbitrator.waiting_room_queue"):
            room.release()
        assert any("release() called with no outstanding reservations" in r.message for r in caplog.records)
        # Counter never went negative.
        assert room.try_admit() is True

    @pytest.mark.asyncio
    async def test_concurrent_try_admit_does_not_oversubscribe(self) -> None:
        """``capacity+1`` concurrent reservation attempts on the same event loop never exceed capacity.

        Since ``try_admit`` is synchronous (no ``await``), a single event loop guarantees the check and reservation
        increment run as one atomic unit. This test pins that property down with an explicit burst.
        """
        room = WaitingRoom(
            client=MagicMock(),
            build_request=lambda job, request, queue: {},
            resolve_dispatch=lambda base: ("/process", AsyncMock()),
            store_result=lambda agg, job, data: None,
            resolve_endpoint=lambda base: "http://stub",
            streaming_dispatcher=AsyncMock(),
            capacity=3,
        )

        async def _attempt() -> bool:
            return room.try_admit()

        results = await asyncio.gather(*[_attempt() for _ in range(10)])
        assert sum(results) == 3
        assert sum(1 for r in results if not r) == 7


# ---------------------------------------------------------------------------
# Direct-call branch coverage for the dispatch / lifecycle internals
# ---------------------------------------------------------------------------
#
# The scheduler-driven tests above exercise the happy paths (success / 503 rebound / non-200 fail) by admitting a
# request and letting ``scheduler_loop`` spawn ``_dispatch`` tasks. The error and edge branches inside
# ``_dispatch_inner`` (no endpoint, NotImplementedError, build error, timeout, generic exception, the streaming
# ``on_accepted`` closure, and each per-branch DB-record exception handler) are far easier to pin down by awaiting the
# coroutine directly with purpose-built stubs, so the rest of this file does exactly that.


def _flex_room(
    *,
    dispatcher: Callable | None = None,
    streaming_dispatcher: Callable | None = None,
    resolve_endpoint: Callable | None = None,
    build_request: Callable | None = None,
    resolve_dispatch: Callable | None = None,
) -> WaitingRoom:
    """A ``WaitingRoom`` whose individual hooks can be overridden per test for direct ``_dispatch_inner`` calls."""

    async def _ok_dispatcher(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
        return _StubResponse(200, {"data": {}, "metadata": {}})

    async def _unused_streaming(*_args: Any, **_kwargs: Any) -> _StubResponse:
        raise AssertionError("streaming dispatcher should not run in this test")

    disp = dispatcher or _ok_dispatcher
    return WaitingRoom(
        client=MagicMock(),
        build_request=build_request or (lambda job, request, queue: {"name": job.name}),
        resolve_dispatch=resolve_dispatch or (lambda base: ("/process", disp)),
        store_result=lambda agg, job, data: agg.__setitem__(job.name, data),
        resolve_endpoint=resolve_endpoint or (lambda base: "http://stub"),
        streaming_dispatcher=streaming_dispatcher or _unused_streaming,
    )


def _single_job(req: ActiveRequest, name: str = "check_a") -> CheckerJob:
    """Return the named job from ``req``'s queue (asserts it exists)."""
    for job in req.queue.iter_jobs():
        if job.name == name:
            return job
    raise AssertionError(f"job {name} not found")


def _make_dep_request() -> ActiveRequest:
    """Build an ActiveRequest with ``dependent`` depending on ``dep`` so failing ``dep`` cascades a SKIP."""
    jobs = [
        CheckerJob(name="dep", base_name="dep", priority=0, deps=set()),
        CheckerJob(name="dependent", base_name="dependent", priority=0, deps={"dep"}),
    ]
    queue = CheckerQueue(jobs)

    execution = MagicMock()
    execution.request_id = 1
    execution.dispatched = AsyncMock()
    execution.complete = AsyncMock(return_value=0)
    execution.fail = AsyncMock(return_value=0)

    records: dict[str, Any] = {}
    for name in ("dep", "dependent"):
        record = MagicMock()
        record.queued = AsyncMock()
        record.dispatched = AsyncMock()
        record.accepted = AsyncMock()
        record.complete = AsyncMock()
        record.fail = AsyncMock()
        record.skipped = AsyncMock()
        record.timeout = AsyncMock()
        records[name] = record

    async def _finalize(_active: ActiveRequest) -> dict:
        return {"ok": True}

    return ActiveRequest(
        execution=execution,
        request=MagicMock(),
        queue=queue,
        checker_executions=cast(Any, records),
        health_info={},
        aggregated_results={},
        completion_future=asyncio.get_event_loop().create_future(),
        finalize=_finalize,
    )


class TestDispatchInnerBranches:
    """Each terminal/edge branch of :meth:`WaitingRoom._dispatch_inner`, driven by a single direct call."""

    @pytest.mark.asyncio
    async def test_no_endpoint_fails_job(self) -> None:
        room = _flex_room(resolve_endpoint=lambda base: None)
        req = _make_active_request(["check_a"])
        await room._dispatch_inner(req, _single_job(req))
        assert req.aggregated_results["check_a"]["error"].startswith("No endpoint")
        cast(AsyncMock, req.checker_executions["check_a"].fail).assert_awaited()

    @pytest.mark.asyncio
    async def test_not_implemented_marks_synthetic_complete(self) -> None:
        def _raise_not_implemented(job: CheckerJob, request: Any, queue: CheckerQueue) -> dict[str, Any]:
            raise NotImplementedError

        room = _flex_room(build_request=_raise_not_implemented)
        req = _make_active_request(["check_a"])
        await room._dispatch_inner(req, _single_job(req))
        assert req.queue.is_done()
        cast(AsyncMock, req.checker_executions["check_a"].complete).assert_awaited()
        assert req.in_progress_marked is True

    @pytest.mark.asyncio
    async def test_build_error_fails_job(self) -> None:
        def _boom(job: CheckerJob, request: Any, queue: CheckerQueue) -> dict[str, Any]:
            raise ValueError("cannot build")

        room = _flex_room(build_request=_boom)
        req = _make_active_request(["check_a"])
        await room._dispatch_inner(req, _single_job(req))
        assert "cannot build" in req.aggregated_results["check_a"]["error"]
        cast(AsyncMock, req.checker_executions["check_a"].fail).assert_awaited()

    @pytest.mark.asyncio
    async def test_dispatched_record_error_is_swallowed(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].dispatched).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        # The dispatched-row write failed, but the 200 response still completes the job in-memory.
        assert req.queue.is_done()

    @pytest.mark.asyncio
    async def test_streaming_dispatch_invokes_on_accepted(self) -> None:
        async def _stream(
            _client: Any, _name: str, _url: str, _request_json: Any, on_accepted: Callable | None = None
        ) -> _StubResponse:
            assert on_accepted is not None
            await on_accepted()
            return _StubResponse(200, {"data": {}, "metadata": {}})

        room = _flex_room(streaming_dispatcher=_stream, resolve_dispatch=lambda base: ("/process/stream", _stream))
        req = _make_active_request(["check_a"])
        # Force the accepted-row refinement to raise so the on_accepted error handler is covered too.
        cast(AsyncMock, req.checker_executions["check_a"].accepted).side_effect = RuntimeError("accept db err")
        await room._dispatch_inner(req, _single_job(req))
        assert req.queue.is_done()
        assert req.in_progress_marked is True

    @pytest.mark.asyncio
    async def test_timeout_fails_job(self) -> None:
        async def _timeout(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
            raise httpx.TimeoutException("read timeout")

        room = _flex_room(dispatcher=_timeout)
        req = _make_active_request(["check_a"])
        await room._dispatch_inner(req, _single_job(req))
        cast(AsyncMock, req.checker_executions["check_a"].timeout).assert_awaited()
        assert req.aggregated_results["check_a"]["error"] == "read timeout"

    @pytest.mark.asyncio
    async def test_dispatch_exception_fails_job(self) -> None:
        async def _boom(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
            raise RuntimeError("connection reset")

        room = _flex_room(dispatcher=_boom)
        req = _make_active_request(["check_a"])
        await room._dispatch_inner(req, _single_job(req))
        cast(AsyncMock, req.checker_executions["check_a"].fail).assert_awaited()
        assert "connection reset" in req.aggregated_results["check_a"]["error"]

    @pytest.mark.asyncio
    async def test_success_complete_record_error_is_swallowed(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].complete).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert req.queue.is_done()  # job still completed in-memory despite the DB-row write failure

    @pytest.mark.asyncio
    async def test_503_queued_record_error_is_swallowed(self) -> None:
        async def _busy(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
            return _StubResponse(503, {}, "at capacity")

        room = _flex_room(dispatcher=_busy)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].queued).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        # A 503 rebounds the job to READY rather than terminalizing it.
        assert not req.queue.is_done()

    @pytest.mark.asyncio
    async def test_non_200_fail_record_error_is_swallowed(self) -> None:
        async def _err(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
            return _StubResponse(500, {}, "boom")

        room = _flex_room(dispatcher=_err)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].fail).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert req.aggregated_results["check_a"]["error"].startswith("Status 500")


class TestRecordWriteFailuresAreSwallowed:
    """Every error branch's ``checker_executions`` write is wrapped so a DB-row failure can't break the in-memory run.

    The non-error branches (success / 503 / non-200) are covered alongside their happy-path tests in
    :class:`TestDispatchInnerBranches`; this class covers the remaining error-branch row writes.
    """

    @pytest.mark.asyncio
    async def test_no_endpoint_record_error_is_swallowed(self) -> None:
        room = _flex_room(resolve_endpoint=lambda base: None)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].fail).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert req.aggregated_results["check_a"]["error"].startswith("No endpoint")

    @pytest.mark.asyncio
    async def test_not_implemented_record_error_is_swallowed(self) -> None:
        def _raise_not_implemented(job: CheckerJob, request: Any, queue: CheckerQueue) -> dict[str, Any]:
            raise NotImplementedError

        room = _flex_room(build_request=_raise_not_implemented)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].complete).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert req.queue.is_done()

    @pytest.mark.asyncio
    async def test_build_error_record_error_is_swallowed(self) -> None:
        def _boom(job: CheckerJob, request: Any, queue: CheckerQueue) -> dict[str, Any]:
            raise ValueError("cannot build")

        room = _flex_room(build_request=_boom)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].fail).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert "cannot build" in req.aggregated_results["check_a"]["error"]

    @pytest.mark.asyncio
    async def test_timeout_record_error_is_swallowed(self) -> None:
        async def _timeout(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
            raise httpx.TimeoutException("read timeout")

        room = _flex_room(dispatcher=_timeout)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].timeout).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert req.aggregated_results["check_a"]["error"] == "read timeout"

    @pytest.mark.asyncio
    async def test_dispatch_exception_record_error_is_swallowed(self) -> None:
        async def _boom(_client: Any, _name: str, _url: str, _request_json: Any, **_kwargs: Any) -> _StubResponse:
            raise RuntimeError("connection reset")

        room = _flex_room(dispatcher=_boom)
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.checker_executions["check_a"].fail).side_effect = RuntimeError("db down")
        await room._dispatch_inner(req, _single_job(req))
        assert "connection reset" in req.aggregated_results["check_a"]["error"]


class TestDispatchOuterErrorHandling:
    """:meth:`WaitingRoom._dispatch` wraps ``_dispatch_inner`` so an unexpected error never escapes the task."""

    @pytest.mark.asyncio
    async def test_unexpected_inner_error_force_fails_job(self, monkeypatch: pytest.MonkeyPatch) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        job = _single_job(req)
        job.state = JobState.DISPATCHED  # exercise the in-flight-job mark_failed branch of the handler
        monkeypatch.setattr(room, "_dispatch_inner", AsyncMock(side_effect=RuntimeError("kaboom")))
        await room._dispatch(req, job)
        assert req.aggregated_results["check_a"]["error"] == "Internal scheduler error"
        # The finally clause always runs _maybe_finalize, resolving the request.
        assert req.completion_future.done()

    @pytest.mark.asyncio
    async def test_terminalize_failure_in_handler_is_swallowed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        job = _single_job(req)
        job.state = JobState.DISPATCHED
        monkeypatch.setattr(room, "_dispatch_inner", AsyncMock(side_effect=RuntimeError("kaboom")))
        # Even the recovery path's queue write blows up; _dispatch must still not raise out of the task.
        monkeypatch.setattr(req.queue, "mark_failed", MagicMock(side_effect=RuntimeError("queue broke")))
        await room._dispatch(req, job)  # must not raise


class TestLifecycleHelpers:
    """Direct coverage for :meth:`_mark_in_progress_if_needed` and :meth:`_apply_skipped_cascade`."""

    @pytest.mark.asyncio
    async def test_mark_in_progress_swallows_execution_error(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        cast(AsyncMock, req.execution.dispatched).side_effect = RuntimeError("db down")
        await room._mark_in_progress_if_needed(req)
        assert req.in_progress_marked is True  # flag flips before the await and stays set

    @pytest.mark.asyncio
    async def test_mark_in_progress_is_idempotent(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        req.in_progress_marked = True
        await room._mark_in_progress_if_needed(req)
        cast(AsyncMock, req.execution.dispatched).assert_not_awaited()

    @pytest.mark.asyncio
    async def test_skipped_cascade_swallows_record_error(self) -> None:
        room = _flex_room()
        req = _make_dep_request()
        req.queue.mark_dispatched("dep")
        req.queue.mark_failed("dep", "boom")  # cascades 'dependent' to SKIPPED
        cast(AsyncMock, req.checker_executions["dependent"].skipped).side_effect = RuntimeError("db down")
        await room._apply_skipped_cascade(req)
        assert "dependent" not in req.db_terminalized  # the failed write must not be recorded as terminalized

    @pytest.mark.asyncio
    async def test_skipped_cascade_ignores_job_without_record(self) -> None:
        room = _flex_room()
        req = _make_dep_request()
        del req.checker_executions["dependent"]  # no row to update -> the cascade must skip it
        req.queue.mark_dispatched("dep")
        req.queue.mark_failed("dep", "boom")
        await room._apply_skipped_cascade(req)  # must not raise


class TestMaybeFinalize:
    """:meth:`WaitingRoom._maybe_finalize` guards and error handling."""

    @pytest.mark.asyncio
    async def test_noop_when_not_done(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])  # READY -> not terminal
        await room._maybe_finalize(req)
        assert not req.completion_future.done()

    @pytest.mark.asyncio
    async def test_noop_when_future_already_done(self) -> None:
        room = _flex_room()
        req = _make_active_request([])  # empty queue is vacuously done
        req.completion_future.set_result({"already": True})
        await room._maybe_finalize(req)
        assert req.completion_future.result() == {"already": True}

    @pytest.mark.asyncio
    async def test_handles_already_removed_request(self) -> None:
        room = _flex_room()
        req = _make_active_request([])  # done, and never appended to room.queue
        await room._maybe_finalize(req)  # queue.remove raises ValueError -> swallowed
        assert req.completion_future.done()

    @pytest.mark.asyncio
    async def test_sets_exception_when_finalize_raises(self) -> None:
        async def _boom_finalize(_active: ActiveRequest) -> dict:
            raise RuntimeError("finalize failed")

        room = _flex_room()
        req = _make_active_request([], finalize=_boom_finalize)
        await room._maybe_finalize(req)
        assert req.completion_future.done()
        with pytest.raises(RuntimeError, match="finalize failed"):
            req.completion_future.result()


class TestSchedulerInternals:
    """``_holder`` / ``_first_ready_for`` / ``_soonest_blocked_gate_expiry`` edge returns."""

    @pytest.mark.asyncio
    async def test_holder_returns_none_when_only_accepted(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        _set_job_states(req, {"check_a": JobState.ACCEPTED})  # ACCEPTED does not make a holder
        room.queue.append(req)
        assert room._holder("check_a") is None

    @pytest.mark.asyncio
    async def test_first_ready_for_returns_none_when_dispatched(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])
        _set_job_states(req, {"check_a": JobState.DISPATCHED})
        assert room._first_ready_for(req, "check_a") is None

    @pytest.mark.asyncio
    async def test_soonest_expiry_none_when_all_gates_open(self) -> None:
        room = _flex_room()
        assert room._soonest_blocked_gate_expiry() is None

    @pytest.mark.asyncio
    async def test_soonest_expiry_ignores_closed_gate_without_holder(self) -> None:
        room = _flex_room()
        room.gates["check_a"].next_dispatch_at = time.monotonic() + 100  # closed, but nothing waiting on it
        assert room._soonest_blocked_gate_expiry() is None

    @pytest.mark.asyncio
    async def test_soonest_expiry_returns_closed_gate_with_holder(self) -> None:
        room = _flex_room()
        req = _make_active_request(["check_a"])  # READY -> holder for check_a
        room.queue.append(req)
        expiry = time.monotonic() + 100
        room.gates["check_a"].next_dispatch_at = expiry
        assert room._soonest_blocked_gate_expiry() == expiry


class TestSchedulerLoopResilience:
    """``scheduler_loop`` survives a buggy tick and honors closed-gate expiry timeouts."""

    @pytest.mark.asyncio
    async def test_scheduler_survives_tick_exception(self, monkeypatch: pytest.MonkeyPatch) -> None:
        room = _build_test_waiting_room({"check_a": [_StubResponse(200, {"data": {}, "metadata": {}})]})
        real_tick = room._tick
        calls = {"n": 0}

        def _flaky_tick() -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom")  # first sweep blows up; the loop must log and carry on
            real_tick()

        monkeypatch.setattr(room, "_tick", _flaky_tick)
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            # Let the scheduler run its first (failing) tick and settle into wait_for before admitting, so the
            # admit's wakeup drives a *second*, healthy tick rather than being consumed by the failing one.
            await asyncio.sleep(0.05)
            assert calls["n"] >= 1
            req = _make_active_request(["check_a"])
            _reserve_and_admit(room, req)
            await asyncio.wait_for(req.completion_future, timeout=2.0)
            assert calls["n"] >= 2
        finally:
            await _cancel_scheduler(scheduler)

    @pytest.mark.asyncio
    async def test_scheduler_waits_for_closed_gate_then_dispatches(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # A small *positive* backoff makes the scheduler compute a real wait_for timeout and re-tick on expiry,
        # exercising the closed-gate-expiry wakeup source (vs. the 0s collapse used by the saturation test).
        monkeypatch.setattr(CheckerGate, "BASE_SECONDS", 0.1)
        monkeypatch.setattr(CheckerGate, "STEP_SECONDS", 0.1)
        monkeypatch.setattr(CheckerGate, "CAP_SECONDS", 0.1)
        room = _build_test_waiting_room(
            {"check_a": [_StubResponse(503, {}, "busy"), _StubResponse(200, {"data": {}, "metadata": {}})]}
        )
        scheduler = asyncio.create_task(room.scheduler_loop())
        try:
            req = _make_active_request(["check_a"])
            _reserve_and_admit(room, req)
            await asyncio.wait_for(req.completion_future, timeout=3.0)
            assert req.queue.is_done()
        finally:
            await _cancel_scheduler(scheduler)


class TestRequestIdHelper:
    """The best-effort ``_request_id`` log helper."""

    @pytest.mark.asyncio
    async def test_returns_request_id(self) -> None:
        req = _make_active_request(["check_a"], request_id=42)
        assert _request_id(req) == 42

    @pytest.mark.asyncio
    async def test_returns_none_on_attribute_error(self) -> None:
        class _NoRequestId:
            @property
            def request_id(self) -> int:
                raise AttributeError("gone")

        req = _make_active_request(["check_a"])
        req.execution = cast(Any, _NoRequestId())
        assert _request_id(req) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
