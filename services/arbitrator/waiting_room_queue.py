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

"""Per-replica waiting-room queue and event-driven scheduler for the Arbitrator.

The waiting room replaces the per-request wave loop. It:

- Maintains a FIFO of admitted requests (``WaitingRoom.queue``).
- Owns one :class:`CheckerGate` per checker, per replica. The gate combines a serialization guard
  (``inflight_job_id``: at most one DISPATCHED job per checker per replica) with a 503 backoff timer
  (15 / +15 / cap 60 s).
- Computes the *holder* of a checker on each sweep: the oldest admitted request that still has a job for that checker
  in ``READY`` or ``DISPATCHED`` state. Only the holder's jobs may be dispatched. A holder retains exclusive access
  until its job reaches ``ACCEPTED`` (then the next-oldest request becomes eligible).
- Runs a single scheduler coroutine per replica (event-driven, no polling tick): wakes on admit / response / soonest
  blocked-gate expiry.

Wake sources:

1. :meth:`WaitingRoom.admit` — new request appended to the FIFO.
2. :meth:`WaitingRoom._on_response` — any in-flight dispatch terminates.
3. ``asyncio.wait_for`` timeout — at least one closed gate has a holder waiting.

When fully idle (no admitted requests, no inflight, no closed gates with holders), ``wait_for(timeout=None)`` blocks
indefinitely.
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
import logging
import time
from typing import Any, ClassVar

import httpx

from services.arbitrator.checker_queue import CheckerJob, CheckerQueue, JobState
from services.arbitrator.records.checker_execution_record import CheckerExecutionRecord
from services.arbitrator.records.execution_record import ExecutionRecord

logger = logging.getLogger(__name__)


class WaitingRoomStateError(RuntimeError):
    """A :class:`WaitingRoom` invariant was violated by a caller.

    Raised by :meth:`WaitingRoom.admit` when no reservation is outstanding (i.e. ``admit()`` was called without a
    paired prior ``try_admit()``). Defined as a typed exception rather than enforced via ``assert`` so the contract
    survives ``python -O`` / ``PYTHONOPTIMIZE=1`` and surfaces in tracebacks and tests.
    """


@dataclass
class CheckerGate:
    """Per-checker, per-replica state.

    Combines two independent dispatch guards:

    - ``inflight_job_id`` — at most one DISPATCHED-but-not-yet-ACCEPTED job per checker per replica. Cleared on any
      response.
    - ``next_dispatch_at`` — wall-clock cooldown after a 503. Open whenever ``time.monotonic() >= next_dispatch_at``.

    Both must be clear for a new dispatch to be issued.
    """

    inflight_job_id: str | None = None
    # Monotonic timestamp; ``> now`` means the gate is closed by a recent 503.
    next_dispatch_at: float = 0.0
    # Current backoff window in seconds. Resets to 0 on any accepted response.
    current_backoff: float = 0.0

    BASE_SECONDS: ClassVar[float] = 15.0
    STEP_SECONDS: ClassVar[float] = 15.0
    CAP_SECONDS: ClassVar[float] = 60.0

    def can_dispatch(self) -> bool:
        """True iff a new dispatch may be issued for this checker on this replica."""
        return self.inflight_job_id is None and time.monotonic() >= self.next_dispatch_at

    def on_dispatch(self, job_id: str) -> None:
        """Record that ``job_id`` is now in flight to this checker."""
        self.inflight_job_id = job_id

    def on_accepted(self) -> None:
        """Checker accepted the in-flight job. Clear inflight and reset backoff.

        A 200 / streaming ``accepted`` event is positive evidence that the checker has capacity right now. A
        subsequent 503 (e.g. from another request immediately afterwards) restarts the escalation chain at
        :attr:`BASE_SECONDS`.
        """
        self.inflight_job_id = None
        self.current_backoff = 0.0
        self.next_dispatch_at = 0.0

    def on_rejection(self) -> None:
        """Checker returned 503. Clear inflight and bump the backoff window."""
        self.inflight_job_id = None
        self.current_backoff = (
            self.BASE_SECONDS
            if self.current_backoff == 0.0
            else min(self.current_backoff + self.STEP_SECONDS, self.CAP_SECONDS)
        )
        self.next_dispatch_at = time.monotonic() + self.current_backoff

    def on_terminal_failure(self) -> None:
        """Non-503 error / exception / HTTP timeout. Clear inflight without bumping backoff."""
        self.inflight_job_id = None


# Type aliases for the per-checker dispatcher table and helper callbacks. Defined here rather than imported from
# rest_api_common to avoid a circular import.
DispatcherFn = Callable[..., Awaitable[Any]]
ResolveDispatchFn = Callable[[str], tuple[str, DispatcherFn]]
BuildRequestFn = Callable[[CheckerJob, Any, CheckerQueue], dict[str, Any]]
StoreResultFn = Callable[[dict[str, Any], CheckerJob, Any], None]
EndpointResolverFn = Callable[[str], str | None]
FinalizeFn = Callable[["ActiveRequest"], Awaitable[Any]]


# Live (non-terminal) :class:`JobState` values exposed per checker on ``/metrics``. Terminal states
# (``COMPLETED`` / ``FAILED`` / ``SKIPPED``) are dropped from the waiting-room queue on finalize, so they would always
# be zero from a gauge's perspective and are intentionally omitted. Module-level so callers (e.g.
# ``rest_api_common.get_metrics`` constructing a zero-snapshot before the lifespan has run) can pre-seed the
# per-checker maps without reaching into a private attribute on :class:`WaitingRoom`.
LIVE_JOB_STATES: tuple[JobState, ...] = (
    JobState.PENDING,
    JobState.READY,
    JobState.DISPATCHED,
    JobState.ACCEPTED,
)


@dataclass(frozen=True)
class WaitingRoomMetrics:
    """Point-in-time snapshot of this replica's :class:`WaitingRoom` for metrics emission.

    Counts:

    - ``in_progress`` -- number of admitted requests whose :attr:`ActiveRequest.in_progress_marked` is ``True``
      (i.e. at least one checker has accepted a job for the request).
    - ``queued`` -- admitted requests still waiting for their first checker acceptance.
    - ``per_checker_state`` -- per checker base name, a nested map from live :class:`JobState` value
      (``"pending" | "ready" | "dispatched" | "accepted"`` -- the values of :data:`LIVE_JOB_STATES`) to the count of
      jobs in that state across all admitted requests. Terminal states (``COMPLETED`` / ``FAILED`` / ``SKIPPED``) are
      omitted because finalized requests are removed from the waiting-room queue, so those counts would always be
      zero from a gauge's perspective.

    The outer map is keyed by checker base name and pre-seeded by :meth:`WaitingRoom.snapshot_metrics` with every
    caller-supplied known checker (zero across every live state when idle) so Prometheus ``rate()`` / ``increase()``
    queries do not gap when a checker happens to have no work in a particular state.
    """

    in_progress: int
    queued: int
    per_checker_state: dict[str, dict[str, int]]


@dataclass
class ActiveRequest:
    """One admitted request and the local state the scheduler needs to run it.

    ``aggregated_results`` is filled in by the scheduler as jobs complete; the finalize callback reads it to assemble
    the response. ``in_progress_marked`` ensures the parent execution's ``queued -> in_progress`` flip fires exactly
    once across the whole request's lifetime.
    """

    execution: ExecutionRecord
    request: Any
    queue: CheckerQueue
    checker_executions: dict[str, CheckerExecutionRecord]
    health_info: dict[str, Any]
    aggregated_results: dict[str, Any]
    completion_future: asyncio.Future[Any]
    finalize: FinalizeFn
    in_progress_marked: bool = False
    # Names of jobs whose checker_executions row has already been moved to a terminal status. Lets
    # ``_apply_skipped_cascade`` skip jobs we already finalized on a different code path.
    db_terminalized: set[str] = field(default_factory=set)


class WaitingRoom:
    """Per-replica scheduler that drains all admitted requests.

    Construct once at process start, register the running httpx client and helper callbacks via :meth:`__init__`, then
    start :meth:`scheduler_loop` as a single asyncio task.
    """

    # Long timeout for non-streaming (``/process``) checkers. The streaming dispatcher passes its own ``httpx.Timeout``
    # overriding the read deadline to ~90 s using the keepalive contract.
    CHECKER_TIMEOUT: ClassVar[float] = 600.0

    def __init__(
        self,
        client: httpx.AsyncClient,
        build_request: BuildRequestFn,
        resolve_dispatch: ResolveDispatchFn,
        store_result: StoreResultFn,
        resolve_endpoint: EndpointResolverFn,
        streaming_dispatcher: DispatcherFn,
        capacity: int | None = None,
    ) -> None:
        self.client = client
        self._build_request = build_request
        self._resolve_dispatch = resolve_dispatch
        self._store_result = store_result
        self._resolve_endpoint = resolve_endpoint
        self._streaming_dispatcher = streaming_dispatcher

        self.capacity = capacity
        self.queue: deque[ActiveRequest] = deque()
        self.gates: defaultdict[str, CheckerGate] = defaultdict(CheckerGate)
        self._wakeup: asyncio.Event = asyncio.Event()
        self._dispatch_tasks: set[asyncio.Task[None]] = set()
        # Slots reserved by ``try_admit`` but not yet consumed by ``admit`` / released by ``release``. Counted toward
        # fullness so concurrent admissions can't oversubscribe across the ``await`` between reserve and commit.
        self._pending_admissions: int = 0

    # ------------------------------------------------------------------
    # Public surface
    # ------------------------------------------------------------------

    def is_at_capacity(self) -> bool:
        """True iff a capacity is configured and the FIFO + outstanding reservations are full."""
        return self.capacity is not None and len(self.queue) + self._pending_admissions >= self.capacity

    def try_admit(self) -> bool:
        """Atomically check capacity and reserve a slot.

        Returns ``True`` if a slot was reserved — the caller MUST eventually call :meth:`admit` (commit) or
        :meth:`release` (rollback). Returns ``False`` if the queue is full; no slot was reserved and the caller must
        NOT call ``admit()`` or ``release()``.

        Synchronous and free of ``await``s on purpose: the check and the reservation increment must be inseparable so
        concurrent coroutines on the same event loop cannot both pass the check when only one slot remains.
        """
        if self.is_at_capacity():
            return False
        self._pending_admissions += 1
        return True

    def admit(self, req: ActiveRequest) -> None:
        """Consume a previously-reserved slot by appending the request to the FIFO.

        Must be paired with a prior successful :meth:`try_admit`. Wakes the scheduler so the next sweep picks up the
        request. If ``req.queue`` is born already terminal (e.g. ``av.objects_multi_view`` is the only requested
        checker and its camera set doesn't match any multi-view config, so its single job is SKIPPED at admission;
        also covers empty queues), schedules :meth:`_maybe_finalize` directly — ``_tick`` only iterates checkers with
        ``READY`` / ``DISPATCHED`` jobs, so without this admit-path call ``_dispatch`` would never fire,
        ``_maybe_finalize`` would never run, and ``req.completion_future`` would hang indefinitely.

        Raises:
            WaitingRoomStateError: if no reservation is outstanding. ``admit`` is the half of the contract that
                genuinely should never fire without a paired ``try_admit`` — unlike :meth:`release`, there is no
                asyncio-cancellation race that could legitimately produce an unbalanced call here.
        """
        if self._pending_admissions <= 0:
            raise WaitingRoomStateError("admit() called without a prior try_admit()")
        self._pending_admissions -= 1
        self.queue.append(req)
        self._wakeup.set()
        if req.queue.is_done():
            task = asyncio.create_task(self._maybe_finalize(req))
            self._dispatch_tasks.add(task)
            task.add_done_callback(self._dispatch_tasks.discard)

    def release(self) -> None:
        """Return a reserved slot without admitting.

        Use on any error path between :meth:`try_admit` and :meth:`admit`. Defensively a no-op when no reservation is
        outstanding: an ``asyncio.CancelledError`` (e.g. a client disconnecting mid-request) can fire between
        ``admit()``'s synchronous decrement and the caller's ``reservation_consumed`` flag flip, leaving the
        ``finally`` clause to call ``release()`` after the slot was already consumed.
        """
        if self._pending_admissions <= 0:
            logger.warning("release() called with no outstanding reservations; ignoring")
            return
        self._pending_admissions -= 1

    def snapshot_metrics(self, known_checkers: Iterable[str] = ()) -> WaitingRoomMetrics:
        """Return a point-in-time :class:`WaitingRoomMetrics` snapshot of this replica.

        Must be called from the same event loop as :meth:`scheduler_loop`. Iteration of ``self.queue`` and each
        request's :class:`CheckerQueue` is safe without locking because all mutations are single-event-loop. The deque
        is snapshotted via ``list(...)`` so the caller does not observe mid-mutation if a dispatch callback removes a
        finished request concurrently.

        ``known_checkers`` seeds the per-checker map so every known checker emits a gauge value for every live state
        in :data:`LIVE_JOB_STATES` (zero when idle), letting downstream Prometheus rate / increase queries avoid gaps.
        Pass the full configured checker set (e.g. ``settings.checker_endpoints``); checkers not in the set are still
        counted if they appear in an admitted request's queue (the per-state map is lazily extended for them as jobs
        are encountered).
        """
        in_progress = 0
        queued = 0
        per_checker_state: dict[str, dict[str, int]] = {
            name: {state.value: 0 for state in LIVE_JOB_STATES} for name in known_checkers
        }
        for req in list(self.queue):
            if req.in_progress_marked:
                in_progress += 1
            else:
                queued += 1
            for job in req.queue.iter_jobs():
                if job.state not in LIVE_JOB_STATES:
                    continue
                checker_states = per_checker_state.setdefault(
                    job.base_name, {state.value: 0 for state in LIVE_JOB_STATES}
                )
                checker_states[job.state.value] += 1
        return WaitingRoomMetrics(
            in_progress=in_progress,
            queued=queued,
            per_checker_state=per_checker_state,
        )

    async def scheduler_loop(self) -> None:
        """Single per-replica scheduler coroutine. Started in lifespan.

        Runs forever. Per iteration: clear the wakeup event, sweep all checkers, then sleep until either (a) a wake
        source fires or (b) the soonest closed-gate expiry elapses.
        """
        logger.info("Waiting-room scheduler started")
        while True:
            self._wakeup.clear()
            try:
                self._tick()
            except Exception:
                # A single buggy tick must not kill the entire replica's scheduling. Per-job exceptions are handled
                # inside _dispatch.
                logger.exception("Scheduler tick raised; continuing")

            next_expiry = self._soonest_blocked_gate_expiry()
            timeout: float | None
            if next_expiry is None:
                timeout = None
            else:
                timeout = max(0.0, next_expiry - time.monotonic())

            try:
                await asyncio.wait_for(self._wakeup.wait(), timeout=timeout)
            except TimeoutError:
                # A closed-gate expiry elapsed; loop around and re-tick.
                pass

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _tick(self) -> None:
        """One sweep: dispatch as much eligible work as the gates allow."""
        # Requests whose CheckerQueue is already terminal at admission (e.g. only ``av.objects_multi_view`` was
        # requested and its camera set doesn't match any multi-view config, so its single job is SKIPPED) are skipped
        # implicitly here: ``_checkers_with_pending_work()`` only returns checkers with READY/DISPATCHED jobs.
        # ``admit()`` schedules ``_maybe_finalize`` directly for those requests, so their ``completion_future`` is
        # resolved without ever needing a dispatch.
        for checker in self._checkers_with_pending_work():
            gate = self.gates[checker]
            if not gate.can_dispatch():
                continue
            holder = self._holder(checker)
            if holder is None:
                continue
            job = self._first_ready_for(holder, checker)
            if job is None:
                # Holder may have only DISPATCHED jobs for this checker (rare race when the in-flight dispatch is
                # mid-flight but we already cleared the gate). Skip; the response handler will wake us again.
                continue
            gate.on_dispatch(job.name)
            task = asyncio.create_task(self._dispatch(holder, job))
            self._dispatch_tasks.add(task)
            task.add_done_callback(self._dispatch_tasks.discard)

    def _checkers_with_pending_work(self) -> list[str]:
        """Distinct base-name set across all admitted requests.

        We only iterate checkers that have at least one in-memory request wanting them; this is the small constant-set
        across all of an arbitrator's known dispatch table entries (egomotion, single_view, multi_view, vlm), but
        bound to just what's actually queued.
        """
        seen: set[str] = set()
        for req in self.queue:
            for job in req.queue.iter_jobs():
                if job.state in (JobState.READY, JobState.DISPATCHED):
                    seen.add(job.base_name)
        return sorted(seen)

    def _holder(self, checker: str) -> ActiveRequest | None:
        """Oldest admitted request with at least one job for ``checker`` in ``READY`` or ``DISPATCHED`` state.

        ``ACCEPTED`` does not count.
        """
        for req in self.queue:
            for job in req.queue.iter_jobs():
                if job.base_name != checker:
                    continue
                if job.state in (JobState.READY, JobState.DISPATCHED):
                    return req
        return None

    def _first_ready_for(self, req: ActiveRequest, checker: str) -> CheckerJob | None:
        """First READY job for ``checker`` in this request's queue.

        Iteration order is the queue's insertion order. Within a holder, jobs targeting the same checker dispatch one
        at a time (the gate's inflight guard naturally serializes them), so ordering across the holder's own jobs is
        deliberately "any" — the user-facing FIFO contract is at the request level, not the per-job level.
        """
        for job in req.queue.iter_jobs():
            if job.base_name == checker and job.state == JobState.READY:
                return job
        return None

    def _soonest_blocked_gate_expiry(self) -> float | None:
        """Earliest future expiry across gates that are closed AND have a holder waiting.

        Returns ``None`` if no gate needs a wakeup (either every gate is open or closed gates have no work to gate).
        """
        now = time.monotonic()
        earliest: float | None = None
        for checker, gate in self.gates.items():
            if now >= gate.next_dispatch_at:
                continue  # gate already open
            if self._holder(checker) is None:
                continue  # nothing waiting on this gate
            if earliest is None or gate.next_dispatch_at < earliest:
                earliest = gate.next_dispatch_at
        return earliest

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    async def _dispatch(self, req: ActiveRequest, job: CheckerJob) -> None:
        """Single dispatch attempt for one job. Updates queue, gate, DB row, results.

        Always wakes the scheduler on completion (success or failure) so the next sweep can pick up newly-eligible
        work.
        """
        checker = job.base_name
        gate = self.gates[checker]
        try:
            await self._dispatch_inner(req, job)
        except Exception:
            logger.exception("Unexpected error in _dispatch for %s; force-failing job", job.name)
            try:
                if job.state in (JobState.DISPATCHED, JobState.ACCEPTED):
                    req.queue.mark_failed(job.name, "Internal scheduler error")
                req.aggregated_results.setdefault(job.name, {"error": "Internal scheduler error"})
            except Exception:
                logger.exception("Failed to terminalize job %s after scheduler error", job.name)
            gate.on_terminal_failure()
        finally:
            self._wakeup.set()
            await self._maybe_finalize(req)

    async def _dispatch_inner(self, req: ActiveRequest, job: CheckerJob) -> None:
        gate = self.gates[job.base_name]
        record = req.checker_executions.get(job.name)

        endpoint_url = self._resolve_endpoint(job.base_name)
        if not endpoint_url:
            err = f"No endpoint configured for '{job.base_name}'"
            req.queue.mark_dispatched(job.name)
            req.queue.mark_failed(job.name, err)
            self._store_result(req.aggregated_results, job, {"error": err})
            if record is not None:
                try:
                    await record.fail(response_json={"error": err}, duration_ms=0, error_message=err)
                    req.db_terminalized.add(job.name)
                except Exception:
                    logger.exception("Failed to mark checker_execution %s fail (no endpoint)", job.name)
            await self._apply_skipped_cascade(req)
            gate.on_terminal_failure()
            return

        # Build the request payload. Build errors are terminal.
        try:
            request_json = self._build_request(job, req.request, req.queue)
        except NotImplementedError:
            logger.warning("Checker %s not yet implemented", job.name)
            req.queue.mark_dispatched(job.name)
            req.queue.mark_accepted(job.name)
            req.queue.mark_completed(job.name, "Not yet implemented")
            self._store_result(req.aggregated_results, job, "Not yet implemented")
            if record is not None:
                try:
                    await record.complete(
                        response_json={"data": "Not yet implemented", "metadata": {}},
                        duration_ms=0,
                    )
                    req.db_terminalized.add(job.name)
                except Exception:
                    logger.exception("Failed to mark checker_execution %s complete (synthetic)", job.name)
            gate.on_terminal_failure()
            await self._mark_in_progress_if_needed(req)
            return
        except Exception as exc:
            err = str(exc)
            logger.exception("Failed to construct request for %s", job.name)
            req.queue.mark_dispatched(job.name)
            req.queue.mark_failed(job.name, err)
            self._store_result(req.aggregated_results, job, {"error": err})
            if record is not None:
                try:
                    await record.fail(response_json={"error": err}, duration_ms=0, error_message=err)
                    req.db_terminalized.add(job.name)
                except Exception:
                    logger.exception("Failed to mark checker_execution %s fail (build error)", job.name)
            await self._apply_skipped_cascade(req)
            gate.on_terminal_failure()
            return

        # READY -> DISPATCHED in the queue + DB row goes 'queued' -> 'dispatched'.
        req.queue.mark_dispatched(job.name)
        if record is not None:
            try:
                await record.dispatched()
            except Exception:
                logger.exception("Failed to mark checker_execution %s dispatched", job.name)

        process_path, dispatcher = self._resolve_dispatch(job.base_name)
        process_url = f"{endpoint_url.rstrip('/')}{process_path}"

        # Build the on_accepted callback for the streaming dispatcher. Default-arg trick freezes ``job.name`` per
        # dispatch so the closure does not pick up a different value if reused.
        async def _on_accepted(_jn: str = job.name, _record: CheckerExecutionRecord | None = record) -> None:
            req.queue.mark_accepted(_jn)
            self.gates[job.base_name].on_accepted()
            if _record is not None:
                try:
                    await _record.accepted()
                except Exception:
                    logger.exception("Failed to refine checker_execution %s start_time on accept", _jn)
            await self._mark_in_progress_if_needed(req)
            # Wake scheduler so the next dispatch (if eligible) can fire even while the streaming connection is still
            # draining progress events.
            self._wakeup.set()

        # Issue the HTTP call.
        response: Any
        try:
            if dispatcher is self._streaming_dispatcher:
                response = await dispatcher(
                    self.client,
                    job.name,
                    process_url,
                    request_json,
                    on_accepted=_on_accepted,
                )
            else:
                response = await dispatcher(self.client, job.name, process_url, request_json)
        except httpx.TimeoutException as exc:
            logger.error("Checker %s timed out: %s", job.name, exc)
            error_result = {"error": str(exc)}
            req.queue.mark_failed(job.name, str(exc))
            self._store_result(req.aggregated_results, job, error_result)
            if record is not None:
                try:
                    await record.timeout(error_message=repr(exc))
                    req.db_terminalized.add(job.name)
                except Exception:
                    logger.exception("Failed to mark checker_execution %s timeout", job.name)
            await self._apply_skipped_cascade(req)
            gate.on_terminal_failure()
            return
        except Exception as exc:
            logger.exception("Checker %s raised exception", job.name)
            error_result = {"error": str(exc)}
            req.queue.mark_failed(job.name, str(exc))
            self._store_result(req.aggregated_results, job, error_result)
            if record is not None:
                try:
                    await record.fail(
                        response_json=error_result,
                        duration_ms=0,
                        error_message=repr(exc),
                    )
                    req.db_terminalized.add(job.name)
                except Exception:
                    logger.exception("Failed to mark checker_execution %s fail", job.name)
            await self._apply_skipped_cascade(req)
            gate.on_terminal_failure()
            return

        # Synchronous successful dispatch: response has status_code attribute.
        status_code = getattr(response, "status_code", None)
        response_json = getattr(response, "response_json", None) or {}
        error_text = getattr(response, "error_text", "") or ""

        if status_code == 200:
            data = response_json.get("data", {}) if isinstance(response_json, dict) else {}
            metadata = response_json.get("metadata", {}) if isinstance(response_json, dict) else {}
            duration_ms = int(metadata.get("duration_ms", 0)) if isinstance(metadata, dict) else 0

            # mark_accepted is idempotent — for streaming dispatchers we already advanced via the on_accepted
            # callback; for sync dispatchers this is the first transition.
            req.queue.mark_accepted(job.name)
            req.queue.mark_completed(job.name, data)
            self._store_result(req.aggregated_results, job, data)
            gate.on_accepted()
            if record is not None:
                try:
                    await record.complete(
                        response_json=response_json,
                        duration_ms=duration_ms,
                        output_metadata=metadata if isinstance(metadata, dict) else None,
                    )
                    req.db_terminalized.add(job.name)
                except Exception:
                    logger.exception("Failed to mark checker_execution %s complete", job.name)
            await self._mark_in_progress_if_needed(req)
            return

        if status_code == 503:
            err = f"Status 503: {error_text}"
            req.queue.mark_rejected(job.name, err)
            gate.on_rejection()
            if record is not None:
                try:
                    await record.queued()
                except Exception:
                    logger.exception("Failed to mark checker_execution %s queued (503 rebound)", job.name)
            return

        # Non-200, non-503: terminal fail.
        err = f"Status {status_code}"
        error_result = {"error": err, "details": error_text}
        req.queue.mark_failed(job.name, err)
        self._store_result(req.aggregated_results, job, error_result)
        gate.on_terminal_failure()
        if record is not None:
            try:
                await record.fail(
                    response_json=error_result,
                    duration_ms=0,
                    error_message=f"{err}: {error_text}",
                )
                req.db_terminalized.add(job.name)
            except Exception:
                logger.exception("Failed to mark checker_execution %s fail", job.name)
        await self._apply_skipped_cascade(req)

    # ------------------------------------------------------------------
    # Lifecycle helpers
    # ------------------------------------------------------------------

    async def _mark_in_progress_if_needed(self, req: ActiveRequest) -> None:
        """Flip parent ``arbitrator_executions.status`` to ``in_progress`` once.

        Fires on the first checker accepted-equivalent event for this request (streaming ``accepted`` or sync 200 /
        synthetic ``Not yet implemented``).
        """
        if req.in_progress_marked:
            return
        req.in_progress_marked = True
        try:
            await req.execution.dispatched()
        except Exception:
            logger.exception("Failed to flip arbitrator_executions to in_progress")

    async def _apply_skipped_cascade(self, req: ActiveRequest) -> None:
        """After a fail, update DB rows for any newly-SKIPPED jobs."""
        for name, info in req.queue.get_results().items():
            if info["state"] != "skipped":
                continue
            if name in req.db_terminalized:
                continue
            record = req.checker_executions.get(name)
            if record is None:
                continue
            error_msg = info.get("error") or "Dependency failed"
            try:
                await record.skipped(error_message=str(error_msg))
                req.db_terminalized.add(name)
            except Exception:
                logger.exception("Failed to mark checker_execution %s skipped", name)

    async def _maybe_finalize(self, req: ActiveRequest) -> None:
        """If the request is now terminal, run finalize and remove it from the FIFO."""
        if not req.queue.is_done():
            return
        if req.completion_future.done():
            return
        # Make sure any SKIPPED-on-cascade DB updates have been applied.
        await self._apply_skipped_cascade(req)
        try:
            self.queue.remove(req)
        except ValueError:
            # Already removed; safe to continue.
            pass
        try:
            result = await req.finalize(req)
        except Exception as exc:
            logger.exception("finalize() raised for request_id=%s; setting future exception", _request_id(req))
            if not req.completion_future.done():
                req.completion_future.set_exception(exc)
            return
        if not req.completion_future.done():
            req.completion_future.set_result(result)


def _request_id(req: ActiveRequest) -> Any:
    """Best-effort request_id extraction for log messages."""
    try:
        return req.execution.request_id
    except AttributeError:
        return None
