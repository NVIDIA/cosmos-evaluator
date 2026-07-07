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

"""Unit tests for :class:`services.arbitrator.waiting_room_queue.CheckerGate`.

The gate combines two independent dispatch guards:

- ``inflight_job_id`` — at most one DISPATCHED-but-not-yet-ACCEPTED job per
  checker per replica.
- ``next_dispatch_at`` — wall-clock cooldown after a 503 (15s, +15s, cap 60s).

These tests exercise both guards in isolation and in combination.
"""

import sys
from unittest import mock

import pytest

from services.arbitrator.waiting_room_queue import CheckerGate

# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------


def test_new_gate_can_dispatch() -> None:
    gate = CheckerGate()
    assert gate.can_dispatch() is True
    assert gate.inflight_job_id is None
    assert gate.next_dispatch_at == 0.0
    assert gate.current_backoff == 0.0


def test_backoff_class_constants_match_spec() -> None:
    """15s base, +15s step, 60s cap. Locked here so changes to the spec are explicit."""
    assert CheckerGate.BASE_SECONDS == 15.0
    assert CheckerGate.STEP_SECONDS == 15.0
    assert CheckerGate.CAP_SECONDS == 60.0


# ---------------------------------------------------------------------------
# Inflight guard
# ---------------------------------------------------------------------------


def test_on_dispatch_marks_inflight_and_blocks_further_dispatch() -> None:
    gate = CheckerGate()
    gate.on_dispatch("av.egomotion")
    assert gate.inflight_job_id == "av.egomotion"
    assert gate.can_dispatch() is False


def test_on_accepted_clears_inflight_and_reopens_gate() -> None:
    gate = CheckerGate()
    gate.on_dispatch("av.egomotion")
    gate.on_accepted()
    assert gate.inflight_job_id is None
    assert gate.can_dispatch() is True


def test_on_terminal_failure_clears_inflight_without_bumping_backoff() -> None:
    """A non-503 fail (timeout / 500 / connection error) doesn't extend the gate's cooldown."""
    gate = CheckerGate()
    gate.on_dispatch("av.egomotion")
    gate.on_terminal_failure()
    assert gate.inflight_job_id is None
    assert gate.current_backoff == 0.0
    assert gate.next_dispatch_at == 0.0
    assert gate.can_dispatch() is True


# ---------------------------------------------------------------------------
# 503 backoff escalation
# ---------------------------------------------------------------------------


def test_first_rejection_sets_base_seconds() -> None:
    gate = CheckerGate()
    gate.on_dispatch("a")
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=1000.0):
        gate.on_rejection()
    assert gate.current_backoff == CheckerGate.BASE_SECONDS
    assert gate.next_dispatch_at == 1000.0 + CheckerGate.BASE_SECONDS


def test_second_rejection_adds_step_seconds() -> None:
    gate = CheckerGate()
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=1000.0):
        gate.on_dispatch("a")
        gate.on_rejection()  # 15s
        gate.on_dispatch("a")
        gate.on_rejection()  # 30s
    assert gate.current_backoff == CheckerGate.BASE_SECONDS + CheckerGate.STEP_SECONDS
    assert gate.next_dispatch_at == 1000.0 + (CheckerGate.BASE_SECONDS + CheckerGate.STEP_SECONDS)


def test_backoff_caps_at_cap_seconds() -> None:
    gate = CheckerGate()
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=1000.0):
        for _ in range(20):  # well past the cap
            gate.on_dispatch("a")
            gate.on_rejection()
    assert gate.current_backoff == CheckerGate.CAP_SECONDS
    assert gate.next_dispatch_at == 1000.0 + CheckerGate.CAP_SECONDS


def test_rejection_clears_inflight_so_next_dispatch_is_only_gated_by_timer() -> None:
    """After 503, the inflight slot is free; can_dispatch is purely the timer."""
    gate = CheckerGate()
    gate.on_dispatch("a")
    gate.on_rejection()
    assert gate.inflight_job_id is None
    # Timer in the future blocks dispatch.
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=0.0):
        assert gate.can_dispatch() is False
    # Once the timer elapses, dispatch is allowed again.
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=gate.next_dispatch_at):
        assert gate.can_dispatch() is True


def test_acceptance_after_rejection_resets_backoff_window() -> None:
    """A subsequent acceptance is fresh evidence of capacity; the next 503 restarts at BASE_SECONDS."""
    gate = CheckerGate()
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=1000.0):
        gate.on_dispatch("a")
        gate.on_rejection()  # 15s
        gate.on_dispatch("a")
        gate.on_rejection()  # 30s
        # Holder retries and finally gets accepted.
        gate.on_dispatch("a")
        gate.on_accepted()
        assert gate.current_backoff == 0.0
        # Brand-new 503 starts at BASE_SECONDS, not at 30 + 15 = 45s.
        gate.on_dispatch("a")
        gate.on_rejection()
    assert gate.current_backoff == CheckerGate.BASE_SECONDS


def test_can_dispatch_requires_both_inflight_clear_and_timer_open() -> None:
    """A closed timer blocks even when inflight is free; an open timer doesn't help if inflight is set."""
    gate = CheckerGate()
    gate.on_dispatch("a")  # inflight set, timer at 0.0
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=10_000.0):
        assert gate.can_dispatch() is False  # inflight blocks
    gate.on_terminal_failure()  # clear inflight, timer untouched
    with mock.patch("services.arbitrator.waiting_room_queue.time.monotonic", return_value=10_000.0):
        assert gate.can_dispatch() is True


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, *sys.argv[1:]]))
