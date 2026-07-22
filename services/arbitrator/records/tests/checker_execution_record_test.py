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

"""Tests for the CheckerExecutionRecord dataclass."""

from datetime import UTC, datetime
import logging
import unittest
from unittest.mock import AsyncMock

from services.arbitrator.records.checker_execution_record import CheckerExecutionRecord

# Suppress logging during tests
logging.getLogger("services.arbitrator.records.checker_execution_record").setLevel(logging.CRITICAL)


class TestCheckerExecutionRecord(unittest.IsolatedAsyncioTestCase):
    """Tests for CheckerExecutionRecord dataclass."""

    def test_checker_execution_record_initialization(self) -> None:
        """Test CheckerExecutionRecord initializes with correct default values."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"camera_name": "front"},
            version="2.0.0",
            commit_sha="def456",
        )

        self.assertEqual(record.api_client, mock_client)
        self.assertEqual(record.request_id, 42)
        self.assertEqual(record.checker_name, "av.objects_single_view")
        self.assertEqual(record.request_json, {"camera_name": "front"})
        self.assertEqual(record.version, "2.0.0")
        self.assertEqual(record.commit_sha, "def456")
        self.assertIsNone(record.execution_id)
        self.assertIsNone(record.camera_name)

    async def test_checker_execution_record_save_success(self) -> None:
        """Test CheckerExecutionRecord.save calls create_checker_execution and sets execution_id."""
        mock_client = AsyncMock()
        mock_client.create_checker_execution.return_value = 456

        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"camera_name": "front"},
            version="2.0.0",
            commit_sha="def456",
        )
        result = await record.save()

        self.assertTrue(result)
        self.assertEqual(record.execution_id, 456)
        mock_client.create_checker_execution.assert_called_once_with(
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"camera_name": "front"},
            version="2.0.0",
            commit_sha="def456",
            camera_name=None,
        )

    async def test_checker_execution_record_save_returns_false_when_none(self) -> None:
        """Test CheckerExecutionRecord.save returns False when API returns None."""
        mock_client = AsyncMock()
        mock_client.create_checker_execution.return_value = None

        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        result = await record.save()

        self.assertFalse(result)
        self.assertIsNone(record.execution_id)

    async def test_checker_execution_record_save_forwards_camera_name(self) -> None:
        """Per-camera fan-out: camera_name is passed through to the API client."""
        mock_client = AsyncMock()
        mock_client.create_checker_execution.return_value = 789

        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.egomotion",
            request_json={"video_url": "s3://v.mp4"},
            version="3.0.0",
            commit_sha="abc789",
            camera_name="camera_front_wide_120fov",
        )
        result = await record.save()

        self.assertTrue(result)
        self.assertEqual(record.camera_name, "camera_front_wide_120fov")
        self.assertEqual(record.execution_id, 789)
        mock_client.create_checker_execution.assert_called_once_with(
            request_id=42,
            checker_name="av.egomotion",
            request_json={"video_url": "s3://v.mp4"},
            version="3.0.0",
            commit_sha="abc789",
            camera_name="camera_front_wide_120fov",
        )

    async def test_checker_execution_record_save_api_error(self) -> None:
        """Test CheckerExecutionRecord.save handles API errors gracefully."""
        mock_client = AsyncMock()
        mock_client.create_checker_execution.side_effect = Exception("API error")

        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        result = await record.save()

        self.assertFalse(result)
        self.assertIsNone(record.execution_id)

    async def test_checker_execution_record_dispatched(self) -> None:
        """Test CheckerExecutionRecord.dispatched updates status to 'dispatched'."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.dispatched()

        mock_client.update_checker_execution.assert_called_once_with(execution_id=456, status="dispatched")

    async def test_checker_execution_record_queued(self) -> None:
        """``record.queued()`` flips status back to 'queued' on a 503 rebound."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.queued()

        mock_client.update_checker_execution.assert_called_once_with(execution_id=456, status="queued")

    async def test_checker_execution_record_skipped(self) -> None:
        """``record.skipped()`` finalizes the row with status 'skipped'."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.skipped(error_message="Dependency failed")

        call_kwargs = mock_client.update_checker_execution.call_args.kwargs
        self.assertEqual(call_kwargs["status"], "skipped")
        self.assertEqual(call_kwargs["error_message"], "Dependency failed")

    async def test_checker_execution_record_complete(self) -> None:
        """Test CheckerExecutionRecord.complete updates with response and duration_ms."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.complete(
            response_json={"success": True, "data": {"score": 0.95}},
            duration_ms=1234,
            output_metadata={"frames_processed": 100},
        )

        mock_client.update_checker_execution.assert_called_once_with(
            execution_id=456,
            status="success",
            response_json={"success": True, "data": {"score": 0.95}},
            duration_ms=1234,
            error_message=None,
            output_metadata={"frames_processed": 100},
        )

    async def test_checker_execution_record_complete_without_metadata(self) -> None:
        """Test CheckerExecutionRecord.complete works without output_metadata."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.complete(response_json={"success": True}, duration_ms=500)

        call_kwargs = mock_client.update_checker_execution.call_args[1]
        self.assertEqual(call_kwargs["status"], "success")
        self.assertEqual(call_kwargs["duration_ms"], 500)
        self.assertIsNone(call_kwargs["output_metadata"])

    async def test_checker_execution_record_fail(self) -> None:
        """Test CheckerExecutionRecord.fail updates with error message."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.fail(
            response_json={"success": False, "error": "Processing failed"},
            duration_ms=100,
            error_message="Status 500: Internal Server Error",
        )

        call_kwargs = mock_client.update_checker_execution.call_args[1]
        self.assertEqual(call_kwargs["status"], "fail")
        self.assertEqual(call_kwargs["duration_ms"], 100)
        self.assertEqual(call_kwargs["error_message"], "Status 500: Internal Server Error")

    async def test_checker_execution_record_timeout(self) -> None:
        """Test CheckerExecutionRecord.timeout updates with timeout status."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        await record.timeout(error_message="Request timeout after 600s")

        mock_client.update_checker_execution.assert_called_once_with(
            execution_id=456,
            status="timeout",
            response_json={},
            duration_ms=0,
            error_message="Request timeout after 600s",
            output_metadata=None,
        )

    async def test_checker_execution_record_accepted_writes_start_time_and_in_progress(self) -> None:
        """``record.accepted()`` flips status to 'in_progress' AND refines start_time.

        Under the waiting-room design the row's status moves through
        ``queued -> dispatched -> in_progress -> success/fail/timeout``; the streaming
        ``accepted`` event is what flips the row to ``in_progress`` (sync rows skip
        ``in_progress`` entirely and go straight from ``dispatched`` to terminal).
        """
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.egomotion",
            request_json={"camera_name": "front"},
        )
        record.execution_id = 456

        await record.accepted()

        mock_client.update_checker_execution.assert_called_once()
        kwargs = mock_client.update_checker_execution.call_args.kwargs
        self.assertEqual(kwargs["execution_id"], 456)
        self.assertIsInstance(kwargs["start_time"], datetime)
        self.assertEqual(kwargs["status"], "in_progress")
        # No terminal payload — accepted is a partial update on status + start_time only.
        self.assertNotIn("duration_ms", kwargs)
        self.assertNotIn("response_json", kwargs)
        self.assertNotIn("error_message", kwargs)
        self.assertNotIn("output_metadata", kwargs)

    async def test_checker_execution_record_accepted_uses_provided_timestamp(self) -> None:
        """An explicit ``timestamp=`` overrides the default ``datetime.now``."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.egomotion",
            request_json={},
        )
        record.execution_id = 456

        fixed = datetime(2026, 5, 7, 12, 0, 0, tzinfo=UTC)
        await record.accepted(timestamp=fixed)

        kwargs = mock_client.update_checker_execution.call_args.kwargs
        self.assertEqual(kwargs["start_time"], fixed)

    async def test_checker_execution_record_accepted_no_op_without_execution_id(self) -> None:
        """If ``save()`` failed and ``execution_id`` is None, ``accepted()`` is a no-op."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.egomotion",
            request_json={},
        )
        # execution_id intentionally left as None.

        await record.accepted()
        mock_client.update_checker_execution.assert_not_called()

    async def test_checker_execution_record_accepted_swallows_api_errors(self) -> None:
        """A DB-side failure on ``record.accepted()`` is logged but never raised."""
        mock_client = AsyncMock()
        mock_client.update_checker_execution.side_effect = Exception("DB unreachable")

        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.egomotion",
            request_json={},
        )
        record.execution_id = 456

        # Must not raise — the streaming dispatcher cannot be aborted by a transient DB blip.
        await record.accepted()
        mock_client.update_checker_execution.assert_called_once()

    async def test_checker_execution_record_update_no_execution_id(self) -> None:
        """Test CheckerExecutionRecord update methods do nothing when execution_id is None."""
        mock_client = AsyncMock()
        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )

        await record.dispatched()
        await record.complete({"result": "ok"}, duration_ms=100)
        await record.fail({"error": "test"}, duration_ms=50)
        await record.timeout("timeout error")

        mock_client.update_checker_execution.assert_not_called()

    async def test_checker_execution_record_update_api_error(self) -> None:
        """Test CheckerExecutionRecord update methods handle API errors gracefully."""
        mock_client = AsyncMock()
        mock_client.update_checker_execution.side_effect = Exception("API error")

        record = CheckerExecutionRecord(
            api_client=mock_client,
            request_id=42,
            checker_name="av.objects_single_view",
            request_json={"test": "data"},
        )
        record.execution_id = 456

        # Should not raise
        await record.dispatched()
        await record.complete({"result": "ok"}, duration_ms=100)
        await record.fail({"error": "test"}, duration_ms=50)
        await record.timeout("timeout error")


if __name__ == "__main__":
    unittest.main()
