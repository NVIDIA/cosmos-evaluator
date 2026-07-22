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

"""Unit tests for the client-agnostic services.database.service.DatabaseService base.

Covers the arbitrator database table access with a mocked asyncpg pool.
"""

import contextlib
from datetime import UTC, datetime
from ipaddress import IPv4Address
from typing import Any
import unittest
from unittest.mock import AsyncMock, MagicMock

from services.database.service import DatabaseService, PoolUnavailableError, _build_postgres_url
from services.database.settings import Settings


def _make_service(pool: Any = None) -> DatabaseService:
    """Create a base DatabaseService with an injected mock pool."""
    service = DatabaseService(Settings())
    service._pool = pool
    return service


def _mock_pool(conn: Any) -> MagicMock:
    """Create a mock asyncpg pool whose acquire() works as an async context manager."""
    pool = MagicMock()

    @contextlib.asynccontextmanager
    async def _acquire() -> Any:
        yield conn

    pool.acquire = _acquire
    return pool


class TestPoolUnavailable(unittest.IsolatedAsyncioTestCase):
    """When the asyncpg pool is None, read/write methods return empty/None/False.

    The exceptions are ``update_execution`` and ``update_checker_execution``, which raise
    ``PoolUnavailableError`` so the transport layer can answer 503 (pool down) distinctly from 404
    (no matching row).
    """

    def setUp(self) -> None:
        self.service = _make_service(pool=None)

    async def test_get_execution_returns_none(self) -> None:
        self.assertIsNone(await self.service.get_execution(1))

    async def test_get_checker_executions_for_request_returns_empty(self) -> None:
        self.assertEqual(await self.service.get_checker_executions_for_request(1), [])

    async def test_create_execution_returns_none(self) -> None:
        self.assertIsNone(await self.service.create_execution(1, {}, "v", "sha"))

    async def test_update_execution_raises_when_pool_unavailable(self) -> None:
        with self.assertRaises(PoolUnavailableError):
            await self.service.update_execution(1, "success")

    async def test_create_checker_execution_returns_none(self) -> None:
        self.assertIsNone(await self.service.create_checker_execution(1, "chk", {}))

    async def test_update_checker_execution_raises_when_pool_unavailable(self) -> None:
        with self.assertRaises(PoolUnavailableError):
            await self.service.update_checker_execution(1, "success")

    async def test_record_client_returns_none(self) -> None:
        self.assertIsNone(await self.service.record_client("1.2.3.4"))


class TestGetExecution(unittest.IsolatedAsyncioTestCase):
    """Tests for get_execution with a mocked pool."""

    async def test_returns_dict_when_found(self) -> None:
        row = {"request_id": 1, "status": "success", "timestamp": None}
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value=row)
        service = _make_service(pool=_mock_pool(conn))
        result = await service.get_execution(1)
        self.assertEqual(result, {"request_id": 1, "status": "success", "timestamp": None})

    async def test_returns_none_when_not_found(self) -> None:
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value=None)
        service = _make_service(pool=_mock_pool(conn))
        self.assertIsNone(await service.get_execution(999))

    async def test_converts_timestamp_to_iso(self) -> None:
        ts = datetime(2026, 1, 15, 12, 0, 0, tzinfo=UTC)
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value={"request_id": 1, "timestamp": ts})
        service = _make_service(pool=_mock_pool(conn))
        result = await service.get_execution(1)
        assert result is not None
        self.assertEqual(result["timestamp"], ts.isoformat())


class TestGetCheckerExecutionsForRequest(unittest.IsolatedAsyncioTestCase):
    """Tests for get_checker_executions_for_request with a mocked pool."""

    async def test_returns_rows_with_iso_timestamps(self) -> None:
        start = datetime(2026, 1, 1, 0, 0, 0, tzinfo=UTC)
        conn = AsyncMock()
        conn.fetch = AsyncMock(
            return_value=[{"execution_id": 1, "status": "success", "start_time": start, "end_time": None}]
        )
        service = _make_service(pool=_mock_pool(conn))
        out = await service.get_checker_executions_for_request(7)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["start_time"], start.isoformat())
        self.assertIsNone(out[0]["end_time"])


class TestCreateExecution(unittest.IsolatedAsyncioTestCase):
    """Tests for create_execution with a mocked pool."""

    async def test_returns_request_id(self) -> None:
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value={"request_id": 42})
        service = _make_service(pool=_mock_pool(conn))
        request_id = await service.create_execution(1, {"foo": "bar"}, "1.0.0", "abc123")
        self.assertEqual(request_id, 42)

    async def test_metadata_none_passes_null_json(self) -> None:
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value={"request_id": 1})
        service = _make_service(pool=_mock_pool(conn))
        await service.create_execution(1, {}, "v", "s", metadata=None)
        args = conn.fetchrow.call_args[0]
        self.assertIsNone(args[3])


class TestUpdateExecutionBranches(unittest.IsolatedAsyncioTestCase):
    """Tests for the three update_execution SQL branches."""

    async def test_with_response_json(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        service = _make_service(pool=_mock_pool(conn))
        self.assertTrue(await service.update_execution(1, "done", response_json={"a": 1}, duration_ms=12))
        conn.execute.assert_awaited_once()

    async def test_status_and_duration_only(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        service = _make_service(pool=_mock_pool(conn))
        self.assertTrue(await service.update_execution(2, "done", response_json=None, duration_ms=5))
        self.assertIn("duration_ms", conn.execute.call_args[0][0])

    async def test_status_only(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        service = _make_service(pool=_mock_pool(conn))
        self.assertTrue(await service.update_execution(3, "pending", response_json=None, duration_ms=None))
        self.assertIn("SET status", conn.execute.call_args[0][0])

    async def test_returns_false_when_no_row_matched(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 0"
        service = _make_service(pool=_mock_pool(conn))
        self.assertFalse(await service.update_execution(4, "done"))


class TestCheckerExecutionWrites(unittest.IsolatedAsyncioTestCase):
    """Tests for create/update checker execution with a mocked pool."""

    async def test_create_checker_execution_returns_id(self) -> None:
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value={"execution_id": 99})
        service = _make_service(pool=_mock_pool(conn))
        eid = await service.create_checker_execution(1, "chk", {}, camera_name="cam")
        self.assertEqual(eid, 99)

    async def test_update_checker_execution_terminal(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        service = _make_service(pool=_mock_pool(conn))
        ok = await service.update_checker_execution(
            5, "success", response_json={"x": 1}, duration_ms=10, error_message=None, output_metadata={"o": 1}
        )
        self.assertTrue(ok)
        conn.execute.assert_awaited_once()

    async def test_update_checker_execution_partial_status_only(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 1"
        service = _make_service(pool=_mock_pool(conn))
        self.assertTrue(await service.update_checker_execution(5, "dispatched"))
        self.assertIn("status = $1", conn.execute.call_args[0][0])

    async def test_update_checker_execution_returns_false_when_no_row_matched(self) -> None:
        conn = AsyncMock()
        conn.execute.return_value = "UPDATE 0"
        service = _make_service(pool=_mock_pool(conn))
        self.assertFalse(await service.update_checker_execution(5, "dispatched"))


class TestRecordClient(unittest.IsolatedAsyncioTestCase):
    """Tests for record_client with a mocked pool."""

    async def test_returns_dict_on_success(self) -> None:
        row = {"client_id": 1, "ip_address": IPv4Address("1.2.3.4"), "name": "test", "description": None}
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value=row)
        service = _make_service(pool=_mock_pool(conn))
        result = await service.record_client("1.2.3.4", name="test")
        assert result is not None
        self.assertEqual(result["client_id"], 1)

    async def test_returns_none_when_fetchrow_returns_none(self) -> None:
        conn = AsyncMock()
        conn.fetchrow = AsyncMock(return_value=None)
        service = _make_service(pool=_mock_pool(conn))
        self.assertIsNone(await service.record_client("1.2.3.4"))


class TestBuildPostgresUrl(unittest.TestCase):
    """Tests for the _build_postgres_url helper."""

    def test_builds_dsn_with_escaped_credentials(self) -> None:
        url = _build_postgres_url(
            {"user": "u", "password": "p@ss word", "host": "db", "port": 5432, "database": "staging"}
        )
        self.assertEqual(url, "postgresql://u:p%40ss+word@db:5432/staging")


class TestLifecycle(unittest.IsolatedAsyncioTestCase):
    """Tests for init/close when no database is configured."""

    async def test_init_with_no_db_config_skips_pool(self) -> None:
        service = DatabaseService(Settings())
        await service.init()
        self.assertIsNone(service._pool)

    async def test_close_with_pool(self) -> None:
        pool = AsyncMock()
        service = _make_service(pool=pool)
        await service.close()
        pool.close.assert_awaited_once()
        self.assertIsNone(service._pool)


if __name__ == "__main__":
    unittest.main()
