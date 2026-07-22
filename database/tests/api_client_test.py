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

"""Unit tests for the orchestration subset of the async ApiClient.

Covers the shared HTTP plumbing (connection handling, retry/idempotent semantics) and the orchestration-table
operations (clients, arbitrator_executions, checker_executions).

These tests assert the contract by patching the underlying ``httpx.AsyncClient`` calls with ``AsyncMock`` and awaiting
from ``IsolatedAsyncioTestCase`` test methods.
"""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from database.api_client import ApiClient


def _ok_response(payload: object) -> MagicMock:
    """Build a 200-status mock httpx.Response whose JSON envelope is ``{"data": payload}``."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = 200
    response.raise_for_status = MagicMock()
    response.json.return_value = {"data": payload}
    return response


def _http_error_response(status_code: int) -> MagicMock:
    """Build a mock httpx.Response that raises HTTPStatusError on ``raise_for_status``."""
    response = MagicMock(spec=httpx.Response)
    response.status_code = status_code
    response.raise_for_status.side_effect = httpx.HTTPStatusError(
        f"{status_code}", request=MagicMock(), response=response
    )
    return response


class _BaseClientTest(unittest.IsolatedAsyncioTestCase):
    """Shared setup for ApiClient tests.

    Uses ``IsolatedAsyncioTestCase`` so each test gets its own event loop; the client opens an
    ``httpx.AsyncClient`` in __init__ which would otherwise leak across tests.
    """

    async def asyncSetUp(self) -> None:
        self.client = ApiClient(base_url="https://db.example.com", api_key="test-key")
        self.mock_response = _ok_response(None)

    async def asyncTearDown(self) -> None:
        await self.client.aclose()


class TestGetExecution(_BaseClientTest):
    """get_execution returns parsed dict, None on 404, raises on other 4xx/5xx."""

    async def test_returns_dict_on_200(self) -> None:
        self.mock_response.json.return_value = {
            "data": {"request_id": 7, "status": "in_progress", "timestamp": "2026-01-01T00:00:00"}
        }
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=self.mock_response)) as mock_get:
            result = await self.client.get_execution(7)

        mock_get.assert_called_once_with("/arbitrator-executions/7", params=None)
        assert result is not None
        self.assertEqual(result["request_id"], 7)
        self.assertEqual(result["status"], "in_progress")

    async def test_returns_none_on_404(self) -> None:
        """404 means the execution simply does not exist; the snapshot endpoint maps this to its own 404."""
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=_http_error_response(404))):
            self.assertIsNone(await self.client.get_execution(9999))

    async def test_raises_on_500(self) -> None:
        """A DB outage should propagate; the snapshot endpoint maps this to 502."""
        with (
            patch.object(self.client._client, "get", new=AsyncMock(return_value=_http_error_response(500))),
            self.assertRaises(httpx.HTTPStatusError),
        ):
            await self.client.get_execution(7)


class TestGetCheckerExecutionsForRequest(_BaseClientTest):
    """get_checker_executions_for_request hits the per-request listing route."""

    async def test_returns_list(self) -> None:
        self.mock_response.json.return_value = {
            "data": [
                {"execution_id": 1, "checker_name": "av.egomotion", "status": "success"},
                {"execution_id": 2, "checker_name": "av.objects_single_view", "status": "in_progress"},
            ]
        }
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=self.mock_response)) as mock_get:
            result = await self.client.get_checker_executions_for_request(7)

        mock_get.assert_called_once_with("/arbitrator-executions/7/checker-executions", params=None)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["execution_id"], 1)

    async def test_returns_empty_list_when_data_is_none(self) -> None:
        """A just-submitted run with zero checker rows is a valid state, not an error."""
        self.mock_response.json.return_value = {"data": None}
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=self.mock_response)):
            result = await self.client.get_checker_executions_for_request(7)
        self.assertEqual(result, [])


class TestGetCheckerExecutionsByVideo(_BaseClientTest):
    async def test_returns_list_with_filters(self) -> None:
        self.mock_response.json.return_value = {"data": [{"execution_id": 1}]}
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=self.mock_response)) as mock_get:
            result = await self.client.get_checker_executions_by_video("vid-123", checker_name="av.objects_single_view")

        mock_get.assert_called_once_with(
            "/checker-executions/by-video/vid-123",
            params={"status": "success", "checker_name": "av.objects_single_view"},
        )
        self.assertEqual(result, [{"execution_id": 1}])

    async def test_passes_camera_name_filter(self) -> None:
        """camera_name filter is forwarded as a query param."""
        self.mock_response.json.return_value = {"data": []}
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=self.mock_response)) as mock_get:
            await self.client.get_checker_executions_by_video(
                "vid-123",
                checker_name="av.egomotion",
                camera_name="camera_front_wide_120fov",
            )
        params = mock_get.call_args[1]["params"]
        self.assertEqual(params["camera_name"], "camera_front_wide_120fov")
        self.assertEqual(params["checker_name"], "av.egomotion")

    async def test_returns_empty_list_when_no_data(self) -> None:
        self.mock_response.json.return_value = {"data": None}
        with patch.object(self.client._client, "get", new=AsyncMock(return_value=self.mock_response)):
            result = await self.client.get_checker_executions_by_video("vid-123")
        self.assertEqual(result, [])


class TestRecordClient(_BaseClientTest):
    async def test_posts_client_record(self) -> None:
        self.mock_response.json.return_value = {
            "data": {"client_id": 1, "ip_address": "10.0.0.1", "name": "test", "description": None}
        }
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)) as mock_post:
            result = await self.client.record_client("10.0.0.1", name="test")
        mock_post.assert_called_once_with("/clients", json={"ip_address": "10.0.0.1", "name": "test"})
        assert result is not None
        self.assertEqual(result["client_id"], 1)

    async def test_omits_none_fields(self) -> None:
        self.mock_response.json.return_value = {"data": {"client_id": 1, "ip_address": "10.0.0.1"}}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)) as mock_post:
            await self.client.record_client("10.0.0.1")
        mock_post.assert_called_once_with("/clients", json={"ip_address": "10.0.0.1"})


class TestCreateExecution(_BaseClientTest):
    async def test_returns_request_id(self) -> None:
        self.mock_response.json.return_value = {"data": {"request_id": 42}}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)) as mock_post:
            result = await self.client.create_execution(
                client_id=1, request_json={"test": True}, version="1.0", commit_sha="abc"
            )
        self.assertEqual(result, 42)
        call_json = mock_post.call_args[1]["json"]
        self.assertEqual(call_json["client_id"], 1)
        self.assertEqual(call_json["version"], "1.0")

    async def test_includes_metadata_when_provided(self) -> None:
        self.mock_response.json.return_value = {"data": {"request_id": 42}}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)) as mock_post:
            await self.client.create_execution(
                client_id=1, request_json={}, version="1.0", commit_sha="abc", metadata={"env": "test"}
            )
        call_json = mock_post.call_args[1]["json"]
        self.assertEqual(call_json["metadata"], {"env": "test"})

    async def test_returns_none_when_data_is_none(self) -> None:
        self.mock_response.json.return_value = {"data": None}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)):
            result = await self.client.create_execution(client_id=1, request_json={}, version="1.0", commit_sha="abc")
        self.assertIsNone(result)


class TestUpdateExecution(_BaseClientTest):
    async def test_puts_status_update(self) -> None:
        self.mock_response.json.return_value = {"data": {"request_id": 42, "status": "success"}}
        with patch.object(self.client._client, "put", new=AsyncMock(return_value=self.mock_response)) as mock_put:
            result = await self.client.update_execution(42, "success", response_json={"ok": True}, duration_ms=150)
        self.assertTrue(result)
        mock_put.assert_called_once_with(
            "/arbitrator-executions/42",
            json={"status": "success", "response_json": {"ok": True}, "duration_ms": 150},
        )

    async def test_omits_none_optional_fields(self) -> None:
        self.mock_response.json.return_value = {"data": {"request_id": 42}}
        with patch.object(self.client._client, "put", new=AsyncMock(return_value=self.mock_response)) as mock_put:
            await self.client.update_execution(42, "running")
        mock_put.assert_called_once_with("/arbitrator-executions/42", json={"status": "running"})


class TestCreateCheckerExecution(_BaseClientTest):
    async def test_returns_execution_id(self) -> None:
        self.mock_response.json.return_value = {"data": {"execution_id": 99}}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)) as mock_post:
            result = await self.client.create_checker_execution(
                request_id=42, checker_name="av.objects_single_view", request_json={"camera": "front"}
            )
        self.assertEqual(result, 99)
        call_json = mock_post.call_args[1]["json"]
        self.assertEqual(call_json["request_id"], 42)
        self.assertEqual(call_json["checker_name"], "av.objects_single_view")
        self.assertNotIn("camera_name", call_json)

    async def test_returns_none_when_data_is_none(self) -> None:
        self.mock_response.json.return_value = {"data": None}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)):
            result = await self.client.create_checker_execution(
                request_id=42, checker_name="av.objects_single_view", request_json={}
            )
        self.assertIsNone(result)

    async def test_includes_camera_name_in_payload(self) -> None:
        """Per-camera fan-out: camera_name is passed in the POST body."""
        self.mock_response.json.return_value = {"data": {"execution_id": 100}}
        with patch.object(self.client._client, "post", new=AsyncMock(return_value=self.mock_response)) as mock_post:
            await self.client.create_checker_execution(
                request_id=42,
                checker_name="av.egomotion",
                request_json={},
                camera_name="camera_front_wide_120fov",
            )
        call_json = mock_post.call_args[1]["json"]
        self.assertEqual(call_json["camera_name"], "camera_front_wide_120fov")
        self.assertEqual(call_json["checker_name"], "av.egomotion")


class TestUpdateCheckerExecution(_BaseClientTest):
    async def test_puts_final_state(self) -> None:
        self.mock_response.json.return_value = {"data": {"execution_id": 99, "status": "success"}}
        with patch.object(self.client._client, "put", new=AsyncMock(return_value=self.mock_response)) as mock_put:
            result = await self.client.update_checker_execution(
                99, "success", response_json={"score": 0.95}, duration_ms=3200, output_metadata={"frames": 100}
            )
        self.assertTrue(result)
        mock_put.assert_called_once_with(
            "/checker-executions/99",
            json={
                "status": "success",
                "response_json": {"score": 0.95},
                "duration_ms": 3200,
                "output_metadata": {"frames": 100},
            },
        )

    async def test_includes_error_message(self) -> None:
        self.mock_response.json.return_value = {"data": {"execution_id": 99}}
        with patch.object(self.client._client, "put", new=AsyncMock(return_value=self.mock_response)) as mock_put:
            await self.client.update_checker_execution(99, "fail", error_message="Timeout after 600s")
        call_json = mock_put.call_args[1]["json"]
        self.assertEqual(call_json["error_message"], "Timeout after 600s")


class TestApiKeyHeader(_BaseClientTest):
    async def test_sets_api_key_header(self) -> None:
        self.assertEqual(self.client._client.headers.get("X-API-Key"), "test-key")

    async def test_strips_trailing_slash_from_base_url(self) -> None:
        client = ApiClient(base_url="https://db.example.com/", api_key="k")
        try:
            self.assertEqual(str(client._client.base_url), "https://db.example.com")
        finally:
            await client.aclose()


class TestAclose(_BaseClientTest):
    async def test_aclose_calls_client_aclose(self) -> None:
        with patch.object(self.client._client, "aclose", new=AsyncMock()) as mock_aclose:
            await self.client.aclose()
        mock_aclose.assert_awaited_once()


class TestRetryOnConnectionError(unittest.IsolatedAsyncioTestCase):
    """Verify that connection-level errors trigger retries with backoff.

    This suite uses ``backoff_base=0.0`` so retries don't actually sleep; the
    ``test_backoff_delays`` case below switches to non-zero values and patches
    ``asyncio.sleep`` to assert the requested delay schedule.
    """

    async def asyncSetUp(self) -> None:
        self.client = ApiClient(
            base_url="https://db.example.com",
            api_key="test-key",
            max_retries=3,
            backoff_base=0.0,
        )
        self.mock_response = _ok_response([{"execution_id": 1}])

    async def asyncTearDown(self) -> None:
        await self.client.aclose()

    async def test_succeeds_after_transient_connect_error(self) -> None:
        with patch.object(
            self.client._client,
            "get",
            new=AsyncMock(side_effect=[httpx.ConnectError("SSL handshake timed out"), self.mock_response]),
        ):
            result = await self.client.get_checker_executions_for_request(7)
        self.assertEqual(result, [{"execution_id": 1}])

    async def test_succeeds_after_transient_connect_timeout(self) -> None:
        with patch.object(
            self.client._client,
            "get",
            new=AsyncMock(side_effect=[httpx.ConnectTimeout("connection timed out"), self.mock_response]),
        ):
            result = await self.client.get_checker_executions_for_request(7)
        self.assertEqual(result, [{"execution_id": 1}])

    async def test_raises_after_max_retries_exhausted(self) -> None:
        with (
            patch.object(
                self.client._client,
                "get",
                new=AsyncMock(side_effect=httpx.ConnectError("SSL handshake timed out")),
            ),
            self.assertRaises(httpx.ConnectError),
        ):
            await self.client.get_checker_executions_for_request(7)

    async def test_does_not_retry_http_status_errors(self) -> None:
        error_response = _http_error_response(500)
        with (
            patch.object(self.client._client, "get", new=AsyncMock(return_value=error_response)) as mock_get,
            self.assertRaises(httpx.HTTPStatusError),
        ):
            await self.client.get_checker_executions_for_request(7)
        mock_get.assert_called_once()

    async def test_retry_works_for_post(self) -> None:
        self.mock_response.json.return_value = {"data": {"request_id": 42}}
        with patch.object(
            self.client._client,
            "post",
            new=AsyncMock(side_effect=[httpx.ConnectError("refused"), self.mock_response]),
        ):
            result = await self.client.create_execution(client_id=1, request_json={}, version="1.0", commit_sha="abc")
        self.assertEqual(result, 42)

    async def test_retry_works_for_put(self) -> None:
        self.mock_response.json.return_value = {"data": {"request_id": 42}}
        with patch.object(
            self.client._client,
            "put",
            new=AsyncMock(side_effect=[httpx.ConnectTimeout("timeout"), self.mock_response]),
        ):
            result = await self.client.update_execution(42, "success")
        self.assertTrue(result)

    async def test_retry_works_for_delete(self) -> None:
        self.mock_response.json.return_value = {"data": {"deleted": True}}
        with patch.object(
            self.client._client,
            "delete",
            new=AsyncMock(side_effect=[httpx.ConnectError("reset"), self.mock_response]),
        ):
            result = await self.client._delete("/some-resource/1")
        self.assertEqual(result, {"deleted": True})

    async def test_backoff_delays(self) -> None:
        """Verify exponential backoff timing between retries."""
        client = ApiClient(
            base_url="https://db.example.com",
            api_key="test-key",
            max_retries=3,
            backoff_base=1.0,
            backoff_factor=2.0,
        )
        try:
            with (
                patch.object(
                    client._client,
                    "get",
                    new=AsyncMock(side_effect=httpx.ConnectError("fail")),
                ),
                patch("database.api_client.asyncio.sleep", new=AsyncMock()) as mock_sleep,
                self.assertRaises(httpx.ConnectError),
            ):
                await client.get_checker_executions_for_request(7)
            # 3 retries → 2 sleeps (after attempt 1 and 2, not after final failure).
            self.assertEqual(mock_sleep.call_count, 2)
            mock_sleep.assert_any_await(1.0)  # 1.0 * 2^0
            mock_sleep.assert_any_await(2.0)  # 1.0 * 2^1
        finally:
            await client.aclose()


if __name__ == "__main__":
    unittest.main()
