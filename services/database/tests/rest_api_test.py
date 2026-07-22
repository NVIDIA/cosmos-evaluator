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

"""Unit tests for the Database REST API app.

Exercises the base ``DatabaseRestApi`` app built by ``services.database.rest_api`` to verify the container serves
/health and the core endpoints, and enforces RBAC.
"""

import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from services.utils import get_contents_from_runfile

with patch("services.settings_base.SettingsBase.get_env_files", return_value=[]):
    from services.database.settings import get_settings

    get_settings.cache_clear()
    from services.database.app import DatabaseRestApi
    from services.database.rest_api import app

# Intentionally never stopped: this module-level patch persists for the entire test process.
_git_sha_patcher = patch("services.utils.get_git_sha", return_value="test_sha")
_git_sha_patcher.start()


def _mock_service() -> MagicMock:
    """Create a mock DatabaseService and attach it to app.state."""
    service = MagicMock()
    service.get_execution = AsyncMock()
    service.get_checker_executions_for_request = AsyncMock()
    service.record_client = AsyncMock()
    service.create_execution = AsyncMock()
    service.update_execution = AsyncMock()
    service.create_checker_execution = AsyncMock()
    service.update_checker_execution = AsyncMock()
    app.state.service = service
    return service


class TestLifespan(unittest.TestCase):
    """Exercise FastAPI lifespan startup/shutdown on the base app builder."""

    def test_lifespan_init_and_close_called(self) -> None:
        mock_svc = MagicMock()
        mock_svc.init = AsyncMock()
        mock_svc.close = AsyncMock()
        with (
            patch.object(DatabaseRestApi, "service_class", MagicMock(return_value=mock_svc)),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
        mock_svc.init.assert_awaited_once()
        mock_svc.close.assert_awaited_once()

    def test_lifespan_init_failure_still_attaches_service(self) -> None:
        mock_svc = MagicMock()
        mock_svc.init = AsyncMock(side_effect=ConnectionError("db down"))
        mock_svc.close = AsyncMock()
        with (
            patch.object(DatabaseRestApi, "service_class", MagicMock(return_value=mock_svc)),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").status_code, 200)
        mock_svc.init.assert_awaited_once()
        self.assertIs(app.state.service, mock_svc)


class TestHealthEndpoint(unittest.TestCase):
    """Test cases for /health endpoint."""

    def setUp(self) -> None:
        _mock_service()
        self.client = TestClient(app, raise_server_exceptions=False)

    def test_health_returns_200(self) -> None:
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["data"]["status"], "healthy")
        self.assertEqual(data["data"]["service"], "Database REST API")
        self.assertEqual(data["data"]["version"], get_contents_from_runfile("services/database/version.txt"))
        self.assertEqual(data["data"]["git_sha"], "test_sha")


class TestArbitratorEndpoints(unittest.TestCase):
    """Test cases for the arbitrator endpoints served by the standalone app."""

    def setUp(self) -> None:
        self.service = _mock_service()
        self.client = TestClient(app, raise_server_exceptions=False)

    def test_get_execution_returns_200_when_found(self) -> None:
        self.service.get_execution.return_value = {"request_id": 1, "status": "success"}
        response = self.client.get("/arbitrator-executions/1")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["data"]["request_id"], 1)

    def test_get_execution_returns_404_when_missing(self) -> None:
        self.service.get_execution.return_value = None
        self.assertEqual(self.client.get("/arbitrator-executions/999").status_code, 404)

    def test_create_execution_returns_201(self) -> None:
        self.service.create_execution.return_value = 42
        response = self.client.post(
            "/arbitrator-executions",
            json={"client_id": 1, "request_json": {}, "version": "1.0", "commit_sha": "abc"},
        )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["data"]["request_id"], 42)

    def test_record_client_returns_201(self) -> None:
        self.service.record_client.return_value = {"client_id": 1, "ip_address": "10.0.0.1", "name": None}
        response = self.client.post("/clients", json={"ip_address": "10.0.0.1"})
        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["data"]["client_id"], 1)


# =========================================================================
# RBAC (API key authentication)
# =========================================================================

READ_KEY = "test-read-key-123"
ADMIN_KEY = "test-admin-key-456"


class TestRbac(unittest.TestCase):
    """When keys are configured, endpoints require the appropriate key."""

    def setUp(self) -> None:
        _mock_service()
        self._orig_settings = app.state.settings
        app.state.settings = MagicMock(read_key=READ_KEY, admin_key=ADMIN_KEY)
        self.client = TestClient(app, raise_server_exceptions=False)

    def tearDown(self) -> None:
        app.state.settings = self._orig_settings

    def test_health_rejects_no_key(self) -> None:
        self.assertEqual(self.client.get("/health").status_code, 401)

    def test_health_accepts_read_key(self) -> None:
        self.assertEqual(self.client.get("/health", headers={"X-API-Key": READ_KEY}).status_code, 200)

    def test_write_endpoint_rejects_read_key(self) -> None:
        response = self.client.post("/clients", json={"ip_address": "10.0.0.1"}, headers={"X-API-Key": READ_KEY})
        self.assertEqual(response.status_code, 403)

    def test_write_endpoint_accepts_admin_key(self) -> None:
        self.service = _mock_service()
        self.service.record_client.return_value = {"client_id": 1, "ip_address": "10.0.0.1", "name": None}
        app.state.settings = MagicMock(read_key=READ_KEY, admin_key=ADMIN_KEY)
        response = self.client.post("/clients", json={"ip_address": "10.0.0.1"}, headers={"X-API-Key": ADMIN_KEY})
        self.assertEqual(response.status_code, 201)

    def test_openapi_accessible_without_key(self) -> None:
        self.assertEqual(self.client.get("/openapi.json").status_code, 200)


if __name__ == "__main__":
    unittest.main()
