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

"""Unit tests for the framework API key auth middleware."""

from fastapi import FastAPI
from fastapi.testclient import TestClient

from services.framework.auth import install_api_key_auth

API_KEY = "s3cr3t-key"


def _build_app(api_key: str | None) -> FastAPI:
    """Build a small app exposing the same endpoint shapes the AV checkers use."""
    app = FastAPI()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "healthy"}

    @app.get("/config")
    async def config() -> dict[str, str]:
        return {"config": "ok"}

    @app.post("/process")
    async def process() -> dict[str, str]:
        return {"processed": "ok"}

    install_api_key_auth(app, api_key)
    return app


def test_no_key_leaves_all_endpoints_open() -> None:
    """When no key is configured the middleware is a no-op and every path is reachable."""
    client = TestClient(_build_app(None))

    assert client.get("/health").status_code == 200
    assert client.get("/config").status_code == 200
    assert client.post("/process").status_code == 200


def test_empty_key_leaves_all_endpoints_open() -> None:
    """An empty-string key is treated the same as no key (unrestricted)."""
    client = TestClient(_build_app(""))

    assert client.post("/process").status_code == 200


def test_protected_path_rejects_missing_key() -> None:
    """A non-exempt path returns 401 when no X-API-Key header is supplied."""
    client = TestClient(_build_app(API_KEY))

    response = client.post("/process")
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid or missing API key"


def test_protected_path_rejects_wrong_key() -> None:
    """A non-exempt path returns 401 when the X-API-Key header is incorrect."""
    client = TestClient(_build_app(API_KEY))

    response = client.post("/process", headers={"X-API-Key": "wrong"})
    assert response.status_code == 401


def test_protected_path_accepts_correct_key() -> None:
    """A non-exempt path is reachable when the correct X-API-Key header is supplied."""
    client = TestClient(_build_app(API_KEY))

    response = client.post("/process", headers={"X-API-Key": API_KEY})
    assert response.status_code == 200
    assert response.json()["processed"] == "ok"


def test_config_path_is_protected() -> None:
    """/config is not exempt, so it requires the key when one is configured."""
    client = TestClient(_build_app(API_KEY))

    assert client.get("/config").status_code == 401
    assert client.get("/config", headers={"X-API-Key": API_KEY}).status_code == 200


def test_health_is_exempt_even_with_key_set() -> None:
    """/health must stay reachable without a key."""
    client = TestClient(_build_app(API_KEY))

    assert client.get("/health").status_code == 200


def test_docs_surface_is_exempt_even_with_key_set() -> None:
    """The OpenAPI docs surface stays browsable without a key."""
    client = TestClient(_build_app(API_KEY))

    assert client.get("/openapi.json").status_code == 200
    assert client.get("/docs").status_code == 200
