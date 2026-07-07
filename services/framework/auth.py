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

"""Reusable API key authentication middleware for checker REST apps.

Provides ``install_api_key_auth``: a one-line helper that registers an ``X-API-Key`` enforcement middleware on a
FastAPI app. When the supplied key is falsy the helper is a no-op, so endpoints stay open (the default for local/dev
and for any environment where the key is unset). When a key is supplied, every request is rejected with HTTP 401
unless it carries a matching ``X-API-Key`` header, except for the exempt paths (health and the OpenAPI docs surface)
which always pass through.

This is intentionally a coarse, single-key service gate. It is kept separate from the Database REST API's role-based
keys.
"""

import secrets

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

# Paths that must remain reachable without a key
EXEMPT_PATHS = frozenset({"/health", "/docs", "/openapi.json", "/redoc"})

# Header carrying the API key. Matches the convention already used by the Database REST API's RBAC.
API_KEY_HEADER = "X-API-Key"


def install_api_key_auth(
    app: FastAPI,
    api_key: str | None,
    exempt_paths: frozenset[str] = EXEMPT_PATHS,
) -> None:
    """Register ``X-API-Key`` enforcement on ``app``. No-op when ``api_key`` is falsy.

    Args:
        app: The FastAPI application to protect.
        api_key: The key required on incoming requests, or ``None``/empty to leave the app open.
        exempt_paths: Request paths that bypass the check (defaults to health + OpenAPI docs).
    """
    if not api_key:
        return

    @app.middleware("http")
    async def _enforce_api_key(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path in exempt_paths:
            return await call_next(request)
        provided = request.headers.get(API_KEY_HEADER)
        if not provided or not secrets.compare_digest(provided, api_key):
            return JSONResponse({"detail": "Invalid or missing API key"}, status_code=401)
        return await call_next(request)
