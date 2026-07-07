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

"""Client-agnostic FastAPI app builder for the Database REST API service.

``DatabaseRestApi`` assembles a complete, runnable application surface — health check, the RBAC-gated arbitrator router,
and the service lifespan — over an injected ``Settings`` instance.

Authentication uses two API keys via the X-API-Key header:
- Read key: grants access to GET endpoints and /health
- Admin key: grants access to all endpoints (read + write)
- /docs, /redoc, /openapi.json remain unauthenticated
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
import logging

from fastapi import APIRouter, Depends, FastAPI
from fastapi.responses import JSONResponse

from services import utils
from services.database.auth import require_read_key
from services.database.routers import arbitrator
from services.database.service import DatabaseService
from services.database.settings import Settings
from services.framework.response_formatters.json_response_formatter import JsonResponseFormatter
from utils.environment import Environment

logger = logging.getLogger(__name__)
json_formatter = JsonResponseFormatter()


class DatabaseRestApi:
    """Builder for the Database REST API FastAPI app."""

    title: str = "Database REST API"
    description: str = "Database REST API Service"
    service_class: type[DatabaseService] = DatabaseService

    def __init__(self, settings: Settings, version: str) -> None:
        """Store the resolved settings and the version string surfaced by ``/health``.

        Args:
            settings: The resolved Settings instance; stored on ``app.state.settings`` for the RBAC dependencies.
            version: Version string surfaced by ``/health`` (typically read from the deployment's version.txt runfile).
        """
        self._settings = settings
        self._version = version

    def routers(self) -> list[APIRouter]:
        """Routers mounted under the read-key guard."""
        return [arbitrator.router]

    def _build_service(self) -> DatabaseService:
        """Build the service for the app lifespan."""
        return self.service_class(self._settings)

    @asynccontextmanager
    async def _lifespan(self, app: FastAPI) -> AsyncGenerator[None]:
        """Construct the service, initialize its backends, and attach it to ``app.state`` for the request handlers."""
        logger.info("Initializing %s for %s environment...", self.title, self._settings.env.value)

        service = self._build_service()
        try:
            await service.init()
            logger.info("Service initialized successfully")
        except Exception:
            logger.exception("Failed to initialize database service; endpoints will return errors until it recovers.")

        app.state.service = service

        yield

        logger.info("Shutting down service...")
        await service.close()
        logger.info("Service shutdown complete")

    def build(self) -> FastAPI:
        """Assemble and return the configured FastAPI application ready to serve."""
        app = FastAPI(
            title=self.title,
            description=self.description,
            version=self._version,
            lifespan=self._lifespan,
            debug=self._settings.env == Environment.LOCAL,
        )
        # The RBAC dependencies resolve the active read/admin keys from here per request (dependency injection).
        app.state.settings = self._settings

        for router in self.routers():
            app.include_router(router, dependencies=[Depends(require_read_key)])

        settings = self._settings

        @app.get("/health", dependencies=[Depends(require_read_key)])
        async def health_check() -> JSONResponse:
            """Health check endpoint."""
            return await json_formatter.format_success(
                {
                    "service": app.title,
                    "status": "healthy",
                    "version": app.version,
                    "git_sha": utils.get_git_sha(),
                    "environment": settings.env.value,
                }
            )

        return app
