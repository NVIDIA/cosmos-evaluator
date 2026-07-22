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

"""
Configuration module for the services.

This module provides environment-specific configuration management.
"""

from enum import Enum
import logging
import os
from pathlib import Path
from typing import Any

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from utils.environment import Environment


class LogLevel(str, Enum):
    """Log level enumeration (uppercase to match logging module)."""

    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


# Shared log line format for every REST service: timestamp, level, logger name, message.
LOG_FORMAT = "%(asctime)s - %(levelname)s - %(name)s - %(message)s"


class UvicornErrorRenameFilter(logging.Filter):
    """Relabel uvicorn's misleadingly-named ``uvicorn.error`` logger to ``uvicorn`` for display.

    Uvicorn routes *all* of its lifecycle records (startup, shutdown, "Uvicorn running on ...") through a logger named
    ``uvicorn.error`` regardless of severity. With ``%(name)s`` in ``LOG_FORMAT`` this renders ordinary INFO startup
    lines as ``... - INFO - uvicorn.error - ...``, which reads like an error. This filter rewrites the record's logger
    name to ``uvicorn`` so the label matches the ``INFO`` level; it never drops records (always returns ``True``) and
    leaves genuine error-level records untouched apart from the cosmetic name change.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == "uvicorn.error":
            record.name = "uvicorn"
        return True


def build_log_config(log_level: str) -> dict[str, Any]:
    """Build a uvicorn ``log_config`` dict that configures the *root* logger.

    ``uvicorn.run()`` applies this dictConfig in-process and, crucially, inside *each worker process* when
    ``workers > 1``. Without a configured root logger, application and third-party dependency records fall through
    to ``logging.lastResort`` (WARNING) and are dropped — only uvicorn's own loggers print. Defining the root here
    surfaces every module's logs at ``log_level`` regardless of worker count, and uvicorn's own loggers propagate
    to the same handler. ``disable_existing_loggers=False`` keeps loggers created at import time (before uvicorn
    applies this) alive. Pass via ``uvicorn.run(..., log_config=build_log_config(args.log_level))``.
    """
    return {
        "version": 1,
        "disable_existing_loggers": False,
        "filters": {"uvicorn_error_rename": {"()": f"{__name__}.UvicornErrorRenameFilter"}},
        "formatters": {"default": {"format": LOG_FORMAT}},
        "handlers": {
            "default": {
                "class": "logging.StreamHandler",
                "formatter": "default",
                "filters": ["uvicorn_error_rename"],
            }
        },
        "root": {"handlers": ["default"], "level": log_level},
    }


class SettingsBase(BaseSettings):
    """Base settings for the services."""

    model_config = SettingsConfigDict(
        strict=True, extra="ignore", env_prefix="COSMOS_EVALUATOR_", case_sensitive=False, frozen=True
    )

    # Use validation_alias to ensure all services read from COSMOS_EVALUATOR_ENV regardless of the child class's
    # env_prefix
    env: Environment = Field(
        default=Environment.LOCAL,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_ENV", "env"),
    )

    log_level: LogLevel = Field(
        default=LogLevel.INFO,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_LOG_LEVEL", "log_level"),
    )

    # Optional per-environment API keys. When the key for the active environment is set, REST apps that install the
    # framework auth middleware require a matching ``X-API-Key`` header; when unset, those endpoints stay open. Kept
    # separate from the Database REST API's RBAC keys (DATABASE_READ_KEY / DATABASE_ADMIN_KEY), which use their own
    # bespoke per-route enforcement.
    staging_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_STAGING_API_KEY", "staging_api_key"),
    )

    prod_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_PROD_API_KEY", "prod_api_key"),
    )

    # Storage configuration (cloud-agnostic)
    #
    # Each checker service builds two storage providers: one for downloading request inputs and one for uploading
    # checker outputs. ``input_storage_type``and ``output_storage_type`` pick the backend for each direction
    # independently and fall back to ``COSMOS_EVALUATOR_STORAGE_TYPE`` (when set) so existing single-mode deployments
    # continue to work without changes.
    input_storage_type: str = Field(
        default="s3",
        validation_alias=AliasChoices(
            "COSMOS_EVALUATOR_INPUT_STORAGE_TYPE", "COSMOS_EVALUATOR_STORAGE_TYPE", "input_storage_type"
        ),
    )

    output_storage_type: str = Field(
        default="s3",
        validation_alias=AliasChoices(
            "COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE", "COSMOS_EVALUATOR_STORAGE_TYPE", "output_storage_type"
        ),
    )

    storage_bucket: str | None = Field(
        default=None,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_STORAGE_BUCKET", "storage_bucket"),
    )

    storage_region: str | None = Field(
        default=None,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_STORAGE_REGION", "AWS_DEFAULT_REGION", "storage_region"),
    )

    storage_access_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_STORAGE_ACCESS_KEY", "AWS_ACCESS_KEY_ID", "storage_access_key"),
    )

    storage_secret_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "COSMOS_EVALUATOR_STORAGE_SECRET_KEY", "AWS_SECRET_ACCESS_KEY", "storage_secret_key"
        ),
    )

    storage_session_token: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "COSMOS_EVALUATOR_STORAGE_SESSION_TOKEN", "AWS_SESSION_TOKEN", "storage_session_token"
        ),
    )

    storage_endpoint: str | None = Field(
        default=None,
        validation_alias=AliasChoices("COSMOS_EVALUATOR_STORAGE_ENDPOINT", "storage_endpoint"),
    )

    # Comma-separated exact hostnames allowed to resolve to private/reserved IPs when fetching presigned/HTTPS inputs
    # (SSRF allowlist for internal S3-compatible clusters, e.g. "pbss.s8k.io"). Empty by default — no exemption; set
    # per checker pod that needs internal-cluster input support. Parsed into S3Config.trusted_internal_hosts by the
    # storage-provider factory.
    storage_trusted_internal_hosts: str = Field(
        default="",
        validation_alias=AliasChoices(
            "COSMOS_EVALUATOR_STORAGE_TRUSTED_INTERNAL_HOSTS", "storage_trusted_internal_hosts"
        ),
    )

    @property
    def active_api_key(self) -> str | None:
        """API key required for the current environment, or ``None`` to allow unrestricted access.

        Driven entirely by ``COSMOS_EVALUATOR_ENV`` (the ``env`` field): staging resolves to ``staging_api_key`` and
        production to ``prod_api_key``. Local and dev always resolve to ``None`` so local development and the existing
        test suite (which runs under ``COSMOS_EVALUATOR_ENV=local``) stay open with no header required.
        """
        if self.env == Environment.STAGING:
            return self.staging_api_key or None
        if self.env == Environment.PROD:
            return self.prod_api_key or None
        return None

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Auto-injects a service-prefixed alias for every aliased field.

        When a subclass declares its own ``env_prefix`` (e.g. ``EGOMOTION_``),
        every field on this class whose ``validation_alias`` is an
        ``AliasChoices`` gets a new highest-priority alias of the form
        ``<env_prefix><FIELD_NAME_UPPER>`` (e.g. ``EGOMOTION_INPUT_STORAGE_TYPE``).
        That lets each service override any aliased setting individually
        without losing the global ``COSMOS_EVALUATOR_*`` / ``AWS_*`` knobs that
        sit lower in the alias chain.

        We hook ``__pydantic_init_subclass__`` (not Python's
        ``__init_subclass__``) because pydantic populates ``cls.model_fields``
        during its metaclass setup; ``__init_subclass__`` runs before
        subclass-only fields land there, and the resulting
        ``model_rebuild`` would silently drop them.

        The ``"COSMOS_EVALUATOR_"`` early return is defensive: subclasses that
        re-declare the parent prefix would otherwise produce
        ``COSMOS_EVALUATOR_COSMOS_EVALUATOR_*`` aliases.
        """
        super().__pydantic_init_subclass__(**kwargs)
        prefix = cls.model_config.get("env_prefix") or ""
        if not prefix or prefix == "COSMOS_EVALUATOR_":
            return
        mutated = False
        for name, field_info in cls.model_fields.items():
            alias = field_info.validation_alias
            if not isinstance(alias, AliasChoices):
                continue
            service_alias = f"{prefix}{name.upper()}"
            if service_alias in alias.choices:
                continue
            field_info.validation_alias = AliasChoices(service_alias, *alias.choices)
            mutated = True
        if mutated:
            cls.model_rebuild(force=True)

    @staticmethod
    def get_env_files() -> list[Path]:
        """Gets the environment files."""
        env_str = os.environ.get("COSMOS_EVALUATOR_ENV", Environment.LOCAL.value)
        if Environment(env_str) == Environment.LOCAL:
            return [Path("~/.cosmos_evaluator/.env").expanduser(), Path("~/.aws/.env").expanduser()]

        return []
