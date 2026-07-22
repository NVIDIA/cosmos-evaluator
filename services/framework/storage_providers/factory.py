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

"""Factories for creating directional StorageProvider instances from settings."""

from __future__ import annotations

from services.framework.protocols.storage_provider import StorageProvider
from services.framework.storage_providers.config import S3Config
from services.framework.storage_providers.local_storage_provider import LocalStorageProvider
from services.framework.storage_providers.s3_storage_provider import S3StorageProvider
from services.settings_base import SettingsBase
from utils.s3 import load_s3_cluster_credentials

# S3-compatible clusters (e.g. PBSS) reject v4 signing on HeadObject; v2 ('s3') works for
# both those clusters and AWS S3, matching how utils.s3 accesses them.
_CLUSTER_SIGNATURE_VERSION = "s3"


def _trusted_internal_hosts(settings: SettingsBase) -> frozenset[str]:
    """Parse the comma-separated ``COSMOS_EVALUATOR_STORAGE_TRUSTED_INTERNAL_HOSTS`` into exact hostnames.

    These are the hosts an S3 provider's ``download_from_url`` will allow to resolve to private/reserved IPs
    (the SSRF allowlist for internal clusters like ``pbss.s8k.io``). Empty when the env var is unset.
    """
    return frozenset(host.strip() for host in settings.storage_trusted_internal_hosts.split(",") if host.strip())


def _build(storage_type: str, settings: SettingsBase, key_prefix: str) -> StorageProvider:
    """Builds a StorageProvider for the given resolved storage type.

    Bucket / region / credentials / endpoint are read from the shared
    ``settings.storage_*`` fields; only the storage type is per-direction.

    Args:
        storage_type: Resolved storage backend (``"local"`` or ``"s3"``)
        settings: Application settings with the shared storage_* fields
        key_prefix: Prefix prepended to all storage keys (cloud) or used as
            the base directory (local)

    Returns:
        A configured StorageProvider instance

    Raises:
        ValueError: If ``storage_type`` is not supported, or if S3 is
            requested without ``COSMOS_EVALUATOR_STORAGE_BUCKET`` /
            ``COSMOS_EVALUATOR_STORAGE_REGION``
    """
    if storage_type == "local":
        return LocalStorageProvider(base_path=key_prefix)

    if storage_type == "s3":
        if not settings.storage_bucket:
            raise ValueError("COSMOS_EVALUATOR_STORAGE_BUCKET must be set for S3 storage")
        if not settings.storage_region:
            raise ValueError("COSMOS_EVALUATOR_STORAGE_REGION must be set for S3 storage")
        config = S3Config(
            bucket_name=settings.storage_bucket,
            region_name=settings.storage_region,
            aws_access_key_id=settings.storage_access_key,
            aws_secret_access_key=settings.storage_secret_key,
            aws_session_token=settings.storage_session_token,
            endpoint_url=settings.storage_endpoint,
            key_prefix=key_prefix,
            trusted_internal_hosts=_trusted_internal_hosts(settings),
        )
        return S3StorageProvider(config=config)

    raise ValueError(f"Unsupported storage type: {storage_type}")


def _build_cluster(settings: SettingsBase, cluster: str, bucket: str, key_prefix: str) -> StorageProvider:
    """Builds an S3 provider for a named cluster (e.g. ``"pbss"``).

    Region / credentials / endpoint prefer the explicit ``settings.storage_*`` values when set, and
    otherwise fall back to the cluster-prefixed environment variables (e.g. ``PBSS_AWS_*``, themselves
    falling back to plain ``AWS_*``) via :func:`utils.s3.load_s3_cluster_credentials`. This lets a
    deployment override the cluster's defaults through the standard storage settings without those
    settings being silently ignored, while still reaching the cluster out of the box when only the
    cluster-prefixed vars are present. v2 signing is pinned, which these clusters require.

    Args:
        settings: Application settings supplying the optional ``storage_*`` overrides.
        cluster: Cluster name (e.g. ``"pbss"``, ``"pdx"``) selecting the credential set.
        bucket: Target bucket on that cluster.
        key_prefix: Prefix prepended to all storage keys.

    Returns:
        A configured S3 StorageProvider for the cluster.
    """
    creds = load_s3_cluster_credentials(cluster)
    config = S3Config(
        bucket_name=bucket,
        region_name=settings.storage_region or creds["region"] or "us-east-1",
        aws_access_key_id=settings.storage_access_key or creds["access_key_id"] or None,
        aws_secret_access_key=settings.storage_secret_key or creds["secret_access_key"] or None,
        endpoint_url=settings.storage_endpoint or creds["endpoint_url"] or None,
        signature_version=_CLUSTER_SIGNATURE_VERSION,
        key_prefix=key_prefix,
        trusted_internal_hosts=_trusted_internal_hosts(settings),
    )
    return S3StorageProvider(config=config)


def build_input_storage_provider(
    settings: SettingsBase, key_prefix: str = "", *, cluster: str | None = None, bucket: str | None = None
) -> StorageProvider:
    """Builds the storage provider used for downloading request inputs.

    Dispatches on ``settings.input_storage_type``, which itself resolves
    via the alias chain ``COSMOS_EVALUATOR_INPUT_STORAGE_TYPE`` ->
    ``COSMOS_EVALUATOR_STORAGE_TYPE`` -> default ``"s3"``.

    When ``cluster`` is given, an S3 provider is built for that named cluster (v2 signing); the
    region / credentials / endpoint prefer the explicit ``settings.storage_*`` values and fall back
    to the cluster-prefixed env vars (see :func:`_build_cluster`). ``bucket`` then selects the target
    bucket on that cluster (falling back to ``settings.storage_bucket``).

    Args:
        settings: Application settings
        key_prefix: Key prefix prepended to all storage keys (cloud) or used
            as the base directory (local). Default empty so the same provider
            instance can be reused across requests with the per-request prefix
            baked into the key passed to ``store_file``.
        cluster: Optional named S3 cluster to read from (e.g. ``"pbss"``).
        bucket: Optional bucket override (required when no ``settings.storage_bucket``).

    Returns:
        A configured StorageProvider instance
    """
    if cluster:
        return _build_cluster(settings, cluster, _require_bucket(settings, bucket), key_prefix)
    return _build(settings.input_storage_type, settings, key_prefix)


def build_output_storage_provider(
    settings: SettingsBase, key_prefix: str = "", *, cluster: str | None = None, bucket: str | None = None
) -> StorageProvider:
    """Builds the storage provider used for uploading checker outputs.

    Dispatches on ``settings.output_storage_type``, which itself resolves
    via the alias chain ``COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE`` ->
    ``COSMOS_EVALUATOR_STORAGE_TYPE`` -> default ``"s3"``.

    When ``cluster`` is given, an S3 provider is built for that named cluster (see
    :func:`build_input_storage_provider`).

    Args:
        settings: Application settings
        key_prefix: Key prefix prepended to all storage keys (cloud) or used
            as the base directory (local). Default empty so the same provider
            instance can be reused across requests with the per-request prefix
            baked into the key passed to ``store_file``.
        cluster: Optional named S3 cluster to write to (e.g. ``"pbss"``).
        bucket: Optional bucket override (required when no ``settings.storage_bucket``).

    Returns:
        A configured StorageProvider instance
    """
    if cluster:
        return _build_cluster(settings, cluster, _require_bucket(settings, bucket), key_prefix)
    return _build(settings.output_storage_type, settings, key_prefix)


def _require_bucket(settings: SettingsBase, bucket: str | None) -> str:
    """Resolve the cluster bucket from the explicit override or settings, or raise."""
    resolved = bucket or settings.storage_bucket
    if not resolved:
        raise ValueError(
            "A bucket is required for cluster storage (pass bucket= or set COSMOS_EVALUATOR_STORAGE_BUCKET)"
        )
    return resolved
