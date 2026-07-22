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

"""Tests for the directional storage provider factories."""

import os
import unittest
from unittest import mock

from services.framework.storage_providers.factory import (
    build_input_storage_provider,
    build_output_storage_provider,
)
from services.framework.storage_providers.local_storage_provider import LocalStorageProvider
from services.framework.storage_providers.s3_storage_provider import S3StorageProvider
from services.settings_base import SettingsBase

_S3_ENV = {
    "COSMOS_EVALUATOR_STORAGE_BUCKET": "my-bucket",
    "COSMOS_EVALUATOR_STORAGE_REGION": "us-east-1",
}

_CLUSTER_ENV = {
    "PBSS_AWS_ACCESS_KEY_ID": "pbsskey",
    "PBSS_AWS_SECRET_ACCESS_KEY": "pbsssecret",
    "PBSS_AWS_ENDPOINT_URL": "https://pbss.example.com",
    "PBSS_AWS_DEFAULT_REGION": "us-west-2",
}


class TestBuildInputStorageProvider(unittest.TestCase):
    """Tests for build_input_storage_provider."""

    def test_creates_s3_provider_by_default(self) -> None:
        with mock.patch.dict(os.environ, _S3_ENV, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings)

        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.bucket_name, "my-bucket")
        self.assertEqual(provider.config.region_name, "us-east-1")
        self.assertEqual(provider.config.key_prefix, "")

    def test_input_storage_type_overrides_base(self) -> None:
        env = {
            **_S3_ENV,
            "COSMOS_EVALUATOR_STORAGE_TYPE": "local",
            "COSMOS_EVALUATOR_INPUT_STORAGE_TYPE": "s3",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings)

        self.assertIsInstance(provider, S3StorageProvider)

    def test_falls_back_to_base_storage_type(self) -> None:
        with mock.patch.dict(os.environ, {"COSMOS_EVALUATOR_STORAGE_TYPE": "local"}, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings, key_prefix="/tmp/inputs")

        self.assertIsInstance(provider, LocalStorageProvider)

    def test_applies_key_prefix(self) -> None:
        with mock.patch.dict(os.environ, _S3_ENV, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings, key_prefix="my/prefix/")

        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.key_prefix, "my/prefix/")

    def test_raises_when_bucket_missing(self) -> None:
        with mock.patch.dict(os.environ, {"COSMOS_EVALUATOR_STORAGE_REGION": "us-east-1"}, clear=True):
            settings = SettingsBase()
        with self.assertRaises(ValueError) as ctx:
            build_input_storage_provider(settings)
        self.assertIn("BUCKET", str(ctx.exception))

    def test_raises_when_region_missing(self) -> None:
        with mock.patch.dict(os.environ, {"COSMOS_EVALUATOR_STORAGE_BUCKET": "my-bucket"}, clear=True):
            settings = SettingsBase()
        with self.assertRaises(ValueError) as ctx:
            build_input_storage_provider(settings)
        self.assertIn("REGION", str(ctx.exception))

    def test_unsupported_storage_type_raises(self) -> None:
        with mock.patch.dict(os.environ, {"COSMOS_EVALUATOR_INPUT_STORAGE_TYPE": "gcs"}, clear=True):
            settings = SettingsBase()
        with self.assertRaises(ValueError) as ctx:
            build_input_storage_provider(settings)
        self.assertIn("gcs", str(ctx.exception))

    def test_passes_aws_credentials(self) -> None:
        env = {
            **_S3_ENV,
            "AWS_ACCESS_KEY_ID": "AKIATEST",
            "AWS_SECRET_ACCESS_KEY": "secret123",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings)

        assert isinstance(provider, S3StorageProvider)
        assert provider.config.aws_access_key_id is not None
        assert provider.config.aws_secret_access_key is not None
        self.assertEqual(provider.config.aws_access_key_id.get_secret_value(), "AKIATEST")
        self.assertEqual(provider.config.aws_secret_access_key.get_secret_value(), "secret123")


class TestBuildOutputStorageProvider(unittest.TestCase):
    """Tests for build_output_storage_provider."""

    def test_creates_s3_provider_by_default(self) -> None:
        with mock.patch.dict(os.environ, _S3_ENV, clear=True):
            settings = SettingsBase()
            provider = build_output_storage_provider(settings)

        self.assertIsInstance(provider, S3StorageProvider)

    def test_output_storage_type_overrides_base(self) -> None:
        env = {
            **_S3_ENV,
            "COSMOS_EVALUATOR_STORAGE_TYPE": "s3",
            "COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE": "local",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_output_storage_provider(settings, key_prefix="/tmp/output")

        self.assertIsInstance(provider, LocalStorageProvider)

    def test_falls_back_to_base_storage_type(self) -> None:
        with mock.patch.dict(os.environ, {"COSMOS_EVALUATOR_STORAGE_TYPE": "local"}, clear=True):
            settings = SettingsBase()
            provider = build_output_storage_provider(settings, key_prefix="/tmp/output")

        self.assertIsInstance(provider, LocalStorageProvider)

    def test_applies_key_prefix(self) -> None:
        with mock.patch.dict(os.environ, _S3_ENV, clear=True):
            settings = SettingsBase()
            provider = build_output_storage_provider(settings, key_prefix="run-42/")

        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.key_prefix, "run-42/")

    def test_raises_when_bucket_missing(self) -> None:
        with mock.patch.dict(os.environ, {"COSMOS_EVALUATOR_STORAGE_REGION": "us-east-1"}, clear=True):
            settings = SettingsBase()
        with self.assertRaises(ValueError) as ctx:
            build_output_storage_provider(settings)
        self.assertIn("BUCKET", str(ctx.exception))


class TestClusterMode(unittest.TestCase):
    """Tests for the cluster-aware S3 provider path (e.g. PBSS)."""

    def test_cluster_resolves_endpoint_creds_and_v2_signing(self) -> None:
        env = {**_CLUSTER_ENV, "COSMOS_EVALUATOR_STORAGE_BUCKET": "cosmos-mads-dataset"}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings, cluster="pbss")

        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.bucket_name, "cosmos-mads-dataset")
        self.assertEqual(provider.config.endpoint_url, "https://pbss.example.com")
        self.assertEqual(provider.config.region_name, "us-west-2")
        self.assertEqual(provider.config.signature_version, "s3")
        assert provider.config.aws_access_key_id is not None
        self.assertEqual(provider.config.aws_access_key_id.get_secret_value(), "pbsskey")

    def test_bucket_override_takes_precedence(self) -> None:
        env = {**_CLUSTER_ENV, "COSMOS_EVALUATOR_STORAGE_BUCKET": "settings-bucket"}
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_output_storage_provider(settings, cluster="pbss", bucket="explicit-bucket")
        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.bucket_name, "explicit-bucket")

    def test_cluster_without_bucket_raises(self) -> None:
        with mock.patch.dict(os.environ, _CLUSTER_ENV, clear=True):
            settings = SettingsBase()
        with self.assertRaises(ValueError) as ctx:
            build_input_storage_provider(settings, cluster="pbss")
        self.assertIn("bucket", str(ctx.exception).lower())

    def test_storage_settings_override_cluster_creds(self) -> None:
        """Explicit storage_* settings take precedence over the cluster-prefixed env vars."""
        env = {
            **_CLUSTER_ENV,
            "COSMOS_EVALUATOR_STORAGE_BUCKET": "cosmos-mads-dataset",
            "COSMOS_EVALUATOR_STORAGE_ACCESS_KEY": "override-key",
            "COSMOS_EVALUATOR_STORAGE_SECRET_KEY": "override-secret",
            "COSMOS_EVALUATOR_STORAGE_REGION": "eu-central-1",
            "COSMOS_EVALUATOR_STORAGE_ENDPOINT": "https://override.example.com",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings, cluster="pbss")

        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.region_name, "eu-central-1")
        self.assertEqual(provider.config.endpoint_url, "https://override.example.com")
        assert provider.config.aws_access_key_id is not None
        self.assertEqual(provider.config.aws_access_key_id.get_secret_value(), "override-key")
        assert provider.config.aws_secret_access_key is not None
        self.assertEqual(provider.config.aws_secret_access_key.get_secret_value(), "override-secret")

    def test_cluster_creds_fill_unset_storage_settings(self) -> None:
        """A partial storage_* override leaves the rest sourced from the cluster-prefixed env vars."""
        env = {
            **_CLUSTER_ENV,
            "COSMOS_EVALUATOR_STORAGE_BUCKET": "cosmos-mads-dataset",
            "COSMOS_EVALUATOR_STORAGE_REGION": "eu-central-1",  # only the region is overridden
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            provider = build_input_storage_provider(settings, cluster="pbss")

        assert isinstance(provider, S3StorageProvider)
        self.assertEqual(provider.config.region_name, "eu-central-1")  # from settings
        self.assertEqual(provider.config.endpoint_url, "https://pbss.example.com")  # from cluster
        assert provider.config.aws_access_key_id is not None
        self.assertEqual(provider.config.aws_access_key_id.get_secret_value(), "pbsskey")  # from cluster


class TestMixedMode(unittest.TestCase):
    """Tests for the s3-input / local-output workflow on a single settings instance."""

    def test_input_s3_output_local(self) -> None:
        env = {
            **_S3_ENV,
            "COSMOS_EVALUATOR_STORAGE_TYPE": "s3",
            "COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE": "local",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            input_provider = build_input_storage_provider(settings)
            output_provider = build_output_storage_provider(settings, key_prefix="/tmp/output")

        self.assertIsInstance(input_provider, S3StorageProvider)
        self.assertIsInstance(output_provider, LocalStorageProvider)

    def test_input_local_output_s3(self) -> None:
        env = {
            **_S3_ENV,
            "COSMOS_EVALUATOR_STORAGE_TYPE": "local",
            "COSMOS_EVALUATOR_OUTPUT_STORAGE_TYPE": "s3",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            settings = SettingsBase()
            input_provider = build_input_storage_provider(settings, key_prefix="/tmp/inputs")
            output_provider = build_output_storage_provider(settings)

        self.assertIsInstance(input_provider, LocalStorageProvider)
        self.assertIsInstance(output_provider, S3StorageProvider)


if __name__ == "__main__":
    unittest.main()
