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

"""Unit tests for Objects REST API."""

import asyncio
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from services.framework import streaming as framework_streaming
from services.framework.auth import install_api_key_auth
from services.framework.protocols.storage_provider import StorageUrls
from services.framework.storage_providers.config import S3Config
from services.framework.storage_providers.local_storage_provider import LocalStorageProvider
from services.framework.storage_providers.s3_storage_provider import S3StorageProvider
from services.objects.single_view import rest_api_common as rest_api
from services.objects.single_view.models import (
    ObjectsCloudRequest,
    ObjectsRequest,
    ObjectsResult,
)
from services.utils import get_contents_from_runfile

# Mock get_git_sha for all tests since @cosmos_eval//utils:git_sha is not in the test's runfiles
_git_sha_patcher = patch("services.utils.get_git_sha", return_value="test_sha")
_git_sha_patcher.start()


class TestObjectsAPI(unittest.TestCase):
    """Test cases for Objects REST API."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)
        self.temp_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.temp_dir) / "input"
        self.input_dir.mkdir()

        self.video_file = Path(self.temp_dir) / "test_video.mp4"
        self.video_file.write_text("mock video content")

        self.world_video_file = Path(self.temp_dir) / "test_world_video.mp4"
        self.world_video_file.write_text("mock world video content")

        self.valid_request = {
            "input_data_path": str(self.input_dir),
            "clip_id": "test_clip_12345",
            "camera_name": "front_camera",
            "video_path": str(self.video_file),
            "world_video_path": str(self.world_video_file),
            "config": {
                "av.objects_single_view": {
                    "overlap_check": {"vehicle": {"method": "ratio"}},
                    "importance_filter": {
                        "distance_threshold_m": 50.0,
                        "oncoming_objects": False,
                        "relevant_lanes": ["ego", "left", "right"],
                    },
                }
            },
            "verbose": "INFO",
            "trial_frames": 10,
        }

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir)
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    def test_health_endpoint(self) -> None:
        """Test health check endpoint."""
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["success"])
        self.assertEqual(data["data"]["status"], "healthy")
        self.assertEqual(data["data"]["service"], "Objects Single-View Service API")

        # Read expected version from the same source as the API
        expected_version = get_contents_from_runfile("services/objects/single_view/version.txt")
        self.assertEqual(data["data"]["version"], expected_version)
        self.assertIn("timestamp", data)

    @patch("services.objects.single_view.rest_api_common.service")
    def test_config_endpoint(self, mock_service: MagicMock) -> None:
        """Test config endpoint."""
        # Mock the service get_default_config method
        mock_service.get_default_config = AsyncMock(
            return_value={
                "av.objects_single_view": {
                    "enabled": True,
                    "overlap_check": ["pedestrian", "vehicle"],
                    "importance_filter": {
                        "distance_threshold_m": 100,
                        "skip_oncoming_objects": True,
                        "relevant_lanes": ["ego", "left", "right"],
                    },
                }
            }
        )

        response = self.client.get("/config")

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["success"])
        self.assertIn("default_config", data["data"])
        self.assertIn("description", data["data"])

        # Verify config structure
        default_config = data["data"]["default_config"]
        self.assertIn("av.objects_single_view", default_config)
        self.assertIn("overlap_check", default_config["av.objects_single_view"])
        self.assertIn("importance_filter", default_config["av.objects_single_view"])

    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_process_endpoint_success(self, mock_service: MagicMock, mock_process_s3: MagicMock) -> None:
        """Test successful synchronous processing endpoint for S3 requests."""
        # Create S3 request
        s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {"vehicle": {"method": "ratio"}}}},
            "trial_frames": 10,
        }

        # Mock S3 processing
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip_12345",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config=s3_request["config"],
            model_device="cpu",
            trial_frames=10,
        )
        mock_temp_dir = Path("/tmp/temp_s3")
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        # Mock service methods
        mock_service.validate_input = AsyncMock(return_value=True)
        mock_service.process = AsyncMock(return_value=self._create_mock_result())
        mock_service.cleanup = AsyncMock()

        mock_provider = MagicMock()
        _mock_output_provider(
            mock_provider,
            StorageUrls(raw="s3://bucket/results.json", presigned="https://presigned.url/results.json"),
        )

        with patch.object(rest_api, "output_storage_provider", mock_provider):
            response = self.client.post("/process", json=s3_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["success"])
        self.assertIn("data", data)
        self.assertIn("metadata", data)
        self.assertIn("timestamp", data)

        # Verify S3 processing was called
        mock_process_s3.assert_called_once()

        # Verify data structure - now returns dict directly
        result_data = data["data"]
        self.assertEqual(result_data["clip_id"], "test_clip_12345")
        self.assertEqual(result_data["processed_frames"], 10)
        self.assertAlmostEqual(result_data["mean_score"], 0.75)

        # Verify S3 URLs are included
        self.assertIn("visualizations_urls", result_data)
        self.assertIn("visualizations_presigned_urls", result_data)
        self.assertIn("results_json_urls", result_data)
        self.assertIn("results_json_presigned_urls", result_data)

        # Verify metadata
        metadata = data["metadata"]
        self.assertIn("processing_rate", metadata)
        self.assertIn("duration_ms", metadata)
        self.assertIsInstance(metadata["duration_ms"], (int, float))
        self.assertGreaterEqual(metadata["duration_ms"], 0)

    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_process_endpoint_validation_error(self, mock_service: MagicMock, mock_process_s3: MagicMock) -> None:
        """Test process endpoint with validation error."""
        # Create S3 request
        s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {}},
        }

        # Mock S3 processing
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
        )
        mock_temp_dir = Path("/tmp/temp_s3")
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        mock_service.validate_input = AsyncMock(side_effect=ValueError("Input data path does not exist"))
        mock_service.cleanup = AsyncMock()

        response = self.client.post("/process", json=s3_request)

        self.assertEqual(response.status_code, 422)
        data = response.json()

        self.assertFalse(data["success"])
        self.assertIn("error", data)
        self.assertEqual(data["error"]["type"], "ValueError")
        self.assertIn("Input data path does not exist", data["error"]["message"])

        # Verify duration_ms is in error metadata
        self.assertIn("metadata", data)
        self.assertIn("duration_ms", data["metadata"])
        self.assertIsInstance(data["metadata"]["duration_ms"], (int, float))
        self.assertGreaterEqual(data["metadata"]["duration_ms"], 0)

    def test_process_endpoint_invalid_json(self) -> None:
        """Test process endpoint with invalid JSON for S3 requests."""
        invalid_s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            # Missing required augmented_video_url and other fields
        }

        response = self.client.post("/process", json=invalid_s3_request)

        self.assertEqual(response.status_code, 422)
        data = response.json()

        self.assertIn("detail", data)
        self.assertIsInstance(data["detail"], list)
        self.assertGreater(len(data["detail"]), 0)

    def test_process_endpoint_empty_body(self) -> None:
        """Test process endpoint with empty request body."""
        response = self.client.post("/process", json={})

        self.assertEqual(response.status_code, 422)
        data = response.json()

        self.assertIn("detail", data)
        self.assertIsInstance(data["detail"], list)
        self.assertGreater(len(data["detail"]), 0)

    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_process_endpoint_internal_error(self, mock_service: MagicMock, mock_process_s3: MagicMock) -> None:
        """Test process endpoint with internal server error."""
        # Create S3 request
        s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {}},
        }

        # Mock S3 processing
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
        )
        mock_temp_dir = Path("/tmp/temp_s3")
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        mock_service.validate_input = AsyncMock(return_value=True)
        mock_service.process = AsyncMock(side_effect=RuntimeError("Internal processing error"))
        mock_service.cleanup = AsyncMock()

        response = self.client.post("/process", json=s3_request)

        self.assertEqual(response.status_code, 500)
        data = response.json()

        self.assertFalse(data["success"])
        self.assertIn("error", data)
        self.assertEqual(data["error"]["type"], "RuntimeError")

        # Verify duration_ms is in error metadata
        self.assertIn("metadata", data)
        self.assertIn("duration_ms", data["metadata"])
        self.assertIsInstance(data["metadata"]["duration_ms"], (int, float))
        self.assertGreaterEqual(data["metadata"]["duration_ms"], 0)

    def test_nonexistent_endpoint(self) -> None:
        """Test request to non-existent endpoint."""
        response = self.client.get("/nonexistent")
        self.assertEqual(response.status_code, 404)

    def test_wrong_method_on_endpoint(self) -> None:
        """Test wrong HTTP method on endpoint."""
        response = self.client.get("/process")  # Should be POST
        self.assertEqual(response.status_code, 405)

    def _create_mock_result(self) -> ObjectsResult:
        """Create a mock ObjectsResult for testing."""
        return ObjectsResult(
            processed_frames=10,
            total_video_frames=10,
            mean_score=0.75,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3, 5],
            processed_frame_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            config_summary={
                "overlap_check": {"vehicle": {"method": "ratio"}},
                "importance_filter": {"distance_threshold_m": 50.0},
            },
            clip_id="test_clip_12345",
            output_dir="/tmp/test_output",
        )


class TestObjectsCloudRequest(unittest.TestCase):
    """Test cases for ObjectsCloudRequest model validation."""

    def test_s3_request_validation_success(self) -> None:
        """Test successful creation of S3 request with all valid fields."""
        valid_s3_request = ObjectsCloudRequest(
            rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4?presigned",
            world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            camera_name="front_camera",
            config={
                "av.objects_single_view": {
                    "overlap_check": {"vehicle": {"method": "ratio"}},
                    "importance_filter": {"distance_threshold_m": 50.0},
                }
            },
        )

        # Verify required fields
        self.assertEqual(valid_s3_request.rds_hq_url, "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned")
        self.assertEqual(valid_s3_request.augmented_video_url, "https://s3.amazonaws.com/bucket/video.mp4?presigned")
        self.assertEqual(valid_s3_request.camera_name, "front_camera")
        self.assertIsInstance(valid_s3_request.config, dict)

        # Verify default values
        self.assertEqual(valid_s3_request.verbose, "INFO")
        self.assertIsNone(valid_s3_request.trial_frames)
        self.assertIsNone(valid_s3_request.output_storage_prefix)

    def test_s3_request_missing_required_fields(self) -> None:
        """Test S3 request validation fails with missing required fields."""
        # Test missing rds_hq_url
        with self.assertRaises(Exception) as context:
            ObjectsCloudRequest(  # type: ignore[call-arg]
                augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4",
                world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4",
                camera_name="front_camera",
                config={"av.objects_single_view": {}},
            )
        self.assertIn("rds_hq_url", str(context.exception))

        # Test missing augmented_video_url
        with self.assertRaises(Exception) as context:
            ObjectsCloudRequest(  # type: ignore[call-arg]
                rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip",
                world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4",
                camera_name="front_camera",
                config={"av.objects_single_view": {}},
            )
        self.assertIn("augmented_video_url", str(context.exception))

        # Test missing world_model_video_url
        with self.assertRaises(Exception) as context:
            ObjectsCloudRequest(  # type: ignore[call-arg]
                rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip",
                augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4",
                camera_name="front_camera",
                config={"av.objects_single_view": {}},
            )
        self.assertIn("world_model_video_url", str(context.exception))

        # Test missing camera_name
        with self.assertRaises(Exception) as context:
            ObjectsCloudRequest(  # type: ignore[call-arg]
                rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip",
                augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4",
                world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4",
                config={"av.objects_single_view": {}},
            )
        self.assertIn("camera_name", str(context.exception))

    def test_s3_request_custom_values(self) -> None:
        """Test S3 request with custom field values."""
        custom_s3_request = ObjectsCloudRequest(
            rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip",
            augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4",
            world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4",
            camera_name="rear_camera",
            config={"av.objects_single_view": {"custom": "config"}},
            verbose="DEBUG",
            trial_frames=100,
        )

        # Verify custom values
        self.assertEqual(custom_s3_request.verbose, "DEBUG")
        self.assertEqual(custom_s3_request.trial_frames, 100)

    def test_s3_request_invalid_config_type(self) -> None:
        """Test S3 request validation fails with invalid config type."""
        with self.assertRaises(Exception) as context:
            ObjectsCloudRequest(
                rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip",
                augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4",
                world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4",
                camera_name="front_camera",
                config="not_a_dict",  # String instead of dict
            )
        self.assertIn("Input should be a valid dictionary", str(context.exception))

    def test_s3_request_negative_trial_frames(self) -> None:
        """Test S3 request validation with negative trial_frames."""
        # Pydantic should allow this at model level, validation happens in service
        s3_request = ObjectsCloudRequest(
            rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip",
            augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4",
            world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4",
            camera_name="front_camera",
            config={"av.objects_single_view": {}},
            trial_frames=-5,
        )

        # Should be created successfully (validation happens at service level)
        self.assertEqual(s3_request.trial_frames, -5)


class TestRequestProcessing(unittest.IsolatedAsyncioTestCase):
    """Test cases for _process_request function."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        self.temp_dir = tempfile.mkdtemp()
        self.mock_s3_request = ObjectsCloudRequest(
            rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4?presigned",
            world_model_video_url="https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            camera_name="front_camera",
            config={
                "av.objects_single_view": {
                    "overlap_check": {"vehicle": {"method": "ratio"}},
                    "importance_filter": {"distance_threshold_m": 50.0},
                }
            },
            verbose="INFO",
            trial_frames=10,
        )

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    @patch("services.objects.single_view.rest_api_common.input_storage_provider")
    @patch("services.objects.single_view.rest_api_common.utils.extract_clip_id")
    @patch("zipfile.ZipFile")
    @patch("services.objects.single_view.rest_api_common.Path")
    @patch("os.getpid")
    @patch("asyncio.get_event_loop")
    async def test_process_request_success(
        self,
        mock_get_loop: MagicMock,
        mock_getpid: MagicMock,
        mock_path_class: MagicMock,
        mock_zipfile: MagicMock,
        mock_extract_clip_id: MagicMock,
        mock_storage: MagicMock,
    ) -> None:
        """Test successful S3 request processing."""
        # Setup mocks
        mock_getpid.return_value = 12345
        mock_get_loop.return_value.time.return_value = 1234567890.123

        mock_temp_dir = MagicMock()
        mock_temp_dir.__truediv__ = MagicMock(side_effect=lambda x: MagicMock())
        mock_path_class.return_value = mock_temp_dir

        mock_storage.download_from_url = AsyncMock(return_value=None)
        mock_extract_clip_id.return_value = "test_clip_12345"

        # Mock zipfile extraction
        mock_zip_ref = MagicMock()
        mock_zipfile.return_value.__enter__.return_value = mock_zip_ref

        # Call the function
        internal_request, _ = await rest_api._process_request(self.mock_s3_request)

        # Verify downloads were called
        self.assertEqual(mock_storage.download_from_url.call_count, 3)

        # Verify zip extraction
        mock_zipfile.assert_called_once()
        mock_zip_ref.extractall.assert_called_once()

        # Verify clip ID extraction
        mock_extract_clip_id.assert_called_once()

        # Verify internal request creation
        self.assertIsNotNone(internal_request)
        self.assertEqual(internal_request.camera_name, "front_camera")
        # Device is sourced from Settings (authoritative for the REST path), not the cloud request.
        self.assertEqual(internal_request.model_device, rest_api.settings.model_device)
        self.assertEqual(internal_request.verbose, "INFO")
        self.assertEqual(internal_request.trial_frames, 10)

    @patch("services.objects.single_view.rest_api_common.input_storage_provider")
    @patch("shutil.rmtree")
    @patch("services.objects.single_view.rest_api_common.Path")
    @patch("tempfile.mkdtemp")
    async def test_process_request_download_failure(
        self,
        mock_mkdtemp: MagicMock,
        mock_path_class: MagicMock,
        mock_rmtree: MagicMock,
        mock_storage: MagicMock,
    ) -> None:
        """Test S3 request processing with download failure."""
        mock_mkdtemp.return_value = "/tmp/objects_test"

        # Create mock temp dir returned by Path()
        mock_temp_dir = MagicMock()
        mock_temp_dir.exists.return_value = True
        mock_temp_dir.__truediv__ = MagicMock(return_value=MagicMock())
        mock_path_class.return_value = mock_temp_dir

        # Mock download failure
        mock_storage.download_from_url = AsyncMock(side_effect=Exception("Download failed"))

        # Call should raise exception and clean up
        with self.assertRaises(Exception) as context:
            await rest_api._process_request(self.mock_s3_request)

        self.assertIn("Download failed", str(context.exception))

        # Verify cleanup was attempted
        mock_rmtree.assert_called_once_with(mock_temp_dir, ignore_errors=True)

    @patch("services.objects.single_view.rest_api_common.input_storage_provider")
    @patch("services.objects.single_view.rest_api_common.utils.extract_clip_id")
    @patch("zipfile.ZipFile")
    @patch("shutil.rmtree")
    @patch("services.objects.single_view.rest_api_common.Path")
    @patch("tempfile.mkdtemp")
    async def test_process_request_extraction_failure(
        self,
        mock_mkdtemp: MagicMock,
        mock_path_class: MagicMock,
        mock_rmtree: MagicMock,
        mock_zipfile: MagicMock,
        mock_extract_clip_id: MagicMock,
        mock_storage: MagicMock,
    ) -> None:
        """Test S3 request processing with clip ID extraction failure."""
        mock_mkdtemp.return_value = "/tmp/objects_test"

        # Create mock temp dir returned by Path()
        mock_temp_dir = MagicMock()
        mock_temp_dir.exists.return_value = True
        mock_temp_dir.__truediv__ = MagicMock(return_value=MagicMock())
        mock_path_class.return_value = mock_temp_dir

        mock_storage.download_from_url = AsyncMock(return_value=None)
        mock_extract_clip_id.side_effect = ValueError("No .tar files found")

        # Mock zipfile extraction
        mock_zip_ref = MagicMock()
        mock_zipfile.return_value.__enter__.return_value = mock_zip_ref

        # Call should raise exception and clean up
        with self.assertRaises(ValueError) as context:
            await rest_api._process_request(self.mock_s3_request)

        self.assertIn("No .tar files found", str(context.exception))

        # Verify cleanup was attempted
        mock_rmtree.assert_called_once_with(mock_temp_dir, ignore_errors=True)

    @patch("services.objects.single_view.rest_api_common.input_storage_provider")
    @patch("zipfile.ZipFile")
    @patch("shutil.rmtree")
    @patch("services.objects.single_view.rest_api_common.Path")
    @patch("tempfile.mkdtemp")
    async def test_process_request_zipfile_failure(
        self,
        mock_mkdtemp: MagicMock,
        mock_path_class: MagicMock,
        mock_rmtree: MagicMock,
        mock_zipfile: MagicMock,
        mock_storage: MagicMock,
    ) -> None:
        """Test S3 request processing with zip file extraction failure."""
        mock_mkdtemp.return_value = "/tmp/objects_test"

        # Create mock temp dir returned by Path()
        mock_temp_dir = MagicMock()
        mock_temp_dir.exists.return_value = True
        mock_temp_dir.__truediv__ = MagicMock(return_value=MagicMock())
        mock_path_class.return_value = mock_temp_dir

        mock_storage.download_from_url = AsyncMock(return_value=None)
        mock_zipfile.side_effect = Exception("Corrupted zip file")

        # Call should raise exception and clean up
        with self.assertRaises(Exception) as context:
            await rest_api._process_request(self.mock_s3_request)

        self.assertIn("Corrupted zip file", str(context.exception))

        # Verify cleanup was attempted
        mock_rmtree.assert_called_once_with(mock_temp_dir, ignore_errors=True)


class TestCloudAPIIntegration(unittest.TestCase):
    """Test cases for Cloud API integration in REST endpoints."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)
        self.temp_dir = tempfile.mkdtemp()

        self.valid_s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {
                "av.objects_single_view": {
                    "overlap_check": {"vehicle": {"method": "ratio"}},
                    "importance_filter": {"distance_threshold_m": 50.0},
                }
            },
            "verbose": "INFO",
            "trial_frames": 10,
        }

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_process_endpoint_with_s3_request(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test /process endpoint with S3 request."""
        _mock_output_provider(mock_build_provider, StorageUrls())

        # Mock S3 processing - create a realistic internal request
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip_12345",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=10,
        )
        mock_temp_dir = Path(self.temp_dir) / "temp_s3"
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        # Mock service
        mock_service.validate_input = AsyncMock(return_value=True)
        mock_service.process = AsyncMock(return_value=self._create_mock_result())
        mock_service.cleanup = AsyncMock()

        response = self.client.post("/process", json=self.valid_s3_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Verify S3 processing was called
        mock_process_s3.assert_called_once()

        # Verify service was called with internal request
        mock_service.validate_input.assert_called_once_with(mock_internal_request)
        mock_service.process.assert_called_once_with(mock_internal_request)

    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_s3_request_processing_failure(self, mock_service: MagicMock, mock_process_s3: MagicMock) -> None:
        """Test handling of S3 processing failures."""
        # Mock S3 processing failure
        mock_process_s3.side_effect = Exception("S3 download failed")

        response = self.client.post("/process", json=self.valid_s3_request)

        self.assertEqual(response.status_code, 500)
        data = response.json()
        self.assertFalse(data["success"])
        self.assertIn("error", data)

    def test_s3_request_detection_logic(self) -> None:
        """Test that S3 and local requests are routed to the correct endpoints."""
        # Test with S3 request on /process - should call _process_request
        with (
            patch("services.objects.single_view.rest_api_common._process_request") as mock_process_s3,
            patch("services.objects.single_view.rest_api_common.service") as mock_service,
        ):
            mock_internal_request = ObjectsRequest(
                input_data_path="/tmp/test_input",
                clip_id="test_clip_12345",
                camera_name="front_camera",
                video_path="/tmp/test_video.mp4",
                world_video_path="/tmp/test_world_video.mp4",
                config={"av.objects_single_view": {}},
                model_device="cpu",
                trial_frames=10,
            )
            mock_temp_dir = Path(self.temp_dir) / "temp_s3"
            mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)
            mock_service.validate_input = AsyncMock(return_value=True)
            mock_service.process = AsyncMock(return_value=self._create_mock_result())
            mock_service.cleanup = AsyncMock()

            self.client.post("/process", json=self.valid_s3_request)

            # Should call S3 processing
            mock_process_s3.assert_called_once()

    def _create_mock_result(self) -> MagicMock:
        """Create a mock ObjectsResult for testing."""
        return MagicMock(
            processed_frames=10,
            total_video_frames=10,
            mean_score=0.75,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            config_summary={"test": "config"},
            clip_id="test_clip_12345",
            output_dir="/tmp/test_output",
            model_dump=lambda **kwargs: {
                "processed_frames": 10,
                "total_video_frames": 10,
                "mean_score": 0.75,
                "std_score": 0.12,
                "min_score": 0.45,
                "max_score": 0.95,
                "unique_track_ids": [1, 2, 3],
                "processed_frame_ids": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
                "config_summary": {"test": "config"},
                "clip_id": "test_clip_12345",
                "output_dir": "/tmp/test_output",
            },
        )


class TestUploadLogic(unittest.TestCase):
    """Test cases for upload logic in the /process endpoint."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)
        self.temp_dir = tempfile.mkdtemp()

        # Create a mock segmentation video file
        self.output_dir = Path(self.temp_dir) / "output"
        self.output_dir.mkdir()
        self.segmentation_video = self.output_dir / "test_clip_12345.dynamic.objects.mp4"
        self.segmentation_video.write_text("mock video content")

        self.valid_s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {"vehicle": {"method": "ratio"}}}},
            "trial_frames": 10,
        }

    def tearDown(self) -> None:
        """Clean up test fixtures."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_s3_upload_success(
        self,
        mock_service: MagicMock,
        mock_process_s3: MagicMock,
        mock_build_provider: MagicMock,
    ) -> None:
        """Test successful S3 upload after processing."""
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip_12345",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=10,
        )
        mock_temp_dir = Path(self.temp_dir) / "temp_s3"
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        mock_service.validate_input = AsyncMock(return_value=True)
        mock_result = self._create_mock_result_with_output_dir(str(self.output_dir))
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        _mock_output_provider(
            mock_build_provider,
            StorageUrls(raw="s3://bucket/objects/results.json", presigned="https://presigned.url/results.json"),
        )

        response = self.client.post("/process", json=self.valid_s3_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        response_data = data["data"]
        self.assertIn("visualizations_urls", response_data)
        self.assertIn("visualizations_presigned_urls", response_data)
        self.assertIsInstance(response_data["visualizations_urls"], dict)
        self.assertIsInstance(response_data["visualizations_presigned_urls"], dict)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_s3_upload_failure_continues_processing(
        self,
        mock_service: MagicMock,
        mock_process_s3: MagicMock,
        mock_build_provider: MagicMock,
    ) -> None:
        """Test that S3 upload failure doesn't break the response."""
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip_12345",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=10,
        )
        mock_temp_dir = Path(self.temp_dir) / "temp_s3"
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        mock_service.validate_input = AsyncMock(return_value=True)
        mock_result = self._create_mock_result_with_output_dir(str(self.output_dir))
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        _mock_output_provider(mock_build_provider, StorageUrls())

        response = self.client.post("/process", json=self.valid_s3_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        response_data = data["data"]
        self.assertEqual(response_data.get("visualizations_urls"), {})
        self.assertEqual(response_data.get("visualizations_presigned_urls"), {})
        self.assertEqual(response_data["clip_id"], "test_clip_12345")
        self.assertEqual(response_data["processed_frames"], 10)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_s3_upload_returns_urls(
        self,
        mock_service: MagicMock,
        mock_process_s3: MagicMock,
        mock_build_provider: MagicMock,
    ) -> None:
        """Test that S3 upload returns URLs correctly."""
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip_12345",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=10,
        )
        mock_temp_dir = Path(self.temp_dir) / "temp_s3"
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        mock_service.validate_input = AsyncMock(return_value=True)
        mock_result = self._create_mock_result_with_output_dir(str(self.output_dir))
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        _mock_output_provider(
            mock_build_provider,
            StorageUrls(raw="s3://bucket/objects/results.json", presigned="https://presigned.url/results.json"),
        )

        response = self.client.post("/process", json=self.valid_s3_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_no_s3_upload_when_video_missing(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test that S3 upload is skipped when segmentation video doesn't exist."""
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip_12345",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=10,
        )
        mock_temp_dir = Path(self.temp_dir) / "temp_s3"
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        empty_output_dir = Path(self.temp_dir) / "empty_output"
        empty_output_dir.mkdir()
        mock_service.validate_input = AsyncMock(return_value=True)
        mock_result = self._create_mock_result_with_output_dir(str(empty_output_dir))
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        _mock_output_provider(mock_build_provider)

        response = self.client.post("/process", json=self.valid_s3_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        response_data = data["data"]
        self.assertEqual(response_data.get("visualizations_urls"), {})
        self.assertEqual(response_data.get("visualizations_presigned_urls"), {})

    def _create_mock_result_with_output_dir(self, output_dir: str) -> ObjectsResult:
        """Create a mock ObjectsResult with specific output directory."""
        return ObjectsResult(
            processed_frames=10,
            total_video_frames=10,
            mean_score=0.75,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            config_summary={"test": "config"},
            clip_id="test_clip_12345",
            output_dir=output_dir,
        )


class TestProcessingRateCalculation(unittest.TestCase):
    """Test cases for processing rate calculation logic."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)

    def tearDown(self) -> None:
        """Reset capacity state."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_processing_rate_calculation_full_processing(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test processing rate calculation for full processing."""
        _mock_output_provider(mock_build_provider, StorageUrls())

        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {"overlap_check": {}}},
            model_device="cpu",
        )
        mock_process_s3.return_value = (mock_internal_request, Path("/tmp/temp_s3"))

        mock_service.validate_input = AsyncMock(return_value=True)

        # Mock result with all frames processed
        mock_result = ObjectsResult(
            processed_frames=100,
            total_video_frames=100,
            mean_score=0.75,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=list(range(100)),
            config_summary={"test": "config"},
            clip_id="test_clip",
            output_dir="/tmp/test_output",
        )
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        valid_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {}}},
        }

        response = self.client.post("/process", json=valid_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Verify processing rate is in metadata only
        response_data = data["data"]
        self.assertNotIn("processing_rate", response_data)  # Not in data anymore

        # Verify metadata contains processing rate
        metadata = data["metadata"]
        self.assertEqual(metadata["processing_rate"], "100.0%")

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_processing_rate_calculation_partial_processing(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test processing rate calculation for partial processing."""
        _mock_output_provider(mock_build_provider, StorageUrls())

        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {"overlap_check": {}}},
            model_device="cpu",
        )
        mock_process_s3.return_value = (mock_internal_request, Path("/tmp/temp_s3"))

        mock_service.validate_input = AsyncMock(return_value=True)

        # Mock result with partial processing (50 out of 200 frames)
        mock_result = ObjectsResult(
            processed_frames=50,
            total_video_frames=200,
            mean_score=0.65,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=list(range(50)),
            config_summary={"test": "config"},
            clip_id="test_clip",
            output_dir="/tmp/test_output",
        )
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        valid_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {}}},
        }

        response = self.client.post("/process", json=valid_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Verify processing rate is in metadata only
        response_data = data["data"]
        self.assertNotIn("processing_rate", response_data)  # Not in data anymore

        # Verify metadata contains processing rate
        metadata = data["metadata"]
        self.assertEqual(metadata["processing_rate"], "25.0%")

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_processing_rate_calculation_zero_total_frames(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test processing rate calculation when total frames is zero."""
        _mock_output_provider(mock_build_provider, StorageUrls())

        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {"overlap_check": {}}},
            model_device="cpu",
        )
        mock_process_s3.return_value = (mock_internal_request, Path("/tmp/temp_s3"))

        mock_service.validate_input = AsyncMock(return_value=True)

        # Mock result with zero total frames
        mock_result = ObjectsResult(
            processed_frames=0,
            total_video_frames=0,
            mean_score=0.0,
            std_score=0.0,
            min_score=0.0,
            max_score=0.0,
            unique_track_ids=[],
            processed_frame_ids=[],
            config_summary={"test": "config"},
            clip_id="test_clip",
            output_dir="/tmp/test_output",
        )
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        valid_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {}}},
        }

        response = self.client.post("/process", json=valid_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Verify processing rate is in metadata only
        response_data = data["data"]
        self.assertNotIn("processing_rate", response_data)  # Not in data anymore

        # Verify metadata contains processing rate
        metadata = data["metadata"]
        self.assertEqual(metadata["processing_rate"], "null")

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_processing_rate_calculation_precision(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test processing rate calculation precision (1 decimal place)."""
        _mock_output_provider(mock_build_provider, StorageUrls())

        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {"overlap_check": {}}},
            model_device="cpu",
        )
        mock_process_s3.return_value = (mock_internal_request, Path("/tmp/temp_s3"))

        mock_service.validate_input = AsyncMock(return_value=True)

        # Mock result with processing rate that needs rounding (33.333...%)
        mock_result = ObjectsResult(
            processed_frames=33,
            total_video_frames=99,
            mean_score=0.55,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=list(range(33)),
            config_summary={"test": "config"},
            clip_id="test_clip",
            output_dir="/tmp/test_output",
        )
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        valid_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {}}},
        }

        response = self.client.post("/process", json=valid_request)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Verify processing rate is in metadata only
        response_data = data["data"]
        self.assertNotIn("processing_rate", response_data)  # Not in data anymore

        # Verify metadata contains processing rate rounded to 1 decimal place
        metadata = data["metadata"]
        self.assertEqual(metadata["processing_rate"], "33.3%")


class TestEndpointSpecificBehavior(unittest.TestCase):
    """Test cases for endpoint-specific behavior for S3 vs local processing."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)

    def tearDown(self) -> None:
        """Reset capacity state."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_process_endpoint_handles_s3_requests(self, mock_service: MagicMock, mock_process_s3: MagicMock) -> None:
        """Test that /process endpoint handles S3 requests properly."""
        # S3 request with both required fields
        s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {}}},
        }

        # Mock S3 processing
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
        )
        mock_temp_dir = Path("/tmp/temp_s3")
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        # Mock service
        mock_service.validate_input = AsyncMock(return_value=True)
        mock_result = ObjectsResult(
            processed_frames=10,
            total_video_frames=10,
            mean_score=0.75,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=list(range(10)),
            config_summary={"test": "config"},
            clip_id="test_clip",
            output_dir="/tmp/test_output",
        )
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        mock_provider = MagicMock()
        _mock_output_provider(
            mock_provider,
            StorageUrls(raw="s3://bucket/results.json", presigned="https://presigned.url/results.json"),
        )

        with patch.object(rest_api, "output_storage_provider", mock_provider):
            response = self.client.post("/process", json=s3_request)

        self.assertEqual(response.status_code, 200)
        mock_process_s3.assert_called_once()

    def test_s3_endpoint_json_parsing_error(self) -> None:
        """Test S3 endpoint with invalid JSON."""
        # Send invalid JSON
        response = self.client.post("/process", content="invalid json", headers={"content-type": "application/json"})

        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertIn("detail", data)
        self.assertIsInstance(data["detail"], list)
        self.assertGreater(len(data["detail"]), 0)

    def test_s3_endpoint_empty_body(self) -> None:
        """Test S3 endpoint with empty body."""
        response = self.client.post("/process", content="", headers={"content-type": "application/json"})

        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertIn("detail", data)
        self.assertIsInstance(data["detail"], list)
        self.assertGreater(len(data["detail"]), 0)


class TestEdgeCasesAndErrorHandling(unittest.TestCase):
    """Test cases for edge cases and error handling in new logic."""

    def setUp(self) -> None:
        """Set up test fixtures."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)

    def tearDown(self) -> None:
        """Reset capacity state."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_s3_request_with_default_values(
        self, mock_service: MagicMock, mock_process_s3: MagicMock, mock_build_provider: MagicMock
    ) -> None:
        """Test S3 request with omitted optional fields (using default values)."""
        _mock_output_provider(mock_build_provider, StorageUrls())
        s3_request_with_nulls = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world_video.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {"overlap_check": {}}},
            # Note: trial_frames and output_dir are omitted to test default values
        }

        # Mock S3 processing
        mock_internal_request = ObjectsRequest(
            input_data_path="/tmp/test_input",
            clip_id="test_clip",
            camera_name="front_camera",
            video_path="/tmp/test_video.mp4",
            world_video_path="/tmp/test_world_video.mp4",
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=None,
        )
        mock_temp_dir = Path("/tmp/temp_s3")
        mock_process_s3.return_value = (mock_internal_request, mock_temp_dir)

        # Mock service
        mock_service.validate_input = AsyncMock(return_value=True)
        mock_result = ObjectsResult(
            processed_frames=10,
            total_video_frames=10,
            mean_score=0.75,
            std_score=0.12,
            min_score=0.45,
            max_score=0.95,
            unique_track_ids=[1, 2, 3],
            processed_frame_ids=list(range(10)),
            config_summary={"test": "config"},
            clip_id="test_clip",
            output_dir="/tmp/test_output",
        )
        mock_service.process = AsyncMock(return_value=mock_result)
        mock_service.cleanup = AsyncMock()

        response = self.client.post("/process", json=s3_request_with_nulls)

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Verify S3 processing was called
        mock_process_s3.assert_called_once()

    def test_malformed_json_with_s3_fields(self) -> None:
        """Test malformed JSON that contains S3 field names."""
        # This tests the JSON parsing logic before request type detection
        malformed_json = '{"rds_hq_url": "test", "augmented_video_url": incomplete'

        response = self.client.post("/process", content=malformed_json, headers={"content-type": "application/json"})

        self.assertEqual(response.status_code, 422)
        data = response.json()
        self.assertIn("detail", data)
        self.assertIsInstance(data["detail"], list)
        self.assertGreater(len(data["detail"]), 0)


def _mock_output_provider(
    target: MagicMock,
    store_file_return: StorageUrls | None = None,
    flavor: str = "s3",
) -> MagicMock:
    """Configures the given MagicMock to behave like the long-lived output StorageProvider.

    The output provider is now a module-level global that is set up once at
    lifespan startup and reused for every request, so tests patch the global
    directly (``rest_api.output_storage_provider``) rather than the factory.

    ``make_key_prefix`` is wired to delegate to the real provider implementation
    (S3 by default; ``flavor='local'`` selects ``LocalStorageProvider``)
    so tests can verify upload keys without re-implementing the join semantics.
    """
    target.store_file = AsyncMock(return_value=store_file_return or StorageUrls())

    if flavor == "local":
        target.make_key_prefix = MagicMock(side_effect=LocalStorageProvider("").make_key_prefix)
    else:
        target.make_key_prefix = MagicMock(side_effect=S3StorageProvider(S3Config(bucket_name="test")).make_key_prefix)
    return target


class TestBuildResponseDataStorageLayout(unittest.IsolatedAsyncioTestCase):
    """Tests for the storage key/prefix shape produced by _build_response_data."""

    def setUp(self) -> None:
        self.temp_dir = Path(tempfile.mkdtemp())
        self.output_dir = self.temp_dir / "out"
        self.output_dir.mkdir()
        self.clip_id = "test_clip_12345"
        # Single-view writes 4 files (dynamic + static * results JSON + MP4).
        for fname in (
            f"{self.clip_id}.dynamic.objects.results.json",
            f"{self.clip_id}.static.objects.results.json",
            f"{self.clip_id}.dynamic.objects.mp4",
            f"{self.clip_id}.static.objects.mp4",
        ):
            (self.output_dir / fname).write_text("payload")

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _make_result(self) -> ObjectsResult:
        return ObjectsResult(
            processed_frames=10,
            total_video_frames=10,
            mean_score=0.0,
            std_score=0.0,
            min_score=0.0,
            max_score=0.0,
            unique_track_ids=[],
            processed_frame_ids=[],
            config_summary={"av.objects_single_view": {}},
            clip_id=self.clip_id,
            output_dir=str(self.output_dir),
        )

    def _make_request(
        self,
        camera_name: str = "camera_front_wide_120fov",
        output_storage_prefix: str | None = None,
    ) -> ObjectsCloudRequest:
        return ObjectsCloudRequest(
            rds_hq_url="https://example.com/rds_hq.zip",
            augmented_video_url="https://example.com/video.mp4",
            world_model_video_url="https://example.com/world_video.mp4",
            camera_name=camera_name,
            output_storage_prefix=output_storage_prefix,
        )

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_default_prefix_uploads_flat_clip_filenames(self, mock_provider: MagicMock) -> None:
        """When output_storage_prefix is None, keys are flat '<clip_id>.<...>' with no subfolder.

        camera_name is deliberately not part of the key -- see _build_response_data's docstring:
        the caller (Applied's WFM obstacle-check runner) always passes a prefix already scoped to
        one camera, so adding another camera segment here would be redundant.
        """
        _mock_output_provider(mock_provider)

        await rest_api._build_response_data(
            self._make_request(camera_name="camera_front_wide_120fov", output_storage_prefix=None),
            self._make_result(),
        )

        storage_keys = [call.args[1] for call in mock_provider.store_file.await_args_list]
        self.assertTrue(storage_keys, "Expected at least one upload")
        for key in storage_keys:
            self.assertTrue(
                key.startswith(f"{self.clip_id}."),
                f"Key {key!r} does not start with the flat clip-id filename",
            )
            self.assertNotIn("/", key, f"Key {key!r} should have no subfolder when prefix is empty")

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_empty_prefix_uploads_flat_clip_filenames(self, mock_provider: MagicMock) -> None:
        """When output_storage_prefix is the empty string, keys are flat clip-id filenames too."""
        _mock_output_provider(mock_provider)

        await rest_api._build_response_data(
            self._make_request(camera_name="camera_cross_left_120fov", output_storage_prefix=""),
            self._make_result(),
        )

        storage_keys = [call.args[1] for call in mock_provider.store_file.await_args_list]
        self.assertTrue(storage_keys, "Expected at least one upload")
        for key in storage_keys:
            self.assertTrue(
                key.startswith(f"{self.clip_id}."),
                f"Key {key!r} does not start with the flat clip-id filename",
            )

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_explicit_prefix_is_preserved_as_outer_segment(self, mock_provider: MagicMock) -> None:
        """A caller-supplied prefix is normalised and used as the leading segment, with no

        additional segment appended by _build_response_data itself.
        """
        _mock_output_provider(mock_provider)

        await rest_api._build_response_data(
            self._make_request(
                camera_name="camera_rear_left_70fov",
                output_storage_prefix="my-team/run-42/",
            ),
            self._make_result(),
        )

        storage_keys = [call.args[1] for call in mock_provider.store_file.await_args_list]
        self.assertTrue(storage_keys, "Expected at least one upload")
        for key in storage_keys:
            self.assertTrue(
                key.startswith(f"my-team/run-42/{self.clip_id}."),
                f"Key {key!r} does not start with expected prefix",
            )

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_storage_keys_are_stable_across_reruns(self, mock_provider: MagicMock) -> None:
        """Re-invoking for the same clip/camera reuses the same 4 keys (no per-invocation uuid).

        This is deliberate: it means a re-run overwrites the previous run's files instead of
        accumulating an ever-growing set of differently-named outputs with no reliable way for a
        downstream consumer to tell which one is current.
        """
        _mock_output_provider(mock_provider)

        await rest_api._build_response_data(self._make_request(), self._make_result())
        await rest_api._build_response_data(self._make_request(), self._make_result())

        all_keys = [c.args[1] for c in mock_provider.store_file.await_args_list]
        self.assertEqual(len(all_keys), 8, f"Expected 4 uploads per call, got: {all_keys}")
        first_call_keys, second_call_keys = all_keys[0:4], all_keys[4:8]
        self.assertEqual(set(first_call_keys), set(second_call_keys))

        # Sanity-check the 4 expected filenames made it through unchanged.
        stems = {key.rsplit("/", 1)[-1] for key in first_call_keys}
        self.assertEqual(
            stems,
            {
                f"{self.clip_id}.dynamic.objects.results.json",
                f"{self.clip_id}.static.objects.results.json",
                f"{self.clip_id}.dynamic.objects.mp4",
                f"{self.clip_id}.static.objects.mp4",
            },
        )

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_different_cameras_get_distinct_storage_keys_via_caller_prefix(
        self, mock_provider: MagicMock
    ) -> None:
        """Two invocations for different cameras don't collide -- as long as the caller passes a

        per-camera output_storage_prefix (as Applied's WFM obstacle-check runner always does).
        _build_response_data no longer adds its own camera segment (see class docstring), so this
        is now the caller's responsibility rather than a guarantee this function provides.
        """
        _mock_output_provider(mock_provider)

        await rest_api._build_response_data(
            self._make_request(
                camera_name="camera_front_wide_120fov", output_storage_prefix="job/front_wide/"
            ),
            self._make_result(),
        )
        await rest_api._build_response_data(
            self._make_request(
                camera_name="camera_cross_left_120fov", output_storage_prefix="job/cross_left/"
            ),
            self._make_result(),
        )

        all_keys = [c.args[1] for c in mock_provider.store_file.await_args_list]
        first_call_keys = all_keys[0:4]
        second_call_keys = all_keys[4:8]

        for key in first_call_keys:
            self.assertTrue(key.startswith("job/front_wide/"), f"Key {key!r} missing caller prefix")
        for key in second_call_keys:
            self.assertTrue(key.startswith("job/cross_left/"), f"Key {key!r} missing caller prefix")
        self.assertEqual(set(first_call_keys) & set(second_call_keys), set())

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_local_absolute_prefix_yields_absolute_keys(self, mock_provider: MagicMock) -> None:
        """In local mode, an absolute output_storage_prefix anchors uploads at the filesystem root."""
        _mock_output_provider(mock_provider, flavor="local")

        await rest_api._build_response_data(
            self._make_request(camera_name="camera_front_wide_120fov", output_storage_prefix="/tmp/x"),
            self._make_result(),
        )

        storage_keys = [call.args[1] for call in mock_provider.store_file.await_args_list]
        self.assertTrue(storage_keys, "Expected at least one upload")
        for key in storage_keys:
            self.assertTrue(
                key.startswith(f"/tmp/x/{self.clip_id}."),
                f"Key {key!r} should start with absolute /tmp/x/...",
            )

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_local_relative_prefix_remains_relative(self, mock_provider: MagicMock) -> None:
        """In local mode, a relative output_storage_prefix stays relative."""
        _mock_output_provider(mock_provider, flavor="local")

        await rest_api._build_response_data(
            self._make_request(camera_name="camera_front_wide_120fov", output_storage_prefix="my/dir"),
            self._make_result(),
        )

        storage_keys = [call.args[1] for call in mock_provider.store_file.await_args_list]
        self.assertTrue(storage_keys, "Expected at least one upload")
        for key in storage_keys:
            self.assertTrue(
                key.startswith(f"my/dir/{self.clip_id}."),
                f"Key {key!r} should start with relative my/dir/...",
            )
            self.assertFalse(key.startswith("/"), f"Key {key!r} unexpectedly absolute")

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    async def test_s3_absolute_prefix_strips_leading_slash(self, mock_provider: MagicMock) -> None:
        """In S3 mode, a leading slash in output_storage_prefix is stripped (regression guard)."""
        _mock_output_provider(mock_provider, flavor="s3")

        await rest_api._build_response_data(
            self._make_request(camera_name="camera_front_wide_120fov", output_storage_prefix="/tmp/x"),
            self._make_result(),
        )

        storage_keys = [call.args[1] for call in mock_provider.store_file.await_args_list]
        self.assertTrue(storage_keys, "Expected at least one upload")
        for key in storage_keys:
            self.assertFalse(key.startswith("/"), f"S3 key {key!r} must not start with /")
            self.assertTrue(
                key.startswith(f"tmp/x/{self.clip_id}."),
                f"S3 key {key!r} should start with stripped tmp/x/...",
            )


class TestProcessCapacityGate(unittest.IsolatedAsyncioTestCase):
    """Tests for /process capacity gating via ConcurrencyLimiter."""

    async def asyncSetUp(self) -> None:
        """Reset limiter to a fresh single-slot limiter before each test."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(1)

    async def asyncTearDown(self) -> None:
        """Restore limiter after each test."""
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    async def test_acquire_rejects_when_capacity_full(self) -> None:
        """Second acquire is rejected at capacity."""
        first_acquired = await rest_api._limiter.try_acquire()
        second_acquired = await rest_api._limiter.try_acquire()

        self.assertTrue(first_acquired)
        self.assertFalse(second_acquired)

    async def test_release_frees_capacity_for_next_request(self) -> None:
        """Releasing a slot allows another acquire."""
        acquired = await rest_api._limiter.try_acquire()
        self.assertTrue(acquired)

        await rest_api._limiter.release()

        acquired_again = await rest_api._limiter.try_acquire()
        self.assertTrue(acquired_again)


class TestProcessStreamKeepalive(unittest.TestCase):
    """``/process/stream`` must emit periodic ``progress`` events while the pipeline runs.

    Mirrors the egomotion test: with ``progress_pump`` patched to a fast interval, a slow
    ``service.process`` must produce at least one ``progress`` event between ``accepted`` and
    ``completed`` so the arbitrator's 90 s read timer stays warm.
    """

    def setUp(self) -> None:
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)
        self.client = TestClient(rest_api.app)
        self.temp_dir = tempfile.mkdtemp()
        self.input_dir = Path(self.temp_dir) / "input"
        self.input_dir.mkdir()
        self.video_file = Path(self.temp_dir) / "test_video.mp4"
        self.video_file.write_text("mock video")
        self.world_video_file = Path(self.temp_dir) / "test_world_video.mp4"
        self.world_video_file.write_text("mock world video")

        self.valid_s3_request = {
            "rds_hq_url": "https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            "augmented_video_url": "https://s3.amazonaws.com/bucket/video.mp4?presigned",
            "world_model_video_url": "https://s3.amazonaws.com/bucket/world.mp4?presigned",
            "camera_name": "front_camera",
            "config": {"av.objects_single_view": {}},
            "verbose": "INFO",
            "trial_frames": 10,
        }

    def tearDown(self) -> None:
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        rest_api._limiter = rest_api.ConcurrencyLimiter(rest_api._limiter.limit)

    @patch("services.objects.single_view.rest_api_common.output_storage_provider")
    @patch("services.objects.single_view.rest_api_common._process_request")
    @patch("services.objects.single_view.rest_api_common.service")
    def test_stream_emits_progress_between_accepted_and_completed(
        self,
        mock_service: MagicMock,
        mock_process_s3: MagicMock,
        mock_build_provider: MagicMock,
    ) -> None:
        _mock_output_provider(mock_build_provider)

        internal_request = ObjectsRequest(
            input_data_path="/tmp/in",
            clip_id="test_clip_stream",
            camera_name="front_camera",
            video_path=str(self.video_file),
            world_video_path=str(self.world_video_file),
            config={"av.objects_single_view": {}},
            model_device="cpu",
            trial_frames=10,
        )
        temp_dir = Path(tempfile.mkdtemp())
        mock_process_s3.return_value = (internal_request, temp_dir)
        mock_service.validate_input = AsyncMock(return_value=True)

        async def _slow_process(_req: object) -> ObjectsResult:
            await asyncio.sleep(0.15)
            return ObjectsResult(
                processed_frames=1,
                total_video_frames=1,
                mean_score=0.0,
                std_score=0.0,
                min_score=0.0,
                max_score=0.0,
                unique_track_ids=[],
                processed_frame_ids=[],
                config_summary={"av.objects_single_view": {}},
                clip_id="test_clip_stream",
                output_dir=str(temp_dir / "out"),
            )

        mock_service.process = AsyncMock(side_effect=_slow_process)
        mock_service.cleanup = AsyncMock()

        original_pump = framework_streaming.progress_pump

        def fast_pump(work, *, interval=30.0, message="processing"):  # type: ignore[no-untyped-def]
            return original_pump(work, interval=0.05, message=message)

        with (
            patch("services.objects.single_view.rest_api_common.progress_pump", new=fast_pump),
            self.client.stream("POST", "/process/stream", json=self.valid_s3_request) as response,
        ):
            self.assertEqual(response.status_code, 200)
            events: list[dict] = []
            for line in response.iter_lines():
                line = line.strip()
                if not line:
                    continue
                events.append(json.loads(line))

        self.assertGreaterEqual(len(events), 3)
        self.assertEqual(events[0]["event"], "accepted")
        self.assertEqual(events[-1]["event"], "completed")
        self.assertTrue(any(ev["event"] == "progress" for ev in events[1:-1]))


class TestProcessStreamConcurrencyLimit(unittest.IsolatedAsyncioTestCase):
    """Regression test: ``/process/stream`` must respect ``_limiter`` across iteration.

    The old implementation wrapped ``return StreamingResponse(event_stream())`` in
    ``async with _limiter.slot()``, which released the slot on ``return`` — *before*
    FastAPI iterated the body. That silently disabled the concurrency limit for
    streaming endpoints (a single-slot limiter would still admit N concurrent
    streams). The fix uses ``_limiter.slot_for_stream(...)`` which holds the slot
    until the wrapper generator is exhausted or closed.

    We assert this contract by calling the handler directly as a coroutine, which
    produces a ``StreamingResponse`` without iterating its body — exactly the
    state in which the old bug masqueraded as "slot released".
    """

    async def asyncSetUp(self) -> None:
        self._original_limiter = rest_api._limiter
        rest_api._limiter = rest_api.ConcurrencyLimiter(1)
        self._original_service = rest_api.service
        rest_api.service = MagicMock()  # non-None so the early-return guard passes
        self._cloud_request = ObjectsCloudRequest(
            rds_hq_url="https://s3.amazonaws.com/bucket/rds_hq.zip?presigned",
            augmented_video_url="https://s3.amazonaws.com/bucket/video.mp4?presigned",
            world_model_video_url="https://s3.amazonaws.com/bucket/world.mp4?presigned",
            camera_name="front_camera",
            config={"av.objects_single_view": {}},
            verbose="INFO",
            trial_frames=10,
        )

    async def asyncTearDown(self) -> None:
        rest_api._limiter = self._original_limiter
        rest_api.service = self._original_service

    @patch("services.objects.single_view.rest_api_common._process_request")
    async def test_second_concurrent_stream_returns_503_then_third_succeeds_after_drain(
        self,
        mock_process_request: MagicMock,
    ) -> None:
        """A 2nd /process/stream while the 1st's StreamingResponse is outstanding gets 503.

        Once the 1st response is drained, the slot is released and a 3rd request
        succeeds. This proves both halves of the contract: the slot is held across
        the StreamingResponse's lifetime, and is released when iteration ends.

        We patch ``_process_request`` to raise immediately so that draining the
        response body produces ``accepted`` then ``error`` and exits the inner
        generator deterministically — without touching the filesystem or storage
        providers. The slot's lifetime is independent of pipeline outcome, so a
        deliberately-failing pipeline is the cleanest signal for this test.
        """
        mock_process_request.side_effect = ValueError("intentional test failure")

        first = await rest_api.process_stream(self._cloud_request)
        self.assertIsInstance(first, StreamingResponse)
        self.assertEqual(rest_api._limiter.active, 1)

        # The slot must be held by the wrapper, NOT released by ``return``. With the
        # pre-fix code (``async with _limiter.slot(): return StreamingResponse(...)``)
        # this assertion would fail (active==0), and the next call would also succeed.
        second = await rest_api.process_stream(self._cloud_request)
        self.assertIsInstance(second, JSONResponse)
        self.assertEqual(second.status_code, 503)
        self.assertEqual(rest_api._limiter.active, 1)

        # Drain the first response's body. The wrapper's ``finally`` releases the
        # slot. The inner generator yields ``accepted``, then the pipeline raises
        # the patched ValueError, the inner generator yields ``error``, and exits.
        assert isinstance(first, StreamingResponse)
        async for _ in first.body_iterator:
            pass
        self.assertEqual(rest_api._limiter.active, 0)

        third = await rest_api.process_stream(self._cloud_request)
        self.assertIsInstance(third, StreamingResponse)
        self.assertEqual(rest_api._limiter.active, 1)
        assert isinstance(third, StreamingResponse)
        async for _ in third.body_iterator:
            pass
        self.assertEqual(rest_api._limiter.active, 0)


class TestApiKeyAuthWiring(unittest.TestCase):
    """The framework API key middleware is wired into this service's app.

    The live ``app`` runs under ``COSMOS_EVALUATOR_ENV=local`` (``active_api_key is None``) so it is unprotected.
    To exercise enforcement we build a probe app that reuses the real routes and installs the middleware with a key,
    mirroring how the app behaves in staging/prod.
    """

    API_KEY = "test-api-key"

    def _probe_client(self) -> TestClient:
        probe = FastAPI()
        probe.router.routes = list(rest_api.app.router.routes)
        install_api_key_auth(probe, self.API_KEY)
        return TestClient(probe)

    def test_health_is_exempt(self) -> None:
        self.assertEqual(self._probe_client().get("/health").status_code, 200)

    def test_protected_path_requires_key(self) -> None:
        self.assertEqual(self._probe_client().get("/config").status_code, 401)

    def test_protected_path_rejects_invalid_key(self) -> None:
        response = self._probe_client().get("/config", headers={"X-API-Key": "bad"})
        self.assertEqual(response.status_code, 401)

    def test_protected_path_accepts_valid_key(self) -> None:
        # Stub the service so /config reaches a successful handler; this proves the valid key passes the middleware
        # AND lands on a working route (a bare assertNotEqual(401) would also accept a 500/503).
        service_stub = MagicMock()
        service_stub.get_default_config = AsyncMock(return_value={})
        with patch.object(rest_api, "service", service_stub):
            response = self._probe_client().get("/config", headers={"X-API-Key": self.API_KEY})
        self.assertEqual(response.status_code, 200)


class TestVerifyModelDevices(unittest.TestCase):
    """Tests for the lifespan fail-fast CUDA guard (_verify_model_devices).

    torch/onnxruntime are imported at module top level but are not test deps, so the CUDA paths patch the
    module-level ``rest_api.torch`` / ``rest_api.ort`` names with mocks rather than importing the real
    (heavy) packages.
    """

    def test_cpu_device_is_noop(self) -> None:
        # When configured for CPU the guard must return without touching torch/onnxruntime or raising.
        # The test passes as long as no exception is raised.
        rest_api._verify_model_devices("cpu")

    def test_cuda_ok_when_both_backends_available(self) -> None:
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_ort = MagicMock()
        mock_ort.get_available_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        # The test passes as long as no exception is raised.
        with patch.object(rest_api, "torch", mock_torch), patch.object(rest_api, "ort", mock_ort):
            rest_api._verify_model_devices("cuda")

    def test_cuda_raises_when_torch_cuda_unavailable(self) -> None:
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = False
        with patch.object(rest_api, "torch", mock_torch), self.assertRaises(RuntimeError) as ctx:
            rest_api._verify_model_devices("cuda")
        self.assertIn("CWIP", str(ctx.exception))

    def test_cuda_raises_when_onnx_cuda_provider_missing(self) -> None:
        mock_torch = MagicMock()
        mock_torch.cuda.is_available.return_value = True
        mock_ort = MagicMock()
        mock_ort.get_available_providers.return_value = ["CPUExecutionProvider"]
        with (
            patch.object(rest_api, "torch", mock_torch),
            patch.object(rest_api, "ort", mock_ort),
            self.assertRaises(RuntimeError) as ctx,
        ):
            rest_api._verify_model_devices("cuda")
        self.assertIn("SegFormer", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
