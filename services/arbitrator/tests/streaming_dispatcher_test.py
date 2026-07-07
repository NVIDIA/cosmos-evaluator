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

"""Unit tests for the streaming dispatcher (``send_checker_request_streaming``).

These tests stub ``httpx.AsyncClient.stream`` with a context manager that yields canned NDJSON lines so the
dispatcher can be exercised without standing up a real checker. They pin down the protocol contract:

  accepted -> progress* -> {completed | error}

and the duration_ms bookend semantic — ``metadata.duration_ms`` measures post-accept work only, not stream open
to completed.
"""

from collections.abc import AsyncIterator
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

import httpx

from services.arbitrator.rest_api_common import (
    STREAMING_READ_TIMEOUT,
    CheckerResponse,
    send_checker_request_streaming,
)
from services.arbitrator.tests.streaming_test_helpers import StreamCM


def _make_client(stream_cm: StreamCM) -> MagicMock:
    """Build a fake ``httpx.AsyncClient`` whose ``stream`` returns ``stream_cm``."""
    client = MagicMock()
    client.stream = MagicMock(return_value=stream_cm)
    return client


class TestStreamingDispatcherHappyPath(unittest.IsolatedAsyncioTestCase):
    """The accepted -> completed sequence yields a 200 ``CheckerResponse``."""

    async def test_accepted_then_completed_returns_success(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"completed","data":{"score":0.95}}',
            ],
        )
        client = _make_client(stream_cm)
        on_accepted = AsyncMock()

        result = await send_checker_request_streaming(
            client, "av.egomotion", "http://test/process/stream", {"k": "v"}, on_accepted=on_accepted
        )

        self.assertIsInstance(result, CheckerResponse)
        self.assertEqual(result.status_code, 200)
        assert result.response_json is not None
        # Synthesized envelope mirrors the non-streaming checker response shape so the wave loop is dispatcher-agnostic.
        self.assertEqual(result.response_json["data"], {"score": 0.95})
        self.assertIn("metadata", result.response_json)
        self.assertIn("duration_ms", result.response_json["metadata"])
        # On a fast in-memory stream the post-accept span is measurable in ms but bounded.
        self.assertGreaterEqual(result.response_json["metadata"]["duration_ms"], 0)
        on_accepted.assert_awaited_once()

    async def test_progress_events_between_accepted_and_completed(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"progress","message":"step 1"}',
                '{"event":"progress","message":"step 2"}',
                '{"event":"progress","message":"step 3"}',
                '{"event":"completed","data":{"ok":true}}',
            ],
        )
        client = _make_client(stream_cm)
        on_accepted = AsyncMock()

        with self.assertLogs("services.arbitrator.rest_api_common", level="DEBUG") as cm_logs:
            result = await send_checker_request_streaming(
                client, "av.egomotion", "http://test/process/stream", {}, on_accepted=on_accepted
            )

        self.assertEqual(result.status_code, 200)
        assert result.response_json is not None
        self.assertEqual(result.response_json["data"], {"ok": True})
        on_accepted.assert_awaited_once()
        # Progress events are logged at DEBUG only — no per-event response state is mutated.
        debug_lines = [line for line in cm_logs.output if "progress" in line.lower()]
        self.assertGreaterEqual(len(debug_lines), 3)

    async def test_duration_ms_is_post_accept_only(self) -> None:
        """Bookend on the accepted event, not stream open.

        Drives ``time.monotonic`` through a controlled sequence:

          stream open      -> t = 0.0
          (other plumbing) -> t = 1.0
          accepted event   -> t = 5.0   (dispatcher captures this)
          progress event   -> t = 8.0
          completed event  -> t = 10.0  (dispatcher computes 10.0 - 5.0 = 5000ms)
        """
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"progress","message":"halfway"}',
                '{"event":"completed","data":{"ok":true}}',
            ],
        )
        client = _make_client(stream_cm)

        with patch(
            "services.arbitrator.rest_api_common.time.monotonic",
            side_effect=[0.0, 5.0, 8.0, 10.0, 11.0, 12.0],
        ):
            result = await send_checker_request_streaming(client, "av.egomotion", "http://test/process/stream", {})

        self.assertEqual(result.status_code, 200)
        assert result.response_json is not None
        # 10.0 (completed) - 5.0 (accepted) = 5.0 s = 5000 ms
        self.assertEqual(result.response_json["metadata"]["duration_ms"], 5000)


class TestStreamingDispatcher503(unittest.IsolatedAsyncioTestCase):
    """503 (capacity unavailable) must short-circuit before stream consumption."""

    async def test_503_returns_without_consuming_stream(self) -> None:
        stream_cm = StreamCM(status_code=503, body=b"capacity full")
        client = _make_client(stream_cm)
        on_accepted = AsyncMock()

        result = await send_checker_request_streaming(
            client, "av.egomotion", "http://test/process/stream", {}, on_accepted=on_accepted
        )

        self.assertEqual(result.status_code, 503)
        self.assertEqual(result.error_text, "capacity full")
        # No accepted event consumed → callback never fires.
        on_accepted.assert_not_awaited()


class TestStreamingDispatcherErrorEvent(unittest.IsolatedAsyncioTestCase):
    """``error`` event after acceptance returns a 500 ``CheckerResponse``."""

    async def test_error_event_returns_500(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"error","error":"GPU OOM"}',
            ],
        )
        client = _make_client(stream_cm)
        on_accepted = AsyncMock()

        result = await send_checker_request_streaming(
            client, "av.egomotion", "http://test/process/stream", {}, on_accepted=on_accepted
        )

        self.assertEqual(result.status_code, 500)
        self.assertEqual(result.error_text, "GPU OOM")
        # ``accepted`` arrived before the error, so the callback fires exactly once.
        on_accepted.assert_awaited_once()


class TestStreamingDispatcherTruncation(unittest.IsolatedAsyncioTestCase):
    """Stream that ends without a terminal event must surface as a 500."""

    async def test_stream_ends_without_completed_returns_500(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"progress","message":"midway"}',
                # Connection closes here; no terminal event.
            ],
        )
        client = _make_client(stream_cm)

        result = await send_checker_request_streaming(client, "av.egomotion", "http://test/process/stream", {})

        self.assertEqual(result.status_code, 500)
        self.assertIn("Stream ended without completed event", result.error_text)


class TestStreamingDispatcherReadTimeout(unittest.IsolatedAsyncioTestCase):
    """A read-timeout from httpx propagates to the wave-loop's exception path."""

    async def test_read_timeout_propagates(self) -> None:
        async def _aiter_raises() -> AsyncIterator[str]:
            yield '{"event":"accepted"}'
            raise httpx.ReadTimeout("read timeout")

        stream_cm = StreamCM(status_code=200, line_iter_factory=_aiter_raises)
        client = _make_client(stream_cm)

        with self.assertRaises(httpx.ReadTimeout):
            await send_checker_request_streaming(client, "av.egomotion", "http://test/process/stream", {})


class TestStreamingDispatcherConnectionRetry(unittest.IsolatedAsyncioTestCase):
    """A mid-stream connection drop is re-dispatched instead of becoming a terminal failure.

    This guards against the platform/gateway connection recycle that periodically severs all in-flight upstream
    streams: the checker is healthy and the request was never a real failure, so a fresh re-dispatch should succeed.
    """

    @staticmethod
    async def _drop_after_accepted() -> AsyncIterator[str]:
        """Emit ``accepted`` then sever the connection the way httpx surfaces a peer-side mid-stream close."""
        yield '{"event":"accepted"}'
        raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")

    async def test_remote_protocol_error_is_retried_then_succeeds(self) -> None:
        drop_cm = StreamCM(status_code=200, line_iter_factory=self._drop_after_accepted)
        success_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"completed","data":{"ok":true}}',
            ],
        )
        client = MagicMock()
        client.stream = MagicMock(side_effect=[drop_cm, success_cm])
        on_accepted = AsyncMock()

        result = await send_checker_request_streaming(
            client,
            "av.objects_single_view",
            "http://test/process/stream",
            {},
            on_accepted=on_accepted,
            retry_delay=0.0,
        )

        self.assertEqual(result.status_code, 200)
        assert result.response_json is not None
        self.assertEqual(result.response_json["data"], {"ok": True})
        # Re-dispatched exactly once (two stream opens total).
        self.assertEqual(client.stream.call_count, 2)
        # ``on_accepted`` fired once even though both attempts emitted an ``accepted`` event.
        self.assertEqual(on_accepted.await_count, 1)

    async def test_network_error_is_retried(self) -> None:
        async def _drop_network() -> AsyncIterator[str]:
            yield '{"event":"accepted"}'
            raise httpx.ConnectError("connection reset")

        drop_cm = StreamCM(status_code=200, line_iter_factory=_drop_network)
        success_cm = StreamCM(
            status_code=200,
            lines=['{"event":"accepted"}', '{"event":"completed","data":{}}'],
        )
        client = MagicMock()
        client.stream = MagicMock(side_effect=[drop_cm, success_cm])

        result = await send_checker_request_streaming(
            client, "av.objects_single_view", "http://test/process/stream", {}, retry_delay=0.0
        )

        self.assertEqual(result.status_code, 200)
        self.assertEqual(client.stream.call_count, 2)

    async def test_retries_exhausted_reraises_last_error(self) -> None:
        client = MagicMock()
        client.stream = MagicMock(
            side_effect=lambda *_a, **_k: StreamCM(status_code=200, line_iter_factory=self._drop_after_accepted)
        )

        with self.assertRaises(httpx.RemoteProtocolError):
            await send_checker_request_streaming(
                client,
                "av.objects_single_view",
                "http://test/process/stream",
                {},
                max_retries=2,
                retry_delay=0.0,
            )

        # Initial attempt + 2 retries = 3 stream opens.
        self.assertEqual(client.stream.call_count, 3)

    async def test_read_timeout_is_not_retried(self) -> None:
        """Timeouts signal a hung checker and must still propagate without re-dispatch."""

        async def _timeout_after_accepted() -> AsyncIterator[str]:
            yield '{"event":"accepted"}'
            raise httpx.ReadTimeout("read timeout")

        client = MagicMock()
        client.stream = MagicMock(
            side_effect=lambda *_a, **_k: StreamCM(status_code=200, line_iter_factory=_timeout_after_accepted)
        )

        with self.assertRaises(httpx.ReadTimeout):
            await send_checker_request_streaming(
                client, "av.objects_single_view", "http://test/process/stream", {}, retry_delay=0.0
            )

        # No re-dispatch on timeout: exactly one stream open.
        self.assertEqual(client.stream.call_count, 1)


class TestStreamingDispatcherUnknownEvent(unittest.IsolatedAsyncioTestCase):
    """Unknown stream events log a warning but do not break the protocol."""

    async def test_unknown_event_is_skipped(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"foobar","data":{}}',
                '{"event":"completed","data":{"ok":true}}',
            ],
        )
        client = _make_client(stream_cm)

        with self.assertLogs("services.arbitrator.rest_api_common", level="WARNING") as cm_logs:
            result = await send_checker_request_streaming(client, "av.egomotion", "http://test/process/stream", {})

        self.assertEqual(result.status_code, 200)
        self.assertTrue(any("unknown stream event" in line.lower() for line in cm_logs.output))


class TestStreamingDispatcherTimeoutDefault(unittest.IsolatedAsyncioTestCase):
    """Confirm the dispatcher passes the configured timeout to ``client.stream``."""

    async def test_default_timeout_is_streaming_read_timeout(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                '{"event":"completed","data":{}}',
            ],
        )
        client = _make_client(stream_cm)

        await send_checker_request_streaming(client, "av.egomotion", "http://test/process/stream", {})

        # ``client.stream`` was called with a Timeout whose read budget = STREAMING_READ_TIMEOUT.
        call_kwargs = client.stream.call_args.kwargs
        timeout = call_kwargs["timeout"]
        self.assertIsInstance(timeout, httpx.Timeout)
        self.assertEqual(timeout.read, STREAMING_READ_TIMEOUT)


class TestStreamingDispatcherJsonDecodeError(unittest.IsolatedAsyncioTestCase):
    """Non-JSON stream lines log a warning and are skipped (defensive)."""

    async def test_non_json_line_is_skipped(self) -> None:
        stream_cm = StreamCM(
            status_code=200,
            lines=[
                '{"event":"accepted"}',
                "this-is-not-json",
                '{"event":"completed","data":{"ok":true}}',
            ],
        )
        client = _make_client(stream_cm)

        with self.assertLogs("services.arbitrator.rest_api_common", level="WARNING") as cm_logs:
            result = await send_checker_request_streaming(client, "av.egomotion", "http://test/process/stream", {})

        self.assertEqual(result.status_code, 200)
        self.assertTrue(any("non-json" in line.lower() for line in cm_logs.output))


if __name__ == "__main__":
    unittest.main()
