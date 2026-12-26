"""Split server contract tests."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch


import ephemeral_buffer_mcp.response_budgets as response_budgets
from ephemeral_buffer_mcp.metrics import LocalMetrics
from ephemeral_buffer_mcp.socket_protocol import (
    FRAME_HEADER_SIZE,
    FRAME_MAGIC,
    encode_frame,
    encode_socket_request,
)

from tests.unit.server_test_helpers import (
    ChunkedReader,
    FakeReader,
    FakeWriter,
    StalledReader,
    response_json,
)

import ephemeral_buffer_mcp.server as server
import ephemeral_buffer_mcp.socket_transport as socket_transport
import ephemeral_buffer_mcp.tools.formatting as formatting_tools
from ephemeral_buffer_mcp.admission import (
    BoundedAdmissionGate,
)
from ephemeral_buffer_mcp.transport_bindings import (
    get_socket_tool_binding,
)


class TestServerSocket(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        socket_transport.engine.clear("all")
        self.original_limit = socket_transport.engine.max_buffer_bytes
        self.original_model = socket_transport.engine._semantic_index.embedding_model
        socket_transport.engine.max_buffer_bytes = 1024
        socket_transport.engine._semantic_index.embedding_model = type(
            "TestEmbedding",
            (),
            {"embed": lambda _self, texts: [[0.0] * 384 for _ in texts]},
        )()

    def tearDown(self):
        socket_transport.engine.max_buffer_bytes = self.original_limit
        socket_transport.engine._semantic_index.embedding_model = self.original_model
        socket_transport.engine.clear("all")

    async def run_handler(self, payload):
        writer = FakeWriter()
        task = socket_transport.handle_socket_client(FakeReader(payload), writer)
        await task
        await asyncio.sleep(0)
        return writer

    @staticmethod
    def capture_tool_result(
        capture_id,
        label,
        line_count,
        byte_size,
        *,
        truncated=False,
        original_byte_size=None,
        command_exit_code=None,
        timed_out=False,
        duration_ms=1.0,
        structured_metrics=None,
    ):
        summary = formatting_tools.summary_payload(
            {
                "status": "ok",
                "schema_version": 1,
                "capture_id": capture_id,
                "label": label,
                "source": "socket",
                "execution_status": "captured",
                "partial": False,
                "content_type": "text",
                "total_lines": line_count,
                "byte_size": byte_size,
                "truncated": truncated,
                "original_byte_size": original_byte_size,
                "command_exit_code": command_exit_code,
                "timed_out": timed_out,
                "duration_ms": duration_ms,
                "keyword_signals": {},
                "errors": [],
                "warnings": [],
                "structured_metrics": structured_metrics or {},
            }
        )
        return json.dumps(summary, ensure_ascii=False, sort_keys=True)

    async def test_startup_probe_is_acknowledged_without_registering_tool_call(self):
        token = b"startup-probe-token"
        address = "/tmp/ephemeral-startup-probe.sock"

        class PeerSocket:
            def getpeername(self):
                return address

        class ProbeWriter(FakeWriter):
            def get_extra_info(self, name, default=None):
                return PeerSocket() if name == "socket" else default

        class Services:
            def register_tool_call(self, _name):
                raise AssertionError("startup probe must not register tool work")

        writer = ProbeWriter()
        with (
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_ADDRESS", address),
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_TOKEN", token),
            patch.object(socket_transport, "DEFAULT_SERVICES", Services()),
        ):
            await socket_transport.handle_socket_client(FakeReader(b""), writer)

        self.assertEqual(writer.writes, [encode_frame(token)])
        self.assertTrue(writer.closed)

    async def test_startup_gate_rejects_clients_before_dispatch(self):
        class PeerSocket:
            def getpeername(self):
                return "/tmp/ordinary-client.sock"

        class ClientWriter(FakeWriter):
            def get_extra_info(self, name, default=None):
                return PeerSocket() if name == "socket" else default

        class Services:
            def register_tool_call(self, _name):
                raise AssertionError("startup-gated clients must not be dispatched")

        writer = ClientWriter()
        with (
            patch.object(socket_transport, "_SOCKET_STARTUP_GATED", True),
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_ADDRESS", None),
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_TOKEN", None),
            patch.object(socket_transport, "DEFAULT_SERVICES", Services()),
        ):
            await socket_transport.handle_socket_client(FakeReader(b""), writer)

        response = response_json(writer)
        self.assertEqual(response["code"], "server_starting")
        self.assertTrue(writer.closed)

    async def test_startup_gate_closes_when_error_reply_fails(self):
        writer = FakeWriter()
        with (
            patch.object(socket_transport, "_SOCKET_STARTUP_GATED", True),
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_ADDRESS", None),
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_TOKEN", None),
            patch.object(
                socket_transport,
                "_write_socket_error",
                new=AsyncMock(side_effect=OSError("client disconnected")),
            ) as write_error,
        ):
            await socket_transport.handle_socket_client(FakeReader(b""), writer)

        write_error.assert_awaited_once()
        self.assertTrue(writer.closed)

    async def test_client_request_is_processed_while_startup_probe_is_active(self):
        probe_address = "/tmp/ephemeral-startup-probe.sock"
        client_address = "/tmp/ephemeral-cli-client.sock"
        token = b"startup-probe-token"

        class PeerSocket:
            def getpeername(self):
                return client_address

        class ClientWriter(FakeWriter):
            def get_extra_info(self, name, default=None):
                return PeerSocket() if name == "socket" else default

        payload = encode_frame(
            json.dumps(
                {
                    "label": "startup-race",
                    "text": "client request must be preserved",
                }
            ).encode()
        )
        writer = ClientWriter()
        with (
            patch.object(
                socket_transport, "_SOCKET_STARTUP_PROBE_ADDRESS", probe_address
            ),
            patch.object(socket_transport, "_SOCKET_STARTUP_PROBE_TOKEN", token),
        ):
            task = socket_transport.handle_socket_client(FakeReader(payload), writer)
            await task

        self.assertEqual(response_json(writer)["status"], "ok")
        self.assertTrue(
            any(
                capture.label == "startup-race"
                for capture in socket_transport.engine._captures.values()
            )
        )

    async def test_client_without_peer_address_uses_regular_shutdown_path(self):
        class ShuttingDownServices:
            def register_tool_call(self, _name):
                return None

        writer = FakeWriter()
        with (
            patch.object(
                socket_transport, "_SOCKET_STARTUP_PROBE_ADDRESS", "/tmp/probe.sock"
            ),
            patch.object(
                socket_transport, "_SOCKET_STARTUP_PROBE_TOKEN", b"probe-token"
            ),
            patch.object(socket_transport, "DEFAULT_SERVICES", ShuttingDownServices()),
        ):
            await socket_transport.handle_socket_client(FakeReader(b""), writer)

        self.assertEqual(response_json(writer)["code"], "server_shutting_down")

    async def test_socket_client_task_is_retained_until_finished(self):
        gate_entered = asyncio.Event()
        release_gate = asyncio.Event()

        class Context:
            closing = False

            def register_tool_call(self, _name):
                return "socket-call", None

            def finish_tool_call(self, _call_id):
                return None

        class Ticket:
            def release(self):
                return None

        class Gate:
            async def acquire(self, _name):
                gate_entered.set()
                await release_gate.wait()
                return Ticket()

        writer = FakeWriter()
        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", Context()),
            patch.object(socket_transport, "admission_gate", return_value=Gate()),
        ):
            task = socket_transport.handle_socket_client(FakeReader(b""), writer)
            try:
                await gate_entered.wait()
                self.assertIn(task, socket_transport._SOCKET_CLIENT_TASKS)
            finally:
                release_gate.set()
            await task
            await asyncio.sleep(0)

        self.assertNotIn(task, socket_transport._SOCKET_CLIENT_TASKS)
        self.assertTrue(writer.closed)

    async def test_socket_handler_rejects_shutdown_and_admission_failure(self):
        class Context:
            def __init__(self, closing=False):
                self.is_closing = closing
                self.finished = []

            @property
            def closing(self):
                return self.is_closing

            def register_tool_call(self, _name):
                return None if self.is_closing else ("socket-call", None)

            def finish_tool_call(self, call_id):
                self.finished.append(call_id)

        shutting_down = Context(closing=True)
        writer = FakeWriter()
        with patch.object(socket_transport, "DEFAULT_SERVICES", shutting_down):
            await socket_transport.handle_socket_client(FakeReader(b""), writer)
        self.assertEqual(response_json(writer)["code"], "server_shutting_down")
        self.assertTrue(writer.closed)

        context = Context()

        class FailingGate:
            async def acquire(self, _name):
                raise RuntimeError("admission failed")

        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", context),
            patch.object(
                socket_transport, "admission_gate", return_value=FailingGate()
            ),
        ):
            failed_writer = FakeWriter()
            with self.assertRaisesRegex(RuntimeError, "admission failed"):
                await socket_transport.handle_socket_client(
                    FakeReader(b""), failed_writer
                )
        self.assertEqual(context.finished, ["socket-call"])
        self.assertEqual(
            response_json(failed_writer)["code"], "socket_admission_failed"
        )
        self.assertTrue(failed_writer.closed)

        class Ticket:
            def __init__(self):
                self.released = False

            def release(self):
                self.released = True

        class ClosingGate:
            def __init__(self):
                self.ticket = Ticket()

            async def acquire(self, _name):
                context.is_closing = True
                return self.ticket

        gate = ClosingGate()
        writer = FakeWriter()
        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", context),
            patch.object(socket_transport, "admission_gate", return_value=gate),
        ):
            await socket_transport.handle_socket_client(FakeReader(b""), writer)
        self.assertEqual(response_json(writer)["code"], "server_shutting_down")
        self.assertTrue(gate.ticket.released)
        self.assertEqual(context.finished, ["socket-call", "socket-call"])
        self.assertTrue(writer.closed)

    async def test_socket_admission_failure_closes_when_error_response_fails(self):
        class Context:
            def __init__(self):
                self.finished = []

            def register_tool_call(self, _name):
                return "socket-call", None

            def finish_tool_call(self, call_id):
                self.finished.append(call_id)

        class FailingGate:
            async def acquire(self, _name):
                raise RuntimeError("admission failed")

        class FailingCloseWriter(FakeWriter):
            def __init__(self):
                super().__init__()
                self.wait_closed_called = False

            def close(self):
                self.closed = True
                raise OSError("close failed")

            async def wait_closed(self):
                self.wait_closed_called = True
                raise OSError("wait_closed failed")

        context = Context()
        writer = FailingCloseWriter()
        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", context),
            patch.object(
                socket_transport, "admission_gate", return_value=FailingGate()
            ),
            patch.object(
                socket_transport,
                "_write_socket_error",
                new=AsyncMock(side_effect=OSError("response write failed")),
            ) as write_error,
        ):
            with self.assertRaisesRegex(RuntimeError, "admission failed"):
                await socket_transport.handle_socket_client(FakeReader(b""), writer)

        write_error.assert_awaited_once_with(
            writer,
            "socket_admission_failed",
            "Unable to admit this socket request; retry shortly.",
        )
        self.assertEqual(context.finished, ["socket-call"])
        self.assertTrue(writer.closed)
        self.assertTrue(writer.wait_closed_called)

    async def test_socket_admission_cancellation_closes_without_error_response(self):
        class Context:
            def __init__(self):
                self.finished = []

            def register_tool_call(self, _name):
                return "socket-call", None

            def finish_tool_call(self, call_id):
                self.finished.append(call_id)

        class CancelledGate:
            async def acquire(self, _name):
                raise asyncio.CancelledError

        context = Context()
        writer = FakeWriter()
        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", context),
            patch.object(
                socket_transport, "admission_gate", return_value=CancelledGate()
            ),
        ):
            with self.assertRaises(asyncio.CancelledError):
                await socket_transport.handle_socket_client(FakeReader(b""), writer)

        self.assertEqual(context.finished, ["socket-call"])
        self.assertEqual(writer.writes, [])
        self.assertTrue(writer.closed)

    async def test_json_payload_returns_success_response(self):
        payload = encode_frame(
            json.dumps({"label": "socket-test", "text": "hello"}).encode()
        )
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result("cap_socket", "socket-test", 1, 5)
            ),
        ):
            writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["label"], "socket-test")
        self.assertTrue(writer.closed)

    async def test_socket_rejects_busy_client_before_reading_its_frame(self):
        gate = BoundedAdmissionGate(max_active=1, max_queued=0)
        reserved = await gate.acquire("socket_blocker")
        writer = FakeWriter()
        reader = FakeReader(encode_frame(b"request that must not be read"))
        try:
            with patch.object(socket_transport, "admission_gate", return_value=gate):
                await socket_transport.handle_socket_client(reader, writer)
        finally:
            reserved.release()

        response = response_json(writer)
        self.assertEqual(response["code"], "server_busy")
        self.assertEqual(
            len(reader.payload), len(encode_frame(b"request that must not be read"))
        )
        self.assertTrue(writer.closed)

    async def test_socket_busy_response_write_failure_still_closes_client(self):
        gate = BoundedAdmissionGate(max_active=1, max_queued=0)
        reserved = await gate.acquire("socket_blocker")
        writer = FakeWriter()
        try:
            with (
                patch.object(socket_transport, "admission_gate", return_value=gate),
                patch.object(
                    socket_transport,
                    "_write_socket_error",
                    new=AsyncMock(side_effect=OSError("closed peer")),
                ),
            ):
                await socket_transport.handle_socket_client(FakeReader(b""), writer)
        finally:
            reserved.release()

        self.assertTrue(writer.closed)

    async def test_stalled_socket_frame_times_out_and_releases_admission(self):
        gate = BoundedAdmissionGate(max_active=1, max_queued=0)
        writer = FakeWriter()
        reader = StalledReader(FRAME_MAGIC + b"\x01")
        with (
            patch.object(socket_transport, "admission_gate", return_value=gate),
            patch.object(socket_transport, "SOCKET_CLIENT_READ_TIMEOUT_SECONDS", 0.01),
        ):
            await socket_transport.handle_socket_client(reader, writer)

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "socket_read_timeout")
        self.assertEqual(gate._active, 0)
        self.assertTrue(writer.closed)

    async def run_socket_deadline_case(self, current_time_after_admission):
        class FakeLoop:
            def __init__(self):
                self.current_time = 100.0

            def time(self):
                return self.current_time

        class ImmediateGate:
            async def acquire(self, work_type):
                fake_loop.current_time = current_time_after_admission
                return ticket

        class Ticket:
            def __init__(self):
                self.released = False

            def release(self):
                self.released = True

        fake_loop = FakeLoop()
        ticket = Ticket()
        gate = ImmediateGate()
        writer = FakeWriter()
        reader = StalledReader(FRAME_MAGIC + b"\x01")
        timeouts = []
        original_wait_for = asyncio.wait_for

        async def immediate_timeout_read(_reader, _read_limit):
            raise asyncio.TimeoutError()

        async def tracked_wait_for(awaitable, timeout):
            timeouts.append(timeout)
            if len(timeouts) == 1:
                return await original_wait_for(awaitable, timeout)
            await awaitable

        with (
            patch.object(socket_transport, "admission_gate", return_value=gate),
            patch.object(socket_transport, "SOCKET_CLIENT_READ_TIMEOUT_SECONDS", 0.5),
            patch.object(
                socket_transport, "_read_socket_payload", immediate_timeout_read
            ),
            patch.object(asyncio, "get_running_loop", lambda: fake_loop),
            patch.object(asyncio, "wait_for", tracked_wait_for),
        ):
            task = socket_transport.handle_socket_client(reader, writer)
            await task

        response = response_json(writer)
        return response, timeouts, ticket, writer

    async def test_socket_frame_read_uses_remaining_admission_deadline(self):
        response, timeouts, ticket, writer = await self.run_socket_deadline_case(100.45)

        self.assertEqual(response["code"], "socket_read_timeout")
        self.assertEqual(len(timeouts), 2)
        self.assertGreater(timeouts[1], 0)
        self.assertLess(timeouts[1], 0.1)
        self.assertTrue(ticket.released)
        self.assertTrue(writer.closed)

    async def test_socket_frame_read_rejects_nonpositive_remaining_deadline(self):
        response, timeouts, ticket, writer = await self.run_socket_deadline_case(100.6)

        self.assertEqual(response["code"], "socket_read_timeout")
        self.assertEqual(len(timeouts), 2)
        self.assertLessEqual(timeouts[1], 0)
        self.assertTrue(ticket.released)
        self.assertTrue(writer.closed)

    async def test_socket_admission_deadline_rejects_before_gate_acquisition(self):
        class Context:
            def __init__(self):
                self.finished = []

            def register_tool_call(self, _name):
                return "socket-call", None

            def finish_tool_call(self, call_id):
                self.finished.append(call_id)

        class NeverAcquiredGate:
            async def acquire(self, _name):
                raise AssertionError("admission gate must not be acquired")

        context = Context()
        writer = FakeWriter()
        payload = encode_frame(json.dumps({"text": "hello"}).encode())
        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", context),
            patch.object(
                socket_transport, "admission_gate", return_value=NeverAcquiredGate()
            ),
            patch.object(socket_transport, "SOCKET_CLIENT_READ_TIMEOUT_SECONDS", 0),
        ):
            await socket_transport.handle_socket_client(FakeReader(payload), writer)

        response = response_json(writer)
        self.assertEqual(response["code"], "socket_admission_timeout")
        self.assertEqual(context.finished, ["socket-call"])
        self.assertTrue(writer.closed)

    async def test_socket_admission_timeout_after_waiting_for_gate(self):
        class Context:
            def __init__(self):
                self.finished = []

            def register_tool_call(self, _name):
                return "socket-call", None

            def finish_tool_call(self, call_id):
                self.finished.append(call_id)

        class SlowGate:
            async def acquire(self, _name):
                await asyncio.sleep(1)

        context = Context()
        writer = FakeWriter()
        payload = encode_frame(json.dumps({"text": "hello"}).encode())
        with (
            patch.object(socket_transport, "DEFAULT_SERVICES", context),
            patch.object(socket_transport, "admission_gate", return_value=SlowGate()),
            patch.object(socket_transport, "SOCKET_CLIENT_READ_TIMEOUT_SECONDS", 0.01),
        ):
            await socket_transport.handle_socket_client(FakeReader(payload), writer)

        response = response_json(writer)
        self.assertEqual(response["code"], "socket_admission_timeout")
        self.assertEqual(context.finished, ["socket-call"])
        self.assertTrue(writer.closed)

    async def test_read_timeout_response_disconnect_does_not_escape_handler(self):
        class BrokenWriter(FakeWriter):
            async def drain(self):
                raise ConnectionResetError("closed peer")

        gate = BoundedAdmissionGate(max_active=1, max_queued=0)
        writer = BrokenWriter()
        reader = StalledReader(FRAME_MAGIC + b"\x01")
        with (
            patch.object(socket_transport, "admission_gate", return_value=gate),
            patch.object(socket_transport, "SOCKET_CLIENT_READ_TIMEOUT_SECONDS", 0.01),
        ):
            await socket_transport.handle_socket_client(reader, writer)

        self.assertEqual(gate._active, 0)
        self.assertTrue(writer.closed)

    async def test_error_response_disconnect_does_not_escape_handler(self):
        class BrokenWriter(FakeWriter):
            def __init__(self):
                super().__init__()
                self.wait_closed_called = False

            async def drain(self):
                raise ConnectionResetError("closed peer")

            async def wait_closed(self):
                self.wait_closed_called = True
                raise ConnectionResetError("closed peer")

        gate = BoundedAdmissionGate(max_active=1, max_queued=0)
        writer = BrokenWriter()
        with patch.object(socket_transport, "admission_gate", return_value=gate):
            await socket_transport.handle_socket_client(FakeReader(b"bad"), writer)

        self.assertEqual(gate._active, 0)
        self.assertTrue(writer.closed)
        self.assertTrue(writer.wait_closed_called)

    async def test_socket_response_includes_compact_summary(self):
        payload = encode_frame(
            json.dumps({"label": "socket-summary", "text": "hello"}).encode()
        )
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result(
                    "cap_socket_summary", "socket-summary", 1, 5
                )
            ),
        ):
            writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertEqual(response["summary"]["schema_version"], 1)
        self.assertEqual(response["summary"]["status"], "captured")
        self.assertNotIn("previews", response["summary"])

    async def test_socket_dispatch_uses_capture_registration_and_preserves_ingest_metadata(
        self,
    ):
        payload = encode_socket_request(
            {
                "label": "registered-socket-capture",
                "text": "first line\nsecond line",
                "content_type": "text",
                "truncated": True,
                "original_byte_size": 40,
                "command_exit_code": 7,
                "timed_out": True,
                "duration_ms": 12.5,
                "structured_metrics": {"rows": 2},
            }
        )
        expected_result = self.capture_tool_result(
            "cap_registered_socket",
            "registered-socket-capture",
            2,
            len("first line\nsecond line"),
            truncated=True,
            original_byte_size=40,
            command_exit_code=7,
            timed_out=True,
            duration_ms=12.5,
            structured_metrics={"rows": 2},
        )
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(return_value=expected_result),
        ) as offload:
            writer = await self.run_handler(encode_frame(payload))

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["line_count"], 2)
        self.assertEqual(response["byte_size"], len("first line\nsecond line"))
        summary = response["summary"]
        self.assertEqual(summary["source"], "socket")
        self.assertTrue(summary["truncated"])
        self.assertEqual(summary["original_byte_size"], 40)
        self.assertEqual(summary["exit_code"], 7)
        self.assertTrue(summary["timed_out"])
        self.assertEqual(summary["duration_ms"], 12.5)
        self.assertEqual(summary["structured_metrics"], {"rows": 2})
        self.assertIs(
            offload.await_args.args[0],
            get_socket_tool_binding().function,
        )
        self.assertEqual(offload.await_args.args[1], "first line\nsecond line")
        self.assertEqual(
            offload.await_args.kwargs,
            {
                "label": "registered-socket-capture",
                "content_type": "text",
                "structured_metrics": {"rows": 2},
                "__ingest_metadata": {
                    "source": "socket",
                    "duration_ms": 12.5,
                    "truncated": True,
                    "original_byte_size": 40,
                    "command_exit_code": 7,
                    "timed_out": True,
                    "command_cancelled": False,
                    "cleanup_confirmed": None,
                },
            },
        )

    async def test_socket_capture_error_retains_cli_command_outcome(self):
        server.engine.max_buffer_bytes = 512
        payload = encode_socket_request(
            {
                "label": "L" * 600,
                "text": "command output",
                "command_exit_code": 9,
                "timed_out": False,
                "duration_ms": 4.5,
                "command_cancelled": True,
                "cleanup_confirmed": False,
            }
        )

        writer = await self.run_handler(encode_frame(payload))

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "capture_failed")
        self.assertEqual(response["command_status"], "cancelled")
        self.assertEqual(response["capture_status"], "failed")
        self.assertEqual(response["exit_code"], 9)
        self.assertEqual(response["duration_ms"], 4.5)
        self.assertFalse(response["cleanup_confirmed"])
        self.assertIn("exceeding the 512-byte buffer limit", response["capture_error"])

    async def test_socket_request_adapter_preserves_protocol_error(self):
        payload = encode_socket_request({"label": "invalid-adapter", "text": "hello"})
        binding = SimpleNamespace(
            name="capture_text",
            admission_lane="socket",
            request_adapter=Mock(
                side_effect=socket_transport.SocketRequestError(
                    "invalid mapped request"
                )
            ),
            response_adapter=Mock(),
            function=Mock(),
        )
        writer = FakeWriter()
        with patch.object(
            socket_transport,
            "get_socket_tool_binding",
            return_value=binding,
        ):
            await socket_transport.handle_socket_client(
                FakeReader(encode_frame(payload)), writer
            )

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "invalid_socket_payload")
        self.assertEqual(response["message"], "invalid mapped request")
        binding.request_adapter.assert_called_once()
        binding.function.assert_not_called()

    async def test_socket_response_bounds_long_command_label(self):
        long_label = "x" * 10_000
        payload = encode_frame(
            json.dumps({"label": long_label, "text": "hello"}).encode()
        )
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result(
                    "cap_long_label", long_label, 1, 5
                )
            ),
        ):
            writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertLessEqual(
            len(response["label"].encode("utf-8")),
            response_budgets.SUMMARY_LABEL_MAX_BYTES,
        )
        self.assertTrue(response["summary"]["label_truncated"])
        self.assertLessEqual(
            len(json.dumps(response).encode("utf-8")),
            3 * response_budgets.SUMMARY_LABEL_MAX_BYTES,
        )

    async def test_socket_byte_metrics_count_framed_request_and_response(self):
        original_metrics = socket_transport.METRICS
        metrics = LocalMetrics(enabled=True)
        socket_transport.METRICS = metrics
        try:
            payload = encode_frame(
                json.dumps({"label": "socket-metrics", "text": "hello"}).encode()
            )
            with patch.object(
                server,
                "to_thread",
                new=AsyncMock(
                    return_value=self.capture_tool_result(
                        "cap_socket_metrics", "socket-metrics", 1, 5
                    )
                ),
            ):
                writer = await self.run_handler(payload)
        finally:
            socket_transport.METRICS = original_metrics

        counters = metrics.snapshot()["bytes"]
        self.assertEqual(counters["socket_request_bytes"], len(payload))
        self.assertEqual(counters["socket_response_bytes"], len(writer.writes[0]))

    async def test_json_payload_is_reassembled_across_socket_reads(self):
        payload = encode_frame(
            json.dumps({"label": "chunked", "text": "complete payload"}).encode()
        )
        writer = FakeWriter()
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result("cap_chunked", "chunked", 1, 16)
            ),
        ):
            await socket_transport.handle_socket_client(
                ChunkedReader(payload[:7], payload[7:]),
                writer,
            )

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["label"], "chunked")

    async def test_escape_heavy_payload_within_capture_limit_is_accepted(self):
        socket_transport.engine.max_buffer_bytes = 100_000
        text = "\x00" * socket_transport.engine.max_buffer_bytes
        payload = encode_frame(json.dumps({"label": "escaped", "text": text}).encode())
        self.assertGreater(
            len(payload),
            socket_transport.engine.max_buffer_bytes
            + socket_transport.SOCKET_PAYLOAD_OVERHEAD,
        )
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result(
                    "cap_escaped",
                    "escaped",
                    1,
                    socket_transport.engine.max_buffer_bytes,
                )
            ),
        ):
            writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["label"], "escaped")

    async def test_oversized_payload_is_rejected_across_socket_reads(self):
        payload = encode_frame(
            b"x"
            * (
                socket_transport.engine.max_buffer_bytes
                * socket_transport.SOCKET_JSON_MAX_EXPANSION
                + socket_transport.SOCKET_PAYLOAD_OVERHEAD
                + 1
            )
        )
        writer = FakeWriter()

        await socket_transport.handle_socket_client(
            ChunkedReader(payload[:128], payload[128:]),
            writer,
        )

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        enforced_limit = (
            socket_transport.engine.max_buffer_bytes
            * socket_transport.SOCKET_JSON_MAX_EXPANSION
            + socket_transport.SOCKET_PAYLOAD_OVERHEAD
        )
        self.assertEqual(
            response["message"],
            f"CLI payload exceeds the {enforced_limit:,}-byte socket payload limit",
        )

    async def test_socket_byte_metrics_count_consumed_rejected_request_bytes(self):
        original_metrics = socket_transport.METRICS
        metrics = LocalMetrics(enabled=True)
        socket_transport.METRICS = metrics
        try:
            oversized = encode_frame(
                b"x"
                * (
                    socket_transport.engine.max_buffer_bytes
                    * socket_transport.SOCKET_JSON_MAX_EXPANSION
                    + socket_transport.SOCKET_PAYLOAD_OVERHEAD
                    + 1
                )
            )
            await self.run_handler(oversized)
            truncated_header = FRAME_MAGIC + b"\x01\x00"
            await self.run_handler(truncated_header)
        finally:
            socket_transport.METRICS = original_metrics

        self.assertEqual(
            metrics.snapshot()["bytes"]["socket_request_bytes"],
            FRAME_HEADER_SIZE + len(truncated_header),
        )

    async def test_ingest_is_offloaded_from_event_loop(self):
        payload = encode_frame(
            encode_socket_request({"label": "offload-test", "text": "hello"})
        )
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result(
                    "cap_offload", "offload-test", 1, 5
                )
            ),
        ) as offload:
            await self.run_handler(payload)

        self.assertEqual(offload.await_count, 1)
        registered_handler = offload.await_args.args[0]
        self.assertIs(registered_handler, get_socket_tool_binding().function)
        self.assertEqual(offload.await_args.args[1], "hello")
        self.assertEqual(
            offload.await_args.kwargs,
            {
                "label": "offload-test",
                "content_type": "auto",
                "structured_metrics": {},
                "__ingest_metadata": {
                    "source": "socket",
                    "duration_ms": None,
                    "truncated": False,
                    "original_byte_size": None,
                    "command_exit_code": None,
                    "timed_out": False,
                    "command_cancelled": False,
                    "cleanup_confirmed": None,
                },
            },
        )

    async def test_oversized_payload_returns_error_response(self):
        payload = encode_frame(
            b"x"
            * (
                socket_transport.engine.max_buffer_bytes
                * socket_transport.SOCKET_JSON_MAX_EXPANSION
                + socket_transport.SOCKET_PAYLOAD_OVERHEAD
                + 1
            )
        )

        writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "socket_request_failed")
        self.assertIn("exceeds", response["message"])
        self.assertTrue(writer.closed)

    async def test_empty_payload_returns_success_response(self):
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result("cap_empty", "CLI pipe", 0, 0)
            ),
        ):
            writer = await self.run_handler(encode_frame(b""))

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["label"], "CLI pipe")
        self.assertEqual(response["line_count"], 0)
        self.assertEqual(response["byte_size"], 0)
        self.assertTrue(writer.writes)
        self.assertTrue(writer.closed)

    async def test_malformed_payload_falls_back_to_plain_text(self):
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result("cap_plain", "CLI pipe", 1, 8)
            ),
        ):
            writer = await self.run_handler(encode_frame(b"not-json"))

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(response["label"], "CLI pipe")

    async def test_unknown_request_fields_are_ignored(self):
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result(
                    "cap_unknown_field", "known-label", 1, 7
                )
            ),
        ) as offload:
            writer = await self.run_handler(
                encode_frame(
                    json.dumps(
                        {
                            "text": "payload",
                            "label": "known-label",
                            "future_field": "ignored",
                        }
                    ).encode()
                )
            )

        self.assertEqual(response_json(writer)["status"], "ok")
        self.assertEqual(offload.await_args.args[1], "payload")
        self.assertEqual(offload.await_args.kwargs["label"], "known-label")

    async def test_legacy_v1_request_without_text_defaults_to_empty_string(self):
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(
                return_value=self.capture_tool_result(
                    "cap_legacy_empty", "missing-text", 0, 0
                )
            ),
        ) as offload:
            writer = await self.run_handler(encode_frame(b'{"label":"missing-text"}'))

        response = response_json(writer)
        self.assertEqual(response["status"], "ok")
        self.assertEqual(offload.await_args.args[1], "")
        self.assertEqual(offload.await_args.kwargs["label"], "missing-text")

    async def test_ingest_failure_returns_error_response(self):
        with patch.object(
            server,
            "to_thread",
            new=AsyncMock(side_effect=ValueError("invalid capture")),
        ):
            writer = await self.run_handler(
                encode_frame(json.dumps({"text": "payload"}).encode())
            )

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "socket_request_failed")
        self.assertIn("invalid capture", response["message"])

    async def test_invalid_original_size_returns_error_without_retaining_capture(self):
        original_metrics = socket_transport.METRICS
        original_engine_metrics = socket_transport.engine.metrics
        metrics = LocalMetrics(enabled=True)
        socket_transport.METRICS = metrics
        socket_transport.engine.metrics = metrics
        try:
            payload = encode_frame(
                json.dumps(
                    {
                        "text": "payload",
                        "truncated": True,
                        "original_byte_size": "not-an-integer",
                    }
                ).encode()
            )
            writer = await self.run_handler(payload)
        finally:
            socket_transport.METRICS = original_metrics
            socket_transport.engine.metrics = original_engine_metrics

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "invalid_socket_payload")
        self.assertIn("original_byte_size", response["message"])
        self.assertEqual(socket_transport.engine._captures, {})
        self.assertEqual(metrics.snapshot()["events"]["captures"], 0)

    async def test_invalid_socket_metrics_return_error_without_capturing_envelope(self):
        payload = encode_frame(
            json.dumps(
                {
                    "label": "invalid-metrics",
                    "text": "payload",
                    "structured_metrics": ["not", "an", "object"],
                }
            ).encode()
        )

        writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "invalid_socket_payload")
        self.assertIn("structured_metrics", response["message"])
        self.assertEqual(socket_transport.engine._captures, {})

    async def test_oversized_socket_metrics_return_typed_payload_error(self):
        payload = encode_frame(
            json.dumps(
                {
                    "text": "payload",
                    "structured_metrics": {"value": "x" * (16 * 1024)},
                }
            ).encode()
        )

        writer = await self.run_handler(payload)

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "invalid_socket_payload")
        self.assertIn("structured_metrics exceeds", response["message"])
        self.assertEqual(socket_transport.engine._captures, {})

    async def test_non_object_json_payload_returns_error_without_capturing(self):
        writer = await self.run_handler(encode_frame(b"[]"))

        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "invalid_socket_payload")
        self.assertIn("JSON object", response["message"])
        self.assertEqual(socket_transport.engine._captures, {})

    async def test_truncated_frame_returns_error_response(self):
        writer = await self.run_handler(FRAME_MAGIC + b"\x01\x00")
        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "socket_request_failed")
        self.assertIn("truncated socket frame", response["message"])

    async def test_unsupported_frame_version_returns_error_response(self):
        writer = await self.run_handler(FRAME_MAGIC + b"\x02\x00\x00\x00\x00")
        response = response_json(writer)
        self.assertEqual(response["status"], "error")
        self.assertEqual(response["code"], "socket_request_failed")
        self.assertIn("unsupported frame version", response["message"])
