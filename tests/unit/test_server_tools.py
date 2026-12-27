"""Split server contract tests."""

import asyncio
import json
import math
import os
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from pydantic import ValidationError

import ephemeral_buffer_mcp
import ephemeral_buffer_mcp.admission as admission
import ephemeral_buffer_mcp.config as config
import ephemeral_buffer_mcp.tool_response as tool_response
from ephemeral_buffer_mcp.mcp_response import (
    DEFAULT_MCP_RESPONSE_BUDGET_POLICY,
    call_tool_result_bytes,
)
from ephemeral_buffer_mcp.capture_utils import BoundedCommandResult
from ephemeral_buffer_mcp.config import load_settings
from ephemeral_buffer_mcp.metrics import LocalMetrics
from ephemeral_buffer_mcp.schema_versions import (
    CAPTURE_SUMMARY_SCHEMA_VERSION,
    CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
    TOOL_RESPONSE_SCHEMA_VERSION,
)

from tests.unit.server_test_helpers import (
    CAPTURE_SUMMARY_BASE_KEYS,
    mcp_result_payload,
    mcp_result_text,
    settings_with_environment,
)

import ephemeral_buffer_mcp.mcp_transport as mcp_transport
import ephemeral_buffer_mcp.server as server
import ephemeral_buffer_mcp.socket_transport as socket_transport
import ephemeral_buffer_mcp.tools.capture as capture_tools
import ephemeral_buffer_mcp.tools.configuration as configuration_tools
import ephemeral_buffer_mcp.tools.diagnostics as diagnostics_tools
import ephemeral_buffer_mcp.tools.execution as execution_tools
import ephemeral_buffer_mcp.tools.formatting as formatting_tools
import ephemeral_buffer_mcp.tools.instrumentation as instrumentation_tools
import ephemeral_buffer_mcp.tools.retrieval as retrieval_tools
import ephemeral_buffer_mcp.tools.search as search_tools
import ephemeral_buffer_mcp.transport_bindings as transport_bindings
from ephemeral_buffer_mcp.admission import (
    AdmissionBusyError,
    AdmissionMetrics,
    BoundedAdmissionGate,
    admission_snapshot,
)
from ephemeral_buffer_mcp.tool_response import _query_marker_line
from ephemeral_buffer_mcp.tool_response import neutral_result_bytes
from ephemeral_buffer_mcp.tools.payloads import PAYLOAD_SCHEMA_VERSIONS
from ephemeral_buffer_mcp.tools.registry import (
    get_tool_categories,
    get_tool_names,
    get_tool_registration,
    register_tool,
)
from ephemeral_buffer_mcp.tools.request_context import RequestContext, request_context
from ephemeral_buffer_mcp.transport_bindings import (
    MCPToolBinding,
    get_mcp_tool_binding,
    get_socket_tool_binding,
)
from ephemeral_buffer_mcp.response_budgets import ResponseBudget, ResponseBudgetPolicy


class TestServerTools(unittest.TestCase):
    def build_mcp_adapter(
        self,
        function,
        name,
        category,
        *,
        structured_result_factory=None,
        result_policy=None,
        payload_model=None,
        payload_schema_version=None,
        response_fitter=None,
        service_context=None,
    ):
        adapters = {}

        def capture_registered_tool(_app, adapter, *, name, **_kwargs):
            adapters[name] = adapter

        with patch.object(
            mcp_transport,
            "_register_mcpserver_tool",
            side_effect=capture_registered_tool,
        ):
            existing_binding = get_mcp_tool_binding(name)
            binding = MCPToolBinding(
                admission_lane=existing_binding.admission_lane,
                response_fitter=response_fitter,
                legacy_error_code=existing_binding.legacy_error_code,
            )
            mcp_transport._register_mcp_tool_for_app(
                None,
                function,
                name,
                category,
                structured_result_factory,
                service_context or server.DEFAULT_SERVICES,
                binding,
                result_policy=result_policy,
                payload_model=payload_model,
                payload_schema_version=payload_schema_version,
            )
        return adapters[name]

    async def call_mcp_tool_inline(self, name, arguments):
        """Exercise the registered response adapter with deterministic inline work."""

        async def run_inline(
            _ticket,
            function,
            /,
            *args,
            _service_context=None,
            _call_id=None,
            **kwargs,
        ):
            return function(*args, **kwargs)

        with patch.object(mcp_transport, "_run_admitted_thread", new=run_inline):
            return await mcp_transport.mcp.call_tool(name, arguments)

    def test_package_exports_the_supported_embedding_api(self):
        self.assertIn("Python embedding API", ephemeral_buffer_mcp.__doc__)
        self.assertIs(ephemeral_buffer_mcp.create_mcp_server, server.create_mcp_server)
        self.assertIs(
            ephemeral_buffer_mcp.create_service_context, server.create_service_context
        )
        self.assertEqual(
            ephemeral_buffer_mcp.__all__,
            ["create_mcp_server", "create_service_context"],
        )
        with self.assertRaises(AttributeError):
            ephemeral_buffer_mcp.not_a_public_name

    def setUp(self):
        server.engine.clear("all")
        self.original_limit = server.engine.max_buffer_bytes
        self.original_index_limit = server.engine.max_indexed_chunks
        self.original_model = server.engine._semantic_index.embedding_model
        server.engine._semantic_index.embedding_model = type(
            "TestEmbedding",
            (),
            {"embed": lambda _self, texts: [[0.0] * 384 for _ in texts]},
        )()

    def tearDown(self):
        server.engine.max_buffer_bytes = self.original_limit
        server.engine.max_indexed_chunks = self.original_index_limit
        server.engine._semantic_index.embedding_model = self.original_model
        server.engine.clear("all")

    def test_service_context_start_starts_embedding_warmup(self):
        with patch.object(server.engine, "start_embedding_warmup") as warmup:
            server.DEFAULT_SERVICES.start()

        warmup.assert_called_once_with()

    def test_service_contexts_isolate_engines_metrics_and_snapshot_files(self):
        with tempfile.TemporaryDirectory() as directory:
            first_metrics = Path(directory) / "first-metrics.json"
            second_metrics = Path(directory) / "second-metrics.json"
            settings = settings_with_environment(EPHEMERAL_METRICS="1")
            first = server.create_service_context(
                settings,
                metrics_file=str(first_metrics),
                engine_options={"semantic_prefetch": False, "embedding_warmup": False},
            )
            second = server.create_service_context(
                settings,
                metrics_file=str(second_metrics),
                engine_options={"semantic_prefetch": False, "embedding_warmup": False},
            )
            try:
                self.assertIsNot(first.engine, second.engine)
                self.assertIsNot(first.metrics, second.metrics)
                self.assertIsNone(first._execution_manager)
                self.assertIsNone(second._execution_manager)

                with server._activate_service_context(first):
                    first_response = json.loads(
                        server.capture_text("first context output")
                    )
                with server._activate_service_context(second):
                    second_response = json.loads(
                        server.capture_text("second context output")
                    )

                first_capture_id = first_response["capture_id"]
                second_capture_id = second_response["capture_id"]
                self.assertEqual(
                    first.engine.get_slice_page(1, 1, capture_id=first_capture_id)[
                        "content"
                    ],
                    "first context output",
                )
                self.assertEqual(
                    second.engine.get_slice_page(1, 1, capture_id=second_capture_id)[
                        "content"
                    ],
                    "second context output",
                )
                self.assertIsNone(server.engine.get_capture(first_capture_id))

                app = server.create_mcp_server(first)
                tool_names = {tool.name for tool in asyncio.run(app.list_tools())}
                self.assertIn("capture_text", tool_names)
            finally:
                first.close()
                second.close()

            self.assertTrue(first_metrics.is_file())
            self.assertTrue(second_metrics.is_file())

    def test_service_context_replaces_and_cleans_private_state_directory(self):
        settings = settings_with_environment(
            EPHEMERAL_EXECUTION_STATE_DIR="",
            EPHEMERAL_SESSION_ID="",
            EPHEMERAL_SOCKET_PATH="",
            EPHEMERAL_METRICS="0",
        )
        self.assertEqual(
            settings.identity.state_source,
            "process:private temporary directory",
        )

        context = server.create_service_context(
            settings,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        state_dir = context.settings.identity.state_dir
        self.assertNotEqual(state_dir, settings.identity.state_dir)
        os.mkdir(state_dir, 0o700)

        context.close()
        context.close()

        self.assertFalse(os.path.exists(state_dir))

    def test_service_context_validates_and_expands_state_directory(self):
        settings = settings_with_environment(
            EPHEMERAL_EXECUTION_STATE_DIR="",
            EPHEMERAL_SESSION_ID="",
            EPHEMERAL_SOCKET_PATH="",
            EPHEMERAL_METRICS="0",
        )
        for invalid in ("relative-state", ":memory:"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(
                    ValueError,
                    "state_dir must be an absolute filesystem path",
                ):
                    server.create_service_context(
                        settings,
                        state_dir=invalid,
                        engine_options={
                            "semantic_prefetch": False,
                            "embedding_warmup": False,
                        },
                    )

        with tempfile.TemporaryDirectory() as directory:
            expanded_state_dir = os.path.join(directory, "expanded-state")
            with patch.object(
                config.os.path,
                "expanduser",
                return_value=expanded_state_dir,
            ):
                context = server.create_service_context(
                    settings,
                    state_dir="~/state",
                    engine_options={
                        "semantic_prefetch": False,
                        "embedding_warmup": False,
                    },
                )
            try:
                self.assertEqual(
                    context.settings.identity.state_dir,
                    expanded_state_dir,
                )
                self.assertFalse(os.path.exists(expanded_state_dir))
            finally:
                context.close()

    def test_lazy_execution_manager_proxy_forwards_to_default_context(self):
        manager = SimpleNamespace(probe="forwarded")
        with patch.object(server.DEFAULT_SERVICES, "_execution_manager", manager):
            self.assertEqual(server.execution_manager.probe, "forwarded")

    def test_tool_instrumentation_logs_content_free_lifecycle(self):
        with patch.object(instrumentation_tools, "log_event") as log:

            @instrumentation_tools._instrument_tool("probe_tool")
            def successful_tool(query):
                return f"result for {query}"

            self.assertEqual(successful_tool("secret query"), "result for secret query")
            self.assertEqual(
                [call.args[2] for call in log.call_args_list],
                ["mcp_tool_started", "mcp_tool_completed"],
            )
            completed = log.call_args_list[1].kwargs
            self.assertEqual(completed["tool"], "probe_tool")
            self.assertTrue(completed["success"])
            self.assertIsInstance(completed["duration_ms"], float)
            self.assertNotIn("secret query", str(log.call_args_list))

            log.reset_mock()

            @instrumentation_tools._instrument_tool("result_failure_tool")
            def result_failure_tool():
                return "Error: invalid request"

            self.assertEqual(result_failure_tool(), "Error: invalid request")
            self.assertEqual(
                [call.args[2] for call in log.call_args_list],
                ["mcp_tool_started", "mcp_tool_result_failed", "mcp_tool_completed"],
            )
            result_failure = log.call_args_list[1].kwargs
            self.assertEqual(result_failure["failure_category"], "validation")
            self.assertNotIn("invalid request", str(log.call_args_list))

            log.reset_mock()

            @instrumentation_tools._instrument_tool("failing_tool")
            def failing_tool():
                raise RuntimeError("private failure")

            with self.assertRaisesRegex(RuntimeError, "private failure"):
                failing_tool()
            self.assertEqual(
                [call.args[2] for call in log.call_args_list],
                ["mcp_tool_started", "mcp_tool_failed"],
            )
            failed = log.call_args_list[1].kwargs
            self.assertEqual(failed["error_type"], "RuntimeError")
            self.assertNotIn("private failure", str(log.call_args_list))

    def test_mcp_tool_instrumentation_persists_snapshot_after_cancellation(self):
        cancel_event = threading.Event()
        metrics = LocalMetrics(enabled=True)

        with (
            patch.object(instrumentation_tools, "active_metrics", return_value=metrics),
            patch.object(
                instrumentation_tools,
                "current_request_cancel_event",
                return_value=cancel_event,
            ),
            patch.object(
                instrumentation_tools, "write_metrics_snapshot"
            ) as write_snapshot,
        ):

            @instrumentation_tools._instrument_tool("cancelled_probe")
            def cancelled_probe():
                cancel_event.set()
                return "completed after cancellation"

            with request_context(RequestContext(transport="mcp")):
                self.assertEqual(cancelled_probe(), "completed after cancellation")

        write_snapshot.assert_called_once_with()

    def test_failure_classifiers_cover_content_free_categories(self):
        self.assertEqual(
            instrumentation_tools._classify_failure_text("deadline exceeded"), "timeout"
        )
        self.assertEqual(
            instrumentation_tools._classify_failure_text("socket reset"), "socket"
        )
        self.assertEqual(
            instrumentation_tools._classify_failure_text("embedding unavailable"),
            "embedding",
        )
        self.assertEqual(
            instrumentation_tools._classify_failure_text("capture evicted"), "eviction"
        )
        self.assertEqual(
            instrumentation_tools._classify_failure_text("invalid request"),
            "validation",
        )
        self.assertEqual(
            instrumentation_tools._classify_failure_text("unexpected detail"), "other"
        )

        class EvictedError(RuntimeError):
            pass

        self.assertEqual(
            instrumentation_tools._classify_tool_exception("probe", EvictedError(), {}),
            "eviction",
        )
        self.assertEqual(
            instrumentation_tools._classify_tool_exception(
                "probe", ConnectionError(), {}
            ),
            "socket",
        )
        self.assertEqual(
            instrumentation_tools._classify_tool_exception("probe", ValueError(), {}),
            "validation",
        )
        self.assertEqual(
            instrumentation_tools._classify_tool_exception(
                "search_capture", ValueError(), {"mode": "semantic"}
            ),
            "embedding",
        )

    def test_tool_instrumentation_records_content_free_failure_categories(self):
        original_metrics = server.METRICS
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        try:

            @instrumentation_tools._instrument_tool("validation_probe")
            def validation_probe():
                return "Error: invalid private request"

            @instrumentation_tools._instrument_tool("execute_and_capture")
            def timeout_probe():
                return json.dumps({"status": "failed", "timed_out": True})

            @instrumentation_tools._instrument_tool("exception_probe")
            def exception_probe():
                raise TimeoutError("private timeout detail")

            @instrumentation_tools._instrument_tool("search_capture")
            def positional_search_probe(query: str, mode: str = "bm25"):
                raise ValueError("private validation failure")

            @instrumentation_tools._instrument_tool("get_capture_summary")
            def retrieval_probe():
                return json.dumps({"status": "ok", "timed_out": True})

            @instrumentation_tools._instrument_tool("start_execution")
            def partial_execution_probe():
                return json.dumps(
                    {
                        "status": "ok",
                        "execution_status": "partial",
                        "phases": [
                            {
                                "status": "failed",
                                "result": {"timed_out": True},
                            }
                        ],
                    }
                )

            self.assertTrue(validation_probe().startswith("Error:"))
            self.assertIn('"timed_out": true', timeout_probe())
            with self.assertRaisesRegex(TimeoutError, "private timeout detail"):
                exception_probe()
            with self.assertRaisesRegex(ValueError, "private validation failure"):
                positional_search_probe("private query", "bm25")
            self.assertIn('"timed_out": true', retrieval_probe())
            self.assertIn('"execution_status": "partial"', partial_execution_probe())
        finally:
            server.METRICS = original_metrics

        snapshot = metrics.snapshot()
        self.assertEqual(
            snapshot["tools"]["validation_probe"]["failure_categories"]["validation"],
            1,
        )
        self.assertEqual(
            snapshot["tools"]["execute_and_capture"]["failure_categories"]["timeout"],
            1,
        )
        self.assertEqual(
            snapshot["tools"]["exception_probe"]["failure_categories"]["timeout"],
            1,
        )
        self.assertEqual(
            snapshot["tools"]["search_capture"]["failure_categories"]["embedding"],
            0,
        )
        self.assertEqual(
            snapshot["tools"]["search_capture"]["failure_categories"]["validation"],
            1,
        )
        self.assertEqual(
            snapshot["tools"]["get_capture_summary"]["successes"],
            1,
        )
        self.assertEqual(
            snapshot["tools"]["get_capture_summary"]["failure_categories"]["timeout"],
            0,
        )
        self.assertEqual(
            snapshot["tools"]["start_execution"]["successes"],
            0,
        )
        self.assertEqual(
            snapshot["tools"]["start_execution"]["failure_categories"]["timeout"],
            1,
        )
        self.assertNotIn("private request", repr(snapshot))
        self.assertNotIn("private timeout detail", repr(snapshot))

    def test_mcp_validation_failures_are_measured_at_the_boundary(self):
        original_metrics = server.METRICS
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        try:

            async def call_with_missing_required_argument():
                await mcp_transport.mcp.call_tool("capture_text", {})

            async def call_with_valid_argument():
                await mcp_transport.mcp.call_tool(
                    "capture_text",
                    {"content": "valid validation-boundary probe"},
                )

            with self.assertRaises(Exception):
                asyncio.run(call_with_missing_required_argument())
            asyncio.run(call_with_valid_argument())
        finally:
            server.METRICS = original_metrics

        stats = metrics.snapshot()["tools"]["capture_text"]
        self.assertEqual(stats["calls"], 2)
        self.assertEqual(stats["successes"], 1)
        self.assertEqual(stats["failures"], 1)
        self.assertEqual(stats["failure_categories"]["validation"], 1)

    def test_registered_mcp_tools_use_async_worker_adapter(self):
        async def exercise():
            def blocking_probe():
                return "worker result"

            mcp_transport._register_mcp_tool_for_app(
                mcp_transport.mcp,
                blocking_probe,
                "blocking_probe",
                "diagnostics",
                None,
                server.DEFAULT_SERVICES,
                MCPToolBinding(),
                result_policy="legacy_text",
            )
            try:
                offload = AsyncMock(return_value="worker result")
                with patch.object(server, "to_thread", offload):
                    result = await mcp_transport.mcp.call_tool("blocking_probe", {})

                self.assertEqual(result.content[0].text, "worker result")
                self.assertEqual(
                    offload.await_args_list,
                    [
                        call(blocking_probe),
                        call(server._write_metrics_snapshot, server.DEFAULT_SERVICES),
                    ],
                )
            finally:
                mcp_transport.mcp.remove_tool("blocking_probe")

        asyncio.run(exercise())

    def test_admission_busy_responses_match_tool_return_shapes_and_reserved_lane(self):
        class BusyGate:
            async def acquire(self, work_type):
                raise AdmissionBusyError(work_type)

        async def exercise():
            adapters = {}
            for name, category, structured, result_policy in (
                (
                    "busy_retrieval_probe",
                    "retrieval",
                    True,
                    "structured_envelope",
                ),
                (
                    "busy_execution_probe",
                    "execution",
                    False,
                    "legacy_text",
                ),
                (
                    "busy_diagnostics_probe",
                    "diagnostics",
                    False,
                    "legacy_text",
                ),
                (
                    "get_buffer_stats",
                    "diagnostics",
                    False,
                    "legacy_text",
                ),
            ):
                factory = (
                    (
                        lambda: server.ToolResponseEnvelope(
                            status="ok", data={}, text="ok"
                        )
                    )
                    if structured
                    else None
                )

                adapters[name] = self.build_mcp_adapter(
                    lambda: "unused",
                    name,
                    category,
                    structured_result_factory=factory,
                    result_policy=result_policy,
                )

            for name, category in (
                ("busy_retrieval_probe", "mcp"),
                ("busy_execution_probe", "mcp"),
                ("busy_diagnostics_probe", "mcp"),
                ("get_buffer_stats", "diagnostics"),
            ):
                with patch.object(
                    mcp_transport, "admission_gate", return_value=BusyGate()
                ) as gate:
                    with patch.object(server, "log_event") as log_event:
                        result = await adapters[name]()
                gate.assert_called_once_with(category)
                self.assertTrue(result.is_error)
                payload = mcp_result_payload(result)
                self.assertEqual(payload["status"], "error")
                self.assertEqual(payload["error"]["code"], "server_busy")
                call_id = payload["error"]["details"]["call_id"]
                busy_event = next(
                    call
                    for call in log_event.call_args_list
                    if call.args[2] == "tool_call_rejected_busy"
                )
                self.assertEqual(call_id, busy_event.kwargs["call_id"])

        asyncio.run(exercise())

    def test_worker_adapter_propagates_context_and_retains_admission_after_cancellation(
        self,
    ):
        async def exercise():
            context_value = ContextVar("worker_context", default="missing")
            token = context_value.set("request-scope")
            try:
                self.assertEqual(
                    await server.to_thread(context_value.get), "request-scope"
                )
            finally:
                context_value.reset(token)

            gate = BoundedAdmissionGate(max_active=1, max_queued=0)
            ticket = await gate.acquire("blocking_probe")
            context = server.create_service_context(
                metrics_file=None,
                engine_options={"embedding_warmup": False, "semantic_prefetch": False},
            )
            self.addCleanup(context.close)
            call_id, cancellation_event = context.register_tool_call(
                "execute_and_capture"
            )
            cancel_token = server._REQUEST_CANCEL_EVENT.set(cancellation_event)
            started = threading.Event()
            finish = threading.Event()

            def blocking_work():
                started.set()
                finish.wait()
                return "finished"

            task = asyncio.create_task(
                server._run_admitted_thread(
                    ticket,
                    blocking_work,
                    _service_context=context,
                    _call_id=call_id,
                )
            )
            try:
                self.assertTrue(
                    await asyncio.to_thread(started.wait, 30),
                    "worker did not start before the deadline",
                )
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
                self.assertTrue(cancellation_event.is_set())
                ticket.release()
                self.assertEqual(admission_snapshot()["admission_active"], 1)
                self.assertFalse(context.wait_for_tool_calls(0))

                finish.set()
                self.assertTrue(
                    await asyncio.to_thread(context.wait_for_tool_calls, 30),
                    "service context did not finish the deferred worker call",
                )
                self.assertEqual(admission_snapshot()["admission_active"], 0)
            finally:
                finish.set()
                if not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
                server._REQUEST_CANCEL_EVENT.reset(cancel_token)

        with patch(
            "ephemeral_buffer_mcp.admission.ADMISSION_METRICS", AdmissionMetrics()
        ):
            asyncio.run(exercise())

    def test_service_context_tracks_deferred_work_and_close_callers(self):
        settings = settings_with_environment(EPHEMERAL_SHUTDOWN_GRACE_SECONDS="0.01")
        context = server.create_service_context(
            settings,
            metrics_file=None,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        call_id, cancellation_event = context.register_tool_call("execute_and_capture")
        future = Future()
        context.defer_tool_call_until(call_id, future)
        context.finish_tool_call(call_id)
        self.assertFalse(context.wait_for_tool_calls(0.001))
        future.set_result(None)
        self.assertTrue(context.wait_for_tool_calls(0))
        context.defer_tool_call_until("missing-call", Future())

        with context._lifecycle_lock:
            context._closing = True
        self.assertIsNone(context.register_tool_call("probe"))
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            _ = context.execution_manager
        with context._lifecycle_lock:
            context._closing = False

        active_call, active_cancel = context.register_tool_call("execute_and_capture")
        self.assertIsNotNone(active_call)
        closed = context.close()
        self.assertTrue(active_cancel.is_set())
        self.assertEqual(closed, context.last_shutdown_report)

    def test_service_context_close_preserves_engine_state(self):
        settings = settings_with_environment(EPHEMERAL_SHUTDOWN_GRACE_SECONDS="0.01")
        context = server.create_service_context(
            settings,
            metrics_file=None,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        capture = context.engine.ingest(
            "close lifecycle payload", label="close-lifecycle"
        )
        before_search = context.engine.search(
            "close lifecycle payload", mode="hybrid", capture_id=capture.capture_id
        )
        before_state = context.engine._get_capture_state(capture.capture_id)
        before_stats = context.engine.get_buffer_stats()

        self.assertEqual(before_search["status"], "ok")
        self.assertEqual(before_search["semantic_coverage"], "complete")
        self.assertGreater(before_search["match_count"], 0)
        self.assertEqual(before_state.semantic_index_state, "ready")
        self.assertIsNotNone(before_state.embeddings)
        self.assertEqual(before_stats["capture_count"], 1)
        self.assertGreater(before_stats["indexed_chunks"], 0)

        context.close()
        after_search = context.engine.search(
            "close lifecycle payload", mode="hybrid", capture_id=capture.capture_id
        )
        after_state = context.engine._get_capture_state(capture.capture_id)
        after_stats = context.engine.get_buffer_stats()

        self.assertEqual(after_search, before_search)
        self.assertEqual(after_state.semantic_index_state, "ready")
        self.assertIsNotNone(after_state.embeddings)
        self.assertIs(after_state.embeddings, before_state.embeddings)
        self.assertEqual(after_stats["capture_count"], before_stats["capture_count"])
        self.assertEqual(after_stats["indexed_chunks"], before_stats["indexed_chunks"])

    def test_concurrent_service_context_close_waits_for_first_close(self):
        context = server.create_service_context(
            metrics_file=None,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        close_started = threading.Event()
        second_waiting = threading.Event()
        finish_close = threading.Event()
        report = {"closed": True}
        original_wait = context._close_complete.wait

        def slow_close():
            close_started.set()
            finish_close.wait(timeout=2)
            context.last_shutdown_report = report
            return report

        def observe_second_wait(*args, **kwargs):
            second_waiting.set()
            return original_wait(*args, **kwargs)

        close_resources = Mock(side_effect=slow_close)
        with (
            patch.object(context, "_close_resources", close_resources),
            patch.object(
                context._close_complete, "wait", side_effect=observe_second_wait
            ),
        ):
            first_results = []
            second_results = []
            first = threading.Thread(
                target=lambda: first_results.append(context.close())
            )
            second = threading.Thread(
                target=lambda: second_results.append(context.close())
            )
            first.start()
            self.assertTrue(close_started.wait(timeout=1))
            second.start()
            try:
                self.assertTrue(second_waiting.wait(timeout=1))
                self.assertEqual(close_resources.call_count, 1)
                self.assertEqual(second_results, [])
            finally:
                finish_close.set()
                first.join(timeout=1)
                second.join(timeout=1)

        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        close_resources.assert_called_once_with()
        self.assertEqual(first_results, [report])
        self.assertEqual(second_results, [report])

    def test_concurrent_service_context_close_propagates_first_error(self):
        context = server.create_service_context(
            metrics_file=None,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        with patch.object(
            context, "_close_resources", side_effect=RuntimeError("close failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "close failed"):
                context.close()
            with self.assertRaisesRegex(RuntimeError, "close failed"):
                context.close()

    def test_context_bound_mcp_adapters_return_shutdown_and_busy_shapes(self):
        settings = settings_with_environment(EPHEMERAL_SHUTDOWN_GRACE_SECONDS="0.01")
        context = server.create_service_context(
            settings,
            metrics_file=None,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        app = server.create_mcp_server(context)

        class Ticket:
            def __init__(self):
                self.released = False

            def release(self):
                self.released = True

        class ClosingGate:
            def __init__(self):
                self.ticket = Ticket()

            async def acquire(self, _work_type):
                with context._lifecycle_lock:
                    context._closing = True
                return self.ticket

        async def exercise():
            with context._lifecycle_lock:
                context._closing = True
            structured = await app.call_tool(
                "capture_text", {"content": "shutdown probe"}
            )
            execution = await app.call_tool(
                "start_execution",
                {"phases": [{"name": "shutdown-probe", "command": "true"}]},
            )
            diagnostic = await app.call_tool("get_buffer_stats", {})
            shutdown_results = (structured, execution, diagnostic)
            for result in (structured, execution, diagnostic):
                self.assertTrue(result.is_error)
                payload = mcp_result_payload(result)
                self.assertEqual(
                    payload.get("status"),
                    "error",
                    result.model_dump(mode="json", by_alias=True),
                )
                self.assertEqual(
                    payload["error"]["code"],
                    "server_shutting_down",
                )
                self.assertIsInstance(payload["error"]["details"]["call_id"], str)

            race_results = []
            for name, arguments in (
                ("capture_text", {"content": "closing race"}),
                (
                    "start_execution",
                    {"phases": [{"name": "closing-race", "command": "true"}]},
                ),
                ("get_buffer_stats", {}),
            ):
                gate = ClosingGate()
                with context._lifecycle_lock:
                    context._closing = False
                with patch.object(mcp_transport, "admission_gate", return_value=gate):
                    result = await app.call_tool(name, arguments)
                self.assertTrue(result.is_error)
                self.assertTrue(gate.ticket.released)
                with context._lifecycle_lock:
                    context._closing = False
                payload = mcp_result_payload(result)
                race_results.append(result)
                self.assertEqual(payload["status"], "error")
                self.assertEqual(
                    payload["error"]["code"],
                    "server_shutting_down",
                )
                self.assertIsInstance(payload["error"]["details"]["call_id"], str)

            class FailingGate:
                async def acquire(self, _work_type):
                    raise RuntimeError("admission failed")

            with patch.object(
                mcp_transport, "admission_gate", return_value=FailingGate()
            ):
                with self.assertRaises(Exception) as raised:
                    await app.call_tool("get_buffer_stats", {})
            self.assertEqual(str(raised.exception.__cause__), "admission failed")
            self.assertEqual(context._active_tool_calls, {})
            return shutdown_results + tuple(race_results)

        try:
            with patch.object(server, "log_event") as log_event:
                rejection_results = asyncio.run(exercise())
            shutdown_log_ids = [
                call.kwargs["call_id"]
                for call in log_event.call_args_list
                if call.args[2] == "tool_call_rejected_shutdown"
            ]
            result_ids = [
                mcp_result_payload(result)["error"]["details"]["call_id"]
                for result in rejection_results
            ]
            self.assertCountEqual(result_ids, shutdown_log_ids)
        finally:
            with context._lifecycle_lock:
                context._closing = False
            context.close()

    def test_command_mcp_adapter_resets_request_cancellation_context(self):
        settings = settings_with_environment(EPHEMERAL_SHUTDOWN_GRACE_SECONDS="0.01")
        context = server.create_service_context(
            settings,
            metrics_file=None,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        app = server.create_mcp_server(context)
        from ephemeral_buffer_mcp.capture_utils import BoundedCommandResult

        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=BoundedCommandResult("ok\n", 0, False, 3, False),
        ):
            result = asyncio.run(
                app.call_tool("execute_and_capture", {"command": "echo ok"})
            )

        self.assertEqual(server._REQUEST_CANCEL_EVENT.get(), None)
        self.assertFalse(result.structured_content["data"]["command_cancelled"])
        context.close()

    def test_tool_registry_rejects_unknown_category(self):
        with self.assertRaisesRegex(ValueError, "unknown tool category"):
            register_tool(
                "invalid_category_probe",
                "unknown",
                result_policy="legacy_text",
            )

    def test_tool_registry_validates_result_and_payload_contract_metadata(self):
        with self.assertRaisesRegex(ValueError, "unknown tool result policy"):
            register_tool(
                "invalid_result_policy_probe", "retrieval", result_policy="other"
            )
        with self.assertRaisesRegex(ValueError, "unknown tool text policy"):
            register_tool(
                "invalid_text_policy_probe",
                "retrieval",
                result_policy="structured_envelope",
                text_policy="other",
            )
        with self.assertRaisesRegex(ValueError, "must be registered together"):
            register_tool(
                "incomplete_payload_contract_probe",
                "retrieval",
                result_policy="structured_envelope",
                payload_model=object(),
            )
        with self.assertRaisesRegex(ValueError, "positive integer"):
            register_tool(
                "invalid_payload_version_probe",
                "retrieval",
                result_policy="structured_envelope",
                payload_model=object(),
                payload_schema_version=True,
            )
        with self.assertRaisesRegex(ValueError, "require the structured_envelope"):
            register_tool(
                "legacy_payload_contract_probe",
                "retrieval",
                result_policy="legacy_text",
                payload_model=object(),
                payload_schema_version=1,
            )
        with self.assertRaisesRegex(
            ValueError, "factories require the structured_envelope"
        ):
            register_tool(
                "legacy_structured_factory_probe",
                "retrieval",
                result_policy="legacy_text",
                structured_result_factory=lambda: None,
            )

    def test_tool_registry_carries_transport_policy_and_socket_entrypoint(self):
        capture_registration = get_tool_registration("capture_text")
        socket_binding = get_socket_tool_binding()
        self.assertEqual(socket_binding.name, "capture_text")
        self.assertEqual(socket_binding.admission_lane, "socket")
        self.assertIsNotNone(socket_binding.request_adapter)
        self.assertIsNotNone(socket_binding.response_adapter)
        self.assertIs(capture_registration.function, capture_tools.capture_text)
        self.assertIs(socket_binding.function, capture_tools._socket_capture_text)
        self.assertNotIn(
            "__ingest_metadata",
            capture_tools.capture_text.__signature__.parameters,
        )
        self.assertEqual(
            get_mcp_tool_binding("get_buffer_stats").admission_lane,
            "diagnostics",
        )
        self.assertTrue(get_tool_registration("start_execution").background_execution)
        self.assertTrue(get_tool_registration("resume_execution").background_execution)

    def test_tool_result_policy_is_independent_of_descriptive_category(self):
        adapter = self.build_mcp_adapter(
            lambda: "legacy category-independent result",
            "category_policy_probe",
            "retrieval",
            result_policy="legacy_text",
        )

        async def run_inline(
            _ticket,
            function,
            /,
            *args,
            _service_context=None,
            _call_id=None,
            **kwargs,
        ):
            return function(*args, **kwargs)

        with patch.object(mcp_transport, "_run_admitted_thread", new=run_inline):
            result = asyncio.run(adapter())
        self.assertEqual(result, "legacy category-independent result")

    def test_registered_mcp_adapter_inherits_registered_result_policy(self):
        adapter = self.build_mcp_adapter(
            lambda: "registered legacy result",
            "get_buffer_stats",
            "diagnostics",
        )

        async def run_inline(
            _ticket,
            function,
            /,
            *args,
            _service_context=None,
            _call_id=None,
            **kwargs,
        ):
            return function(*args, **kwargs)

        with patch.object(mcp_transport, "_run_admitted_thread", new=run_inline):
            result = asyncio.run(adapter())
        self.assertEqual(result, "registered legacy result")

    def test_unregistered_mcp_adapter_requires_explicit_result_policy(self):
        with self.assertRaisesRegex(
            ValueError, "must declare an explicit result_policy"
        ):
            self.build_mcp_adapter(
                lambda: "plain result",
                "missing_result_policy_probe",
                "diagnostics",
            )

        with self.assertRaisesRegex(ValueError, "unknown tool result policy"):
            self.build_mcp_adapter(
                lambda: "plain result",
                "invalid_result_policy_adapter_probe",
                "diagnostics",
                result_policy="other",
            )

    def test_payload_validation_failure_returns_generic_versioned_error(self):
        from ephemeral_buffer_mcp.tools.payloads import PAYLOAD_CONTRACTS

        adapter = self.build_mcp_adapter(
            lambda: "unused",
            "invalid_payload_probe",
            "diagnostics",
            result_policy="structured_envelope",
            payload_model=PAYLOAD_CONTRACTS["get_capture_slice"],
            payload_schema_version=1,
            structured_result_factory=lambda: server.ToolResponseEnvelope(
                status="ok",
                data={"capture_id": "bad", "content_bytes": "wrong type"},
                text="should not be returned",
            ),
        )

        async def run_inline(
            _ticket,
            function,
            /,
            *args,
            _service_context=None,
            _call_id=None,
            **kwargs,
        ):
            return function(*args, **kwargs)

        with patch.object(mcp_transport, "_run_admitted_thread", new=run_inline):
            result = asyncio.run(adapter())
        self.assertTrue(result.is_error)
        self.assertEqual(result.structured_content["status"], "error")
        self.assertEqual(result.structured_content["error"]["code"], "operation_failed")
        self.assertEqual(result.structured_content["payload_schema_version"], 1)
        self.assertEqual(result.structured_content["data"], {})
        self.assertNotIn("wrong type", result.content[0].text)

    def test_socket_bindings_require_one_entrypoint(self):
        binding = get_socket_tool_binding()
        with patch.object(transport_bindings, "_SOCKET_BINDINGS", {}):
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                get_socket_tool_binding()
        with patch.object(
            transport_bindings,
            "_SOCKET_BINDINGS",
            {"one": binding, "two": binding},
        ):
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                get_socket_tool_binding()

    def test_socket_bindings_require_socket_adapters_as_a_pair(self):
        with self.assertRaisesRegex(ValueError, "must be registered together"):
            transport_bindings.register_socket_tool_binding(
                "incomplete_socket_probe",
                transport_bindings.SocketToolBinding(
                    request_adapter=lambda request: request
                ),
            )
        invalid_bindings = (
            (
                "non-callable function",
                "socket tool binding function must be callable",
                transport_bindings.SocketToolBinding(
                    function="not-callable",
                    request_adapter=lambda request: request,
                    response_adapter=lambda response: response,
                ),
            ),
            (
                "non-callable request adapter",
                "socket request adapter must be callable",
                transport_bindings.SocketToolBinding(
                    function=lambda: None,
                    request_adapter="not-callable",
                    response_adapter=lambda response: response,
                ),
            ),
            (
                "non-callable response adapter",
                "socket response adapter must be callable",
                transport_bindings.SocketToolBinding(
                    function=lambda: None,
                    request_adapter=lambda request: request,
                    response_adapter="not-callable",
                ),
            ),
            (
                "missing both adapters",
                "socket request adapter must be callable",
                transport_bindings.SocketToolBinding(
                    function=lambda: None,
                    request_adapter=None,
                    response_adapter=None,
                ),
            ),
        )
        for case_name, expected_message, invalid_binding in invalid_bindings:
            with self.subTest(case_name=case_name):
                with self.assertRaisesRegex(ValueError, expected_message):
                    transport_bindings.register_socket_tool_binding(
                        "invalid_socket_probe", invalid_binding
                    )

    def test_transport_bindings_reject_mismatched_and_conflicting_registrations(self):
        mcp_binding = MCPToolBinding(name="mcp_probe", admission_lane="diagnostics")
        with patch.dict(
            transport_bindings._MCP_BINDINGS,
            {"mcp_probe": mcp_binding},
            clear=True,
        ):
            transport_bindings.register_mcp_tool_binding("mcp_probe", mcp_binding)
            with self.assertRaisesRegex(
                ValueError, "binding name must match its registry key"
            ):
                transport_bindings.register_mcp_tool_binding(
                    "mcp_probe", replace(mcp_binding, name="wrong_probe")
                )
            with self.assertRaisesRegex(ValueError, "tool binding conflict"):
                transport_bindings.register_mcp_tool_binding(
                    "mcp_probe", replace(mcp_binding, admission_lane="mcp")
                )

        socket_binding = transport_bindings.SocketToolBinding(
            name="socket_probe",
            function=lambda: None,
            request_adapter=lambda request: request,
            response_adapter=lambda response: response,
        )
        with patch.dict(
            transport_bindings._SOCKET_BINDINGS,
            {"socket_probe": socket_binding},
            clear=True,
        ):
            transport_bindings.register_socket_tool_binding(
                "socket_probe", socket_binding
            )
            with self.assertRaisesRegex(
                ValueError, "binding name must match its registry key"
            ):
                transport_bindings.register_socket_tool_binding(
                    "socket_probe", replace(socket_binding, name="wrong_probe")
                )
            with self.assertRaisesRegex(ValueError, "tool binding conflict"):
                transport_bindings.register_socket_tool_binding(
                    "socket_probe", replace(socket_binding, admission_lane="other")
                )

    def test_tool_descriptions_include_agent_routing_and_path_guidance(self):
        capture_text_doc = server.capture_text.__doc__
        capture_file_doc = server.capture_file.__doc__
        execute_doc = server.execute_and_capture.__doc__
        preflight_doc = server.preflight_command.__doc__
        search_doc = server.search_capture.__doc__
        normalized_search_doc = " ".join(search_doc.split())
        list_doc = server.list_captures.__doc__
        start_execution_doc = " ".join(server.start_execution.__doc__.split())
        resume_execution_doc = " ".join(server.resume_execution.__doc__.split())

        self.assertIn("already-collected text", capture_text_doc)
        self.assertIn("Resolve symlinks", capture_file_doc)
        self.assertIn("expected to finish within the MCP client's", execute_doc)
        self.assertIn("preserve requested signals", execute_doc)
        self.assertIn("line numbers", execute_doc)
        self.assertIn("duration may approach or exceed that window", execute_doc)
        self.assertIn("duration independently of output size", execute_doc)
        self.assertIn("inherits the server process directory", execute_doc)
        self.assertIn("filesystem safety", execute_doc)
        self.assertIn(
            "capture_id references a currently buffered capture", normalized_search_doc
        )
        self.assertIn("list_captures refreshes IDs", normalized_search_doc)
        self.assertIn("content_type accepts auto", execute_doc)
        self.assertIn("evidence is absent or truncated", execute_doc)
        self.assertIn(
            "returns 124 on confirmed cleanup or 125 on unconfirmed cleanup",
            execute_doc,
        )
        self.assertIn("JSON-compatible named metrics", execute_doc)
        self.assertIn("one command as one phase", start_execution_doc)
        self.assertIn("get_execution_output", start_execution_doc)
        self.assertIn(
            "invoked through MCP, phases run in the background",
            start_execution_doc,
        )
        self.assertIn(
            "Direct Python calls run phases synchronously",
            start_execution_doc,
        )
        self.assertIn(
            "return after the workflow completes or encounters a stopping condition",
            start_execution_doc,
        )
        self.assertIn("Linux process-recovery support", start_execution_doc)
        self.assertIn("admits eight active or queued", start_execution_doc)
        self.assertIn("never rerun", start_execution_doc)
        self.assertIn("confirm_unsafe=True", start_execution_doc)
        self.assertIn("EPHEMERAL_EXECUTION_STATE_DIR", start_execution_doc)
        self.assertIn("session identity", start_execution_doc)
        self.assertIn(
            "invoked through MCP, remaining phases run in the background",
            resume_execution_doc,
        )
        self.assertIn(
            "Direct Python calls run resumed phases synchronously",
            resume_execution_doc,
        )
        self.assertIn(
            "return after the run completes or encounters a stopping condition",
            resume_execution_doc,
        )
        self.assertIn("safe interrupted phases resume normally", resume_execution_doc)
        self.assertIn("confirm_unsafe=True", resume_execution_doc)
        self.assertIn("never executed", preflight_doc)
        self.assertIn("Shell expansion", preflight_doc)
        for argument in ("query", "mode", "capture_id", "top_k", "context_lines"):
            self.assertIn(argument, search_doc)
        for mode in ("hybrid", "bm25", "semantic"):
            self.assertIn(mode, search_doc)
        self.assertIn("structured matches", search_doc)
        self.assertIn("captures", list_doc)
        self.assertIn("capture_count", list_doc)
        self.assertIn("framed CLI request", server.handle_socket_client.__doc__)

    def test_bounded_summary_text_handles_marker_larger_than_budget(self):
        text, truncated = formatting_tools.bounded_summary_text(
            "a long value", 4, "[cut]"
        )

        self.assertTrue(truncated)
        self.assertEqual(text, "[cut"[:4])
        self.assertLessEqual(len(text.encode("utf-8")), 4)
        self.assertEqual(
            formatting_tools.bounded_summary_text("value", 0, "[cut]"), ("", True)
        )
        self.assertEqual(
            formatting_tools.bounded_summary_text("failure \ud800", 1024, "[cut]"),
            ("failure \ufffd", False),
        )

    def test_bounded_json_text_sanitizes_unpaired_surrogates(self):
        self.assertEqual(
            formatting_tools.bounded_json_text("failure " + chr(0xD800), 1024, "[cut]"),
            ("failure \ufffd", False),
        )

        text, truncated = formatting_tools.bounded_json_text(
            "x" * 2048, 1024, "[cut] " + chr(0xDFFF)
        )
        self.assertTrue(truncated)
        self.assertTrue(text.endswith("[cut] \ufffd"))
        self.assertLessEqual(
            len(json.dumps(text, ensure_ascii=False).encode("utf-8")) - 2,
            1024,
        )

    def test_preflight_reports_repo_executable_and_does_not_run_command(self):
        result = json.loads(
            server.preflight_command("printf 'secret output'", cwd=os.getcwd())
        )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["working_directory"]["status"], "ok")
        self.assertEqual(result["working_directory"]["source"], "explicit")
        self.assertEqual(result["repository"]["status"], "detected")
        self.assertEqual(result["command"]["executable"]["requested"], "printf")
        self.assertNotIn("secret output", json.dumps(result))
        self.assertIn("not executed", result["limitations"][0])

    def test_preflight_reports_omitted_missing_and_symlinked_cwds(self):
        omitted = json.loads(server.preflight_command("echo hello"))
        self.assertEqual(omitted["working_directory"]["source"], "process-cwd")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "link"
            missing = root / "missing"
            dangling = root / "dangling"
            try:
                link.symlink_to(target, target_is_directory=True)
                dangling.symlink_to(root / "gone", target_is_directory=True)
            except OSError:
                self.skipTest("symlinks are unavailable on this platform")

            linked = json.loads(server.preflight_command("echo hello", cwd=str(link)))
            self.assertTrue(linked["working_directory"]["is_symlink"])
            self.assertEqual(linked["working_directory"]["status"], "ok")
            self.assertEqual(
                linked["working_directory"]["symlink_target"], str(target.resolve())
            )

            missing_result = json.loads(
                server.preflight_command("echo hello", cwd=str(missing))
            )
            self.assertEqual(missing_result["working_directory"]["status"], "missing")
            self.assertEqual(missing_result["repository"]["status"], "unavailable")

            dangling_result = json.loads(
                server.preflight_command("echo hello", cwd=str(dangling))
            )
            self.assertEqual(
                dangling_result["working_directory"]["status"], "dangling-symlink"
            )

    def test_preflight_distinguishes_unavailable_command_resolution(self):
        missing = json.loads(server.preflight_command("definitely-not-a-real-command"))
        self.assertEqual(missing["command"]["executable"]["status"], "unavailable")

        malformed = json.loads(server.preflight_command("'unterminated"))
        self.assertIn("unavailable", malformed["command"]["parse_status"])
        self.assertEqual(malformed["command"]["executable"]["status"], "unavailable")

        absolute = json.loads(server.preflight_command(f"{sys.executable} --version"))
        self.assertEqual(absolute["command"]["executable"]["status"], "resolved")

        error = json.loads(server.preflight_command("x" * 8193))
        self.assertEqual(error["status"], "error")
        self.assertEqual(error["error"]["code"], "preflight_input_too_large")
        self.assertLessEqual(len(json.dumps(error).encode("utf-8")), 1024)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            executable = root / "tool"
            executable.write_text("#!/bin/sh\n", encoding="utf-8")
            executable.chmod(0o755)
            relative = json.loads(server.preflight_command("./tool", cwd=str(root)))
            self.assertEqual(relative["command"]["executable"]["status"], "resolved")
            unavailable = json.loads(
                server.preflight_command("./missing", cwd=str(root))
            )
            self.assertEqual(
                unavailable["command"]["executable"]["status"], "unavailable"
            )

            regular_file = root / "regular-file"
            regular_file.write_text("not a directory", encoding="utf-8")
            not_directory = json.loads(
                server.preflight_command("echo hello", cwd=str(regular_file))
            )
            self.assertEqual(
                not_directory["working_directory"]["status"], "not-a-directory"
            )

    def test_preflight_resolves_path_entries_from_requested_cwd(self):
        process_cwd = os.getcwd()

        def create_executable(path, body):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
            path.chmod(0o755)

        with tempfile.TemporaryDirectory(
            prefix=".preflight-path-test-", dir=process_cwd
        ) as directory:
            root = Path(directory)

            requested_cwd = root / "requested"
            server_bin = root / "server-tools"
            create_executable(server_bin / "relative_probe", "exit 0")
            relative_path = os.path.relpath(server_bin, process_cwd)
            requested_bin = requested_cwd / relative_path
            create_executable(requested_bin / "relative_probe", "exit 0")
            with patch.dict(os.environ, {"PATH": relative_path}):
                relative = json.loads(
                    server.preflight_command("relative_probe", cwd=str(requested_cwd))
                )
            self.assertEqual(
                relative["command"]["executable"]["resolved"],
                str((requested_bin / "relative_probe").resolve()),
            )

            empty_path_cwd = root / "empty-path-cwd"
            create_executable(empty_path_cwd / "empty_probe", "exit 0")
            with patch.dict(os.environ, {"PATH": ""}):
                empty = json.loads(
                    server.preflight_command("empty_probe", cwd=str(empty_path_cwd))
                )
            self.assertEqual(
                empty["command"]["executable"]["resolved"],
                str((empty_path_cwd / "empty_probe").resolve()),
            )

            absolute_cwd = root / "absolute-cwd"
            absolute_bin = root / "absolute-bin"
            create_executable(absolute_cwd / "absolute_probe", "exit 0")
            create_executable(absolute_bin / "absolute_probe", "exit 0")
            with patch.dict(os.environ, {"PATH": str(absolute_bin)}):
                absolute = json.loads(
                    server.preflight_command("absolute_probe", cwd=str(absolute_cwd))
                )
            self.assertEqual(
                absolute["command"]["executable"]["resolved"],
                str((absolute_bin / "absolute_probe").resolve()),
            )

        self.assertEqual(os.getcwd(), process_cwd)

    def test_preflight_reports_repository_probe_and_unexpected_failures(self):
        with patch.object(
            server.subprocess, "run", side_effect=OSError("git unavailable")
        ):
            unavailable = json.loads(
                server.preflight_command("echo hello", cwd=os.getcwd())
            )
        self.assertEqual(unavailable["repository"]["status"], "unavailable")
        self.assertEqual(unavailable["repository"]["reason"], "OSError")

        with patch.object(
            execution_tools,
            "_resolve_preflight_cwd",
            side_effect=RuntimeError("unexpected"),
        ):
            error = json.loads(server.preflight_command("echo hello"))
            mcp_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "preflight_command",
                    {"command": "echo hello"},
                )
            )
        self.assertEqual(error["status"], "error")
        self.assertEqual(error["error"]["code"], "preflight_failed")
        self.assertEqual(error["error"]["message"], "unexpected")
        self.assertTrue(mcp_response.is_error)
        mcp_error = json.loads(mcp_response.content[0].text)
        self.assertEqual(mcp_error["status"], "error")
        self.assertEqual(mcp_error["error"]["code"], "preflight_failed")
        self.assertEqual(mcp_error["error"]["message"], "unexpected")
        self.assertIsInstance(mcp_error["error"]["details"]["call_id"], str)

    def test_capture_file_reports_missing_path(self):
        result = server.capture_file("/does/not/exist")

        self.assertIn("does not exist", result)

    def test_capture_file_formats_invalid_direct_api_path(self):
        result = server.capture_file(123)

        self.assertIn("Error reading file '123':", result)

    def test_capture_file_rejects_limit_above_buffer_budget(self):
        server.engine.max_buffer_bytes = 16
        with tempfile.NamedTemporaryFile() as file_handle:
            result = server.capture_file(file_handle.name, max_bytes=17)

        self.assertIn("exceeds the configured buffer limit", result)

    def test_capture_file_rejects_non_positive_limit(self):
        with tempfile.NamedTemporaryFile() as file_handle:
            result = server.capture_file(file_handle.name, max_bytes=0)

        self.assertIn("max_bytes must be at least 1", result)

    def test_capture_file_rejects_fifo_without_opening_it(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            fifo_path = Path(directory) / "capture.pipe"
            os.mkfifo(fifo_path)
            result = server.capture_file(str(fifo_path))

        self.assertIn("not a regular file", result)

    def test_capture_file_reports_read_failure(self):
        with (
            tempfile.NamedTemporaryFile() as file_handle,
            patch.object(
                capture_tools,
                "read_file_bounded",
                side_effect=OSError("permission denied"),
            ),
        ):
            result = server.capture_file(file_handle.name)

        self.assertIn("Error reading file", result)
        self.assertIn("permission denied", result)

    def test_capture_file_rejects_unsupported_content_type_before_reading(self):
        with (
            tempfile.NamedTemporaryFile() as file_handle,
            patch.object(capture_tools, "read_file_bounded") as read_file,
        ):
            result = server.capture_file(file_handle.name, content_type="html")

        self.assertEqual(
            result,
            "Error: content_type must be one of: auto, diff, log, or text.",
        )
        read_file.assert_not_called()

    def test_execute_rejects_limit_above_buffer_budget(self):
        server.engine.max_buffer_bytes = 1024

        result = server.execute_and_capture("printf output", max_output_bytes=1025)

        self.assertIn("max_output_bytes", result)
        self.assertIn("exceeds the configured buffer limit", result)

    def test_execute_rejects_too_small_limit(self):
        result = server.execute_and_capture("printf output", max_output_bytes=100)

        self.assertIn("at least 512", result)

    def test_execute_reports_command_failure(self):
        with patch.object(
            capture_tools,
            "run_command_bounded",
            side_effect=OSError("unable to start command"),
        ):
            result = server.execute_and_capture("missing-command")

        self.assertIn("Error executing command", result)
        self.assertIn("unable to start command", result)

    def test_execute_rejects_unsupported_content_type_before_running_command(self):
        with patch.object(capture_tools, "run_command_bounded") as run_command:
            result = server.execute_and_capture("must-not-run", content_type="html")

        self.assertEqual(
            result,
            "Error: content_type must be one of: auto, diff, log, or text.",
        )
        run_command.assert_not_called()

    def test_capture_text_rejects_unsupported_content_type(self):
        result = server.capture_text("content", content_type="html")

        self.assertEqual(
            result,
            "Error: content_type must be one of: auto, diff, log, or text.",
        )

    def test_capture_text_converts_ingest_exceptions_to_failure_payload(self):
        with patch.object(
            capture_tools, "_capture_text", side_effect=RuntimeError("ingestion failed")
        ):
            result = server.capture_text("content")

        payload = json.loads(result)
        self.assertEqual(payload["status"], "capture_failed")
        self.assertEqual(payload["capture_status"], "failed")
        self.assertIn("ingestion failed", payload["capture_error"])

    def test_capture_failure_sanitizes_unpaired_surrogates(self):
        with patch.object(
            capture_tools,
            "_capture_text",
            side_effect=RuntimeError("failure \ud800"),
        ):
            result = server.capture_text("content")

        payload = json.loads(result)
        self.assertEqual(payload["status"], "capture_failed")
        self.assertEqual(payload["capture_status"], "failed")
        self.assertIn("\ufffd", payload["capture_error"])
        self.assertNotIn("\ud800", payload["capture_error"])

    def test_socket_capture_text_converts_ingest_exceptions_to_failure_payload(self):
        metadata = {
            "source": "socket",
            "command_exit_code": 9,
            "timed_out": False,
            "command_cancelled": True,
            "cleanup_confirmed": False,
            "duration_ms": 4.5,
        }
        with patch.object(
            capture_tools,
            "_capture_text",
            side_effect=RuntimeError("ingestion failed"),
        ):
            result = capture_tools._socket_capture_text(
                "content", __ingest_metadata=metadata
            )

        payload = json.loads(result)
        self.assertEqual(payload["status"], "capture_failed")
        self.assertEqual(payload["capture_status"], "failed")
        self.assertIn("ingestion failed", payload["capture_error"])
        self.assertEqual(payload["command_status"], "cancelled")
        self.assertEqual(payload["exit_code"], 9)

    def test_socket_command_outcome_leaves_invalid_summary_shapes_unchanged(self):
        metadata = {"command_exit_code": 1}
        for result in ("not-json", "[]"):
            with self.subTest(result=result):
                self.assertEqual(
                    capture_tools._with_socket_command_outcome(result, metadata),
                    result,
                )

    def test_execute_reports_timeout(self):
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=BoundedCommandResult(
                "partial output", 124, False, 14, True, cleanup_confirmed=True
            ),
        ) as run:
            result = server.execute_and_capture("sleep 10", timeout_seconds=0.5)

        summary = json.loads(result)
        self.assertEqual(summary["status"], "timed_out")
        self.assertTrue(summary["partial"])
        self.assertTrue(summary["timed_out"])
        self.assertEqual(summary["command_status"], "timed_out")
        self.assertEqual(summary["capture_status"], "captured")
        self.assertTrue(summary["cleanup_confirmed"])
        run.assert_called_once()

    def test_execute_includes_bounded_previews_for_log_output(self):
        output = "first diagnostic\nsecond diagnostic\nAssertionError: expected ready"
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=BoundedCommandResult(
                output, 1, False, len(output), False, cleanup_confirmed=True
            ),
        ):
            result = json.loads(
                server.execute_and_capture("pytest tests", content_type="log")
            )

        self.assertEqual(result["previews"]["head"], result["previews"]["tail"])
        self.assertIn("AssertionError: expected ready", result["previews"]["tail"])

    def test_execute_includes_bounded_previews_for_plain_text_output(self):
        lines = [
            f"inspection record {number:02d}: unchanged" for number in range(1, 32)
        ]
        lines.append("inspection result: TARGETED_SIGNAL cache key collision in parser")
        output = "\n".join(lines)
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=BoundedCommandResult(
                output,
                0,
                False,
                len(output.encode("utf-8")),
                False,
                cleanup_confirmed=True,
            ),
        ):
            result = json.loads(
                server.execute_and_capture(
                    "python3 tools/repository_checks.py targeted"
                )
            )

        self.assertEqual(result["content_type"], "text")
        self.assertIn(
            "32 | inspection result: TARGETED_SIGNAL", result["previews"]["tail"]
        )
        self.assertNotIn("inspection record 01", result["previews"]["tail"])
        compact_result = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(status="ok", data=result)
        )
        self.assertIn("Tail preview:", compact_result)
        self.assertIn("32 | inspection result: TARGETED_SIGNAL", compact_result)

    def test_execute_reports_command_and_capture_outcomes_separately(self):
        cases = (
            (
                BoundedCommandResult(
                    "nonzero", 7, False, 7, False, cleanup_confirmed=False
                ),
                "completed",
                False,
            ),
            (
                BoundedCommandResult(
                    "cancelled",
                    130,
                    False,
                    9,
                    False,
                    cleanup_confirmed=True,
                    cancelled=True,
                ),
                "cancelled",
                True,
            ),
        )
        for command_result, expected_status, expected_cleanup in cases:
            with (
                self.subTest(command_status=expected_status),
                patch.object(
                    capture_tools, "run_command_bounded", return_value=command_result
                ),
            ):
                summary = json.loads(server.execute_and_capture("command"))
                mcp_response = None
                if command_result[1] == 7:
                    mcp_response = asyncio.run(
                        self.call_mcp_tool_inline(
                            "execute_and_capture", {"command": "command"}
                        )
                    )
            self.assertEqual(summary["command_status"], expected_status)
            self.assertEqual(summary["capture_status"], "captured")
            self.assertEqual(summary["exit_code"], command_result[1])
            self.assertEqual(summary["cleanup_confirmed"], expected_cleanup)
            self.assertEqual(
                summary["command_cancelled"], expected_status == "cancelled"
            )
            if mcp_response is not None:
                self.assertFalse(mcp_response.is_error)
                self.assertEqual(mcp_response.structured_content["status"], "ok")
                self.assertEqual(
                    mcp_response.structured_content["data"]["exit_code"], 7
                )

    def test_execute_uses_null_when_runner_does_not_report_cleanup(self):
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=("output", 0, False, 6, False),
        ):
            summary = json.loads(server.execute_and_capture("command"))

        self.assertEqual(summary["command_status"], "completed")
        self.assertEqual(summary["capture_status"], "captured")
        self.assertIsNone(summary["cleanup_confirmed"])

    def test_execute_preserves_command_outcome_when_capture_fails_and_maps_mcp_error(
        self,
    ):
        server.engine.max_buffer_bytes = 512
        command_label = "L" * 600
        command_output = "unretained command output"
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=BoundedCommandResult(
                command_output,
                7,
                False,
                len(command_output),
                False,
                cleanup_confirmed=False,
            ),
        ):
            response = asyncio.run(
                self.call_mcp_tool_inline(
                    "execute_and_capture",
                    {"command": "failing-command", "label": command_label},
                )
            )

        structured = response.structured_content
        self.assertEqual(structured["status"], "error")
        self.assertEqual(structured["error"]["code"], "capture_failed")
        outcome = structured["data"]
        self.assertEqual(outcome["status"], "capture_failed")
        self.assertEqual(outcome["capture_status"], "failed")
        self.assertEqual(outcome["command_status"], "completed")
        self.assertEqual(outcome["exit_code"], 7)
        self.assertIsInstance(outcome["duration_ms"], (int, float))
        self.assertFalse(outcome["cleanup_confirmed"])
        self.assertIn("exceeding the 512-byte buffer limit", outcome["capture_error"])
        self.assertNotIn("capture_id", outcome)
        self.assertNotIn("output", outcome)

    def test_execute_does_not_fabricate_outcomes_before_command_result(self):
        with patch.object(
            capture_tools,
            "run_command_bounded",
            side_effect=OSError("unable to start command"),
        ):
            result = server.execute_and_capture("missing-command")

        self.assertIn("Error executing command", result)
        self.assertNotIn("command_status", result)
        self.assertNotIn("cleanup_confirmed", result)

    def test_capture_failure_error_text_is_bounded(self):
        payload = capture_tools._capture_failed_payload(RuntimeError("x" * 5000))

        self.assertEqual(payload["status"], "capture_failed")
        self.assertLessEqual(
            len(payload["capture_error"].encode("utf-8")),
            capture_tools.CAPTURE_ERROR_MAX_BYTES,
        )
        self.assertTrue(payload["capture_error"].endswith("... [truncated]"))

    def test_consolidate_captures_preserves_sources_and_is_searchable(self):
        server.capture_text("alpha failure\nalpha detail", label="repo-a")
        server.capture_text("beta success\nbeta detail", label="repo-b")
        source_ids = [
            item["capture_id"] for item in reversed(server.engine.list_captures())
        ]

        result = json.loads(server.consolidate_captures(source_ids, max_bytes=2048))

        self.assertEqual(result["status"], "captured")
        self.assertEqual(result["source_capture_ids"], source_ids)
        self.assertEqual(result["schema_version"], CAPTURE_SUMMARY_SCHEMA_VERSION)
        self.assertEqual(result["source_count"], 2)
        self.assertEqual(result["record_count"], 4)
        self.assertIn("estimated_tokens", result)
        self.assertIn("retrieval", result)
        self.assertIn(
            source_ids[0],
            server.search_capture("alpha", capture_id=result["capture_id"]),
        )
        self.assertIn(
            "source_line",
            server.get_capture_slice(1, 100, capture_id=result["capture_id"]),
        )

    def test_capture_responses_identify_admission_evictions(self):
        from ephemeral_buffer_mcp.engine import EphemeralEngine

        engine = EphemeralEngine(
            max_captures=1,
            max_buffer_bytes=50,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        token = server._ENGINE_OVERRIDE.set(engine)
        try:
            first = json.loads(server.capture_text("a" * 30, label="first"))
            second = json.loads(server.capture_text("b" * 30, label="second"))
        finally:
            server._ENGINE_OVERRIDE.reset(token)
            engine.shutdown()

        self.assertEqual(
            second["evicted_captures"],
            [{"capture_id": first["capture_id"], "reasons": ["count", "bytes"]}],
        )

    def test_capture_response_bounds_bulk_eviction_details(self):
        from ephemeral_buffer_mcp.engine import EphemeralEngine

        engine = EphemeralEngine(
            max_captures=100,
            max_buffer_bytes=1024,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        token = server._ENGINE_OVERRIDE.set(engine)
        try:
            for _ in range(40):
                server.capture_text("x", label="old")
            engine.max_buffer_bytes = 20
            response = json.loads(server.capture_text("n", label="new"))
            capture = engine._captures[response["capture_id"]]
        finally:
            server._ENGINE_OVERRIDE.reset(token)
            engine.shutdown()

        self.assertEqual(
            len(response["evicted_captures"]), server.MAX_CAPTURE_EVICTION_DETAILS
        )
        self.assertEqual(
            response["evicted_captures_omitted"],
            36 - server.MAX_CAPTURE_EVICTION_DETAILS,
        )
        self.assertEqual(
            len(capture.evicted_captures), server.MAX_CAPTURE_EVICTION_DETAILS
        )
        self.assertEqual(
            capture.evicted_captures_omitted,
            response["evicted_captures_omitted"],
        )
        self.assertLess(len(json.dumps(response).encode("utf-8")), 8192)

    def test_consolidation_response_identifies_unrelated_evictions(self):
        from ephemeral_buffer_mcp.engine import EphemeralEngine

        engine = EphemeralEngine(
            max_captures=3,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        token = server._ENGINE_OVERRIDE.set(engine)
        try:
            unrelated = json.loads(server.capture_text("unrelated", label="unrelated"))
            source_a = json.loads(server.capture_text("alpha", label="source-a"))
            source_b = json.loads(server.capture_text("beta", label="source-b"))
            consolidated = json.loads(
                server.consolidate_captures(
                    [source_a["capture_id"], source_b["capture_id"]],
                    max_bytes=2048,
                )
            )
        finally:
            server._ENGINE_OVERRIDE.reset(token)
            engine.shutdown()

        self.assertEqual(
            consolidated["evicted_captures"],
            [{"capture_id": unrelated["capture_id"], "reasons": ["count"]}],
        )

    def test_consolidated_json_uses_current_schema_version(self):
        server.capture_text("schema version", label="schema-version")
        source_id = server.engine.list_captures()[0]["capture_id"]

        result = server._consolidated_jsonl([source_id], max_captures=1, max_bytes=4096)

        self.assertEqual(
            json.loads(result["content"])["schema_version"],
            CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
        )
        payload = json.loads(result["content"])
        self.assertEqual(
            set(payload),
            {
                "schema_version",
                "sources",
                "records",
                "requested_capture_count",
                "selected_capture_count",
                "missing_capture_ids",
                "omitted_record_count",
            },
        )
        self.assertEqual(
            set(payload["sources"][0]),
            {
                "capture_id",
                "label",
                "content_type",
                "total_lines",
                "byte_size",
                "truncated",
                "original_byte_size",
                "command_exit_code",
                "timed_out",
            },
        )
        self.assertEqual(
            set(payload["records"][0]), {"capture_id", "source_line", "text"}
        )

    def test_consolidate_captures_reports_omitted_records_and_missing_ids(self):
        server.capture_text("important failure " * 20, label="large")
        source_id = server.engine.list_captures()[0]["capture_id"]

        result = json.loads(
            server.consolidate_captures(
                [source_id, "missing"],
                max_bytes=512,
                max_captures=2,
            )
        )

        self.assertEqual(result["selected_capture_count"], 2)
        self.assertEqual(result["source_count"], 1)
        self.assertEqual(result["missing_capture_ids"], ["missing"])
        self.assertGreater(result["omitted_record_count"], 0)
        self.assertEqual(result["byte_size"] <= 512, True)

    def test_consolidation_rejects_when_sources_cannot_be_retained(self):
        original_max_captures = server.engine.max_captures
        server.engine.max_captures = 1
        try:
            server.capture_text("important failure " * 20, label="source")
            source_id = server.engine.list_captures()[0]["capture_id"]

            result = server.consolidate_captures([source_id], max_bytes=512)

            self.assertIn("protected source captures", result)
            self.assertEqual(server.engine.list_captures()[0]["capture_id"], source_id)
        finally:
            server.engine.max_captures = original_max_captures

    def test_consolidate_captures_validates_limits(self):
        self.assertIn(
            "max_captures must be at least 1",
            server.consolidate_captures(max_captures=0),
        )
        self.assertIn(
            "max_captures must be at most",
            server.consolidate_captures(max_captures=26),
        )
        self.assertIn(
            "effective output limit (511) must be at least 512 bytes",
            server.consolidate_captures(max_bytes=511),
        )
        self.assertIn(
            "at most 25 capture IDs",
            server.consolidate_captures(["missing"] * 26),
        )
        self.assertIn(
            "capture_ids must be a list",
            server.consolidate_captures("missing"),
        )
        self.assertIn(
            "capture_ids must contain strings",
            server.consolidate_captures([123]),
        )
        server.engine.max_buffer_bytes = 512
        self.assertIn(
            "exceeds the configured buffer limit",
            server.consolidate_captures(max_bytes=513),
        )

    def test_consolidate_uses_compact_payload_when_pretty_payload_is_too_large(self):
        server.capture_text("compact payload", label="compact")
        source_id = server.engine.list_captures()[0]["capture_id"]

        result = server._consolidated_jsonl([source_id], max_captures=1, max_bytes=512)

        self.assertLessEqual(len(result["content"].encode("utf-8")), 512)
        self.assertNotIn("\n  ", result["content"])
        self.assertEqual(
            json.loads(result["content"])["schema_version"],
            CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
        )

    def test_compact_consolidation_preserves_record_line_boundaries(self):
        source_text = "\n".join(f"record-{index}-" + ("x" * 150) for index in range(4))
        server.capture_text(source_text, label="compact-boundaries")
        source_id = server.engine.list_captures()[0]["capture_id"]

        result = server._consolidated_jsonl([source_id], max_captures=1, max_bytes=1024)
        content = result["content"]
        payload = json.loads(content)
        record_lines = [
            line for line in content.splitlines() if '"source_line":' in line
        ]

        self.assertLessEqual(len(content.encode("utf-8")), 1024)
        self.assertGreater(result["record_count"], 1)
        self.assertEqual(len(record_lines), result["record_count"])
        self.assertEqual(payload["records"][0]["source_line"], 1)

    def test_consolidate_falls_back_when_source_metadata_exceeds_limit(self):
        server.capture_text("café detail", label="label-" + ("x" * 5000))
        source_id = server.engine.list_captures()[0]["capture_id"]

        result = server._consolidated_jsonl([source_id], max_captures=1, max_bytes=512)

        self.assertLessEqual(len(result["content"].encode("utf-8")), 512)
        payload = json.loads(result["content"])
        self.assertTrue(payload["metadata_omitted"])
        self.assertEqual(payload["records"], [])
        self.assertEqual(
            set(payload),
            {"schema_version", "records", "omitted_record_count", "metadata_omitted"},
        )
        self.assertEqual(
            payload["schema_version"],
            CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
        )

    def test_tool_response_envelope_uses_current_schema_version(self):
        envelope = server.ToolResponseEnvelope(status="ok", data={})

        self.assertEqual(TOOL_RESPONSE_SCHEMA_VERSION, 1)
        self.assertEqual(envelope.schema_version, TOOL_RESPONSE_SCHEMA_VERSION)
        self.assertEqual(
            envelope.model_dump()["schema_version"],
            TOOL_RESPONSE_SCHEMA_VERSION,
        )
        self.assertEqual(
            set(envelope.model_dump()),
            {
                "schema_version",
                "status",
                "data",
                "error",
                "text",
                "truncated",
                "next_cursor",
            },
        )
        with self.assertRaises(ValidationError):
            server.ToolResponseEnvelope(schema_version=2, status="ok", data={})

    def test_consolidate_reports_ingest_failure(self):
        with patch.object(
            server.engine,
            "ingest_with_summary",
            side_effect=RuntimeError("storage unavailable"),
        ):
            result = server.consolidate_captures([])

        self.assertIn("Error consolidating captures", result)
        self.assertIn("storage unavailable", result)

    def test_buffer_stats_formats_memory_metrics(self):
        server.capture_text("server stats payload", label="server-test")

        result = server.get_buffer_stats()

        self.assertIn("Captures:", result)
        self.assertIn("Foreground work:", result)
        self.assertIn("Tool capacity (process-wide):", result)
        self.assertIn("Socket capacity (process-wide):", result)
        self.assertIn("rejected=", result)
        self.assertIn("Capture removals by reason: {", result)
        self.assertIn("Deferred storage:", result)
        self.assertIn("Embedding bytes:", result)
        self.assertIn("Embedding model:", result)
        self.assertIn("Semantic backend: available", result)
        self.assertIn("Embedding model load backoff: inactive", result)
        self.assertIn("Embedding warm-up:", result)
        self.assertIn("Process RSS:", result)
        self.assertIn("Unaccounted RSS bytes:", result)

    def test_buffer_stats_reports_embedding_warmup_failure(self):
        original_state = server.engine._semantic_index.embedding_warmup_state
        original_failure = server.engine._semantic_index.embedding_warmup_failure
        server.engine._semantic_index.embedding_warmup_state = "failed"
        server.engine._semantic_index.embedding_warmup_failure = "RuntimeError"
        try:
            result = server.get_buffer_stats()
        finally:
            server.engine._semantic_index.embedding_warmup_state = original_state
            server.engine._semantic_index.embedding_warmup_failure = original_failure

        self.assertIn("Embedding warm-up: failed (RuntimeError)", result)

    def test_buffer_stats_reports_embedding_model_load_backoff(self):
        original_failure = server.engine._semantic_index._embedding_model_load_failure
        server.engine._semantic_index._embedding_model_load_failure = (
            RuntimeError,
            time.monotonic() + 60,
        )
        try:
            result = server.get_buffer_stats()
            server.engine._semantic_index._embedding_model_load_failure = (
                RuntimeError,
                time.monotonic() - 1,
            )
            expired_result = server.get_buffer_stats()
        finally:
            server.engine._semantic_index._embedding_model_load_failure = (
                original_failure
            )

        self.assertIn("Embedding model load backoff: RuntimeError (retry in ", result)
        self.assertIn(
            "Embedding model load retry: available (RuntimeError)", expired_result
        )

    def test_runtime_diagnostics_reports_content_free_metadata(self):
        server.capture_text("secret command output", label="private-label")

        with patch.object(
            server,
            "SETTINGS",
            load_settings(
                {"EPHEMERAL_SESSION_ID": "diagnostic-session"},
                warn_on_legacy_state_transition=False,
            ),
        ):
            result = server.get_runtime_diagnostics()

        self.assertIn("Runtime diagnostics (content-free):", result)
        self.assertIn(
            f"Package version: {diagnostics_tools._runtime_package_version()}", result
        )
        self.assertIn("Python:", result)
        self.assertIn("Socket mode: session-derived path", result)
        self.assertIn("Socket lifecycle:", result)
        self.assertIn("Session ID configured: yes", result)
        self.assertIn("Execution state directory:", result)
        self.assertIn("Execution state durability:", result)
        self.assertIn("Context startup settings snapshot:", result)
        self.assertIn("Effective engine settings:", result)
        self.assertIn("Process-wide admission limits:", result)
        self.assertNotIn("diagnostic-session", result)
        self.assertIn("Captures: 1/", result)
        self.assertIn("Embedding model:", result)
        self.assertIn("Embedding warm-up:", result)
        self.assertIn("Lexical index budget adjustment:", result)
        self.assertNotIn("secret command output", result)
        self.assertNotIn("private-label", result)

    def test_runtime_diagnostics_separates_context_engine_and_process_limits(self):
        context_settings = load_settings(
            {
                "EPHEMERAL_MAX_CAPTURES": "2",
                "EPHEMERAL_MAX_ACTIVE_TOOL_WORK": "1",
                "EPHEMERAL_EMBEDDING_MODEL": config.CATALOGUE_EMBEDDING_MODEL,
            },
            warn_on_legacy_state_transition=False,
        )
        process_settings = load_settings(
            {
                "EPHEMERAL_MAX_ACTIVE_TOOL_WORK": "5",
                "EPHEMERAL_MAX_QUEUED_TOOL_WORK": "7",
                "EPHEMERAL_MAX_ACTIVE_SOCKET_CLIENTS": "3",
                "EPHEMERAL_MAX_QUEUED_SOCKET_CLIENTS": "4",
            },
            warn_on_legacy_state_transition=False,
        )
        context = server.create_service_context(
            context_settings,
            engine_options={
                "max_captures": 3,
                "embedding_warmup": False,
                "semantic_prefetch": False,
            },
        )
        process_limits = {
            "mcp": 5,
            "socket": 3,
            "diagnostics": admission.MAX_ACTIVE_DIAGNOSTIC_WORK,
        }
        try:
            with (
                patch.object(
                    diagnostics_tools, "startup_settings", return_value=process_settings
                ),
                patch.object(admission, "MAX_ACTIVE_TOOL_WORK", 5),
                patch.object(admission, "MAX_QUEUED_TOOL_WORK", 7),
                patch.object(admission, "MAX_ACTIVE_SOCKET_CLIENTS", 3),
                patch.object(admission, "MAX_QUEUED_SOCKET_CLIENTS", 4),
                patch.dict(admission.PROCESS_ADMISSION_ARBITER._limits, process_limits),
            ):
                with server._activate_service_context(context):
                    result = server.get_runtime_diagnostics()

            def section_json(prefix):
                line = next(
                    line for line in result.splitlines() if line.startswith(prefix)
                )
                return json.loads(line[len(prefix) :])

            context_snapshot = section_json("Context startup settings snapshot: ")
            engine_settings = section_json("Effective engine settings: ")
            admission_limits = section_json("Process-wide admission limits: ")

            context_values = context_snapshot["settings"]
            self.assertEqual(context_values["max_captures"]["value"], 2)
            self.assertEqual(context_values["max_active_tool_work"]["value"], 1)
            self.assertEqual(engine_settings["max_captures"]["value"], 3)
            self.assertEqual(
                engine_settings["max_captures"]["origin"],
                {"kind": "engine_options", "option": "max_captures"},
            )
            self.assertEqual(
                engine_settings["embedding_model"]["value"],
                config.CATALOGUE_EMBEDDING_MODEL,
            )
            self.assertEqual(
                engine_settings["embedding_model"]["origin"]["kind"],
                "context setting",
            )
            self.assertEqual(
                engine_settings["embedding_model"]["origin"]["source"], "environment"
            )
            self.assertEqual(admission_limits["max_active_tool_work"]["value"], 5)
            self.assertEqual(
                admission_limits["max_active_tool_work"]["scope"], "process-wide"
            )
            self.assertEqual(
                admission_limits["max_active_tool_work"]["origin"]["source"],
                "environment",
            )
            self.assertEqual(admission_limits["max_queued_tool_work"]["value"], 7)
            self.assertEqual(
                admission_limits["max_queued_tool_work"]["scope"], "per event loop"
            )
            self.assertIn(
                "Context admission settings do not change the process-wide admission gate limits.",
                result,
            )
        finally:
            context.close()

    def test_runtime_diagnostics_uses_context_origins_without_engine_overrides(self):
        settings = load_settings({}, warn_on_legacy_state_transition=False)
        context = server.create_service_context(
            settings,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        try:
            with server._activate_service_context(context):
                result = server.get_runtime_diagnostics()
            line = next(
                line
                for line in result.splitlines()
                if line.startswith("Effective engine settings: ")
            )
            engine_settings = json.loads(line.split(": ", 1)[1])
            self.assertEqual(engine_settings["max_captures"]["value"], 256)
            self.assertEqual(
                engine_settings["max_captures"]["origin"]["kind"], "context setting"
            )
            self.assertEqual(
                engine_settings["max_captures"]["origin"]["source"], "default"
            )
            self.assertEqual(
                engine_settings["embedding_warmup_enabled"]["value"], False
            )
            self.assertEqual(
                engine_settings["embedding_warmup_enabled"]["origin"]["kind"],
                "engine_options",
            )
        finally:
            context.close()

    def test_runtime_diagnostics_marks_supplied_engine_origins_unknown(self):
        settings = load_settings(
            {"EPHEMERAL_MAX_CAPTURES": "5"},
            warn_on_legacy_state_transition=False,
        )
        supplied_engine = server.EphemeralEngine(
            settings=settings,
            max_captures=7,
            embedding_warmup=False,
            semantic_prefetch=False,
        )
        context = server.ServiceContext(settings, engine=supplied_engine)
        try:
            with server._activate_service_context(context):
                result = server.get_runtime_diagnostics()
            line = next(
                line
                for line in result.splitlines()
                if line.startswith("Effective engine settings: ")
            )
            engine_settings = json.loads(line.split(": ", 1)[1])
            self.assertEqual(engine_settings["max_captures"]["value"], 7)
            self.assertEqual(
                engine_settings["max_captures"]["origin"],
                {"kind": "unknown", "reason": "engine supplied directly"},
            )
        finally:
            context.close()

    def test_runtime_diagnostics_marks_contextvar_engine_origin_unknown(self):
        settings = load_settings({}, warn_on_legacy_state_transition=False)
        context = server.create_service_context(
            settings,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        external_engine = server.EphemeralEngine(
            settings=settings,
            max_captures=9,
            embedding_warmup=False,
            semantic_prefetch=False,
        )
        token = server._ENGINE_OVERRIDE.set(external_engine)
        try:
            with server._activate_service_context(context):
                result = server.get_runtime_diagnostics()
            line = next(
                line
                for line in result.splitlines()
                if line.startswith("Effective engine settings: ")
            )
            engine_settings = json.loads(line.split(": ", 1)[1])
            self.assertEqual(engine_settings["max_captures"]["value"], 9)
            self.assertEqual(
                engine_settings["max_captures"]["origin"],
                {"kind": "unknown", "reason": "active engine is externally supplied"},
            )
        finally:
            server._ENGINE_OVERRIDE.reset(token)
            external_engine.shutdown()
            context.close()

    def test_runtime_diagnostics_reports_runtime_index_budget_origin(self):
        settings = load_settings({}, warn_on_legacy_state_transition=False)
        context = server.create_service_context(
            settings,
            engine_options={"embedding_warmup": False, "semantic_prefetch": False},
        )
        try:
            with (
                patch.dict(
                    os.environ,
                    {"EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET": "1"},
                    clear=False,
                ),
                server._activate_service_context(context),
            ):
                server.set_semantic_index_budget(6)
                result = server.get_runtime_diagnostics()
            line = next(
                line
                for line in result.splitlines()
                if line.startswith("Effective engine settings: ")
            )
            engine_settings = json.loads(line.split(": ", 1)[1])
            self.assertEqual(engine_settings["max_indexed_chunks"]["value"], 6)
            self.assertEqual(
                engine_settings["max_indexed_chunks"]["origin"],
                {
                    "kind": "runtime adjustment",
                    "operation": "set_semantic_index_budget",
                },
            )
        finally:
            context.close()

    def test_diagnostics_scalar_omits_non_scalar_option_objects(self):
        self.assertEqual(diagnostics_tools._diagnostic_scalar(None), None)
        self.assertEqual(diagnostics_tools._diagnostic_scalar("value"), "value")
        self.assertEqual(diagnostics_tools._diagnostic_scalar(3), 3)
        self.assertEqual(diagnostics_tools._diagnostic_scalar(False), False)
        self.assertEqual(diagnostics_tools._diagnostic_scalar(1.5), 1.5)
        self.assertEqual(diagnostics_tools._diagnostic_scalar(float("inf")), "inf")
        self.assertEqual(diagnostics_tools._diagnostic_scalar(float("-inf")), "-inf")
        self.assertEqual(diagnostics_tools._diagnostic_scalar(float("nan")), "nan")
        self.assertEqual(
            diagnostics_tools._diagnostic_scalar(object()),
            "unavailable (non-scalar value omitted)",
        )

    def test_runtime_diagnostics_exposes_mcpserver_observability_limitations(self):
        with patch.object(
            diagnostics_tools,
            "_mcpserver_compatibility_diagnostics",
            return_value={
                "sdk_version": "2.test",
                "validation_metrics": "partial",
                "tools_without_validation_metrics": ["capture_text"],
                "validation_observation_failures": {"search_capture": "RuntimeError"},
                "instruction_refresh": "unavailable",
                "instruction_refresh_error_type": "AttributeError",
            },
        ):
            result = server.get_runtime_diagnostics()

        self.assertIn("MCPServer 2.test compatibility limitation:", result)
        self.assertIn("validation metrics unavailable for capture_text", result)
        self.assertIn(
            "validation metrics failed during observation for search_capture", result
        )
        self.assertIn("runtime instruction refresh unavailable", result)
        self.assertIn("Tool dispatch remains available.", result)

    def test_runtime_diagnostics_reports_active_log_file_and_level(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "events.jsonl"
            logger = server.logging.Logger(
                "diagnostics-test", level=server.logging.INFO
            )
            handler = server.logging.FileHandler(log_path, encoding="utf-8")
            logger.addHandler(handler)
            try:
                with patch.object(diagnostics_tools, "LOGGER", logger):
                    result = server.get_runtime_diagnostics()
            finally:
                handler.close()

        self.assertIn(f"Log file: {log_path}", result)
        self.assertIn("Log level: INFO", result)

    def test_runtime_diagnostics_distinguishes_unavailable_and_unconfigured_log_file(
        self,
    ):
        logger = server.logging.Logger("diagnostics-test", level=server.logging.WARNING)
        configured_path = "/tmp/unavailable-diagnostics-test.jsonl"
        with (
            patch.object(diagnostics_tools, "LOGGER", logger),
            patch.dict(
                os.environ, {"EPHEMERAL_LOG_FILE": configured_path}, clear=False
            ),
        ):
            unavailable = server.get_runtime_diagnostics()
        with (
            patch.object(diagnostics_tools, "LOGGER", logger),
            patch.dict(os.environ, {"EPHEMERAL_LOG_FILE": ""}, clear=False),
        ):
            unconfigured = server.get_runtime_diagnostics()

        self.assertIn(
            f"Log file: unavailable (configured path: {configured_path})",
            unavailable,
        )
        self.assertIn("Log file: not configured", unconfigured)
        self.assertIn("Log level: WARNING", unconfigured)

    def test_runtime_index_budget_adjustment_requires_opt_in_and_reports_result(self):
        with patch.dict(
            os.environ, {"EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET": "0"}, clear=False
        ):
            direct_disabled = json.loads(server.set_semantic_index_budget(4))
        self.assertEqual(direct_disabled["status"], "error")
        self.assertEqual(
            direct_disabled["error"]["code"],
            "index_budget_disabled",
        )
        with patch.dict(
            os.environ, {"EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET": "1"}, clear=False
        ):
            result = json.loads(server.set_semantic_index_budget(4))
        self.assertEqual(result["effective"], 4)
        self.assertEqual(server.engine.get_buffer_stats()["max_indexed_chunks"], 4)
        with patch.dict(
            os.environ, {"EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET": "1"}, clear=False
        ):
            invalid = json.loads(server.set_semantic_index_budget("4"))
        self.assertEqual(invalid["status"], "error")
        self.assertEqual(invalid["error"]["code"], "invalid_index_budget")
        self.assertEqual(
            invalid["error"]["message"],
            "max_indexed_chunks must be a positive integer",
        )

    def test_runtime_index_budget_mcp_errors_use_specific_codes(self):
        with patch.object(
            configuration_tools,
            "runtime_index_budget_adjustment_enabled",
            return_value=False,
        ):
            direct = server.set_semantic_index_budget(4)
            mcp_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "set_semantic_index_budget",
                    {"max_indexed_chunks": 4},
                )
            )

        direct = json.loads(direct)
        self.assertEqual(direct["status"], "error")
        self.assertEqual(direct["error"]["code"], "index_budget_disabled")
        self.assertTrue(mcp_response.is_error)
        mcp_error = json.loads(mcp_response.content[0].text)
        self.assertEqual(mcp_error["status"], "error")
        self.assertEqual(mcp_error["error"]["code"], "index_budget_disabled")
        self.assertEqual(direct["error"]["code"], mcp_error["error"]["code"])
        self.assertEqual(
            direct["error"]["message"],
            mcp_error["error"]["message"],
        )
        self.assertEqual(
            mcp_error["error"]["message"],
            "runtime lexical-index budget adjustment is disabled; set "
            "EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET=1 for this adjustment request to enable it.",
        )
        self.assertIsInstance(mcp_error["error"]["details"]["call_id"], str)

        with (
            patch.object(
                configuration_tools,
                "runtime_index_budget_adjustment_enabled",
                return_value=True,
            ),
            patch.object(
                configuration_tools._active_engine(),
                "set_max_indexed_chunks",
                side_effect=ValueError("budget must be non-negative"),
            ),
        ):
            direct = server.set_semantic_index_budget(-1)
            mcp_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "set_semantic_index_budget",
                    {"max_indexed_chunks": -1},
                )
            )

        direct = json.loads(direct)
        self.assertEqual(direct["status"], "error")
        self.assertEqual(direct["error"]["code"], "invalid_index_budget")
        self.assertEqual(direct["error"]["message"], "budget must be non-negative")
        self.assertTrue(mcp_response.is_error)
        mcp_error = json.loads(mcp_response.content[0].text)
        self.assertEqual(mcp_error["status"], "error")
        self.assertEqual(mcp_error["error"]["code"], "invalid_index_budget")
        self.assertEqual(mcp_error["error"]["message"], "budget must be non-negative")
        self.assertIsInstance(mcp_error["error"]["details"]["call_id"], str)

    def test_runtime_diagnostics_reports_explicit_and_default_socket_modes(self):
        with patch.object(
            server,
            "SETTINGS",
            load_settings(
                {"EPHEMERAL_SOCKET_PATH": "/tmp/diagnostic.sock"},
                warn_on_legacy_state_transition=False,
            ),
        ):
            explicit = server.get_runtime_diagnostics()
        with patch.object(
            server,
            "SETTINGS",
            load_settings({}, warn_on_legacy_state_transition=False),
        ):
            default = server.get_runtime_diagnostics()

        self.assertIn("Socket mode: explicit path", explicit)
        self.assertIn("Socket mode: shared default path", default)

    def test_mcp_instructions_report_socket_state_without_routing_guidance(self):
        with (
            patch.object(mcp_transport, "socket_isolation_required", return_value=True),
            patch.object(
                mcp_transport, "socket_isolation_configured", return_value=True
            ),
        ):
            instructions = mcp_transport._mcp_instructions()

        self.assertIn("Socket isolation is configured", instructions)
        self.assertIn("Socket lifecycle is", instructions)
        self.assertLess(len(instructions), 200)
        for routing_text in (
            "execute_and_capture",
            "start_execution",
            "tool-call window",
            "get_execution_output",
        ):
            self.assertNotIn(routing_text, instructions)

    def test_mcp_instructions_describe_legacy_socket_mode(self):
        with (
            patch.object(
                mcp_transport, "socket_isolation_required", return_value=False
            ),
            patch.object(
                mcp_transport, "socket_isolation_configured", return_value=False
            ),
        ):
            instructions = mcp_transport._mcp_instructions()

        self.assertIn("legacy single-session mode", instructions)

    def test_mcp_instructions_report_missing_required_isolation(self):
        with (
            patch.object(mcp_transport, "socket_isolation_required", return_value=True),
            patch.object(
                mcp_transport, "socket_isolation_configured", return_value=False
            ),
        ):
            instructions = mcp_transport._mcp_instructions()

        self.assertIn("startup must fail", instructions)

    def test_mcp_instructions_report_failed_socket(self):
        with patch.object(
            socket_transport,
            "_socket_lifecycle",
            return_value=("failed", "RuntimeError: unavailable"),
        ):
            instructions = mcp_transport._mcp_instructions()

        self.assertIn(
            "Socket lifecycle is failed (RuntimeError: unavailable)", instructions
        )

    def test_mcp_instructions_refresh_before_serving(self):
        with patch.object(
            mcp_transport, "_mcp_instructions", return_value="ready-state guidance"
        ):
            mcp_transport._refresh_mcp_instructions()

        self.assertEqual(mcp_transport.mcp.instructions, "ready-state guidance")

    def test_runtime_diagnostics_includes_enabled_local_metrics(self):
        original_metrics = server.METRICS
        original_engine_metrics = server.engine.metrics
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        server.engine.metrics = metrics
        try:
            result = server.get_runtime_diagnostics()
        finally:
            server.METRICS = original_metrics
            server.engine.metrics = original_engine_metrics

        self.assertIn("Local metrics: enabled", result)
        self.assertIn('"enabled": true', result)
        self.assertIn('"get_runtime_diagnostics": {', result)
        self.assertIn('"used": 1', result)

    def test_buffer_stats_includes_enabled_local_metrics_without_content(self):
        original_metrics = server.METRICS
        original_engine_metrics = server.engine.metrics
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        server.engine.metrics = metrics
        try:
            server.capture_text("secret metrics payload", label="private metrics label")
            result = server.get_buffer_stats()
        finally:
            server.METRICS = original_metrics
            server.engine.metrics = original_engine_metrics

        self.assertIn("Local metrics: {", result)
        self.assertIn("Data-path bytes: {", result)
        self.assertIn('"captures": 1', result)
        self.assertIn('"interface_coverage": {', result)
        self.assertIn('"available": 22', result)
        self.assertIn('"get_buffer_stats": {', result)
        self.assertNotIn("secret metrics payload", result)
        self.assertNotIn("private metrics label", result)

    def test_usage_metrics_returns_versioned_json_snapshot(self):
        original_metrics = server.METRICS
        original_engine_metrics = server.engine.metrics
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        server.engine.metrics = metrics
        try:
            payload = json.loads(server.get_usage_metrics())
        finally:
            server.METRICS = original_metrics
            server.engine.metrics = original_engine_metrics

        self.assertEqual(payload["schema_version"], 2)
        self.assertTrue(payload["enabled"])
        self.assertEqual(payload["scope"], "process")
        self.assertEqual(
            payload["capture_removals_by_reason"],
            {"count": 0, "bytes": 0, "chunks": 0, "clear": 0, "budget": 0},
        )
        self.assertEqual(
            payload["capture_rejections_by_reason"],
            {"bytes": 0, "chunks": 0},
        )
        self.assertIn("started_at", payload)
        self.assertIn("snapshot_at", payload)
        self.assertEqual(payload["interface_coverage"]["available"], 22)
        self.assertNotIn(
            "get_usage_metrics", payload["interface_coverage"]["unused_tools"]
        )
        self.assertEqual(
            payload["interface_coverage"]["by_category"]["diagnostics"]["used"],
            1,
        )
        self.assertIn("workflow_effectiveness", payload)
        self.assertEqual(payload["tools"]["get_usage_metrics"]["calls"], 1)
        self.assertIn("snapshot_token", payload)

    def test_usage_metrics_returns_task_window_delta(self):
        original_metrics = server.METRICS
        original_engine_metrics = server.engine.metrics
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        server.engine.metrics = metrics
        try:
            baseline = json.loads(server.get_usage_metrics())
            server.capture_text("window payload")
            delta_raw = server.get_usage_metrics(since=baseline["snapshot_token"])
            delta = json.loads(delta_raw)
            next_delta = json.loads(
                server.get_usage_metrics(since=delta["snapshot_token"])
            )
        finally:
            server.METRICS = original_metrics
            server.engine.metrics = original_engine_metrics

        self.assertEqual(delta["schema_version"], 2)
        self.assertEqual(delta["window"]["status"], "ok")
        self.assertEqual(delta["window"]["kind"], "delta")
        self.assertEqual(delta["window"]["started_at"], baseline["snapshot_at"])
        self.assertEqual(delta["tools"]["capture_text"]["calls"], 1)
        self.assertEqual(delta["tools"]["get_usage_metrics"]["calls"], 1)
        self.assertEqual(delta["events"]["captures"], 1)
        self.assertEqual(
            delta["capture_removals_by_reason"],
            {"count": 0, "bytes": 0, "chunks": 0, "clear": 0, "budget": 0},
        )
        self.assertEqual(
            delta["capture_rejections_by_reason"],
            {"bytes": 0, "chunks": 0},
        )
        self.assertEqual(delta["interface_coverage"]["used"], 2)
        self.assertIn("snapshot_token", delta)

        self.assertEqual(next_delta["tools"]["get_usage_metrics"]["calls"], 1)
        self.assertEqual(next_delta["tools"]["get_usage_metrics"]["successes"], 1)
        self.assertEqual(
            next_delta["bytes"]["tool_response_bytes"],
            len(delta_raw.encode("utf-8")),
        )

    def test_mcp_errors_include_lifecycle_call_id_and_hide_exception_text(self):
        context = server.create_service_context(
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        app = server.create_mcp_server(context)
        try:
            with patch.object(instrumentation_tools, "log_event") as log:
                returned_error = asyncio.run(
                    app.call_tool(
                        "get_capture_summary",
                        {"capture_id": "missing-call-id-capture"},
                    )
                )
            returned_lifecycle = [
                call
                for call in log.call_args_list
                if call.args[2] in {"mcp_tool_started", "mcp_tool_completed"}
            ]
            returned_call_id = returned_lifecycle[-1].kwargs["call_id"]
            self.assertEqual(
                returned_error.structured_content["error"]["details"]["call_id"],
                returned_call_id,
            )
            self.assertTrue(returned_error.is_error)

            with (
                patch.object(
                    context.engine,
                    "get_summary",
                    side_effect=RuntimeError("private exception text"),
                ),
                patch.object(instrumentation_tools, "log_event") as log,
            ):
                unexpected_error = asyncio.run(
                    app.call_tool(
                        "get_capture_summary",
                        {"capture_id": "exception-call-id-capture"},
                    )
                )
            failure_event = next(
                call for call in log.call_args_list if call.args[2] == "mcp_tool_failed"
            )
            self.assertEqual(
                unexpected_error.structured_content["status"],
                "error",
            )
            self.assertTrue(unexpected_error.is_error)
            self.assertEqual(
                unexpected_error.structured_content["error"]["code"],
                "operation_failed",
            )
            self.assertEqual(
                unexpected_error.structured_content["error"]["message"],
                "The operation failed unexpectedly.",
            )
            self.assertEqual(
                unexpected_error.structured_content["error"]["details"]["call_id"],
                failure_event.kwargs["call_id"],
            )
            self.assertNotIn("private exception text", repr(unexpected_error))
        finally:
            context.close()

    def test_unstructured_mcp_tool_exceptions_return_generic_json_errors(self):
        def fail_with_private_text():
            raise RuntimeError("private exception text")

        adapter = self.build_mcp_adapter(
            fail_with_private_text,
            "unexpected_plain_probe",
            "diagnostics",
            result_policy="legacy_text",
        )
        result = asyncio.run(adapter())
        payload = mcp_result_payload(result)

        self.assertTrue(result.is_error)
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["error"]["code"], "operation_failed")
        self.assertEqual(
            payload["error"]["message"],
            "The operation failed unexpectedly.",
        )
        self.assertIsInstance(payload["error"]["details"]["call_id"], str)
        self.assertNotIn("private exception text", mcp_result_text(result))

    def test_execution_api_errors_use_versioned_mcp_envelope_and_native_error_flag(
        self,
    ):
        with patch(
            "ephemeral_buffer_mcp.tools.execution_responses.get_active_execution_manager"
        ) as get_manager:
            get_manager.return_value.public.side_effect = KeyError(
                "missing-native-error-flag"
            )
            result = asyncio.run(
                self.call_mcp_tool_inline(
                    "get_execution",
                    {"execution_id": "missing-native-error-flag"},
                )
            )

        body = mcp_result_text(result)
        payload = json.loads(body)
        self.assertTrue(result.is_error)
        self.assertEqual(
            result.structured_content["schema_version"], TOOL_RESPONSE_SCHEMA_VERSION
        )
        self.assertEqual(result.structured_content["payload_schema_version"], 2)
        self.assertEqual(result.structured_content["data"], payload)
        self.assertEqual(result.structured_content["status"], "error")
        self.assertEqual(payload["status"], "error")
        self.assertEqual(payload["error"]["code"], "execution_not_found")
        self.assertIsInstance(payload["error"]["details"]["call_id"], str)
        self.assertEqual(
            body,
            json.dumps(
                payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ),
        )

    def test_successful_legacy_json_response_remains_text(self):
        response_text = '{"status":"ok","message":"still legacy text"}'
        adapter = self.build_mcp_adapter(
            lambda: response_text,
            "legacy_success_probe",
            "configuration",
            result_policy="legacy_text",
        )

        result = asyncio.run(adapter())

        self.assertIsInstance(result, str)
        self.assertEqual(result, response_text)

    def test_call_tool_result_size_matches_success_and_error_wire_flags(self):
        envelopes = (
            server.ToolResponseEnvelope(
                status="ok", data={"message": "done"}, text="done"
            ),
            server.ToolResponseEnvelope(
                status="error",
                error=server.ToolErrorEnvelope(
                    code="capture_not_found", message="missing capture"
                ),
                text="Error: missing capture",
            ),
        )

        for envelope in envelopes:
            with self.subTest(status=envelope.status):
                result = mcp_transport._call_tool_result(envelope)
                encoded_result = result.model_dump_json(by_alias=True).encode("utf-8")
                self.assertEqual(result.is_error, envelope.status == "error")
                self.assertEqual(
                    call_tool_result_bytes(envelope),
                    len(encoded_result),
                )

    def test_legacy_json_error_correlation_ignores_non_text_values(self):
        self.assertIsNone(mcp_transport._correlate_json_error(None, "call-id"))
        self.assertIsNone(mcp_transport._legacy_text_result(None))

    def test_mcp_session_scope_binding_without_request_context_is_a_noop(self):
        original_metrics = server.METRICS
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        try:
            with mcp_transport._bind_mcp_metrics_scope():
                with metrics.measure("no_context_probe"):
                    pass
        finally:
            server.METRICS = original_metrics

        self.assertEqual(metrics.snapshot()["scope"], "process")
        self.assertEqual(metrics.snapshot()["tools"]["no_context_probe"]["calls"], 1)

    def test_mcp_session_attribution_is_opaque_and_isolated(self):
        original_metrics = server.METRICS
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics

        class FakeConnection:
            pass

        connection_a = FakeConnection()
        connection_b = FakeConnection()

        def request_context_for(connection, method="tools/call"):
            return SimpleNamespace(
                method=method,
                session=SimpleNamespace(_connection=connection),
            )

        middleware = mcp_transport._MCPRequestMetricsMiddleware(server.DEFAULT_SERVICES)

        async def snapshot_for(request_context, *, measure=False):
            async def call_next(_context):
                if measure:
                    with metrics.measure("capture_text"):
                        pass
                return metrics.snapshot(
                    available_tools=("capture_text",),
                    include_snapshot_token=True,
                )

            return await middleware(request_context, call_next)

        try:
            first, repeat, second = asyncio.run(
                self._exercise_mcp_scope(
                    snapshot_for,
                    request_context_for(connection_a),
                    request_context_for(connection_a),
                    request_context_for(connection_b),
                )
            )
        finally:
            server.METRICS = original_metrics

        self.assertEqual(first["scope"], "mcp_session")
        self.assertEqual(first["interface_coverage"]["used"], 1)
        self.assertEqual(repeat["attribution"]["id"], first["attribution"]["id"])
        self.assertNotEqual(second["attribution"]["id"], first["attribution"]["id"])
        self.assertEqual(second["interface_coverage"]["used"], 0)
        self.assertEqual(
            metrics.snapshot(scope_key="process")["tools"]["capture_text"]["calls"],
            1,
        )
        self.assertNotIn("FakeConnection", json.dumps(first))

    def test_nonweak_mcp_session_fallback_is_bounded_and_identity_safe(self):
        original_metrics = server.METRICS
        original_fallback = mcp_transport._MCP_SESSION_SCOPE_FALLBACK.copy()
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics

        class NonWeakConnection:
            __slots__ = ()
            __hash__ = None

        connection_a = NonWeakConnection()
        connection_b = NonWeakConnection()

        def request_context_for(connection):
            return SimpleNamespace(
                method="tools/call",
                session=SimpleNamespace(_connection=connection),
            )

        middleware = mcp_transport._MCPRequestMetricsMiddleware(server.DEFAULT_SERVICES)

        async def snapshot_for(request_context, *, measure=False):
            async def call_next(_context):
                if measure:
                    with metrics.measure("capture_text"):
                        pass
                return metrics.snapshot(available_tools=("capture_text",))

            return await middleware(request_context, call_next)

        try:
            mcp_transport._MCP_SESSION_SCOPE_FALLBACK.clear()
            first, repeat, second = asyncio.run(
                self._exercise_mcp_scope(
                    snapshot_for,
                    request_context_for(connection_a),
                    request_context_for(connection_a),
                    request_context_for(connection_b),
                )
            )

            async def fill_nonweak_fallback():
                for _ in range(mcp_transport.MAX_MCP_SESSION_SCOPE_FALLBACK + 1):
                    request_context = request_context_for(NonWeakConnection())

                    async def call_next(_context):
                        return None

                    await middleware(request_context, call_next)

            asyncio.run(fill_nonweak_fallback())
            self.assertEqual(
                len(mcp_transport._MCP_SESSION_SCOPE_FALLBACK),
                mcp_transport.MAX_MCP_SESSION_SCOPE_FALLBACK,
            )
        finally:
            mcp_transport._MCP_SESSION_SCOPE_FALLBACK.clear()
            mcp_transport._MCP_SESSION_SCOPE_FALLBACK.update(original_fallback)
            server.METRICS = original_metrics

        self.assertEqual(repeat["attribution"]["id"], first["attribution"]["id"])
        self.assertNotEqual(second["attribution"]["id"], first["attribution"]["id"])
        self.assertLessEqual(
            len(mcp_transport._MCP_SESSION_SCOPE_FALLBACK),
            mcp_transport.MAX_MCP_SESSION_SCOPE_FALLBACK,
        )

    async def _exercise_mcp_scope(
        self,
        snapshot_for,
        first_context,
        repeat_context,
        second_context,
    ):
        first = await snapshot_for(first_context, measure=True)
        repeat = await snapshot_for(repeat_context)
        second = await snapshot_for(second_context)
        return first, repeat, second

    def test_registered_tools_match_mcpserver_inventory(self):
        mcp_tools = asyncio.run(mcp_transport.mcp.list_tools())
        mcp_names = tuple(tool.name for tool in mcp_tools)
        compact_catalog = json.dumps(
            {
                "tools": [
                    tool.model_dump(mode="json", by_alias=True, exclude_none=True)
                    for tool in mcp_tools
                ]
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        description_characters = sum(len(tool.description or "") for tool in mcp_tools)
        # Payload-versioned tools publish their full structured output schemas.
        self.assertLess(len(compact_catalog), 130000)
        self.assertLess(description_characters, 7000)
        self.assertLess(len(mcp_transport._mcp_instructions()), 200)

        self.assertEqual(mcp_names, tuple(get_tool_names()))
        self.assertEqual(
            set(mcp_names),
            set(get_tool_categories()),
        )
        self.assertEqual(
            get_tool_categories(),
            {
                "preflight_command": "diagnostics",
                "start_execution": "execution",
                "resume_execution": "execution",
                "cancel_execution": "execution",
                "get_execution": "execution",
                "get_execution_output": "execution",
                "list_executions": "execution",
                "get_execution_capacity": "execution",
                "retire_executions": "execution",
                "capture_text": "capture",
                "capture_file": "capture",
                "execute_and_capture": "capture",
                "consolidate_captures": "capture",
                "search_capture": "search",
                "get_capture_slice": "retrieval",
                "get_capture_summary": "retrieval",
                "list_captures": "retrieval",
                "clear_captures": "lifecycle",
                "get_buffer_stats": "diagnostics",
                "get_runtime_diagnostics": "diagnostics",
                "get_usage_metrics": "diagnostics",
                "set_semantic_index_budget": "configuration",
            },
        )
        self.assertEqual(len(mcp_names), 22)

    def test_mcp_tools_list_advertises_cache_hint_and_client_reuses_listing(self):
        from mcp import Client

        class CountingMiddleware:
            def __init__(self):
                self.tool_list_requests = 0

            async def __call__(self, request_context, call_next):
                if request_context.method == "tools/list":
                    self.tool_list_requests += 1
                return await call_next(request_context)

        app = server.create_mcp_server()
        counting = CountingMiddleware()
        app.middleware.append(counting)

        async def list_twice():
            async with Client(app) as client:
                first = await client.list_tools()
                second = await client.list_tools()
                return first, second

        first, second = asyncio.run(list_twice())
        self.assertEqual(
            tuple(tool.name for tool in first.tools),
            tuple(tool.name for tool in second.tools),
        )
        self.assertEqual(
            first.model_dump_json(by_alias=True).encode("utf-8"),
            second.model_dump_json(by_alias=True).encode("utf-8"),
        )
        self.assertEqual(counting.tool_list_requests, 1)
        self.assertEqual(
            app._lowlevel_server.cache_hints["tools/list"],
            server.MCP_TOOL_LIST_CACHE_HINTS["tools/list"],
        )
        self.assertEqual(
            server.MCP_TOOL_LIST_CACHE_HINTS["tools/list"].ttl_ms,
            server.MCP_TOOL_LIST_CACHE_TTL_MS,
        )

        counting.tool_list_requests = 0

        async def list_twice_legacy():
            async with Client(app, mode="legacy") as client:
                await client.list_tools()
                await client.list_tools()

        asyncio.run(list_twice_legacy())
        self.assertEqual(counting.tool_list_requests, 2)

    def test_usage_metrics_reports_disabled_state_as_versioned_json(self):
        original_metrics = server.METRICS
        server.METRICS = LocalMetrics(enabled=False)
        try:
            payload = json.loads(server.get_usage_metrics())
        finally:
            server.METRICS = original_metrics

        self.assertEqual(
            payload,
            {
                "enabled": False,
                "capture_rejections_by_reason": {"bytes": 0, "chunks": 0},
                "schema_version": 2,
            },
        )

    def test_metrics_snapshot_file_is_opt_in_and_content_free(self):
        from ephemeral_buffer_mcp.engine import EphemeralEngine

        original_metrics = server.METRICS
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        isolated_engine = EphemeralEngine(metrics=metrics, semantic_prefetch=False)
        engine_token = server._ENGINE_OVERRIDE.set(isolated_engine)
        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_METRICS_FILE=os.path.join(
                            directory, "ephemeral_buffer_mcp.metrics.json"
                        )
                    ),
                ),
            ):
                server.capture_text(
                    "private snapshot content", label="private snapshot label"
                )
                server._write_metrics_snapshot()
                snapshot = json.loads(
                    Path(directory, "ephemeral_buffer_mcp.metrics.json").read_text(
                        encoding="utf-8"
                    )
                )
        finally:
            server._ENGINE_OVERRIDE.reset(engine_token)
            isolated_engine.shutdown()
            server.METRICS = original_metrics

        self.assertEqual(
            snapshot["bytes"]["capture_input_bytes"], len("private snapshot content")
        )
        self.assertNotIn("private snapshot content", json.dumps(snapshot))
        self.assertNotIn("private snapshot label", json.dumps(snapshot))

    def test_metrics_snapshot_honors_explicit_service_context(self):
        with tempfile.TemporaryDirectory() as directory:
            default_path = os.path.join(directory, "default.metrics.json")
            custom_path = os.path.join(directory, "custom.metrics.json")
            default_context = server.ServiceContext(
                settings_with_environment(
                    EPHEMERAL_METRICS="1",
                    EPHEMERAL_METRICS_FILE=default_path,
                ),
                engine_options={"semantic_prefetch": False, "embedding_warmup": False},
            )
            custom_context = server.ServiceContext(
                settings_with_environment(
                    EPHEMERAL_METRICS="1",
                    EPHEMERAL_METRICS_FILE=custom_path,
                ),
                engine_options={"semantic_prefetch": False, "embedding_warmup": False},
            )
            original_default_services = server.DEFAULT_SERVICES
            server.DEFAULT_SERVICES = default_context
            try:
                default_context.engine.ingest("default metrics", label="default")
                custom_context.engine.ingest("custom metrics content", label="custom")
                with server._activate_service_context(custom_context):
                    server._write_metrics_snapshot(server.DEFAULT_SERVICES)

                self.assertTrue(Path(default_path).exists())
                self.assertFalse(Path(custom_path).exists())
                snapshot = json.loads(Path(default_path).read_text(encoding="utf-8"))
                self.assertEqual(
                    snapshot["bytes"]["capture_input_bytes"],
                    len("default metrics"),
                )

                with server._activate_service_context(custom_context):
                    server._write_metrics_snapshot()
                self.assertTrue(Path(custom_path).exists())
            finally:
                server.DEFAULT_SERVICES = original_default_services
                default_context.close()
                custom_context.close()

    def test_metrics_snapshot_file_refreshes_after_async_index_completion(self):
        import numpy as numpy_module

        import ephemeral_buffer_mcp.semantic_index as semantic_index
        from ephemeral_buffer_mcp.engine import EphemeralEngine

        original_metrics = server.METRICS
        original_numpy = semantic_index.np
        metrics = LocalMetrics(enabled=True)
        server.METRICS = metrics
        semantic_index.np = numpy_module
        started = threading.Event()
        release = threading.Event()
        snapshot_written = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = EphemeralEngine(
            max_captures=1,
            semantic_prefetch=True,
            semantic_prefetch_workers=1,
            metrics=metrics,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()

        def write_snapshot():
            server._write_metrics_snapshot()
            snapshot_written.set()

        engine.set_metrics_snapshot_callback(write_snapshot)
        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_METRICS_FILE=os.path.join(
                            directory, "ephemeral_buffer_mcp.metrics.json"
                        )
                    ),
                ),
            ):
                capture = engine.ingest("async snapshot content", label="private")
                self.assertTrue(started.wait(timeout=2))
                with engine._lock:
                    prefetch_done = engine._semantic_index._prefetch_running[
                        capture.capture_id
                    ]
                release.set()
                self.assertTrue(prefetch_done.wait(timeout=2))
                self.assertTrue(snapshot_written.wait(timeout=2))
                snapshot = json.loads(
                    Path(directory, "ephemeral_buffer_mcp.metrics.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertEqual(snapshot["semantic_index"]["prefetch"]["completed"], 1)
        finally:
            release.set()
            engine.shutdown()
            semantic_index.np = original_numpy
            server.METRICS = original_metrics

    def test_metrics_snapshot_file_skips_disabled_metrics(self):
        original_metrics = server.METRICS
        server.METRICS = LocalMetrics(enabled=False)
        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_METRICS_FILE=os.path.join(
                            directory, "ephemeral_buffer_mcp.metrics.json"
                        )
                    ),
                ),
            ):
                server._write_metrics_snapshot()
                self.assertFalse(
                    Path(directory, "ephemeral_buffer_mcp.metrics.json").exists()
                )
        finally:
            server.METRICS = original_metrics

    def test_metrics_snapshot_file_write_failure_is_logged(self):
        original_metrics = server.METRICS
        server.METRICS = LocalMetrics(enabled=True)
        try:
            with (
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_METRICS_FILE="/tmp/metrics.json"
                    ),
                ),
                patch.object(server.os, "replace", side_effect=OSError("read-only")),
                self.assertLogs("ephemeral_buffer.server", level="WARNING") as logs,
            ):
                server._write_metrics_snapshot()
        finally:
            server.METRICS = original_metrics
        self.assertTrue(
            any("metrics_snapshot_write_failed" in entry for entry in logs.output)
        )

    def test_metrics_snapshot_serialization_failure_does_not_replace_tool_result(self):
        original_metrics = server.METRICS
        server.METRICS = LocalMetrics(enabled=True)
        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_METRICS_FILE=os.path.join(directory, "metrics.json")
                    ),
                ),
                patch.object(server, "_metrics_snapshot", return_value=object()),
                self.assertLogs("ephemeral_buffer.server", level="WARNING") as logs,
            ):

                @instrumentation_tools._instrument_tool("metrics_serialization_probe")
                def successful_tool():
                    return "successful result"

                self.assertEqual(successful_tool(), "successful result")
        finally:
            server.METRICS = original_metrics

        self.assertTrue(
            any("metrics_snapshot_write_failed" in entry for entry in logs.output)
        )

    def test_metrics_snapshot_cleanup_failure_is_ignored(self):
        original_metrics = server.METRICS
        server.METRICS = LocalMetrics(enabled=True)
        try:
            with (
                tempfile.TemporaryDirectory() as directory,
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_METRICS_FILE=os.path.join(
                            directory, "ephemeral_buffer_mcp.metrics.json"
                        )
                    ),
                ),
                patch.object(server.os, "replace", side_effect=OSError("read-only")),
                patch.object(Path, "unlink", side_effect=OSError("cleanup failed")),
                self.assertLogs("ephemeral_buffer.server", level="WARNING"),
            ):
                server._write_metrics_snapshot()
        finally:
            server.METRICS = original_metrics

    def test_runtime_package_version_falls_back_to_source_checkout(self):
        with (
            patch.object(
                server.Path, "read_text", side_effect=OSError("missing metadata")
            ),
            patch.object(
                diagnostics_tools,
                "package_version",
                side_effect=diagnostics_tools.PackageNotFoundError(),
            ),
        ):
            self.assertEqual(
                diagnostics_tools._runtime_package_version(), "source checkout"
            )

    def test_capture_file_reads_and_labels_content(self):
        with tempfile.TemporaryDirectory() as directory:
            file_path = Path(directory) / "capture.log"
            file_path.write_text("file content", encoding="utf-8")

            result = server.capture_file(str(file_path))

        summary = json.loads(result)
        self.assertEqual(summary["status"], "captured")
        self.assertEqual(summary["source"], "file")
        self.assertEqual(summary["label"], "capture.log")
        self.assertNotIn("previews", summary)

    def test_capture_text_formats_diff_metadata(self):
        diff = """diff --git a/old.txt b/new.txt
--- a/old.txt
+++ b/new.txt
@@ -1 +1 @@
-old
+new
"""
        result = server.capture_text(diff, label="patch", content_type="diff")

        summary = json.loads(result)
        self.assertEqual(summary["content_type"], "diff")
        self.assertIn("new.txt", summary["diff"]["file_map"])

    def test_execute_reports_failed_and_truncated_command(self):
        output = "x" * 700
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=(output, 7, True, 700, False),
        ):
            result = server.execute_and_capture(
                "failing-command", max_output_bytes=1024
            )

        summary = json.loads(result)
        self.assertEqual(summary["status"], "failed")
        self.assertEqual(summary["exit_code"], 7)
        self.assertTrue(summary["truncated"])
        self.assertEqual(summary["original_byte_size"], 700)
        self.assertEqual(summary["original_estimated_tokens"], 175)
        self.assertEqual(summary["source"], "command")

    def test_execute_bounds_long_command_metadata(self):
        command = "echo " + ("x" * 10_000)
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=("output", 0, False, 6, False),
        ):
            result = json.loads(server.execute_and_capture(command))

        self.assertLessEqual(
            len(result["command"].encode("utf-8")),
            server.SUMMARY_COMMAND_MAX_BYTES,
        )
        self.assertTrue(result["command_truncated"])
        self.assertTrue(
            result["command"].endswith(server.SUMMARY_COMMAND_TRUNCATION_MARKER)
        )

    def test_invalid_command_metrics_are_rejected_before_execution(self):
        with patch.object(capture_tools, "run_command_bounded") as run:
            result = server.execute_and_capture(
                "would-not-run",
                structured_metrics={"value": float("nan")},
            )

        self.assertIn("Error: invalid structured_metrics", result)
        run.assert_not_called()

    def test_invalid_file_metrics_are_rejected_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            file_path = Path(directory) / "capture.log"
            file_path.write_text("file content", encoding="utf-8")
            with patch.object(capture_tools, "read_file_bounded") as read:
                result = server.capture_file(
                    str(file_path),
                    structured_metrics={"value": float("nan")},
                )

        self.assertIn("Error: invalid structured_metrics", result)
        read.assert_not_called()

    def test_invalid_text_metrics_are_rejected_at_capture_boundary(self):
        result = server.capture_text(
            "would-not-ingest",
            structured_metrics={"value": float("nan")},
        )
        self.assertIn("Error: invalid structured_metrics", result)

    def test_execute_formats_diff_command_response(self):
        diff = "diff --git a/old.txt b/new.txt\n--- a/old.txt\n+++ b/new.txt\n@@ -1 +1 @@\n-old\n+new\n"
        with patch.object(
            capture_tools,
            "run_command_bounded",
            return_value=(diff, 0, False, len(diff.encode()), False),
        ):
            result = server.execute_and_capture("git diff", max_output_bytes=1024)

        summary = json.loads(result)
        self.assertEqual(summary["content_type"], "diff")
        self.assertIn("new.txt", summary["diff"]["file_map"])

    def test_search_and_read_tools_report_missing_and_empty_results(self):
        self.assertIn(
            "Search Error", server.search_capture("query", capture_id="missing")
        )
        with patch.object(
            server.engine,
            "search",
            return_value={
                "status": "ok",
                "capture_id": "cap",
                "label": "label",
                "matches": [],
            },
        ):
            self.assertIn("No matches found", server.search_capture("query"))
        self.assertIn("Error:", server.get_capture_slice(1, 1, capture_id="missing"))
        self.assertIn("Error:", server.get_capture_summary(capture_id="missing"))

    def test_search_and_read_tools_format_matches_and_diff_summary(self):
        with patch.object(
            server.engine,
            "search",
            return_value={
                "status": "ok",
                "mode": "bm25",
                "capture_id": "cap",
                "label": "label",
                "total_lines": 2,
                "matches": [
                    {
                        "score": 1.0,
                        "matched_range": "1-1",
                        "context_range": "1-2",
                        "snippet": "match",
                    }
                ],
            },
        ):
            result = server.search_capture("query", mode="bm25")
        self.assertIn("Match #1", result)
        self.assertIn("match", result)

        with patch.object(
            server.engine,
            "get_slice_page",
            return_value={
                "status": "ok",
                "capture_id": "cap",
                "label": "label",
                "requested_start_line": 1,
                "requested_end_line": 1,
                "start_line": 1,
                "end_line": 1,
                "total_lines": 1,
                "segments": [
                    {
                        "line": 1,
                        "text": "line",
                        "byte_offset": 0,
                        "byte_length": 4,
                        "line_complete": True,
                        "separator_after": False,
                        "content_piece": "line",
                        "cursor_after": None,
                    }
                ],
            },
        ):
            self.assertIn("Lines 1 to 1", server.get_capture_slice(1, 1))
        with patch.object(
            server.engine,
            "get_summary",
            return_value={
                "status": "ok",
                "capture_id": "cap",
                "label": "diff",
                "content_type": "diff",
                "file_map": "new.txt [MODIFIED]",
                "diff_stats": "1 file",
                "timestamp": 1,
                "total_lines": 3,
                "byte_size": 10,
                "truncated": True,
                "original_byte_size": 20,
                "signals_summary": "None (Clean patch)",
            },
        ):
            summary = json.loads(server.get_capture_summary("cap"))
        self.assertEqual(summary["schema_version"], 1)
        self.assertEqual(set(summary), CAPTURE_SUMMARY_BASE_KEYS | {"diff"})
        self.assertEqual(
            set(summary["diff"]),
            {"stats", "file_map", "file_map_truncated", "omitted_file_count"},
        )
        self.assertTrue(summary["truncated"])
        self.assertEqual(summary["original_byte_size"], 20)
        self.assertIn("new.txt", summary["diff"]["file_map"])

        with patch.object(
            server.engine,
            "get_summary",
            return_value={
                "status": "ok",
                "capture_id": "cap",
                "label": "log",
                "timestamp": 1,
                "total_lines": 2,
                "byte_size": 10,
                "truncated": False,
                "signals_summary": "None detected",
                "head_preview": "head",
                "tail_preview": "tail",
            },
        ):
            regular = json.loads(
                server.get_capture_summary("cap", include_previews=True)
            )
        self.assertEqual(regular["previews"], {"head": "head", "tail": "tail"})
        self.assertEqual(set(regular), CAPTURE_SUMMARY_BASE_KEYS | {"previews"})

    def test_capture_summary_includes_warnings_metrics_and_token_estimate(self):
        result = server.capture_text(
            "2 tests passed\nWARNING: slow test\nOK",
            label="test-log",
            content_type="log",
            structured_metrics={"tests": 2, "duration_ms": 12.5},
        )

        summary = json.loads(result)
        self.assertEqual(summary["schema_version"], 1)
        self.assertEqual(summary["status"], "captured")
        self.assertEqual(summary["warnings"], [{"type": "warning", "count": 1}])
        self.assertEqual(summary["structured_metrics"]["tests"], 2)
        self.assertGreater(summary["estimated_tokens"], 0)
        self.assertNotIn("previews", summary)

        detailed = json.loads(
            server.get_capture_summary(summary["capture_id"], include_previews=True)
        )
        self.assertIn("previews", detailed)
        self.assertLess(len(result), len(json.dumps(detailed, separators=(",", ":"))))

    def test_summary_response_reduces_prompt_proxy_for_representative_outcomes(self):
        cases = {
            "success": ("completed\n" * 3, 0, False, 27, False),
            "failure": ("ERROR: command failed\n" * 3, 1, False, 66, False),
            "noisy": ("log line with useful context\n" * 500, 0, False, 15_000, False),
            "truncated": ("retained output\n" * 20, 1, True, 80_000, False),
            "timed_out": ("partial output\n" * 3, 124, False, 45, True),
        }
        reductions = {}
        for name, (
            output,
            exit_code,
            truncated,
            original_size,
            timed_out,
        ) in cases.items():
            with patch.object(
                capture_tools,
                "run_command_bounded",
                return_value=(output, exit_code, truncated, original_size, timed_out),
            ):
                compact = server.execute_and_capture(
                    f"representative-{name}",
                    content_type="log",
                    max_output_bytes=1024,
                )
            compact_payload = json.loads(compact)
            compact_capture_summary = {
                key: value
                for key, value in compact_payload.items()
                if key not in {"command_status", "capture_status", "cleanup_confirmed"}
            }
            detailed = server.get_capture_summary(
                compact_payload["capture_id"],
                include_previews=True,
            )
            compact_proxy = math.ceil(
                len(
                    json.dumps(compact_capture_summary, separators=(",", ":")).encode(
                        "utf-8"
                    )
                )
                / 4
            )
            detailed_proxy = math.ceil(len(detailed.encode("utf-8")) / 4)
            # Inline previews carry useful evidence, at a small token cost.
            self.assertLessEqual(compact_proxy, detailed_proxy + 32, name)
            reductions[name] = detailed_proxy - compact_proxy

        self.assertEqual(set(reductions), set(cases))
        self.assertGreater(reductions["noisy"], reductions["success"])

    def test_summary_payload_preserves_engine_errors(self):
        self.assertEqual(
            formatting_tools.summary_payload({"status": "error", "message": "missing"}),
            {"status": "error", "message": "missing"},
        )

    def test_summary_payload_defaults_to_current_schema_version(self):
        payload = formatting_tools.summary_payload(
            {
                "status": "ok",
                "capture_id": "cap-summary-version",
                "label": "summary version",
            }
        )

        self.assertEqual(payload["schema_version"], CAPTURE_SUMMARY_SCHEMA_VERSION)
        self.assertEqual(set(payload), CAPTURE_SUMMARY_BASE_KEYS)
        self.assertEqual(payload["evicted_captures"], [])
        self.assertEqual(payload["evicted_captures_omitted"], 0)

    def test_summary_payload_caps_eviction_details_and_accumulates_omissions(self):
        details = [
            {"capture_id": f"cap-{index}", "reasons": ["bytes"]}
            for index in range(server.MAX_CAPTURE_EVICTION_DETAILS + 5)
        ]
        payload = formatting_tools.summary_payload(
            {
                "status": "ok",
                "capture_id": "cap-summary-evictions",
                "label": "summary evictions",
                "evicted_captures": details,
                "evicted_captures_omitted": 2,
            }
        )

        self.assertEqual(
            len(payload["evicted_captures"]), server.MAX_CAPTURE_EVICTION_DETAILS
        )
        self.assertEqual(payload["evicted_captures_omitted"], 7)

    def test_summary_json_accepts_capture_view(self):
        capture = server.engine.ingest("summary json payload", label="summary-json")

        summary = json.loads(
            capture_tools._summary_json(
                capture.capture_id, include_previews=False, capture=capture
            )
        )

        self.assertEqual(summary["status"], "captured")
        self.assertEqual(summary["capture_id"], capture.capture_id)

    def test_diff_summary_bounds_large_file_maps(self):
        file_map = "\n".join(
            f"  - file-{index:05d}.txt (+1, -0) | Buffer Lines: L1-L2"
            for index in range(10_000)
        )
        payload = formatting_tools.summary_payload(
            {
                "status": "ok",
                "schema_version": 1,
                "capture_id": "cap-diff",
                "label": "large diff",
                "source": "capture_text",
                "execution_status": "captured",
                "partial": False,
                "content_type": "diff",
                "timestamp": "now",
                "duration_ms": 1.0,
                "command_exit_code": None,
                "timed_out": False,
                "total_lines": 20_000,
                "byte_size": 500_000,
                "original_byte_size": None,
                "estimated_tokens": 125_000,
                "original_estimated_tokens": None,
                "truncated": False,
                "keyword_signals": {},
                "errors": [],
                "warnings": [],
                "structured_metrics": {},
                "diff_stats": "10,000 files",
                "file_map": file_map,
            }
        )
        self.assertLessEqual(
            len(payload["diff"]["file_map"].encode("utf-8")),
            capture_tools.SUMMARY_DIFF_FILE_MAP_MAX_BYTES,
        )
        self.assertTrue(payload["diff"]["file_map_truncated"])
        self.assertGreater(payload["diff"]["omitted_file_count"], 0)

        structured_bounded, structured_omitted = (
            formatting_tools._bounded_diff_file_map(
                "unused legacy map",
                {
                    "files": [
                        {
                            "path": "added.py",
                            "status": "added",
                            "additions": 3,
                            "deletions": 0,
                            "start_line": 1,
                            "end_line": 6,
                        }
                        for _ in range(
                            capture_tools.SUMMARY_DIFF_FILE_MAP_MAX_ENTRIES + 1
                        )
                    ]
                },
            )
        )
        self.assertIn("added.py [ADDED]", structured_bounded)
        self.assertEqual(structured_omitted, 1)

        bounded, omitted = formatting_tools._bounded_diff_file_map(
            "x" * (capture_tools.SUMMARY_DIFF_FILE_MAP_MAX_BYTES - 1) + "\nsmall"
        )
        self.assertLessEqual(
            len(bounded.encode("utf-8")), capture_tools.SUMMARY_DIFF_FILE_MAP_MAX_BYTES
        )
        self.assertEqual(omitted, 2)

        with patch.object(formatting_tools, "SUMMARY_DIFF_FILE_MAP_MAX_BYTES", 10):
            bounded, omitted = formatting_tools._bounded_diff_file_map(
                "long line\nsmall"
            )
        self.assertLessEqual(len(bounded.encode("utf-8")), 10)
        self.assertGreater(len(bounded.encode("utf-8")), 0)
        self.assertEqual(omitted, 2)

    def test_socket_capture_response_rejects_invalid_handler_output(self):
        for result in ("not-json", None):
            with (
                self.subTest(result=result),
                self.assertRaisesRegex(ValueError, "invalid summary JSON"),
            ):
                capture_tools._socket_capture_response(result)

        with self.assertRaisesRegex(
            RuntimeError, "capture summary (?:is )?unavailable"
        ):
            capture_tools._socket_capture_response(
                '{"message":"capture summary unavailable"}'
            )
        with self.assertRaisesRegex(
            RuntimeError, "capture summary (?:is )?unavailable"
        ):
            capture_tools._socket_capture_response("[]")

    def test_search_capture_discloses_semantic_fallback(self):
        response = {
            "status": "ok",
            "capture_id": "cap-fallback",
            "label": "fallback",
            "total_lines": 1,
            "mode": "hybrid",
            "match_count": 1,
            "semantic_fallback": "RuntimeError",
            "matches": [
                {
                    "score": 1.0,
                    "matched_range": "L1-L1",
                    "context_range": "L1-L1",
                    "snippet": ">     1 | lexical result",
                }
            ],
        }
        with patch.object(server.engine, "search", return_value=response):
            result = server.search_capture("query", mode="hybrid")

        self.assertIn("Mode: hybrid; lexical fallback (RuntimeError)", result)
        self.assertIn("Semantic fallback active (RuntimeError)", result)

    def test_search_capture_discloses_pending_semantic_coverage(self):
        response = {
            "status": "ok",
            "capture_id": "cap-pending",
            "label": "pending",
            "total_lines": 9000,
            "mode": "hybrid",
            "match_count": 1,
            "semantic_coverage": "pending",
            "semantic_index_state": "pending",
            "semantic_wait_seconds": 10.0,
            "message": "Semantic index still building for this capture; results are lexical (BM25) only.",
            "matches": [
                {
                    "score": 1.0,
                    "matched_range": "L1-L1",
                    "context_range": "L1-L1",
                    "snippet": ">     1 | lexical result",
                }
            ],
        }
        with patch.object(server.engine, "search", return_value=response):
            result = server.search_capture("query", mode="hybrid")
        self.assertIn("Mode: hybrid; semantic pending (lexical only)", result)
        self.assertIn(
            "Semantic index still building; results are lexical (BM25) only.", result
        )
        self.assertIn("Repeat the search for hybrid ranking.", result)

        empty = dict(response, matches=[], match_count=0)
        with patch.object(server.engine, "search", return_value=empty):
            result = server.search_capture("query", mode="hybrid")
        self.assertTrue(result.startswith("No matches found for 'query'"))
        self.assertIn("Semantic index still building", result)

    def test_buffer_stats_reports_semantic_wait_budget(self):
        result = server.get_buffer_stats()
        self.assertRegex(
            result,
            r"Semantic wait budget: [0-9.]+s \(0 on-demand index jobs running, 0 queued\)",
        )

    def test_context_responses_bound_long_labels(self):
        long_label = "label-" + ("x" * 10_000)
        summary = json.loads(server.capture_text("needle content", label=long_label))
        capture_id = summary["capture_id"]

        responses = [
            server.list_captures(),
            server.search_capture("needle", mode="bm25", capture_id=capture_id),
            server.search_capture("missing", mode="bm25", capture_id=capture_id),
            server.get_capture_slice(1, 1, capture_id=capture_id),
        ]
        for response in responses:
            self.assertLessEqual(
                len(response.encode("utf-8")),
                3 * server.SUMMARY_LABEL_MAX_BYTES,
            )
            self.assertNotIn(long_label, response)
            self.assertIn(server.SUMMARY_LABEL_TRUNCATION_MARKER, response)

        long_query = "q" * 100_000
        for mode in ("bm25", "hybrid", "semantic"):
            response = server.search_capture(
                long_query, mode=mode, capture_id=capture_id
            )
            self.assertEqual(
                response,
                f"Search Error: query exceeds the {server.SEARCH_QUERY_MAX_BYTES:,}-byte limit",
            )
        self.assertEqual(
            server.search_capture(None, mode="bm25", capture_id=capture_id),
            "Search Error: query must be a string",
        )
        self.assertEqual(
            server.search_capture("\ud800", mode="bm25", capture_id=capture_id),
            "Search Error: query must contain valid UTF-8 text",
        )

    def test_context_errors_bound_long_capture_ids(self):
        long_id = "z" * 100_000
        summary_error = server.get_capture_summary(long_id)
        consolidation_error = server.consolidate_captures([long_id], max_bytes=512)

        for response in (summary_error, consolidation_error):
            self.assertLessEqual(
                len(response.encode("utf-8")),
                3 * server.SUMMARY_LABEL_MAX_BYTES,
            )
            self.assertNotIn(long_id, response)

    def test_empty_and_populated_capture_listing(self):
        self.assertIn("buffer is empty", server.list_captures())
        server.capture_text("one line", label="listed")
        self.assertIn("listed", server.list_captures())

    def test_mcp_search_bounds_oversized_label_and_keeps_first_match(self):
        captured = json.loads(
            server.capture_text("needle appears here", label="L" * 70_000)
        )
        response = asyncio.run(
            self.call_mcp_tool_inline(
                "search_capture",
                {
                    "query": "needle",
                    "mode": "bm25",
                    "capture_id": captured["capture_id"],
                    "context_lines": 0,
                },
            )
        )

        structured = response.structured_content
        self.assertEqual(structured["status"], "ok")
        data = structured["data"]
        self.assertEqual(data["capture_id"], captured["capture_id"])
        self.assertTrue(data["label_truncated"])
        self.assertLessEqual(
            len(data["label"].encode("utf-8")),
            server.SUMMARY_LABEL_MAX_BYTES,
        )
        self.assertEqual(data["match_count"], 1)
        self.assertIn("needle", data["matches"][0]["snippet"])
        self.assertLessEqual(
            len(response.model_dump_json(by_alias=True).encode("utf-8")),
            server.MCP_TOOL_RESPONSE_MAX_BYTES,
        )

    def test_mcp_search_budget_includes_payload_version_at_match_boundary(self):
        matches = [
            {
                "chunk_id": index,
                "chunk_index": index,
                "score": 1.0,
                "matched_range": f"L{index + 1}-L{index + 1}",
                "matched_line_numbers": [],
                "context_range": f"L{index + 1}-L{index + 1}",
                "context_start_line": index + 1,
                "context_end_line": index + 1,
                "snippet": "s" * 1800,
                "context": "c" * (365 if index == 0 else 372),
            }
            for index in range(15)
        ]
        engine_result = {
            "status": "ok",
            "query": "q",
            "capture_id": "version-boundary-capture",
            "label": "label",
            "total_lines": 15,
            "mode": "bm25",
            "semantic_coverage": "not-requested",
            "matches": matches,
        }
        noncompact_settings = settings_with_environment(
            EPHEMERAL_COMPACT_TOOL_RESULTS="false"
        )
        with (
            patch.object(server.engine, "search", return_value=engine_result),
            patch.object(server, "SETTINGS", noncompact_settings),
            patch.object(server.DEFAULT_SERVICES, "settings", noncompact_settings),
        ):
            response = asyncio.run(
                self.call_mcp_tool_inline(
                    "search_capture",
                    {"query": "q", "mode": "bm25", "context_lines": 0},
                )
            )

        self.assertFalse(response.is_error)
        self.assertEqual(response.structured_content["status"], "ok")
        self.assertIn("available_match_count", response.structured_content["data"])
        data = response.structured_content["data"]
        self.assertEqual(data["available_match_count"], 15)
        self.assertEqual(data["match_count"], 14)
        self.assertEqual(data["match_count"], len(data["matches"]))
        self.assertLess(data["match_count"], data["available_match_count"])
        self.assertTrue(response.structured_content["truncated"])
        self.assertEqual(response.structured_content["payload_schema_version"], 2)
        envelope = server.ToolResponseEnvelope(
            status=response.structured_content["status"],
            data=data,
            text=response.content[0].text,
            truncated=response.structured_content["truncated"],
            next_cursor=response.structured_content["next_cursor"],
            payload_schema_version=response.structured_content[
                "payload_schema_version"
            ],
        )
        self.assertLessEqual(
            call_tool_result_bytes(envelope),
            server.MCP_TOOL_RESPONSE_MAX_BYTES
            - server.MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
        )
        self.assertIn("Additional matches omitted", response.content[0].text)

    def test_mcp_capture_inventory_pages_with_bounded_labels_and_stable_cursor(self):
        captures = []
        for index in range(80):
            label = "\x00" * 1000 if index == 0 else f"label-{index}-" + "x" * 1000
            captures.append(
                json.loads(server.capture_text(f"item {index}", label=label))
            )

        response = asyncio.run(
            self.call_mcp_tool_inline("list_captures", {"limit": 25})
        )
        seen = []
        page_responses = []
        while True:
            page_responses.append(response)
            structured = response.structured_content
            self.assertEqual(structured["status"], "ok")
            data = structured["data"]
            self.assertLessEqual(data["page_count"], 25)
            self.assertEqual(data["page_count"], len(data["captures"]))
            for entry in data["captures"]:
                safe_label = entry["label"]
                self.assertLessEqual(
                    len(json.dumps(safe_label, ensure_ascii=False).encode("utf-8")) - 2,
                    128,
                )
                seen.append(entry["capture_id"])
            self.assertLessEqual(
                len(response.model_dump_json(by_alias=True).encode("utf-8")),
                server.MCP_TOOL_RESPONSE_MAX_BYTES,
            )
            cursor = structured["next_cursor"]
            if cursor is None:
                break
            if len(page_responses) == 1:
                server.capture_text("later", label="later")
                server.engine.get_summary(captures[0]["capture_id"])
            response = asyncio.run(
                self.call_mcp_tool_inline(
                    "list_captures", {"limit": 25, "cursor": cursor}
                )
            )

        expected = [capture["capture_id"] for capture in reversed(captures)]
        self.assertEqual(seen, expected)
        self.assertEqual(len(seen), len(set(seen)))
        self.assertTrue(page_responses[0].structured_content["truncated"])
        self.assertIsNone(page_responses[-1].structured_content["next_cursor"])
        self.assertEqual(
            retrieval_tools.list_captures_result(0).error.code,
            "invalid_limit",
        )
        invalid_cursor = retrieval_tools.list_captures_result(25, "invalid")
        self.assertEqual(invalid_cursor.error.code, "invalid_cursor")
        mcp_invalid_cursor = asyncio.run(
            self.call_mcp_tool_inline(
                "list_captures", {"limit": 25, "cursor": "invalid"}
            )
        )
        self.assertEqual(
            mcp_invalid_cursor.structured_content["error"]["code"],
            "invalid_cursor",
        )

    def test_capture_listing_cursor_handles_removed_snapshot_entries(self):
        older = json.loads(server.capture_text("older", label="older"))
        server.capture_text("newest", label="newest")
        first_page = retrieval_tools.list_captures_result(limit=1)
        self.assertIsNotNone(first_page.next_cursor)

        server.engine.clear(older["capture_id"])
        server.capture_text("later", label="later")
        continuation = retrieval_tools.list_captures_result(
            limit=1,
            cursor=first_page.next_cursor,
        )

        self.assertEqual(continuation.status, "ok")
        self.assertEqual(continuation.data["capture_count"], 2)
        self.assertEqual(continuation.data["page_count"], 0)
        self.assertEqual(continuation.data["captures"], [])
        self.assertIsNone(continuation.next_cursor)
        self.assertIn("Restart listing to refresh", continuation.text)

    def test_capture_search_and_retrieval_mcp_results_include_typed_data(self):
        captured = json.loads(
            server.capture_text("needle αβ\nsecond line", label="typed-result")
        )
        capture_id = captured["capture_id"]
        compact_settings = settings_with_environment(
            EPHEMERAL_COMPACT_TOOL_RESULTS="true"
        )

        with patch.object(server.DEFAULT_SERVICES, "settings", compact_settings):
            capture_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "capture_text",
                    {"content": "another capture", "label": "mcp-envelope"},
                )
            )
        self.assertEqual(
            capture_response.structured_content["schema_version"],
            TOOL_RESPONSE_SCHEMA_VERSION,
        )
        self.assertEqual(capture_response.structured_content["status"], "ok")
        self.assertEqual(
            set(capture_response.structured_content),
            {
                "schema_version",
                "payload_schema_version",
                "status",
                "data",
                "error",
                "truncated",
                "next_cursor",
            },
        )
        self.assertEqual(
            set(capture_response.structured_content["data"]),
            CAPTURE_SUMMARY_BASE_KEYS,
        )
        self.assertIn("capture_id=", capture_response.content[0].text)
        self.assertIn(
            "EPHEMERAL_COMPACT_TOOL_RESULTS=false", capture_response.content[0].text
        )

        with patch.object(server.DEFAULT_SERVICES, "settings", compact_settings):
            summary_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "get_capture_summary",
                    {"capture_id": capture_id},
                )
            )
            missing_summary_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "get_capture_summary",
                    {"capture_id": "missing-summary"},
                )
            )
        self.assertEqual(
            set(summary_response.structured_content["data"]),
            CAPTURE_SUMMARY_BASE_KEYS,
        )
        self.assertEqual(
            missing_summary_response.structured_content["error"]["code"],
            "capture_not_found",
        )
        self.assertEqual(
            set(missing_summary_response.structured_content),
            {
                "schema_version",
                "status",
                "data",
                "error",
                "truncated",
                "next_cursor",
                "payload_schema_version",
            },
        )
        self.assertEqual(
            summary_response.structured_content["payload_schema_version"], 1
        )
        self.assertEqual(
            missing_summary_response.structured_content["payload_schema_version"], 1
        )

        with patch.object(server.DEFAULT_SERVICES, "settings", compact_settings):
            search_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "search_capture",
                    {"query": "needle", "mode": "bm25", "capture_id": capture_id},
                )
            )
        self.assertEqual(
            search_response.structured_content["schema_version"],
            TOOL_RESPONSE_SCHEMA_VERSION,
        )
        self.assertEqual(search_response.structured_content["status"], "ok")
        self.assertEqual(
            set(search_response.structured_content["data"]),
            {
                "capture_id",
                "label",
                "label_truncated",
                "total_lines",
                "mode",
                "query",
                "semantic_coverage",
                "matches",
                "match_count",
                "available_match_count",
            },
        )
        self.assertEqual(
            search_response.structured_content["payload_schema_version"], 2
        )
        self.assertEqual(
            set(search_response.structured_content["data"]["matches"][0]),
            {
                "chunk_id",
                "chunk_index",
                "score",
                "matched_range",
                "matched_line_numbers",
                "context_range",
                "context_start_line",
                "context_end_line",
                "snippet",
                "snippet_truncated",
                "context",
                "context_truncated",
            },
        )
        expected_match = server.engine.search(
            "needle", mode="bm25", capture_id=capture_id
        )["matches"][0]
        self.assertEqual(
            search_response.structured_content["data"]["matches"][0]["matched_range"],
            expected_match["matched_range"],
        )
        self.assertEqual(
            search_response.structured_content["data"]["matches"][0][
                "matched_line_numbers"
            ],
            expected_match["matched_line_numbers"],
        )
        self.assertIn("matched_ranges=", search_response.content[0].text)
        self.assertIn("Exact lexical hit lines L1", search_response.content[0].text)
        self.assertIn("get_capture_slice", search_response.content[0].text)
        self.assertIn(expected_match["snippet"], search_response.content[0].text)
        self.assertLessEqual(
            len(search_response.model_dump_json(by_alias=True).encode("utf-8")),
            server.MCP_TOOL_RESPONSE_MAX_BYTES,
        )

        with patch.object(server.DEFAULT_SERVICES, "settings", compact_settings):
            slice_response = asyncio.run(
                self.call_mcp_tool_inline(
                    "get_capture_slice",
                    {
                        "start_line": 1,
                        "end_line": 2,
                        "capture_id": capture_id,
                        "max_bytes": 8192,
                    },
                )
            )
        self.assertEqual(
            slice_response.structured_content["schema_version"],
            TOOL_RESPONSE_SCHEMA_VERSION,
        )
        self.assertEqual(
            set(slice_response.structured_content["data"]),
            {
                "capture_id",
                "label",
                "requested_start_line",
                "requested_end_line",
                "start_line",
                "end_line",
                "total_lines",
                "content",
                "content_bytes",
                "segments",
            },
        )
        self.assertEqual(slice_response.structured_content["payload_schema_version"], 1)
        self.assertEqual(
            set(slice_response.structured_content["data"]["segments"][0]),
            {"line", "byte_offset", "byte_length", "line_complete", "separator_after"},
        )
        self.assertEqual(
            slice_response.structured_content["data"]["content"],
            "needle αβ\nsecond line",
        )
        self.assertIn("Capture slice, lines 1-2:", slice_response.content[0].text)
        self.assertIn("needle αβ\nsecond line", slice_response.content[0].text)
        self.assertLessEqual(
            len(slice_response.model_dump_json(by_alias=True).encode("utf-8")),
            8192,
        )

    def test_clear_mcp_uses_typed_status_while_python_helper_keeps_text(self):
        direct = server.clear_captures("missing-clear")
        self.assertEqual(direct, "Capture 'missing-clear' not found.")

        missing = asyncio.run(
            self.call_mcp_tool_inline("clear_captures", {"capture_id": "missing-clear"})
        )
        self.assertEqual(missing.structured_content["status"], "error")
        self.assertEqual(
            missing.structured_content["error"]["code"], "capture_not_found"
        )
        self.assertEqual(missing.structured_content["error"]["message"], direct)
        self.assertTrue(missing.is_error)
        self.assertTrue(missing.content[0].text)

        cleared = asyncio.run(
            self.call_mcp_tool_inline("clear_captures", {"capture_id": "all"})
        )
        self.assertEqual(cleared.structured_content["status"], "ok")
        self.assertEqual(
            cleared.structured_content["data"],
            {"message": "Cleared all captures from ephemeral buffer."},
        )

    def test_compact_tool_text_keeps_metadata_and_follow_up_handles(self):
        envelope = server.ToolResponseEnvelope(
            status="ok",
            data={
                "status": "captured",
                "capture_id": "cap-123",
                "label": "x" * 200,
                "query": "needle",
                "mode": "bm25",
                "total_lines": 12,
                "byte_size": 128,
                "content_bytes": 32,
                "capture_count": 2,
                "truncated": True,
                "matches": [{"matched_range": "L2-L4", "snippet": "large payload"}],
            },
            truncated=True,
            next_cursor="opaque-cursor",
        )
        summary = tool_response.compact_tool_text(envelope)
        compact_result_size = call_tool_result_bytes(
            envelope,
            compact_text=True,
        )
        self.assertIn("status=ok", summary)
        self.assertGreater(compact_result_size, 0)
        self.assertIn("result_status=captured", summary)
        self.assertIn('capture_id="cap-123"', summary)
        self.assertIn('label="', summary)
        self.assertIn('query="needle"', summary)
        self.assertIn("total_lines=12", summary)
        self.assertIn("truncated=true", summary)
        self.assertIn('next_cursor="opaque-cursor"', summary)
        self.assertIn('matched_ranges=["L2-L4"]', summary)
        self.assertIn("Matched lines 2-4", summary)
        self.assertIn("large payload", summary)

        captures_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"capture_count": 1, "captures": [{"capture_id": "cap-list"}]},
            )
        )
        self.assertIn('capture_ids=["cap-list"]', captures_summary)
        self.assertIn(
            "capture_details=structuredContent.data.captures", captures_summary
        )

        error_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="error",
                error=server.ToolErrorEnvelope(
                    code="capture_not_found", message="private details"
                ),
                text="private details",
            )
        )
        self.assertIn("error_code=capture_not_found", error_summary)
        self.assertIn("details=structuredContent.error.message", error_summary)
        self.assertNotIn("private details", error_summary)

        clear_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"message": "Cleared capture 'cap-123'."},
            )
        )
        self.assertIn("Cleared capture", clear_summary)
        self.assertIn("cap-123", clear_summary)

    def test_query_marker_line_skips_missing_and_unusable_source_lines(self):
        snippet = "header without a source line\nnot a line number | TARGETED_SIGNAL"

        self.assertIsNone(_query_marker_line(None, snippet))
        self.assertIsNone(_query_marker_line("TARGETED_SIGNAL", snippet))

    def test_query_marker_line_matches_whole_identifiers(self):
        snippet = (
            "  31 | obsolete_TARGETED_SIGNAL_V2 is context\n"
            "  32 | TARGETED_SIGNAL is the actual match"
        )

        self.assertEqual(_query_marker_line("TARGETED_SIGNAL", snippet), 32)
        self.assertIsNone(
            _query_marker_line("TARGETED_SIGNAL", "  31 | obsolete_TARGETED_SIGNAL_V2")
        )

    def test_compact_tool_text_includes_bounded_evidence_with_line_labels(self):
        search_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={
                    "query": "TARGETED_SIGNAL",
                    "matches": [
                        {
                            "matched_range": "L29-L35",
                            "snippet": "  31 | preceding line\n>    32 | TARGETED_SIGNAL is on this source line\n  33 | following line",
                        }
                    ],
                },
            )
        )
        self.assertIn("Matched line 32", search_summary)
        self.assertIn("Matched text (verbatim):", search_summary)
        self.assertIn("TARGETED_SIGNAL is on this source line", search_summary)

        exact_search_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={
                    "query": "TARGETED_SIGNAL",
                    "matches": [
                        {
                            "matched_range": "L29-L35",
                            "matched_line_numbers": [32],
                            "snippet": ">>    32 | TARGETED_SIGNAL is the exact lexical hit",
                        }
                    ],
                },
            )
        )
        self.assertIn("Exact lexical hit lines L32", exact_search_summary)

        semantic_search_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={
                    "query": "TARGETED_SIGNAL",
                    "matches": [
                        {
                            "matched_range": "L29-L35",
                            "matched_line_numbers": [],
                            "snippet": "  32 | TARGETED_SIGNAL appears in semantic context",
                        }
                    ],
                },
            )
        )
        self.assertIn("Exact lexical hit lines unavailable", semantic_search_summary)
        self.assertNotIn("Matched line 32", semantic_search_summary)

        slice_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={
                    "start_line": 32,
                    "end_line": 32,
                    "content": "expected status=ready, got status=stalled",
                },
            )
        )
        self.assertIn("Capture slice, line 32:", slice_summary)
        self.assertIn("expected status=ready, got status=stalled", slice_summary)

        preview_summary = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"previews": {"head": None, "tail": "  32 | final assertion"}},
            )
        )
        self.assertIn("Tail preview:\n  32 | final assertion", preview_summary)
        self.assertNotIn("Head preview", preview_summary)

        malformed_matches = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"matches": [None, {"matched_range": None, "snippet": None}]},
            )
        )
        self.assertIn("Use get_capture_slice", malformed_matches)
        self.assertNotIn("Match #", malformed_matches)

        unlabelled_slice = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"start_line": "32", "end_line": 32, "content": "content"},
            )
        )
        self.assertIn("Capture slice:\ncontent", unlabelled_slice)
        empty_slice = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"content": ""},
            )
        )
        self.assertIn("content=structuredContent.data.content", empty_slice)

        long_slice = tool_response.compact_tool_text(
            server.ToolResponseEnvelope(
                status="ok",
                data={"start_line": 32, "end_line": 32, "content": "x" * 5000},
            )
        )
        self.assertIn("x" * 5000, long_slice)
        self.assertNotIn("[capture slice excerpt truncated]", long_slice)

    def test_compact_slice_pages_expose_every_byte_before_the_cursor(self):
        cases = (
            "A" * 6000 + "HIDDEN_EVIDENCE" + "B" * 20000,
            "x" * 4096,
            "x" * 4097,
            "λ🙂" * 900 + "\nsecond line\n\nfinal line",
            "\x00" * 1500 + "\n最後",
        )
        for content in cases:
            capture = server.engine.ingest(content, label="long-label-" + "x" * 5000)
            for budget in (4096, 8192, 65536):
                with self.subTest(content_bytes=len(content.encode()), budget=budget):
                    cursor = None
                    pages = []
                    seen_cursors = set()
                    while True:
                        arguments = {
                            "start_line": 1,
                            "end_line": len(content.splitlines()),
                            "capture_id": capture.capture_id,
                            "max_bytes": budget,
                        }
                        if cursor is not None:
                            arguments["cursor"] = cursor
                        response = asyncio.run(
                            self.call_mcp_tool_inline("get_capture_slice", arguments)
                        )
                        structured = response.structured_content
                        self.assertEqual(structured["status"], "ok")
                        page = structured["data"]["content"]
                        self.assertLessEqual(len(page.encode()), 4096)
                        self.assertIn(page, response.content[0].text)
                        self.assertNotIn(
                            "[capture slice excerpt truncated]",
                            response.content[0].text,
                        )
                        self.assertLessEqual(
                            len(response.model_dump_json(by_alias=True).encode()),
                            budget,
                        )
                        pages.append(page)
                        cursor = structured["next_cursor"]
                        self.assertEqual(structured["truncated"], cursor is not None)
                        if cursor is None:
                            break
                        self.assertNotIn(cursor, seen_cursors)
                        seen_cursors.add(cursor)
                        self.assertIn(cursor, response.content[0].text)
                    self.assertEqual("".join(pages), content)

    def test_large_slice_keeps_legacy_and_python_page_sizes(self):
        content = "x" * 10000
        capture = server.engine.ingest(content, label="legacy-page")
        direct = server.get_capture_slice_result(1, 1, capture_id=capture.capture_id)
        self.assertEqual(direct.data["content"], content)
        legacy_settings = settings_with_environment(
            EPHEMERAL_COMPACT_TOOL_RESULTS="false"
        )
        with (
            patch.object(server.DEFAULT_SERVICES, "settings", legacy_settings),
            patch.object(server, "SETTINGS", legacy_settings),
        ):
            legacy = asyncio.run(
                self.call_mcp_tool_inline(
                    "get_capture_slice",
                    {
                        "start_line": 1,
                        "end_line": 1,
                        "capture_id": capture.capture_id,
                    },
                )
            )
        self.assertEqual(legacy.structured_content["data"]["content"], content)
        self.assertIn(content, legacy.content[0].text)

    def test_compact_mcp_results_reduce_bytes_and_legacy_mode_preserves_text(self):
        content = "\n".join(
            f"line {index:03d} needle {'context-segment ' * 24}"
            for index in range(1, 13)
        )
        capture_id = json.loads(
            server.capture_text(content, label="issue-386-measurement-source")
        )["capture_id"]
        legacy_settings = settings_with_environment(
            EPHEMERAL_COMPACT_TOOL_RESULTS="false"
        )
        compact_settings = settings_with_environment(
            EPHEMERAL_COMPACT_TOOL_RESULTS="true"
        )
        requests = (
            (
                "capture",
                "capture_text",
                {"content": content, "label": "issue-386-measurement"},
            ),
            (
                "search",
                "search_capture",
                {
                    "query": "needle",
                    "mode": "bm25",
                    "capture_id": capture_id,
                    "top_k": 5,
                },
            ),
            (
                "retrieval",
                "get_capture_slice",
                {
                    "start_line": 1,
                    "end_line": 12,
                    "capture_id": capture_id,
                    "max_bytes": 32768,
                },
            ),
        )
        byte_sizes = {}
        for label, tool, arguments in requests:
            with self.subTest(tool=tool):
                with (
                    patch.object(server.DEFAULT_SERVICES, "settings", legacy_settings),
                    patch.object(server, "SETTINGS", legacy_settings),
                ):
                    legacy = asyncio.run(self.call_mcp_tool_inline(tool, arguments))
                with patch.object(
                    server.DEFAULT_SERVICES, "settings", compact_settings
                ):
                    compact = asyncio.run(self.call_mcp_tool_inline(tool, arguments))

                legacy_bytes = len(
                    legacy.model_dump_json(by_alias=True).encode("utf-8")
                )
                compact_bytes = len(
                    compact.model_dump_json(by_alias=True).encode("utf-8")
                )
                byte_sizes[label] = (legacy_bytes, compact_bytes)
                if tool != "get_capture_slice":
                    self.assertLess(compact_bytes, legacy_bytes)
                else:
                    self.assertLessEqual(compact_bytes, arguments["max_bytes"])
                self.assertEqual(compact.structured_content["status"], "ok")
                self.assertEqual(
                    compact.structured_content["schema_version"],
                    legacy.structured_content["schema_version"],
                )
                self.assertNotIn("Compact result:", legacy.content[0].text)

                if tool == "capture_text":
                    self.assertEqual(
                        json.loads(legacy.content[0].text)["label"],
                        legacy.structured_content["data"]["label"],
                    )
                    self.assertNotIn('"schema_version"', compact.content[0].text)
                elif tool == "search_capture":
                    self.assertIn("### Match #", legacy.content[0].text)
                    self.assertTrue(legacy.structured_content["data"]["matches"])
                    self.assertEqual(
                        compact.structured_content["data"]["matches"],
                        legacy.structured_content["data"]["matches"],
                    )
                else:
                    self.assertIn("needle", legacy.content[0].text)
                    compact_content = compact.structured_content["data"]["content"]
                    self.assertTrue(
                        legacy.structured_content["data"]["content"].startswith(
                            compact_content
                        )
                    )
                    self.assertIn(compact_content, compact.content[0].text)
                    self.assertLessEqual(len(compact_content.encode()), 4096)
                    self.assertIsNotNone(compact.structured_content["next_cursor"])

        self.assertEqual(set(byte_sizes), {"capture", "search", "retrieval"})
        self.byte_sizes = byte_sizes

    def test_server_slice_pages_reconstruct_long_unicode_line_with_bounded_wire_results(
        self,
    ):
        content = "λ" * 5_000 + "\nsecond line"
        capture = json.loads(server.capture_text(content, label="paged-server-slice"))
        capture_id = capture["capture_id"]
        cursor = None
        pages = []
        page_count = 0
        with request_context(
            RequestContext(
                transport="mcp",
                payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["get_capture_slice"],
                response_budget_policy=DEFAULT_MCP_RESPONSE_BUDGET_POLICY,
            )
        ):
            while True:
                response = server.get_capture_slice_result(
                    1,
                    2,
                    capture_id=capture_id,
                    max_bytes=8192,
                    cursor=cursor,
                )
                self.assertEqual(response.status, "ok", response.text)
                self.assertLessEqual(
                    server._call_tool_result_bytes(response),
                    8192 - server.MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
                )
                pages.append(response.data["content"])
                page_count += 1
                cursor = response.next_cursor
                if cursor is None:
                    break
        self.assertGreater(page_count, 2)
        self.assertEqual("".join(pages), content)

    def test_slice_wire_budget_handles_escaped_content_and_long_labels(self):
        content = "\x00" * 512 + "\n最後"
        label = "long-label-" + ("x" * 5_000)
        capture = json.loads(server.capture_text(content, label=label))
        capture_id = capture["capture_id"]

        pages = []
        cursor = None
        with request_context(
            RequestContext(
                transport="mcp",
                payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["get_capture_slice"],
                response_budget_policy=DEFAULT_MCP_RESPONSE_BUDGET_POLICY,
            )
        ):
            while True:
                response = server.get_capture_slice_result(
                    1,
                    2,
                    capture_id=capture_id,
                    max_bytes=4096,
                    cursor=cursor,
                )
                self.assertEqual(response.status, "ok", response.text)
                self.assertLessEqual(
                    server._call_tool_result_bytes(response),
                    4096 - server.MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
                )
                pages.append(response.data["content"])
                cursor = response.next_cursor
                if cursor is None:
                    break

        self.assertEqual("".join(pages), content)

    def test_retrieval_errors_have_stable_codes_and_legacy_text(self):
        capture = json.loads(server.capture_text("one line", label="error-codes"))
        capture_id = capture["capture_id"]
        missing = server.get_capture_slice_result(1, 1, capture_id="missing")
        invalid_range = server.get_capture_slice_result(3, 3, capture_id=capture_id)
        invalid_positive_line = server.get_capture_slice_result(
            0, 1, capture_id=capture_id
        )
        invalid_budget = server.get_capture_slice_result(
            1, 1, capture_id=capture_id, max_bytes=3
        )
        invalid_cursor = server.get_capture_slice_result(
            1, 1, capture_id=capture_id, cursor="invalid"
        )
        missing_search = server.search_capture_result(
            "query", mode="bm25", capture_id="missing"
        )
        with request_context(
            RequestContext(
                response_budget_policy=ResponseBudgetPolicy(ResponseBudget(0))
            )
        ):
            too_small = server.get_capture_slice_result(
                1, 1, capture_id=capture_id, max_bytes=4096
            )

        self.assertEqual(missing.error.code, "capture_not_found")
        self.assertIn("Error:", missing.text)
        self.assertEqual(invalid_range.error.code, "invalid_range")
        self.assertEqual(invalid_positive_line.error.code, "invalid_range")
        self.assertEqual(invalid_budget.error.code, "invalid_byte_budget")
        self.assertEqual(invalid_cursor.error.code, "invalid_cursor")
        self.assertEqual(missing_search.error.code, "capture_not_found")
        self.assertIn(
            "Other captures remain in the buffer", missing_search.error.message
        )
        self.assertIn("current list_captures result", missing_search.error.message)
        self.assertEqual(too_small.error.code, "response_budget_too_small")

    def test_slice_cursor_range_mismatch_returns_guidance_and_safe_shape(self):
        content = "λ" * 5_000 + "\nsecond line"
        capture = json.loads(server.capture_text(content, label="cursor-range"))
        capture_id = capture["capture_id"]
        first_page = server.get_capture_slice_result(
            1, 2, capture_id=capture_id, max_bytes=4096
        )

        self.assertEqual(first_page.status, "ok")
        self.assertIsNotNone(first_page.next_cursor)

        with patch.object(instrumentation_tools, "log_event") as lifecycle_log:
            mismatched_range = asyncio.run(
                self.call_mcp_tool_inline(
                    "get_capture_slice",
                    {
                        "start_line": 2,
                        "end_line": 2,
                        "capture_id": capture_id,
                        "max_bytes": 4096,
                        "cursor": first_page.next_cursor,
                    },
                )
            )

        self.assertEqual(mismatched_range.is_error, True)
        self.assertEqual(
            mismatched_range.structured_content["error"]["code"],
            "invalid_cursor",
        )
        self.assertIn(
            "same capture and line range",
            mismatched_range.structured_content["error"]["message"],
        )
        failure_event = next(
            event
            for event in lifecycle_log.call_args_list
            if event.args[2] == "mcp_tool_result_failed"
        )
        self.assertEqual(failure_event.kwargs["error_code"], "invalid_cursor")
        self.assertEqual(
            failure_event.kwargs["request_shape"],
            {
                "start_line": "integer",
                "end_line": "integer",
                "capture_id": "string",
                "max_bytes": "integer",
                "cursor": "string",
            },
        )
        self.assertTrue(failure_event.kwargs["capture_id_supplied"])
        self.assertTrue(failure_event.kwargs["cursor_supplied"])
        self.assertNotIn(content, str(lifecycle_log.call_args_list))

    def test_retrieval_and_search_input_boundaries_emit_safe_validation_shapes(self):
        capture = json.loads(
            server.capture_text("safe contract boundary", label="input-boundaries")
        )
        capture_id = capture["capture_id"]
        invalid_slice_shapes = (
            {"start_line": 0, "end_line": 1},
            {"start_line": 1, "end_line": 0},
            {"start_line": 1, "end_line": 1, "max_bytes": 1024},
            {"start_line": 1, "end_line": 1, "max_bytes": 70000},
            {"start_line": 1, "end_line": 1, "cursor": 7},
        )
        invalid_search_shapes = (
            {"query": "needle", "mode": "invalid"},
            {"query": "needle", "top_k": 0},
            {"query": "needle", "top_k": 21},
            {"query": "needle", "context_lines": -1},
            {"query": "needle", "context_lines": 101},
            {"query": 7},
        )

        with patch.object(mcp_transport, "log_event") as validation_log:
            for arguments in invalid_slice_shapes:
                with self.subTest(tool="get_capture_slice", arguments=arguments):
                    with self.assertRaises(Exception):
                        asyncio.run(
                            self.call_mcp_tool_inline("get_capture_slice", arguments)
                        )
            for arguments in invalid_search_shapes:
                with self.subTest(tool="search_capture", arguments=arguments):
                    with self.assertRaises(Exception):
                        asyncio.run(
                            self.call_mcp_tool_inline("search_capture", arguments)
                        )

        validation_events = [
            call
            for call in validation_log.call_args_list
            if call.args[2] == "mcp_tool_result_failed"
        ]
        self.assertEqual(
            len(validation_events),
            len(invalid_slice_shapes) + len(invalid_search_shapes),
        )
        self.assertTrue(
            all(
                event.kwargs["error_code"] == "input_validation"
                for event in validation_events
            )
        )
        self.assertIn(
            {"start_line": "integer", "end_line": "integer", "max_bytes": "integer"},
            [event.kwargs["request_shape"] for event in validation_events],
        )
        self.assertNotIn("safe contract boundary", str(validation_log.call_args_list))

        missing_slice = asyncio.run(
            self.call_mcp_tool_inline(
                "get_capture_slice",
                {
                    "start_line": 1,
                    "end_line": 1,
                    "capture_id": "missing-boundary",
                },
            )
        )
        missing_search = asyncio.run(
            self.call_mcp_tool_inline(
                "search_capture",
                {
                    "query": "needle",
                    "mode": "bm25",
                    "capture_id": "missing-boundary",
                },
            )
        )
        too_large_query = asyncio.run(
            self.call_mcp_tool_inline(
                "search_capture",
                {
                    "query": "q" * (server.SEARCH_QUERY_MAX_BYTES + 1),
                    "mode": "bm25",
                    "capture_id": capture_id,
                },
            )
        )
        self.assertEqual(
            missing_slice.structured_content["error"]["code"], "capture_not_found"
        )
        self.assertEqual(
            missing_search.structured_content["error"]["code"], "capture_not_found"
        )
        self.assertEqual(
            too_large_query.structured_content["error"]["code"], "query_too_large"
        )

    def test_legacy_mcp_envelopes_keep_text_and_assign_stable_errors(self):
        plain_text = mcp_transport._legacy_tool_envelope("get_buffer_stats", "not JSON")
        parsed_json = mcp_transport._legacy_tool_envelope(
            "capture_text", '{"schema_version":1,"capture_id":"cap-test"}'
        )
        self.assertEqual(plain_text.status, "ok")
        self.assertEqual(plain_text.text, "not JSON")
        self.assertEqual(plain_text.data["message"], "not JSON")
        self.assertEqual(parsed_json.data["capture_id"], "cap-test")
        unregistered_tool = mcp_transport._legacy_tool_envelope(
            "unregistered_tool", "Error: operation failed"
        )
        self.assertEqual(unregistered_tool.error.code, "operation_failed")

        json_errors = [
            ("capture_text", '{"status":"error","message":"failed"}', "capture_failed"),
            (
                "consolidate_captures",
                '{"status":"error","message":"failed"}',
                "consolidate_captures_failed",
            ),
            (
                "unregistered_tool",
                '{"status":"error","message":"failed"}',
                "operation_failed",
            ),
            (
                "capture_text",
                '{"status":"error","error_code":"specific","message":"failed"}',
                "specific",
            ),
        ]
        for tool, result, code in json_errors:
            with self.subTest(tool=tool, code=code):
                envelope = mcp_transport._legacy_tool_envelope(
                    tool,
                    result,
                    legacy_error_code=get_mcp_tool_binding(tool).legacy_error_code,
                )
                self.assertEqual(envelope.status, "error")
                self.assertEqual(envelope.error.code, code)

        non_object_error_details = mcp_transport._legacy_tool_envelope(
            "unregistered_tool",
            '{"status":"error","error":{"code":"bad","message":"bad details",'
            '"details":"not an object"}}',
        )
        self.assertIsNone(non_object_error_details.error.details)

        text_errors = [
            ("get_capture_summary", "Error: capture not found", "operation_failed"),
            ("get_capture_summary", "Error: storage failed", "operation_failed"),
            (
                "search_capture",
                "Search Error: query must be a string",
                "operation_failed",
            ),
            ("search_capture", "Search Error: index failed", "operation_failed"),
            ("capture_file", "Error: file unavailable", "capture_failed"),
            ("get_capture_slice", "Error: retrieval failed", "operation_failed"),
        ]
        for tool, result, code in text_errors:
            with self.subTest(tool=tool, result=result):
                envelope = mcp_transport._legacy_tool_envelope(
                    tool,
                    result,
                    legacy_error_code=get_mcp_tool_binding(tool).legacy_error_code,
                )
                self.assertEqual(envelope.status, "error")
                self.assertEqual(envelope.error.code, code)

        clear_text = mcp_transport._legacy_tool_envelope(
            "clear_captures", "Capture not found"
        )
        self.assertEqual(clear_text.status, "ok")
        self.assertEqual(clear_text.data["message"], "Capture not found")

        oversized = server.ToolResponseEnvelope(
            status="ok",
            data={"payload": "x" * 5_000},
            text="legacy text " * 500,
        )
        fitted = mcp_transport._fit_tool_envelope(oversized, max_bytes=256)
        self.assertTrue(fitted.truncated)
        self.assertLessEqual(server._call_tool_result_bytes(fitted), 256)

        oversized_without_text = server.ToolResponseEnvelope(
            status="ok",
            data={"payload": "x" * 5_000},
            text=None,
        )
        fitted_without_text = mcp_transport._fit_tool_envelope(
            oversized_without_text, max_bytes=512
        )
        self.assertTrue(fitted_without_text.truncated)
        self.assertIn("response truncated", fitted_without_text.text)
        self.assertLessEqual(server._call_tool_result_bytes(fitted_without_text), 512)

        within_budget_without_text = server.ToolResponseEnvelope(status="ok", text=None)
        fitted_within_budget = mcp_transport._fit_tool_envelope(
            within_budget_without_text, max_bytes=512
        )
        self.assertFalse(fitted_within_budget.truncated)
        self.assertIsNone(fitted_within_budget.text)

        self.assertEqual(
            formatting_tools.bounded_json_text("value", 1, "long marker"), ("", True)
        )
        self.assertIsNone(
            formatting_tools.truncate_utf8_with_marker("value", 1, "long marker")
        )

    def test_mcp_adapter_rejects_non_envelope_factory_results(self):
        with patch.object(mcp_transport.mcp, "add_tool") as add_tool:
            mcp_transport._register_mcp_tool_for_app(
                mcp_transport.mcp,
                lambda: "unused",
                "coverage_invalid_result_factory",
                "retrieval",
                lambda: "not an envelope",
                server.DEFAULT_SERVICES,
                MCPToolBinding(),
                result_policy="structured_envelope",
            )
            adapter = add_tool.call_args.args[0]
            with self.assertRaisesRegex(TypeError, "must return ToolResponseEnvelope"):
                asyncio.run(adapter())

    def test_mcp_adapter_converts_invalid_response_fitter_result_to_operation_error(
        self,
    ):
        from ephemeral_buffer_mcp.tools.payloads import PAYLOAD_CONTRACTS

        failure = {"status": "error", "error": {"code": "failed", "message": "failed"}}
        response = server.ToolResponseEnvelope(
            status="error",
            data=failure,
            error=server.ToolErrorEnvelope(code="failed", message="failed"),
            text=json.dumps(failure, separators=(",", ":")),
        )
        adapter = self.build_mcp_adapter(
            lambda: "unused",
            "coverage_invalid_response_fitter",
            "execution",
            structured_result_factory=lambda: response,
            result_policy="structured_envelope",
            payload_model=PAYLOAD_CONTRACTS["get_execution"],
            payload_schema_version=1,
            response_fitter=lambda _name, _response: None,
        )

        result = asyncio.run(adapter())
        self.assertTrue(result.is_error)
        self.assertEqual(result.structured_content["error"]["code"], "operation_failed")

    def test_search_response_uses_bounded_fallback_when_first_match_cannot_fit(self):
        result = {
            "status": "ok",
            "query": "needle",
            "capture_id": "cap-search-fallback",
            "label": "label",
            "total_lines": 1,
            "mode": "bm25",
            "matches": [
                {
                    "score": 1.0,
                    "matched_range": "L1-L1",
                    "context_range": "L1-L1",
                    "snippet": "needle",
                }
            ],
        }
        with (
            patch.object(server.engine, "search", return_value=result),
            request_context(
                RequestContext(
                    response_budget_policy=ResponseBudgetPolicy(ResponseBudget(0))
                )
            ),
        ):
            response = server.search_capture_result("needle", mode="bm25")

        self.assertTrue(response.truncated)
        self.assertEqual(response.data["matches"], [])
        self.assertIn("Matches were found but omitted", response.text)

    def test_search_response_passes_construction_budget_and_reports_omitted_matches(
        self,
    ):
        with patch.object(
            server.engine,
            "search",
            return_value={
                "status": "ok",
                "query": "needle",
                "capture_id": "cap-budgeted",
                "label": "label",
                "total_lines": 0,
                "mode": "bm25",
                "matches": [],
                "response_matches_omitted": True,
            },
        ) as search:
            response = server.search_capture_result("needle", mode="bm25")

        self.assertEqual(
            search.call_args.kwargs["response_budget_bytes"],
            server.MCP_TOOL_RESPONSE_MAX_BYTES
            - server.MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
        )
        self.assertEqual(response.data["match_count"], 0)
        self.assertTrue(response.truncated)
        self.assertIn("Matches were found but omitted", response.text)

    def test_search_response_has_a_utf8_budget(self):
        matches = [
            {
                "score": 1.0,
                "matched_range": "1-1",
                "context_range": "1-1",
                "snippet": "x" * (server.SEARCH_RESPONSE_MAX_BYTES // 4),
            }
            for _ in range(40)
        ]
        with patch.object(
            server.engine,
            "search",
            return_value={
                "status": "ok",
                "mode": "bm25",
                "capture_id": "cap",
                "label": "label",
                "total_lines": 1,
                "matches": matches,
            },
        ):
            result = server.search_capture("query", mode="bm25")

        self.assertLessEqual(
            len(result.encode("utf-8")), server.SEARCH_RESPONSE_MAX_BYTES
        )
        self.assertIn("Additional matches omitted", result)

    def test_search_response_truncates_oversized_first_match_with_retrievable_ranges(
        self,
    ):
        content = "\n".join(
            f"line {line_number} "
            + ("needle " if 8 <= line_number <= 11 else "")
            + ("é" * 5_000)
            for line_number in range(1, 17)
        )
        capture = json.loads(
            server.capture_text(content, label="oversized-search-match")
        )
        capture_id = capture["capture_id"]
        search_result = server.engine.search(
            "needle",
            mode="bm25",
            capture_id=capture_id,
            top_k=1,
            context_lines=3,
        )
        match = search_result["matches"][0]
        self.assertLessEqual(
            len(match["snippet"].encode("utf-8")),
            16 * 1024,
        )
        self.assertLessEqual(len(match["context"].encode("utf-8")), 4 * 1024)

        with patch.object(server.engine, "search", return_value=search_result):
            response = server.search_capture(
                "needle",
                mode="bm25",
                capture_id=capture_id,
                top_k=1,
                context_lines=3,
            )

        self.assertLessEqual(
            len(response.encode("utf-8")),
            server.SEARCH_RESPONSE_MAX_BYTES,
        )
        self.assertIn(
            f"Range: {match['matched_range']}, Context: {match['context_range']}",
            response,
        )
        self.assertIn("snippet truncated", response)
        self.assertIn("get_capture_slice", response)

        retrieved_content = []
        cursor = None
        while True:
            retrieved = server.get_capture_slice_result(
                match["context_start_line"],
                match["context_end_line"],
                capture_id=capture_id,
                cursor=cursor,
            )
            self.assertEqual(retrieved.status, "ok")
            self.assertLessEqual(
                neutral_result_bytes(retrieved),
                server.SEARCH_RESPONSE_MAX_BYTES,
            )
            retrieved_content.append(retrieved.data["content"])
            cursor = retrieved.next_cursor
            if cursor is None:
                break
        retrieved_text = "".join(retrieved_content)
        expected_text = "\n".join(
            content.splitlines()[
                match["context_start_line"] - 1 : match["context_end_line"]
            ]
        )
        self.assertEqual(retrieved_text, expected_text)
        self.assertIn("needle", retrieved_text)

    def test_search_response_reports_final_match_omitted_at_budget_boundary(self):
        first_snippet_size = 60 * 1024
        matches = [
            {
                "score": 1.0,
                "matched_range": "L1-L1",
                "context_range": "L1-L1",
                "snippet": "x" * first_snippet_size,
            },
            {
                "score": 1.0,
                "matched_range": "L2-L2",
                "context_range": "L1-L2",
                "snippet": "y" * 5_000,
            },
        ]
        with (
            patch.object(
                search_tools, "SEARCH_STRUCTURED_MATCH_MAX_BYTES", first_snippet_size
            ),
            patch.object(
                server.engine,
                "search",
                return_value={
                    "status": "ok",
                    "mode": "bm25",
                    "capture_id": "cap",
                    "label": "label",
                    "total_lines": 2,
                    "matches": matches,
                },
            ),
        ):
            result = server.search_capture_result("query", mode="bm25")

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.data["match_count"], 1)
        self.assertTrue(result.truncated)
        self.assertIn("Found 1 relevant section(s)", result.text)
        self.assertIn("Range: L1-L1, Context: L1-L1", result.text)
        self.assertNotIn("Range: L2-L2, Context: L1-L2", result.text)
        self.assertIn("Additional matches omitted", result.text)
        self.assertIn(
            f"{server.SEARCH_RESPONSE_MAX_BYTES:,}-byte budget",
            result.text,
        )
        self.assertNotIn("snippet truncated", result.text)
        self.assertLessEqual(
            neutral_result_bytes(result),
            server.SEARCH_RESPONSE_MAX_BYTES,
        )

    def test_search_response_does_not_claim_snippet_truncated_when_it_fits(self):
        first_snippet_size = 60 * 1024
        unique_suffix = "UNIQUE_END"
        first_snippet = "x" * (first_snippet_size - len(unique_suffix)) + unique_suffix
        matches = [
            {
                "score": 1.0,
                "matched_range": "L1-L1",
                "context_range": "L1-L1",
                "snippet": first_snippet,
            },
            {
                "score": 1.0,
                "matched_range": "L2-L2",
                "context_range": "L1-L2",
                "snippet": "y" * 5_000,
            },
        ]
        with (
            patch.object(
                search_tools, "SEARCH_STRUCTURED_MATCH_MAX_BYTES", first_snippet_size
            ),
            patch.object(
                server.engine,
                "search",
                return_value={
                    "status": "ok",
                    "mode": "bm25",
                    "capture_id": "cap",
                    "label": "label",
                    "total_lines": 2,
                    "matches": matches,
                },
            ),
        ):
            response = server.search_capture("query", mode="bm25")

        self.assertLessEqual(
            len(response.encode("utf-8")),
            server.SEARCH_RESPONSE_MAX_BYTES,
        )
        self.assertIn(unique_suffix, response)
        self.assertNotIn("snippet truncated", response)
        self.assertIn("Additional matches omitted", response)
        self.assertIn("get_capture_slice", response)

    def test_clear_capture_delegates_success_and_missing_results(self):
        with patch.object(
            server.engine, "clear", return_value="Cleared capture 'cap'."
        ) as clear:
            self.assertEqual(server.clear_captures("cap"), "Cleared capture 'cap'.")
        clear.assert_called_once_with("cap")

        with patch.object(
            server.engine, "clear", return_value="Capture 'missing' not found."
        ):
            self.assertIn("not found", server.clear_captures("missing"))

    def test_buffer_stats_handles_unavailable_memory_metrics(self):
        with patch.object(
            server.engine,
            "get_buffer_stats",
            return_value={
                "capture_count": 0,
                "max_captures": 256,
                "total_bytes": 0,
                "max_buffer_bytes": 50,
                "total_lines": 0,
                "total_chunks": 0,
                "embedding_model": "model",
                "embedding_model_loaded": False,
                "embedding_cache_dir": None,
                "embedding_bytes": 0,
                "semantic_max_index_input_bytes": 4 * 1024 * 1024,
                "embedding_batch_size": 16,
                "embedding_max_batch_tokens": 4096,
                "embedding_cpu_mem_arena_enabled": False,
                "accounted_bytes": 0,
                "process_rss_bytes": None,
                "unaccounted_rss_bytes": None,
            },
        ):
            result = server.get_buffer_stats()
        self.assertIn("Process RSS: unavailable", result)
        self.assertIn("Unaccounted RSS bytes: unavailable", result)
        self.assertIn("Semantic memory limits: 4,194,304 input bytes/capture", result)
        self.assertIn("batch 16, 4,096 padded token slots, CPU arena disabled", result)
