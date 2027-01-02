"""Regression checks for lazy transports and the stable MCP tool contract."""

import ast
import asyncio
import anyio
import io
import json
import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from contextvars import ContextVar
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from jsonschema import Draft202012Validator

from mcp.types import JSONRPCRequest

import ephemeral_buffer_mcp.mcp_transport as mcp_transport
import ephemeral_buffer_mcp.mcpserver_adapter as mcpserver_adapter
import ephemeral_buffer_mcp.response_budgets as response_budgets
import ephemeral_buffer_mcp.transport_bindings as transport_bindings
import ephemeral_buffer_mcp.server as server
import ephemeral_buffer_mcp.tools.execution as execution_tools
import ephemeral_buffer_mcp.tools.retrieval as retrieval_tools
import ephemeral_buffer_mcp.tools.search as search_tools
from ephemeral_buffer_mcp import create_mcp_server, create_service_context
from ephemeral_buffer_mcp.config import load_settings
from ephemeral_buffer_mcp.mcp_response import (
    DEFAULT_MCP_RESPONSE_BUDGET_POLICY,
    ToolErrorEnvelope,
    ToolResponseEnvelope,
    call_tool_result_bytes,
    structured_tool_output_schema,
)
from ephemeral_buffer_mcp.tool_response import neutral_result_bytes
from ephemeral_buffer_mcp.mcp_transport import _record_tool_response_bytes
from ephemeral_buffer_mcp.tools.payloads import (
    PAYLOAD_CONTRACTS,
    PAYLOAD_SCHEMA_VERSIONS,
)
from ephemeral_buffer_mcp.tools.registry import (
    TOOL_CATEGORIES,
    get_tool_categories,
    get_tool_names,
    get_tool_registration,
    get_tool_registrations,
    register_tool,
)
from ephemeral_buffer_mcp.response_budgets import ResponseBudget, ResponseBudgetPolicy
from ephemeral_buffer_mcp.tools.capture_responses import fit_capture_response
from ephemeral_buffer_mcp.tools.execution_responses import fit_execution_response
from ephemeral_buffer_mcp.tools.request_context import RequestContext, request_context
from ephemeral_buffer_mcp.transport_bindings import (
    MCPToolBinding,
    get_mcp_tool_binding,
    get_socket_tool_binding,
    register_mcp_tool_binding,
    register_socket_tool_binding,
)


SDK_RECEIVER_NAMES = frozenset({"cls", "self", "super"})


class TestTransportDecomposition(unittest.TestCase):
    @staticmethod
    def _mcp_aliases(tree: ast.AST) -> set[str]:
        aliases: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mcp" or alias.name.startswith("mcp."):
                        aliases.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                module_parts = node.module.split(".")
                if module_parts[0] == "mcp":
                    for alias in node.names:
                        if alias.name != "*":
                            aliases.add(alias.asname or alias.name)
        return aliases

    @staticmethod
    def _attribute_root_name(node: ast.AST) -> str | None:
        while isinstance(node, ast.Attribute):
            node = node.value
        if isinstance(node, ast.Call):
            node = node.func
        while isinstance(node, ast.Attribute):
            node = node.value
        return node.id if isinstance(node, ast.Name) else None

    def _mcp_derived_class_names(self, tree: ast.AST, aliases: set[str]) -> set[str]:
        derived: set[str] = set()
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef) or node.name in derived:
                    continue
                for base in node.bases:
                    root_name = self._attribute_root_name(base)
                    if root_name in aliases or root_name in derived:
                        derived.add(node.name)
                        changed = True
                        break
        return derived

    def _assert_mcp_sdk_boundary(self, tree: ast.AST, label: str) -> None:
        aliases = self._mcp_aliases(tree)
        mcp_derived_classes = self._mcp_derived_class_names(tree, aliases)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mcp_import_names = [
                    alias.name
                    for alias in node.names
                    if alias.name == "mcp" or alias.name.startswith("mcp.")
                ]
                self.assertFalse(
                    any(
                        part.startswith("_")
                        for name in mcp_import_names
                        for part in name.split(".")[1:]
                    ),
                    f"{label} imports MCP SDK internals",
                )
                continue
            if isinstance(node, ast.ImportFrom) and node.module:
                module_parts = node.module.split(".")
                if module_parts[0] != "mcp":
                    continue
                private_module = any(part.startswith("_") for part in module_parts[1:])
                private_names = [
                    alias.name for alias in node.names if alias.name.startswith("_")
                ]
                self.assertFalse(
                    private_module or private_names,
                    f"{label} imports MCP SDK internals",
                )
                continue
            if isinstance(node, ast.ClassDef) and node.name in mcp_derived_classes:
                for attribute in ast.walk(node):
                    if (
                        isinstance(attribute, ast.Attribute)
                        and attribute.attr.startswith("_")
                        and self._attribute_root_name(attribute) in SDK_RECEIVER_NAMES
                    ):
                        self.fail(f"{label} accesses MCP SDK internals")
                continue
            if (
                isinstance(node, ast.Attribute)
                and node.attr.startswith("_")
                and self._attribute_root_name(node) in aliases
            ):
                self.fail(f"{label} accesses MCP SDK internals")

    def test_transports_use_explicit_imports(self):
        package_root = Path(__file__).parents[2] / "src" / "ephemeral_buffer_mcp"
        for name in ("mcp_transport.py", "socket_transport.py"):
            with self.subTest(transport=name):
                tree = ast.parse((package_root / name).read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom):
                        self.assertNotIn("*", [alias.name for alias in node.names])

    def test_mcp_sdk_private_imports_are_confined_to_adapter(self):
        package_root = Path(__file__).parents[2] / "src" / "ephemeral_buffer_mcp"
        for path in package_root.rglob("*.py"):
            if path.relative_to(package_root).as_posix() == "mcpserver_adapter.py":
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            self._assert_mcp_sdk_boundary(
                tree, path.relative_to(package_root).as_posix()
            )

    def test_mcp_sdk_boundary_scopes_private_import_checks_to_mcp_modules(self):
        self._assert_mcp_sdk_boundary(ast.parse("import foo._bar\n"), "local-import")
        with self.assertRaisesRegex(AssertionError, "imports MCP SDK internals"):
            self._assert_mcp_sdk_boundary(
                ast.parse("import mcp.server._private\n"), "mcp-import"
            )

    def test_mcp_sdk_private_attribute_guard_detects_mcp_aliases(self):
        cases = {
            "plain-import": "import mcp.server.stdio as stdio\nvalue = stdio._claim_fd\n",
            "from-import": (
                "from mcp.server.context import ServerRequestContext\n"
                "value = ServerRequestContext()._connection\n"
            ),
            "inherited-self": (
                "from mcp.server import MCPServer\n"
                "class Transport(MCPServer):\n"
                "    def run(self):\n"
                "        return self._lowlevel_server\n"
            ),
            "inherited-self-chain": (
                "from mcp.server import MCPServer\n"
                "class Base(MCPServer):\n"
                "    pass\n"
                "class Transport(Base):\n"
                "    def run(self):\n"
                "        return self._lowlevel_server\n"
            ),
            "inherited-super": (
                "from mcp.server import MCPServer\n"
                "class Transport(MCPServer):\n"
                "    def run(self):\n"
                "        return super()._lowlevel_server\n"
            ),
            "inherited-cls": (
                "from mcp.server import MCPServer\n"
                "class Transport(MCPServer):\n"
                "    @classmethod\n"
                "    def run(cls):\n"
                "        return cls._lowlevel_server\n"
            ),
        }
        for label, source in cases.items():
            with self.subTest(case=label):
                with self.assertRaisesRegex(
                    AssertionError, "accesses MCP SDK internals"
                ):
                    self._assert_mcp_sdk_boundary(ast.parse(source), label)

    def test_mcp_sdk_boundary_allows_private_receiver_access_in_local_classes(self):
        cases = {
            "local-self": (
                "class Local:\n    def run(self):\n        return self._value\n"
            ),
            "local-super": (
                "class Local:\n    def run(self):\n        return super()._value\n"
            ),
            "local-cls": (
                "class Local:\n"
                "    @classmethod\n"
                "    def run(cls):\n"
                "        return cls._value\n"
            ),
            "derived-public": (
                "from mcp.server import MCPServer\n"
                "class Transport(MCPServer):\n"
                "    def run(self):\n"
                "        return self.lowlevel_server\n"
            ),
        }
        for label, source in cases.items():
            with self.subTest(case=label):
                self._assert_mcp_sdk_boundary(ast.parse(source), label)

    def test_stdio_transport_rejects_oversized_request_ids(self):
        oversized_id = "x" * 300
        request = {
            "jsonrpc": "2.0",
            "id": oversized_id,
            "method": "tools/list",
            "params": {},
        }
        output = self._run_stdio_transport([json.dumps(request)])

        self.assertEqual(len(output), 1)
        response = json.loads(output[0])
        self.assertIsNone(response["id"])
        self.assertEqual(response["error"]["code"], -32600)
        self.assertEqual(
            response["error"]["message"],
            "request id exceeds 256 bytes",
        )
        self.assertNotIn(oversized_id, output[0])
        self.assertLess(len(output[0].encode("utf-8")), 512)

    def test_stdio_transport_rejects_unpaired_surrogate_request_ids(self):
        request = {
            "jsonrpc": "2.0",
            "id": "\ud800",
            "method": "tools/list",
            "params": {},
        }
        line = json.dumps(request, ensure_ascii=True, separators=(",", ":"))
        output = self._run_stdio_transport([line])

        self.assertEqual(len(output), 1)
        response = json.loads(output[0])
        self.assertIsNone(response["id"])
        self.assertEqual(response["error"]["code"], -32600)
        self.assertEqual(
            response["error"]["message"],
            "request id must be valid UTF-8",
        )
        self.assertNotIn("\ud800", output[0])
        self.assertLess(len(output[0].encode("utf-8")), 512)

    def test_stdio_transport_rejects_unpaired_surrogates_in_json(self):
        request = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "\ud800",
            "params": {},
        }
        line = json.dumps(request, ensure_ascii=True, separators=(",", ":"))
        initialize = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        }
        output = self._run_stdio_transport([line, json.dumps(initialize)])

        self.assertEqual(len(output), 1)
        response = json.loads(output[0])
        self.assertEqual(response["id"], 0)
        self.assertIn("result", response)
        self.assertNotIn("error", response)
        self.assertNotIn("\ud800", output[0])

    def test_stdio_transport_rejects_raw_invalid_utf8_request_ids(self):
        raw_request = (
            b'{"jsonrpc":"2.0","id":"raw-\xff","method":"tools/list","params":{}}'
        )
        output = self._run_stdio_transport([raw_request])

        self.assertEqual(len(output), 1)
        response = json.loads(output[0])
        self.assertIsNone(response["id"])
        self.assertEqual(response["error"]["code"], -32600)
        self.assertEqual(
            response["error"]["message"],
            "request line must be valid UTF-8",
        )
        self.assertNotIn("\ufffd", output[0])
        self.assertLess(len(output[0].encode("utf-8")), 512)

    def test_stdio_transport_accepts_request_ids_at_the_byte_boundary(self):
        boundary_id = "x" * 254
        request = {
            "jsonrpc": "2.0",
            "id": boundary_id,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        }
        output = self._run_stdio_transport([json.dumps(request)])

        self.assertEqual(len(output), 1)
        response = json.loads(output[0])
        self.assertEqual(response["id"], boundary_id)
        self.assertIn("result", response)
        self.assertNotIn("error", response)

    def test_stdio_transport_preserves_malformed_json_and_notification_handling(self):
        notification = {
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        }
        initialize = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        }
        output = self._run_stdio_transport(
            [
                "not-json",
                json.dumps(notification),
                json.dumps(initialize),
            ]
        )

        self.assertEqual(len(output), 1)
        response = json.loads(output[0])
        self.assertEqual(response["id"], 0)
        self.assertIn("result", response)

    def test_bounded_read_stream_forwards_last_context(self):
        send_stream, receive_stream = mcpserver_adapter.create_context_streams[
            mcpserver_adapter.SessionMessage | Exception
        ](1)
        bounded_stream = mcpserver_adapter._BoundedReadStream(
            receive_stream,
            send_stream,
        )
        marker = ContextVar("stdio_context_marker", default="fallback")
        message = JSONRPCRequest(
            jsonrpc="2.0",
            id=0,
            method="tools/list",
            params={},
        )

        async def run():
            async with send_stream:
                token = marker.set("sender")
                await send_stream.send(
                    mcpserver_adapter.SessionMessage(message=message)
                )
                marker.reset(token)

            received = await bounded_stream.receive()
            self.assertIs(received.message, message)
            self.assertEqual(bounded_stream.last_context.run(marker.get), "sender")
            self.assertEqual(marker.get(), "fallback")
            await bounded_stream.aclose()

        anyio.run(run)

    def _run_stdio_transport(self, lines, *, max_line_bytes=None, append_newline=True):
        app = mcp_transport.create_mcp_server()
        encoded_lines = [
            line if isinstance(line, bytes) else line.encode("utf-8") for line in lines
        ]
        input_buffer = io.BytesIO(
            b"\n".join(encoded_lines) + (b"\n" if append_newline else b"")
        )
        output_buffer = io.BytesIO()

        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    mcpserver_adapter.sys,
                    "stdin",
                    SimpleNamespace(buffer=input_buffer),
                )
            )
            stack.enter_context(
                patch.object(
                    mcpserver_adapter.sys,
                    "stdout",
                    SimpleNamespace(buffer=output_buffer),
                )
            )
            if max_line_bytes is not None:
                stack.enter_context(
                    patch.object(
                        mcpserver_adapter,
                        "startup_settings",
                        return_value=SimpleNamespace(
                            max_mcp_request_bytes=SimpleNamespace(value=max_line_bytes)
                        ),
                    )
                )
            anyio.run(app.run_stdio_async)

        return output_buffer.getvalue().decode("utf-8").splitlines()

    def test_bounded_stdin_reader_accepts_boundary_and_partial_lines(self):
        class FakeAsyncStream:
            def __init__(self, chunks):
                self.chunks = list(chunks)
                self.read1_calls = 0
                self.read_sizes = []

            async def read1(self, size):
                self.read1_calls += 1
                self.read_sizes.append(size)
                if not self.chunks:
                    return b""
                return self.chunks.pop(0)

        async def collect(stream):
            return [
                line
                async for line in mcpserver_adapter._iter_bounded_stdin_lines(
                    stream, 16
                )
            ]

        stream = FakeAsyncStream([b"part", b"ial\nsec", b"ond\nfinal"])
        self.assertEqual(
            anyio.run(collect, stream), [b"partial\n", b"second\n", b"final"]
        )
        self.assertEqual(stream.read1_calls, 4)
        self.assertEqual(stream.read_sizes, [64 * 1024] * 4)

        async def reject_invalid_limit(stream):
            async for _line in mcpserver_adapter._iter_bounded_stdin_lines(stream, 0):
                pass

        with self.assertRaisesRegex(ValueError, "MCP request line limit"):
            anyio.run(reject_invalid_limit, FakeAsyncStream([]))

    def test_stdio_transport_bounds_request_lines(self):
        request = {
            "jsonrpc": "2.0",
            "id": 0,
            "method": "tools/list",
            "params": {},
        }
        encoded_request = json.dumps(request, separators=(",", ":")).encode("utf-8")
        exact_line = encoded_request + b" " * (127 - len(encoded_request)) + b"\n"
        self.assertEqual(len(exact_line), 128)
        accepted = self._run_stdio_transport([exact_line], max_line_bytes=128)
        self.assertEqual(len(accepted), 1)
        self.assertNotIn("request line exceeds", accepted[0])

        oversized = b"x" * 128 + b"\n"
        initialize = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        }
        rejected = self._run_stdio_transport(
            [oversized, json.dumps(initialize)], max_line_bytes=128
        )
        self.assertEqual(len(rejected), 1)
        response = json.loads(rejected[0])
        self.assertIsNone(response["id"])
        self.assertEqual(response["error"]["code"], -32600)
        self.assertEqual(response["error"]["message"], "request line exceeds 128 bytes")

        missing_newline = self._run_stdio_transport(
            [b"x" * 128],
            max_line_bytes=128,
            append_newline=False,
        )
        self.assertEqual(len(missing_newline), 1)
        self.assertIn("request line exceeds 128 bytes", missing_newline[0])

    def test_bounded_stdin_reader_stops_reading_after_rejection(self):
        class FakeAsyncStream:
            def __init__(self, chunks):
                self.chunks = list(chunks)
                self.read1_calls = 0

            async def read1(self, _size):
                self.read1_calls += 1
                if not self.chunks:
                    return b""
                return self.chunks.pop(0)

        stream = FakeAsyncStream([b"x" * 8, b"\n", b"valid\n"])

        async def collect(stream):
            async for _line in mcpserver_adapter._iter_bounded_stdin_lines(stream, 8):
                pass

        with self.assertRaises(mcpserver_adapter._OversizedMcpRequest):
            anyio.run(collect, stream)
        self.assertEqual(stream.read1_calls, 1)

    def test_bounded_stdin_reader_scans_only_new_chunk_bytes(self):
        class TrackingBuffer(bytearray):
            find_starts = []

            def find(self, sub, start=0, *args):
                type(self).find_starts.append(start)
                return super().find(sub, start, *args)

        TrackingBuffer.find_starts.clear()

        class FakeAsyncStream:
            def __init__(self, chunks):
                self.chunks = list(chunks)

            async def read1(self, _size):
                if not self.chunks:
                    return b""
                return self.chunks.pop(0)

        async def collect(stream):
            return [
                line
                async for line in mcpserver_adapter._iter_bounded_stdin_lines(
                    stream, 64
                )
            ]

        stream = FakeAsyncStream([b"abc", b"def", b"\n"])
        with patch.object(
            mcpserver_adapter,
            "bytearray",
            TrackingBuffer,
            create=True,
        ):
            self.assertEqual(anyio.run(collect, stream), [b"abcdef\n"])
        self.assertEqual(TrackingBuffer.find_starts, [0, 3, 6, 0])

    def test_envelope_schema_stripping_preserves_payload_titles(self):
        payload = {
            "$defs": {
                "Item": {
                    "properties": {
                        "title": {"title": "Nested title", "type": "string"}
                    },
                    "required": ["title"],
                    "title": "Item",
                    "type": "object",
                }
            },
            "properties": {"title": {"title": "Title", "type": "string"}},
            "required": ["title"],
            "title": "Payload",
            "type": "object",
        }

        schema = structured_tool_output_schema(payload, 1)
        embedded_payload = schema["properties"]["data"]["anyOf"][0]
        expected_payload = {
            key: value for key, value in payload.items() if key != "$defs"
        }

        self.assertEqual(embedded_payload, expected_payload)
        self.assertEqual(schema["$defs"], payload["$defs"])
        self.assertNotIn("title", schema["properties"]["error"])

    def test_server_exports_only_the_supported_embedding_api(self):
        self.assertEqual(
            server.__all__, ["create_mcp_server", "create_service_context"]
        )

    def test_legacy_server_aliases_resolve_to_their_owners(self):
        aliases = {
            "mcp_transport": (
                "mcp",
                "MCP_TOOL_LIST_CACHE_HINTS",
                "MCP_TOOL_LIST_CACHE_TTL_MS",
            ),
            "socket_transport": ("handle_socket_client",),
            "tools.execution": (
                "ExecutionPhaseInput",
                "cancel_execution",
                "get_execution",
                "get_execution_capacity",
                "get_execution_output",
                "list_executions",
                "preflight_command",
                "resume_execution",
                "retire_executions",
                "start_execution",
                "subprocess",
            ),
            "tools.capture": (
                "_consolidated_jsonl",
                "capture_file",
                "capture_text",
                "consolidate_captures",
                "execute_and_capture",
            ),
            "tools.search": ("search_capture", "search_capture_result"),
            "tools.retrieval": (
                "clear_captures",
                "get_capture_slice",
                "get_capture_slice_result",
                "get_capture_summary",
                "list_captures",
            ),
            "tools.diagnostics": (
                "get_buffer_stats",
                "get_runtime_diagnostics",
                "get_usage_metrics",
            ),
            "tools.configuration": ("set_semantic_index_budget",),
        }
        for module_name, names in aliases.items():
            module = import_module(f".{module_name}", server.__package__)
            for name in names:
                with self.subTest(alias=name):
                    self.assertIs(getattr(server, name), getattr(module, name))

    def test_unknown_server_names_do_not_load_or_search_modules(self):
        names = (
            "__unknown__",
            "missing_legacy_name",
            "_MCP_unknown",
            "_mcp_unknown",
            "_REGISTERED_MCP_UNKNOWN",
            "MCP_TOOL_LIST_UNKNOWN",
            "MCP_TOOL_CATEGORY_UNKNOWN",
            "_register_mcpserver_unknown",
            "_call_tool_result_unknown",
            "_compact_tool_text_unknown",
            "_legacy_tool_envelope_unknown",
            "_fit_tool_envelope_unknown",
            "SOCKET_UNKNOWN",
            "_SOCKET_UNKNOWN",
            "socket_unknown",
            "_socket_unknown",
            "start_socket_unknown",
            "run_socket_unknown",
            "handle_socket_unknown",
            "_read_socket_unknown",
            "_write_socket_unknown",
            "_require_socket_unknown",
            "_unlink_socket_unknown",
            "_bind_socket_unknown",
            "_connect_socket_unknown",
            "_verify_bound_socket_unknown",
            # These exist in the owning modules but are not compatibility aliases.
            "_mcp_metrics_scope_key",
            "_read_socket_payload",
            "_render_search_text",
            "BaseModel",
        )
        with patch.object(server, "import_module") as importer:
            for name in names:
                with self.subTest(name=name):
                    with self.assertRaisesRegex(AttributeError, name):
                        getattr(server, name)
        importer.assert_not_called()

    def test_mcp_response_byte_metrics_ignore_non_text_content(self):
        record_bytes = Mock()
        metrics = SimpleNamespace(record_bytes=record_bytes)
        _record_tool_response_bytes(
            SimpleNamespace(metrics=metrics), "capture_text", None
        )

        record_bytes.assert_not_called()

    def test_tool_modules_use_only_the_named_server_context_bridge(self):
        tools_root = (
            Path(__file__).parents[2] / "src" / "ephemeral_buffer_mcp" / "tools"
        )
        expected_context_accessors = {
            "_active_engine",
            "_active_execution_manager",
            "_active_metrics",
            "_active_service_context",
            "_active_settings",
            "_metrics_snapshot",
            "_request_cancel_event",
            "_server_started_at",
            "_write_metrics_snapshot",
        }
        context_imports = set()
        for path in tools_root.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if any(alias.name == "*" for alias in node.names):
                    self.fail(f"wildcard import remains in {path.name}")
                if node.module == "server":
                    self.assertEqual(path.name, "_context.py")
                    context_imports.update(alias.name for alias in node.names)
                if node.module == "capture" and any(
                    alias.name.startswith("_") for alias in node.names
                ):
                    self.fail(f"private capture helper imported by {path.name}")
        self.assertEqual(context_imports, expected_context_accessors)

    def test_domain_tools_do_not_import_transport_contracts(self):
        tools_root = (
            Path(__file__).parents[2] / "src" / "ephemeral_buffer_mcp" / "tools"
        )
        forbidden = {"mcp_response", "response_limits"}
        for path in tools_root.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in forbidden:
                    self.fail(f"{path.name} imports {node.module}")
                if isinstance(node, ast.Import) and any(
                    alias.name.startswith(
                        (
                            "ephemeral_buffer_mcp.mcp_response",
                            "ephemeral_buffer_mcp.response_limits",
                        )
                    )
                    for alias in node.names
                ):
                    self.fail(f"{path.name} imports a transport contract")

    def test_transport_bindings_are_separate_from_neutral_registrations(self):
        registrations = get_tool_registrations()
        registration_names = {registration.name for registration in registrations}
        self.assertTrue(registrations)
        self.assertEqual(
            {
                registration.name
                for registration in registrations
                if get_mcp_tool_binding(registration.name).response_fitter is not None
            },
            {
                "start_execution",
                "resume_execution",
                "cancel_execution",
                "get_execution",
                "get_execution_output",
                "list_executions",
                "get_execution_capacity",
                "retire_executions",
                "capture_text",
                "capture_file",
                "execute_and_capture",
                "consolidate_captures",
                "clear_captures",
            },
        )
        socket_binding = get_socket_tool_binding()
        self.assertEqual(socket_binding.name, "capture_text")
        self.assertIsNotNone(socket_binding.request_adapter)
        self.assertIsNotNone(socket_binding.response_adapter)
        self.assertIn(socket_binding.name, registration_names)

        for registration in registrations:
            self.assertNotIn(
                "mcp_response_fitter",
                registration.__dataclass_fields__,
            )
            self.assertNotIn(
                "socket_request_adapter",
                registration.__dataclass_fields__,
            )

    def test_direct_and_mcp_execution_dispatch_use_the_same_neutral_context(self):
        manager = SimpleNamespace(
            start=lambda *_args, **_kwargs: {"execution_id": "direct"},
            start_background=lambda *_args, **_kwargs: {"execution_id": "mcp"},
        )
        with patch.object(
            execution_tools, "_active_execution_manager", return_value=manager
        ):
            direct = json.loads(
                execution_tools.start_execution([{"name": "phase", "command": "true"}])
            )
            with request_context(RequestContext(transport="mcp", background=True)):
                transported = json.loads(
                    execution_tools.start_execution(
                        [{"name": "phase", "command": "true"}]
                    )
                )
        self.assertEqual(direct["execution_id"], "direct")
        self.assertEqual(transported["execution_id"], "mcp")

    def test_direct_and_mcp_search_construction_use_transport_neutral_results(self):
        result = {
            "status": "ok",
            "capture_id": "cap-search-neutral",
            "label": "search",
            "total_lines": 1,
            "mode": "bm25",
            "matches": [
                {
                    "score": 1.0,
                    "matched_range": "L1-L1",
                    "context_range": "L1-L1",
                    "snippet": "needle",
                    "context": "needle",
                }
            ],
        }
        engine = SimpleNamespace(search=Mock(return_value=result))
        metrics = SimpleNamespace(record_result_count=Mock())
        with (
            patch.object(search_tools, "_active_engine", return_value=engine),
            patch.object(search_tools, "_active_metrics", return_value=metrics),
        ):
            direct = search_tools.search_capture_result("needle", mode="bm25")
            with request_context(
                RequestContext(
                    transport="mcp",
                    payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["search_capture"],
                )
            ):
                transported = search_tools.search_capture_result("needle", mode="bm25")

        self.assertEqual(direct, transported)
        self.assertIsNone(direct.payload_schema_version)
        self.assertIsNone(transported.payload_schema_version)

    def test_mcp_search_budget_measures_payload_version_copy(self):
        result = {
            "status": "ok",
            "capture_id": "cap-search-version-budget",
            "label": "search",
            "total_lines": 2,
            "mode": "bm25",
            "matches": [
                {
                    "score": 1.0,
                    "matched_range": "L1-L1",
                    "context_range": "L1-L1",
                    "snippet": "needle one",
                    "context": "needle one",
                },
                {
                    "score": 0.5,
                    "matched_range": "L2-L2",
                    "context_range": "L2-L2",
                    "snippet": "needle two",
                    "context": "needle two",
                },
            ],
        }
        engine = SimpleNamespace(search=Mock(return_value=result))
        metrics = SimpleNamespace(record_result_count=Mock())
        with (
            patch.object(search_tools, "_active_engine", return_value=engine),
            patch.object(search_tools, "_active_metrics", return_value=metrics),
            request_context(
                RequestContext(
                    response_budget_policy=ResponseBudgetPolicy(
                        ResponseBudget(1024 * 1024)
                    )
                )
            ),
        ):
            unversioned = search_tools.search_capture_result("needle", mode="bm25")

        versioned = unversioned.model_copy(update={"payload_schema_version": 2})
        budget = ResponseBudget(
            max_bytes=call_tool_result_bytes(versioned) - 1,
            overhead_bytes=0,
        )
        self.assertLessEqual(
            call_tool_result_bytes(unversioned), budget.effective_max_bytes
        )
        self.assertGreater(
            call_tool_result_bytes(versioned), budget.effective_max_bytes
        )
        with (
            patch.object(search_tools, "_active_engine", return_value=engine),
            patch.object(search_tools, "_active_metrics", return_value=metrics),
            request_context(
                RequestContext(
                    transport="mcp",
                    payload_schema_version=2,
                    response_budget_policy=ResponseBudgetPolicy(
                        budget,
                        measure=call_tool_result_bytes,
                    ),
                )
            ),
        ):
            fitted = search_tools.search_capture_result("needle", mode="bm25")

        self.assertEqual(len(fitted.data["matches"]), 1)
        self.assertEqual(fitted.data["available_match_count"], 2)
        self.assertTrue(fitted.truncated)
        self.assertIsNone(fitted.payload_schema_version)
        self.assertLessEqual(
            call_tool_result_bytes(
                fitted.model_copy(update={"payload_schema_version": 2})
            ),
            budget.effective_max_bytes,
        )

    def test_mcp_adapter_propagates_payload_version_to_search_context(self):
        settings = load_settings({**os.environ, "EPHEMERAL_TEST_EMBEDDINGS": "1"})
        context = create_service_context(
            settings,
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        result = {
            "status": "ok",
            "capture_id": "cap-search-context-version",
            "label": "search",
            "total_lines": 1,
            "mode": "bm25",
            "semantic_coverage": "not-requested",
            "matches": [
                {
                    "chunk_id": 0,
                    "chunk_index": 0,
                    "score": 1.0,
                    "matched_range": "L1-L1",
                    "matched_line_numbers": [1],
                    "context_range": "L1-L1",
                    "context_start_line": 1,
                    "context_end_line": 1,
                    "snippet": "needle",
                    "snippet_truncated": False,
                    "context": "needle",
                    "context_truncated": False,
                }
            ],
        }
        engine = SimpleNamespace(search=Mock(return_value=result))
        metrics = SimpleNamespace(record_result_count=Mock())
        request_contexts = []

        def recording_request_context(**kwargs):
            request = RequestContext(**kwargs)
            request_contexts.append(request)
            return request

        try:
            app = create_mcp_server(context)
            with (
                patch.object(search_tools, "_active_engine", return_value=engine),
                patch.object(search_tools, "_active_metrics", return_value=metrics),
                patch.object(
                    mcp_transport,
                    "RequestContext",
                    recording_request_context,
                ),
            ):
                response = asyncio.run(
                    app.call_tool("search_capture", {"query": "needle"})
                )
        finally:
            context.close()

        self.assertFalse(response.is_error)
        self.assertEqual(len(request_contexts), 1)
        self.assertEqual(request_contexts[0].transport, "mcp")
        self.assertEqual(
            request_contexts[0].payload_schema_version,
            PAYLOAD_SCHEMA_VERSIONS["search_capture"],
        )
        self.assertIs(
            request_contexts[0].response_budget_policy,
            DEFAULT_MCP_RESPONSE_BUDGET_POLICY,
        )

    def test_direct_and_mcp_execution_fitting_share_one_budget_policy(self):
        response = ToolResponseEnvelope(
            status="ok",
            data={"status": "ok", "execution_id": "large"},
            text="x" * 2048,
            payload_schema_version=2,
        )
        direct_policy = ResponseBudgetPolicy(ResponseBudget(1024, 64))
        mcp_policy = ResponseBudgetPolicy(
            ResponseBudget(1024, 64),
            measure=call_tool_result_bytes,
        )
        with request_context(RequestContext(response_budget_policy=direct_policy)):
            direct_fitted = fit_execution_response("get_execution", response)
        with request_context(
            RequestContext(
                transport="mcp",
                response_budget_policy=mcp_policy,
            )
        ):
            mcp_fitted = fit_execution_response("get_execution", response)
        self.assertTrue(direct_fitted.truncated)
        self.assertTrue(mcp_fitted.truncated)
        self.assertLessEqual(neutral_result_bytes(direct_fitted), 960)
        self.assertLessEqual(call_tool_result_bytes(mcp_fitted), 960)

    def test_list_execution_response_fitter_preserves_background_error_codes(self):
        entries = [
            {
                "status": "ok",
                "execution_id": f"execution-{index}",
                "verbose": "x" * 1024,
                "background_error": "worker failed",
                "background_error_code": "quota_exceeded",
            }
            for index in range(100)
        ]
        payload = {
            "status": "ok",
            "limit": 100,
            "offset": 0,
            "executions": entries,
        }
        response = ToolResponseEnvelope(
            status="ok",
            data=payload,
            text=json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["list_executions"],
        )
        policy = ResponseBudgetPolicy(
            ResponseBudget(32_000, 512),
            measure=call_tool_result_bytes,
        )

        with request_context(
            RequestContext(transport="mcp", response_budget_policy=policy)
        ):
            fitted = fit_execution_response("list_executions", response)

        self.assertEqual(fitted.status, "ok")
        self.assertTrue(fitted.truncated)
        self.assertEqual(json.loads(fitted.text), fitted.data)
        self.assertEqual(
            fitted.data["executions"][0]["background_error_code"],
            "quota_exceeded",
        )
        self.assertNotIn("background_error", fitted.data["executions"][0])
        self.assertEqual(fitted.data["returned_count"], 100)
        self.assertEqual(fitted.data["omitted_count"], 0)
        execution_tools.PAYLOAD_CONTRACTS["list_executions"].validate_python(
            fitted.data,
            strict=True,
        )

    def test_direct_list_execution_compaction_preserves_background_error_codes(self):
        entries = [
            {
                "status": "ok",
                "execution_id": f"execution-{index}",
                "verbose": "x" * 1024,
                "background_error": "worker failed",
                "background_error_code": "quota_exceeded",
            }
            for index in range(100)
        ]

        def list_public(limit=None, offset=None):
            self.assertEqual(limit, 100)
            self.assertEqual(offset, 0)
            return entries

        with patch.object(
            execution_tools,
            "_active_execution_manager",
            return_value=SimpleNamespace(list_public=list_public),
        ):
            result = execution_tools.list_executions(limit=100)

        payload = json.loads(result)
        self.assertTrue(payload["response_truncated"])
        self.assertEqual(payload["returned_count"], 100)
        self.assertEqual(payload["omitted_count"], 0)
        self.assertEqual(
            payload["executions"][0]["background_error_code"],
            "quota_exceeded",
        )
        self.assertNotIn("background_error", payload["executions"][0])
        self.assertLessEqual(
            len(result.encode("utf-8")),
            execution_tools.EXECUTION_OUTPUT_MAX_BYTES,
        )
        execution_tools.PAYLOAD_CONTRACTS["list_executions"].validate_python(
            payload,
            strict=True,
        )

    def test_capture_response_fitter_compacts_typed_successes(self):
        summary = {
            "schema_version": 1,
            "capture_id": "cap-contract",
            "label": "capture label",
            "label_truncated": False,
            "source": "capture_text",
            "status": "captured",
            "partial": False,
            "content_type": "text",
            "timestamp": "2026-12-25T00:00:00Z",
            "duration_ms": 1.5,
            "exit_code": 0,
            "timed_out": False,
            "total_lines": 1,
            "byte_size": 16,
            "original_byte_size": None,
            "estimated_tokens": 4,
            "original_estimated_tokens": None,
            "truncated": False,
            "signals": {},
            "errors": [],
            "warnings": [],
            "structured_metrics": {"blob": "x" * 4096},
            "evicted_captures": ["evicted"],
            "evicted_captures_omitted": 1,
            "retrieval": {"search": "search_capture", "slice": "get_capture_slice"},
        }
        command_fields = {
            "command": "echo contract",
            "command_truncated": False,
            "command_cancelled": False,
            "command_status": "completed",
            "capture_status": "captured",
            "cleanup_confirmed": True,
        }
        consolidation_fields = {
            "source_capture_ids": ["source-1", "source-2"],
            "requested_capture_count": 2,
            "selected_capture_count": 2,
            "source_count": 2,
            "record_count": 2,
            "omitted_record_count": 0,
            "missing_capture_ids": [],
            "next_steps": {
                "search": "search_capture(query='...')",
                "slice": "get_capture_slice(start_line=1, end_line=1)",
                "source_detail": "Use source capture IDs.",
            },
        }
        cases = {
            "capture_text": {},
            "capture_file": {"source": "file"},
            "execute_and_capture": command_fields,
            "consolidate_captures": consolidation_fields,
        }
        policy = ResponseBudgetPolicy(ResponseBudget(2048, 64))
        for tool_name, extra_fields in cases.items():
            with self.subTest(tool=tool_name):
                payload = {**summary, **extra_fields}
                response = ToolResponseEnvelope(
                    status="ok",
                    data=payload,
                    text="x" * 4096,
                )
                with request_context(RequestContext(response_budget_policy=policy)):
                    fitted = fit_capture_response(tool_name, response)

                self.assertTrue(fitted.truncated)
                self.assertEqual(fitted.data["capture_id"], "cap-contract")
                self.assertTrue(fitted.data["response_truncated"])
                self.assertEqual(fitted.data["structured_metrics"], {})
                self.assertEqual(json.loads(fitted.text), fitted.data)
                PAYLOAD_CONTRACTS[tool_name].validate_python(fitted.data, strict=True)
                self.assertLessEqual(neutral_result_bytes(fitted), 1984)

    def test_capture_response_fitter_reduces_consolidation_source_ids(self):
        summary = {
            "schema_version": 1,
            "capture_id": "cap-consolidated",
            "label": "consolidated",
            "label_truncated": False,
            "source": "consolidated",
            "status": "captured",
            "partial": False,
            "content_type": "text",
            "timestamp": None,
            "duration_ms": None,
            "exit_code": None,
            "timed_out": False,
            "total_lines": 25,
            "byte_size": 512,
            "original_byte_size": None,
            "estimated_tokens": 128,
            "original_estimated_tokens": None,
            "truncated": False,
            "signals": {},
            "errors": [],
            "warnings": [],
            "structured_metrics": {},
            "evicted_captures": [],
            "evicted_captures_omitted": 0,
            "retrieval": {"search": "search_capture", "slice": "get_capture_slice"},
            "source_capture_ids": [
                f"source-{index}-" + "i" * 64 for index in range(25)
            ],
            "requested_capture_count": 25,
            "selected_capture_count": 25,
            "source_count": 25,
            "record_count": 25,
            "omitted_record_count": 0,
            "missing_capture_ids": ["missing-1"],
            "next_steps": {
                "search": "search_capture(query='...')",
                "slice": "get_capture_slice(start_line=1, end_line=1)",
                "source_detail": "Use source capture IDs.",
            },
        }
        response = ToolResponseEnvelope(
            status="ok",
            data=summary,
            text="x" * 4096,
        )
        policy = ResponseBudgetPolicy(ResponseBudget(2048, 64))
        with request_context(RequestContext(response_budget_policy=policy)):
            fitted = fit_capture_response("consolidate_captures", response)

        self.assertTrue(fitted.truncated)
        self.assertLess(len(fitted.data["source_capture_ids"]), 25)
        self.assertGreater(fitted.data["source_capture_ids_omitted"], 0)
        self.assertEqual(fitted.data["missing_capture_ids"], [])
        self.assertEqual(fitted.data["missing_capture_ids_omitted"], 1)
        PAYLOAD_CONTRACTS["consolidate_captures"].validate_python(
            fitted.data, strict=True
        )
        self.assertLessEqual(neutral_result_bytes(fitted), 1984)

    def test_capture_response_fitter_handles_invalid_eviction_counts(self):
        response = ToolResponseEnvelope(
            status="ok",
            data={
                "evicted_captures": ["x" * 2048],
                "evicted_captures_omitted": "invalid",
            },
            text="x" * 4096,
        )
        policy = ResponseBudgetPolicy(ResponseBudget(2048, 64))
        with request_context(RequestContext(response_budget_policy=policy)):
            fitted = fit_capture_response("capture_text", response)

        self.assertTrue(fitted.truncated)
        self.assertEqual(fitted.data["evicted_captures"], [])
        self.assertEqual(fitted.data["evicted_captures_omitted"], 1)
        self.assertTrue(fitted.data["response_truncated"])
        PAYLOAD_CONTRACTS["capture_text"].validate_python(fitted.data, strict=True)

    def test_capture_response_fitter_compacts_clear_and_error_results(self):
        clear_response = ToolResponseEnvelope(
            status="ok",
            data={"message": "Cleared " + "x" * 4096},
            text="Cleared " + "x" * 4096,
        )
        clear_policy = ResponseBudgetPolicy(ResponseBudget(1024, 64))
        with request_context(RequestContext(response_budget_policy=clear_policy)):
            fitted_clear = fit_capture_response("clear_captures", clear_response)

        self.assertTrue(fitted_clear.truncated)
        self.assertTrue(fitted_clear.data["response_truncated"])
        self.assertLessEqual(
            len(fitted_clear.data["message"].encode("utf-8")),
            512 + len("... [message truncated]"),
        )
        PAYLOAD_CONTRACTS["clear_captures"].validate_python(
            fitted_clear.data, strict=True
        )

        error_response = ToolResponseEnvelope(
            status="error",
            data={
                "capture_id": "cap-error",
                "command_status": "completed",
                "exit_code": 7,
                "timed_out": False,
                "command_cancelled": False,
                "cleanup_confirmed": True,
            },
            error=ToolErrorEnvelope(
                code="capture_failed",
                message="x" * 4096,
            ),
            next_cursor="cursor-1",
            text="x" * 4096,
        )
        error_policy = ResponseBudgetPolicy(ResponseBudget(1024, 64))
        with request_context(RequestContext(response_budget_policy=error_policy)):
            fitted_error = fit_capture_response("capture_text", error_response)

        self.assertEqual(fitted_error.error.code, "capture_failed")
        self.assertEqual(fitted_error.error.details["capture_id"], "cap-error")
        self.assertEqual(fitted_error.error.details["next_cursor"], "cursor-1")
        self.assertEqual(json.loads(fitted_error.text), fitted_error.data)
        PAYLOAD_CONTRACTS["capture_text"].validate_python(
            fitted_error.data, strict=True
        )
        self.assertLessEqual(neutral_result_bytes(fitted_error), 960)

    def test_capture_response_fitter_uses_typed_fallback_for_unknown_shapes(self):
        response = ToolResponseEnvelope(
            status="ok",
            data={
                "capture_id": "cap-unknown",
                "source_capture_ids": [f"source-{index}" for index in range(100)],
            },
            text="x" * 4096,
        )
        policy = ResponseBudgetPolicy(ResponseBudget(512, 0))
        with request_context(RequestContext(response_budget_policy=policy)):
            fitted = fit_capture_response("unknown_capture_tool", response)

        self.assertEqual(fitted.status, "error")
        self.assertEqual(fitted.error.code, "response_too_large")
        self.assertEqual(json.loads(fitted.text), fitted.data)
        PAYLOAD_CONTRACTS["capture_text"].validate_python(fitted.data, strict=True)
        self.assertLessEqual(neutral_result_bytes(fitted), 512)

    def test_response_budget_policy_uses_transport_specific_measurement(self):
        envelope = ToolResponseEnvelope(
            status="ok",
            data={"payload": "x" * 5000},
            text="short result",
        )
        neutral_policy = ResponseBudgetPolicy(ResponseBudget(1024))
        mcp_policy = ResponseBudgetPolicy(
            ResponseBudget(1024),
            measure=call_tool_result_bytes,
        )

        self.assertLess(
            neutral_result_bytes(envelope), call_tool_result_bytes(envelope)
        )
        textless = envelope.model_copy(update={"text": None})
        self.assertGreater(neutral_result_bytes(textless), 0)
        self.assertLess(
            neutral_result_bytes(textless), call_tool_result_bytes(textless)
        )
        self.assertTrue(neutral_policy.fits(envelope))
        self.assertFalse(mcp_policy.fits(envelope))

    def test_direct_execution_output_does_not_page_for_mcp_wire_overhead(self):
        payload = {"status": "ok", "output": "x" * 8000}
        response_text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        envelope = ToolResponseEnvelope(
            status="ok",
            data=payload,
            text=response_text,
            payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["get_execution_output"],
        )
        budget = (
            neutral_result_bytes(envelope) + call_tool_result_bytes(envelope)
        ) // 2
        manager = Mock()
        manager.output_page_factory.return_value = lambda _page_bytes: payload
        policy = ResponseBudgetPolicy(ResponseBudget(budget))

        with (
            patch.object(
                execution_tools,
                "_active_execution_manager",
                return_value=manager,
            ),
            patch.object(
                execution_tools,
                "_execution_public_payload",
                lambda value: value,
            ),
            patch.object(
                execution_tools,
                "_execution_json",
                lambda function, max_response_bytes, **_kwargs: json.dumps(
                    function(),
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            ),
            request_context(
                RequestContext(
                    transport="direct",
                    response_budget_policy=policy,
                )
            ),
        ):
            result = execution_tools.get_execution_output("execution", "phase")

        self.assertEqual(manager.output_page_factory.call_count, 1)
        self.assertEqual(result, response_text)

    def test_fit_tool_result_compacts_only_once(self):
        envelope = ToolResponseEnvelope(
            status="ok",
            data={"content": "x" * 5000},
            text="legacy text " * 500,
        )
        compact_calls = 0
        original_compact_text = response_budgets.compact_tool_text

        def counting_compact_text(value):
            nonlocal compact_calls
            compact_calls += 1
            return original_compact_text(value)

        with patch.object(
            response_budgets,
            "compact_tool_text",
            side_effect=counting_compact_text,
        ):
            fitted = response_budgets.fit_tool_result(
                envelope,
                512,
                compact_text=True,
            )

        self.assertEqual(compact_calls, 1)
        self.assertTrue(fitted.truncated)
        self.assertLessEqual(neutral_result_bytes(fitted), 512)

    def test_legacy_server_mcp_lookups_resolve_from_transport_registry(self):
        self.assertEqual(
            server._MCP_TOOL_REGISTRATIONS,
            [
                (
                    item.function,
                    item.name,
                    item.category,
                    item.structured_result_factory,
                )
                for item in get_tool_registrations()
            ],
        )
        self.assertEqual(server._REGISTERED_MCP_TOOL_NAMES, get_tool_names())
        self.assertEqual(server._REGISTERED_MCP_TOOL_CATEGORIES, get_tool_categories())
        self.assertEqual(server.MCP_TOOL_CATEGORY_NAMES, tuple(TOOL_CATEGORIES))
        with self.assertRaisesRegex(AttributeError, "missing_legacy_name"):
            server.missing_legacy_name

    def test_registry_lookup_and_idempotent_registration(self):
        registration = get_tool_registrations()[0]
        self.assertIs(get_tool_registration(registration.name), registration)
        register_tool(
            registration.name,
            registration.category,
            result_policy=registration.result_policy,
            structured_result_factory=registration.structured_result_factory,
            payload_model=registration.payload_model,
            payload_schema_version=registration.payload_schema_version,
        )(registration.function)
        with self.assertRaisesRegex(ValueError, "duplicate tool registration"):
            register_tool(
                registration.name,
                registration.category,
                result_policy=registration.result_policy,
            )(lambda: None)

    def test_mcp_binding_requires_payload_contract_for_response_fitter(self):
        with self.assertRaisesRegex(
            ValueError, "response fitter requires a payload contract"
        ):
            mcp_transport._register_mcp_tool_for_app(
                None,
                lambda: None,
                "coverage_missing_fitter_contract",
                "diagnostics",
                lambda: None,
                None,
                MCPToolBinding(response_fitter=lambda _name, response: response),
                result_policy="structured_envelope",
            )

    def test_socket_binding_requires_one_entrypoint_and_adapter_pair(self):
        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            register_mcp_tool_binding("", MCPToolBinding())
        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            register_socket_tool_binding("", transport_bindings.SocketToolBinding())
        self.assertEqual(get_socket_tool_binding("capture_text").name, "capture_text")
        with patch.object(transport_bindings, "_SOCKET_BINDINGS", {}):
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                get_socket_tool_binding()
        with patch.object(
            transport_bindings,
            "_SOCKET_BINDINGS",
            {"one": get_socket_tool_binding(), "two": get_socket_tool_binding()},
        ):
            with self.assertRaisesRegex(RuntimeError, "exactly one"):
                get_socket_tool_binding()
        with self.assertRaisesRegex(ValueError, "must be registered together"):
            register_socket_tool_binding(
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
                    register_socket_tool_binding(
                        "invalid_socket_probe", invalid_binding
                    )

    def test_transport_bindings_reject_mismatched_and_conflicting_registrations(self):
        mcp_binding = MCPToolBinding(name="mcp_probe", admission_lane="diagnostics")
        with patch.dict(
            transport_bindings._MCP_BINDINGS,
            {"mcp_probe": mcp_binding},
            clear=True,
        ):
            register_mcp_tool_binding("mcp_probe", mcp_binding)
            with self.assertRaisesRegex(
                ValueError, "binding name must match its registry key"
            ):
                register_mcp_tool_binding(
                    "mcp_probe", replace(mcp_binding, name="wrong_probe")
                )
            with self.assertRaisesRegex(ValueError, "tool binding conflict"):
                register_mcp_tool_binding(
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
            register_socket_tool_binding("socket_probe", socket_binding)
            with self.assertRaisesRegex(
                ValueError, "binding name must match its registry key"
            ):
                register_socket_tool_binding(
                    "socket_probe", replace(socket_binding, name="wrong_probe")
                )
            with self.assertRaisesRegex(ValueError, "tool binding conflict"):
                register_socket_tool_binding(
                    "socket_probe", replace(socket_binding, admission_lane="other")
                )

    def test_every_registered_tool_declares_a_result_policy_and_payload_fixture(self):
        registrations = get_tool_registrations()
        self.assertTrue(registrations)
        for registration in registrations:
            with self.subTest(tool=registration.name):
                self.assertIn(
                    registration.result_policy,
                    {"structured_envelope", "legacy_text"},
                )
                self.assertEqual(
                    registration.payload_model is not None,
                    registration.payload_schema_version is not None,
                )
                if registration.payload_model is not None:
                    self.assertEqual(registration.result_policy, "structured_envelope")

        execution_tool_names = {
            "start_execution",
            "resume_execution",
            "cancel_execution",
            "get_execution",
            "get_execution_output",
            "list_executions",
            "get_execution_capacity",
            "retire_executions",
        }
        execution_tool_names.update(
            {
                "capture_text",
                "capture_file",
                "execute_and_capture",
                "consolidate_captures",
                "clear_captures",
            }
        )
        self.assertEqual(
            {
                registration.name
                for registration in registrations
                if get_mcp_tool_binding(registration.name).response_fitter is not None
            },
            execution_tool_names,
        )

        fixture_path = (
            Path(__file__).parents[1] / "fixtures" / "mcp-result-contract.json"
        )
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        actual = {
            name: {
                "payload_schema_version": PAYLOAD_SCHEMA_VERSIONS[name],
                "schema": adapter.json_schema(mode="validation"),
            }
            for name, adapter in sorted(PAYLOAD_CONTRACTS.items())
        }
        for tool_name in ("capture_text", "capture_file"):
            tool_schema = actual[tool_name]["schema"]
            self.assertIn(
                "response_truncated",
                tool_schema["$defs"]["CaptureIngestSummaryPayload"]["properties"],
            )
        self.assertEqual(fixture, actual)
        self.assertEqual(
            {
                registration.name
                for registration in registrations
                if registration.payload_model
            },
            set(fixture),
        )

        tools = {tool.name: tool for tool in asyncio.run(server.mcp.list_tools())}
        for registration in registrations:
            if registration.payload_model is None:
                continue
            with self.subTest(output_schema=registration.name):
                output_schema = tools[registration.name].output_schema
                expected_schema = structured_tool_output_schema(
                    registration.payload_model.json_schema(mode="validation"),
                    registration.payload_schema_version,
                )
                self.assertEqual(output_schema, expected_schema)
                self.assertEqual(
                    tools[registration.name].model_dump(
                        mode="json", by_alias=True, exclude_none=True
                    )["outputSchema"],
                    output_schema,
                )
                Draft202012Validator.check_schema(output_schema)
                self.assertIsNone(
                    server.mcp._tool_manager._tools[
                        registration.name
                    ].fn_metadata.output_model
                )

    def test_core_socket_wrapper_delegates_to_lazy_transport(self):
        marker = object()
        socket_module = SimpleNamespace(run_socket_server=lambda: marker)
        with patch.object(
            server, "import_module", return_value=socket_module
        ) as importer:
            self.assertIs(server.run_socket_server(), marker)
        importer.assert_called_once_with(".socket_transport", server.__package__)

    def test_core_import_does_not_load_mcp_sdk_or_transport(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from ephemeral_buffer_mcp.server import *; "
                    "assert create_mcp_server; assert create_service_context; "
                    "assert not any(name == 'mcp' or name.startswith('mcp.') "
                    "for name in sys.modules); "
                    "assert 'ephemeral_buffer_mcp.mcp_transport' not in sys.modules; "
                    "assert 'ephemeral_buffer_mcp.socket_transport' not in sys.modules"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "EPHEMERAL_DISABLE_SOCKET_SERVER": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_legacy_tool_lookup_preserves_registration_order_without_loading_sdk(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import ephemeral_buffer_mcp.server as server; "
                    "assert server.capture_text; "
                    "from ephemeral_buffer_mcp.tools.registry import get_tool_names; "
                    "assert get_tool_names()[0] == 'preflight_command'; "
                    "assert not any(name == 'mcp' or name.startswith('mcp.') "
                    "for name in sys.modules); "
                    "assert 'ephemeral_buffer_mcp.mcp_transport' not in sys.modules; "
                    "assert 'ephemeral_buffer_mcp.socket_transport' not in sys.modules"
                ),
            ],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, "EPHEMERAL_DISABLE_SOCKET_SERVER": "1"},
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mcp_tool_inputs_match_pre_payload_contract_fixture(self):
        fixture = Path(__file__).parents[1] / "fixtures" / "mcp-tool-contract.json"
        expected = json.loads(fixture.read_text(encoding="utf-8"))
        context = create_service_context(
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        try:
            app = create_mcp_server(context)
            tools = asyncio.run(app.list_tools())
            actual = [
                {
                    key: tool.model_dump(mode="json", by_alias=True, exclude_none=True)[
                        key
                    ]
                    for key in ("name", "description", "inputSchema")
                }
                for tool in sorted(tools, key=lambda item: item.name)
            ]
        finally:
            context.close()
        expected_inputs = [
            {key: tool[key] for key in ("name", "description", "inputSchema")}
            for tool in expected
        ]
        self.assertEqual(actual, expected_inputs)

    def test_mcp_input_schemas_omit_generated_titles(self):
        context = create_service_context(
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        try:
            app = create_mcp_server(context)
            tools = asyncio.run(app.list_tools())
        finally:
            context.close()

        def title_paths(value, path=()):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key == "title":
                        yield path + (key,)
                    yield from title_paths(item, path + (key,))
            elif isinstance(value, list):
                for index, item in enumerate(value):
                    yield from title_paths(item, path + (index,))

        for tool in tools:
            with self.subTest(tool=tool.name):
                schema = tool.model_dump(mode="json", by_alias=True, exclude_none=True)[
                    "inputSchema"
                ]
                self.assertEqual(list(title_paths(schema)), [])

    def test_mcp_success_and_error_response_envelopes_keep_their_shape(self):
        context = create_service_context(
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        try:
            app = create_mcp_server(context)
            success_result = asyncio.run(
                app.call_tool("capture_text", {"content": "contract response"})
            )
            success = success_result.structured_content
            capture_id = success["data"]["capture_id"]
            summary_success = asyncio.run(
                app.call_tool("get_capture_summary", {"capture_id": capture_id})
            ).structured_content
            failure_result = asyncio.run(
                app.call_tool(
                    "get_capture_summary",
                    {"capture_id": "missing-contract-capture"},
                )
            )
            failure = failure_result.structured_content
            tools = {tool.name: tool for tool in asyncio.run(app.list_tools())}
        finally:
            context.close()

        self.assertEqual(
            set(success),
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
        self.assertEqual(success["status"], "ok")
        self.assertEqual(success["data"]["status"], "captured")
        self.assertIn("capture_id", success["data"])
        self.assertEqual(
            set(failure),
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
        self.assertEqual(failure["status"], "error")
        self.assertEqual(failure["error"]["code"], "capture_not_found")
        summary_output_schema = tools["get_capture_summary"].output_schema
        self.assertIsNotNone(summary_output_schema)
        Draft202012Validator(summary_output_schema).validate(summary_success)
        Draft202012Validator(summary_output_schema).validate(failure)
        capture_output_schema = tools["capture_text"].output_schema
        self.assertIsNotNone(capture_output_schema)
        Draft202012Validator(capture_output_schema).validate(success)

    def test_mcp_response_byte_metrics_measure_the_final_adapter_text_once(self):
        settings = load_settings({**os.environ, "EPHEMERAL_METRICS": "1"})
        context = create_service_context(
            settings,
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        try:
            app = create_mcp_server(context)
            capture = asyncio.run(
                app.call_tool("capture_text", {"content": "needle in response metrics"})
            )
            capture_id = capture.structured_content["data"]["capture_id"]
            search = asyncio.run(
                app.call_tool(
                    "search_capture",
                    {"query": "needle", "mode": "bm25", "capture_id": capture_id},
                )
            )
            retrieval = asyncio.run(
                app.call_tool(
                    "get_capture_slice",
                    {"start_line": 1, "end_line": 1, "capture_id": capture_id},
                )
            )

            capture_text = capture.content[0].text
            search_text = search.content[0].text
            retrieval_text = retrieval.content[0].text
            byte_counts = context.metrics.snapshot()["bytes"]
        finally:
            context.close()

        self.assertEqual(
            byte_counts["tool_response_bytes"],
            sum(
                len(text.encode("utf-8"))
                for text in (capture_text, search_text, retrieval_text)
            ),
        )
        self.assertEqual(
            byte_counts["search_response_bytes"], len(search_text.encode("utf-8"))
        )
        self.assertEqual(
            byte_counts["retrieval_response_bytes"],
            len(retrieval_text.encode("utf-8")),
        )

    def test_capture_slice_candidate_budget_includes_payload_version(self):
        settings = load_settings({**os.environ, "EPHEMERAL_TEST_EMBEDDINGS": "1"})
        context = create_service_context(
            settings,
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        content = "\n".join(f"line-{index:04d}-" + "x" * 36 for index in range(1500))
        try:
            app = create_mcp_server(context)
            captured = asyncio.run(app.call_tool("capture_text", {"content": content}))
            capture_id = captured.structured_content["data"]["capture_id"]
            measured_versions = []

            class MeasuringPolicy(ResponseBudgetPolicy):
                def fits(self, envelope, *, compact_text=False):
                    measured_versions.append(envelope.payload_schema_version)
                    return super().fits(envelope, compact_text=compact_text)

            with patch.object(
                retrieval_tools,
                "ResponseBudgetPolicy",
                MeasuringPolicy,
            ):
                result = asyncio.run(
                    app.call_tool(
                        "get_capture_slice",
                        {
                            "start_line": 1,
                            "end_line": 1500,
                            "capture_id": capture_id,
                        },
                    )
                )
        finally:
            context.close()

        self.assertTrue(measured_versions)
        self.assertEqual(set(measured_versions), {1})
        self.assertFalse(result.is_error)
        structured = result.structured_content
        self.assertEqual(structured["status"], "ok")
        self.assertEqual(structured["payload_schema_version"], 1)
        self.assertTrue(structured["data"]["content"])
        envelope = ToolResponseEnvelope(
            status=structured["status"],
            data=structured["data"],
            text=result.content[0].text,
            truncated=structured["truncated"],
            next_cursor=structured["next_cursor"],
            payload_schema_version=structured["payload_schema_version"],
        )
        self.assertLessEqual(
            call_tool_result_bytes(envelope),
            server.MCP_TOOL_RESPONSE_MAX_BYTES
            - server.MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
        )

    def test_search_on_empty_capture_returns_typed_success(self):
        settings = load_settings({**os.environ, "EPHEMERAL_TEST_EMBEDDINGS": "1"})
        context = create_service_context(
            settings,
            metrics_file=None,
            engine_options={"semantic_prefetch": False, "embedding_warmup": False},
        )
        try:
            app = create_mcp_server(context)
            captured = asyncio.run(app.call_tool("capture_text", {"content": ""}))
            capture_id = captured.structured_content["data"]["capture_id"]
            result = asyncio.run(
                app.call_tool(
                    "search_capture",
                    {"query": "missing", "mode": "bm25", "capture_id": capture_id},
                )
            )
            tools = {tool.name: tool for tool in asyncio.run(app.list_tools())}
        finally:
            context.close()

        self.assertFalse(result.is_error)
        payload = result.structured_content["data"]
        self.assertEqual(result.structured_content["status"], "ok")
        self.assertEqual(payload["mode"], "bm25")
        self.assertEqual(payload["total_lines"], 0)
        self.assertEqual(payload["matches"], [])
        Draft202012Validator(tools["search_capture"].output_schema).validate(
            result.structured_content
        )


if __name__ == "__main__":
    unittest.main()
