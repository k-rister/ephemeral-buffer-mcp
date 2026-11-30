"""Compatibility-boundary tests for MCPServer integration."""

import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from mcp.server import MCPServer
from mcp.types import CallToolResult, TextContent
from pydantic import TypeAdapter

import ephemeral_buffer_mcp.mcpserver_adapter as adapter
from ephemeral_buffer_mcp.tools.request_context import (
    capture_mcp_supplied_arguments,
    current_mcp_request_shape,
    current_mcp_supplied_arguments,
    reset_mcp_supplied_arguments,
)


class TestMCPServerAdapter(TestCase):
    def setUp(self):
        self._limitations = patch.dict(adapter._VALIDATION_LIMITATIONS, {}, clear=True)
        self._observation_failures = patch.dict(
            adapter._VALIDATION_OBSERVATION_FAILURES, {}, clear=True
        )
        self._limitations.start()
        self._observation_failures.start()
        self._instruction_limitation = adapter._INSTRUCTION_REFRESH_LIMITATION
        adapter._INSTRUCTION_REFRESH_LIMITATION = None

    def tearDown(self):
        self._limitations.stop()
        self._observation_failures.stop()
        adapter._INSTRUCTION_REFRESH_LIMITATION = self._instruction_limitation

    def test_supplied_argument_context_nests_and_resets(self):
        capture_mcp_supplied_arguments(
            {
                "query": "private value",
                "_private": "private value",
                3: "private value",
            }
        )
        self.assertEqual(current_mcp_supplied_arguments(), frozenset({"query"}))
        self.assertEqual(current_mcp_request_shape(), {"query": "string"})

        capture_mcp_supplied_arguments({"limit": 4, "cursor": None})
        self.assertEqual(
            current_mcp_supplied_arguments(), frozenset({"limit", "cursor"})
        )
        self.assertEqual(
            current_mcp_request_shape(), {"limit": "integer", "cursor": "null"}
        )
        capture_mcp_supplied_arguments(
            {
                "number": 1.5,
                "bytes": b"private value",
                "array": ["private value"],
                "object": {"private": "value"},
                "other": object(),
            }
        )
        self.assertEqual(
            current_mcp_request_shape(),
            {
                "number": "number",
                "bytes": "bytes",
                "array": "array",
                "object": "object",
                "other": "other",
            },
        )
        reset_mcp_supplied_arguments()
        reset_mcp_supplied_arguments()
        self.assertEqual(current_mcp_supplied_arguments(), frozenset({"query"}))
        reset_mcp_supplied_arguments()
        self.assertIsNone(current_mcp_supplied_arguments())
        self.assertIsNone(current_mcp_request_shape())

        reset_mcp_supplied_arguments()
        capture_mcp_supplied_arguments(None)
        self.assertIsNone(current_mcp_supplied_arguments())

    def test_sdk_validation_runs_once_and_reports_invalid_input(self):
        app = MCPServer("validation-observer")
        calls = []
        observations = []

        def sync_probe(value: int) -> str:
            calls.append(value)
            return str(value)

        observed_shapes = []

        adapter.register_tool(
            app,
            sync_probe,
            name="sync_probe",
            validation_scope=nullcontext,
            validation_observer=lambda: (
                observations.append("validation"),
                observed_shapes.append(current_mcp_request_shape()),
            ),
        )

        asyncio.run(app.call_tool("sync_probe", {"value": 3}))
        self.assertEqual(calls, [3])
        self.assertEqual(observations, [])

        with self.assertRaises(Exception):
            asyncio.run(app.call_tool("sync_probe", {}))
        self.assertEqual(calls, [3])
        self.assertEqual(observations, ["validation"])
        self.assertEqual(observed_shapes, [{}])

    def test_hand_built_output_schema_is_published_without_sdk_output_validation(self):
        app = MCPServer("manual-output-schema")
        output_schema = {
            "type": "object",
            "properties": {"data": {"type": "object"}},
            "required": ["data"],
        }

        def schema_probe() -> CallToolResult:
            return CallToolResult(
                content=[TextContent(type="text", text="probe")],
                structured_content={"data": {"value": "preserved"}},
            )

        adapter.register_tool(
            app,
            schema_probe,
            name="schema_probe",
            output_schema=output_schema,
            validation_scope=nullcontext,
            validation_observer=lambda: None,
        )

        tool = {tool.name: tool for tool in asyncio.run(app.list_tools())}[
            "schema_probe"
        ]
        metadata = app._tool_manager._tools["schema_probe"].fn_metadata
        self.assertEqual(tool.output_schema, output_schema)
        self.assertIsNone(metadata.output_model)

        result = asyncio.run(app.call_tool("schema_probe", {}))
        self.assertEqual(result.structured_content, {"data": {"value": "preserved"}})

    def test_output_schema_installation_failure_is_reported(self):
        class IncompatibleApp:
            def __init__(self):
                self._tool_manager = SimpleNamespace(_tools={})

            def add_tool(self, _fn, name=None, structured_output=None):
                return None

        with self.assertRaisesRegex(
            RuntimeError, "output schema could not be installed"
        ):
            adapter.register_tool(
                IncompatibleApp(),
                lambda: None,
                name="schema_install_failure",
                output_schema={"type": "object"},
            )

    def test_async_tool_and_tool_validation_error_are_not_misclassified(self):
        app = MCPServer("async-validation-observer")
        calls = []
        observations = []

        async def async_probe(value: int) -> str:
            calls.append(value)
            raise TypeAdapter(int).validate_python("tool-body-error")

        adapter.register_tool(
            app,
            async_probe,
            name="async_probe",
            validation_scope=nullcontext,
            validation_observer=lambda: observations.append("validation"),
        )

        with self.assertRaises(Exception):
            asyncio.run(app.call_tool("async_probe", {"value": 5}))
        self.assertEqual(calls, [5])
        self.assertEqual(observations, [])

    def test_scope_failure_keeps_sdk_validation_and_dispatch(self):
        app = MCPServer("scope-fallback")
        calls = []

        def probe(value: int) -> str:
            calls.append(value)
            return str(value)

        def unavailable_scope():
            raise RuntimeError("private scope detail")

        adapter.register_tool(
            app,
            probe,
            name="scope_probe",
            validation_scope=unavailable_scope,
            validation_observer=lambda: None,
        )
        asyncio.run(app.call_tool("scope_probe", {"value": 7}))

        self.assertEqual(calls, [7])
        status = adapter.compatibility_diagnostics()
        self.assertEqual(status["tools_without_validation_metrics"], ["scope_probe"])
        self.assertNotIn("private scope detail", repr(status))

    def test_observer_failure_does_not_replace_sdk_validation_error(self):
        app = MCPServer("observer-fallback")

        async def probe(value: int) -> str:
            return str(value)

        def broken_observer():
            raise RuntimeError("observer detail")

        adapter.register_tool(
            app,
            probe,
            name="observer_probe",
            validation_scope=nullcontext,
            validation_observer=broken_observer,
        )
        with self.assertRaises(Exception):
            asyncio.run(app.call_tool("observer_probe", {}))

        status = adapter.compatibility_diagnostics()
        self.assertEqual(
            status["validation_observation_failures"],
            {"observer_probe": "RuntimeError"},
        )

    def test_registration_fallback_preserves_public_tool_registration(self):
        class PublicOnlyApp:
            def __init__(self):
                self.tools = {}

            def add_tool(self, fn, name=None):
                self.tools[name] = fn

        app = PublicOnlyApp()
        adapter.register_tool(
            app,
            lambda value: value,
            name="fallback_probe",
            validation_scope=nullcontext,
            validation_observer=lambda: None,
        )

        self.assertEqual(app.tools["fallback_probe"](4), 4)
        self.assertEqual(
            adapter.compatibility_diagnostics()["tools_without_validation_metrics"],
            ["fallback_probe"],
        )

    def test_registration_without_validation_instrumentation_uses_public_api(self):
        app = MCPServer("no-observer")

        def probe(value: int) -> str:
            return str(value)

        adapter.register_tool(app, probe, name="public_probe")
        asyncio.run(app.call_tool("public_probe", {"value": 9}))
        self.assertEqual(
            adapter.compatibility_diagnostics()["tools_without_validation_metrics"],
            [],
        )

    def test_unsupported_validation_signature_is_detected(self):
        with patch.object(
            adapter.inspect,
            "signature",
            return_value=SimpleNamespace(parameters={}),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "unsupported argument-validation"
            ):
                adapter._check_supported_validation_hook()

    def test_instruction_refresh_uses_public_setter_when_available(self):
        class PublicInstructions:
            instructions = "initial"

        app = PublicInstructions()
        self.assertTrue(adapter.refresh_instructions(app, "updated"))
        self.assertEqual(app.instructions, "updated")

    def test_instruction_refresh_uses_contained_sdk_compatibility_path(self):
        app = MCPServer("instructions", instructions="initial")
        self.assertTrue(adapter.refresh_instructions(app, "updated"))
        self.assertEqual(app.instructions, "updated")

    def test_instruction_refresh_failure_is_reported_without_raising(self):
        class NoInstructionSetter:
            @property
            def instructions(self):
                return "initial"

        self.assertFalse(adapter.refresh_instructions(NoInstructionSetter(), "updated"))
        status = adapter.compatibility_diagnostics()
        self.assertEqual(status["instruction_refresh"], "unavailable")
        self.assertEqual(status["instruction_refresh_error_type"], "AttributeError")

    def test_compatibility_diagnostics_handles_missing_package_metadata(self):
        with patch.object(adapter, "version", side_effect=adapter.PackageNotFoundError):
            status = adapter.compatibility_diagnostics()
        self.assertEqual(status["sdk_version"], "unknown")


if __name__ == "__main__":
    import unittest

    unittest.main()
