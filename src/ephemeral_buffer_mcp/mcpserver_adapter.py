"""Narrow compatibility boundary for MCPServer SDK integrations.

Normal tool registration and dispatch use MCPServer's public API. Publishing a
supplied result schema, observing validation failures, refreshing
instructions, and running the bounded stdio transport require contained SDK
internals. Failure to publish a required result schema aborts that tool's
registration; the optional observation and instruction capabilities can
degrade without disabling registered tools.
"""

from __future__ import annotations

import inspect
import json
import logging
import sys
import threading
from contextlib import ExitStack
from importlib.metadata import PackageNotFoundError, version
from typing import Any, Callable

import anyio
from mcp.server import MCPServer
from mcp.server.context import ServerRequestContext
from mcp.server.mcpserver.utilities.func_metadata import FuncMetadata
from mcp.server.stdio import (
    _UnownedTextWrapper,
    _claim_fd,
    _open_stdin_diversion,
    _open_stdout_diversion,
)
from mcp.shared._context_streams import create_context_streams
from mcp.shared.exceptions import INVALID_REQUEST
from mcp.shared.message import SessionMessage
from mcp.types import ErrorData, JSONRPCError, JSONRPCRequest
from mcp.types import jsonrpc_message_adapter
from pydantic import PrivateAttr, ValidationError

from .config import startup_settings
from .response_budgets import TOOL_REQUEST_ID_MAX_BYTES
from .tools.request_context import (
    capture_mcp_supplied_arguments,
    reset_mcp_supplied_arguments,
)

_LOGGER = logging.getLogger("mcpserver_adapter")
_STATE_LOCK = threading.Lock()
_VALIDATION_LIMITATIONS: dict[str, str] = {}
_INSTRUCTION_REFRESH_LIMITATION: str | None = None
_VALIDATION_OBSERVATION_FAILURES: dict[str, str] = {}


def _mcp_metrics_scope_key(request_context: ServerRequestContext) -> Any:
    """Return the stable connection identity used for request-scoped metrics."""
    session = getattr(request_context, "session", None)
    # MCPServer 2.3.0 creates one ServerSession proxy per request; its
    # connection is the lifetime-stable identity on stateful transports.
    return getattr(session, "_connection", session)


class _ObservedFuncMetadata(FuncMetadata):
    """Delegate parsing to MCPServer and observe only argument validation failures."""

    _validation_scope: Callable[[], Any] = PrivateAttr()
    _validation_observer: Callable[[], None] = PrivateAttr()
    _tool_name: str = PrivateAttr()

    @classmethod
    def from_metadata(
        cls,
        metadata: FuncMetadata,
        *,
        tool_name: str,
        validation_scope: Callable[[], Any],
        validation_observer: Callable[[], None],
    ) -> "_ObservedFuncMetadata":
        observed = cls.model_validate(metadata.model_dump())
        observed._tool_name = tool_name
        observed._validation_scope = validation_scope
        observed._validation_observer = validation_observer
        return observed

    def validate_arguments(self, arguments_to_validate):
        """Run the SDK validator once and observe its failures when possible."""
        capture_mcp_supplied_arguments(arguments_to_validate)
        scope = ExitStack()
        try:
            scope.enter_context(self._validation_scope())
        except Exception as exc:
            scope.close()
            _record_validation_limitation(self._tool_name, type(exc).__name__)
            # Scope setup belongs to metrics only. Keep MCPServer's normal
            # validation and dispatch path if it cannot be established.
            return super().validate_arguments(arguments_to_validate)

        try:
            try:
                return super().validate_arguments(arguments_to_validate)
            except ValidationError:
                try:
                    self._validation_observer()
                except Exception as exc:
                    _record_validation_observation_failure(
                        self._tool_name, type(exc).__name__
                    )
                reset_mcp_supplied_arguments()
                raise
        finally:
            scope.close()


def _request_id_limit_error(request_id: Any) -> JSONRPCError | None:
    """Return a bounded JSON-RPC error for an invalid request ID."""
    try:
        encoded = json.dumps(
            request_id,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except UnicodeEncodeError:
        return JSONRPCError(
            jsonrpc="2.0",
            id=None,
            error=ErrorData(
                code=INVALID_REQUEST,
                message="request id must be valid UTF-8",
            ),
        )
    if len(encoded) > TOOL_REQUEST_ID_MAX_BYTES:
        return JSONRPCError(
            jsonrpc="2.0",
            id=None,
            error=ErrorData(
                code=INVALID_REQUEST,
                message=f"request id exceeds {TOOL_REQUEST_ID_MAX_BYTES} bytes",
            ),
        )
    return None


def _invalid_utf8_request_error() -> JSONRPCError:
    return JSONRPCError(
        jsonrpc="2.0",
        id=None,
        error=ErrorData(
            code=INVALID_REQUEST,
            message="request line must be valid UTF-8",
        ),
    )


def _oversized_mcp_request_error(max_bytes: int) -> JSONRPCError:
    return JSONRPCError(
        jsonrpc="2.0",
        id=None,
        error=ErrorData(
            code=INVALID_REQUEST,
            message=f"request line exceeds {max_bytes} bytes",
        ),
    )


async def _iter_bounded_stdin_lines(stdin, max_line_bytes: int):
    """Yield newline-delimited stdio lines without buffering past the bound."""
    if max_line_bytes < 1:
        raise ValueError("MCP request line limit must be positive")
    buffer = bytearray()
    scan_offset = 0
    while True:
        chunk = await stdin.read1(64 * 1024)
        if not chunk:
            if buffer:
                yield bytes(buffer)
            return
        buffer.extend(chunk)
        while True:
            newline = buffer.find(b"\n", scan_offset)
            if newline < 0:
                scan_offset = len(buffer)
                if len(buffer) >= max_line_bytes:
                    raise _OversizedMcpRequest(
                        _oversized_mcp_request_error(max_line_bytes)
                    )
                break
            line = bytes(buffer[: newline + 1])
            del buffer[: newline + 1]
            scan_offset = 0
            if len(line) > max_line_bytes:
                raise _OversizedMcpRequest(_oversized_mcp_request_error(max_line_bytes))
            yield line


class _InvalidRequestLine(Exception):
    """Signal that a raw stdio line could not be decoded as UTF-8."""


class _OversizedMcpRequest(Exception):
    """Signal that an MCP stdio line exceeded the configured bound."""

    def __init__(self, error: JSONRPCError) -> None:
        super().__init__("oversized MCP request")
        self.error = error


class _InvalidRequestId(Exception):
    """Signal that a JSON-RPC request ID needs a bounded rejection."""

    def __init__(self, error: JSONRPCError) -> None:
        super().__init__("invalid request id")
        self.error = error


class _BoundedReadStream:
    """Filter invalid request IDs before the SDK dispatches a request."""

    def __init__(self, read_stream, write_stream) -> None:
        self._read_stream = read_stream
        self._write_stream = write_stream

    @property
    def last_context(self):
        return self._read_stream.last_context

    async def receive(self):
        while True:
            item = await self._read_stream.receive()
            if isinstance(item, _InvalidRequestLine):
                error = _invalid_utf8_request_error()
                await self._write_stream.send(SessionMessage(message=error))
                continue
            if isinstance(item, _OversizedMcpRequest):
                await self._write_stream.send(SessionMessage(message=item.error))
                continue
            if isinstance(item, _InvalidRequestId):
                await self._write_stream.send(SessionMessage(message=item.error))
                continue
            if isinstance(item, BaseException):
                return item
            message = getattr(item, "message", None)
            if isinstance(message, JSONRPCRequest):
                error = _request_id_limit_error(message.id)
                if error is not None:
                    await self._write_stream.send(SessionMessage(message=error))
                    continue
            return item

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration

    async def aclose(self) -> None:
        await self._read_stream.aclose()


class _BoundedMCPServer(MCPServer):
    """MCP server whose stdio transport rejects invalid request IDs directly."""

    async def run_stdio_async(self) -> None:
        def no_restore() -> None:
            return None

        restore_stdin = no_restore
        restore_stdout = no_restore
        try:
            stdin_buffer, restore_stdin = _claim_fd(
                0,
                sys.stdin,
                "rb",
                _open_stdin_diversion,
            )
            restore_stdin = restore_stdin or no_restore
            stdin = anyio.wrap_file(stdin_buffer)
            stdout_buffer, restore_stdout = _claim_fd(
                1,
                sys.stdout,
                "wb",
                _open_stdout_diversion,
            )
            restore_stdout = restore_stdout or no_restore
            stdout = anyio.wrap_file(
                _UnownedTextWrapper(stdout_buffer, encoding="utf-8")
            )
            read_stream_writer, read_stream = create_context_streams[
                SessionMessage | Exception
            ](0)
            write_stream, write_stream_reader = create_context_streams[SessionMessage](
                0
            )

            async def stdin_reader() -> None:
                try:
                    async with read_stream_writer:
                        max_mcp_request_bytes = (
                            startup_settings().max_mcp_request_bytes.value
                        )
                        try:
                            async for line in _iter_bounded_stdin_lines(
                                stdin, max_mcp_request_bytes
                            ):
                                try:
                                    line.decode("utf-8")
                                except UnicodeDecodeError:
                                    await read_stream_writer.send(_InvalidRequestLine())
                                    continue
                                try:
                                    message = jsonrpc_message_adapter.validate_json(
                                        line,
                                        by_name=False,
                                    )
                                except Exception as exc:
                                    try:
                                        payload = json.loads(line)
                                    except Exception:
                                        payload = None
                                    if isinstance(payload, dict):
                                        error = _request_id_limit_error(
                                            payload.get("id")
                                        )
                                        if error is not None:
                                            await read_stream_writer.send(
                                                _InvalidRequestId(error)
                                            )
                                            continue
                                    await read_stream_writer.send(exc)
                                    continue
                                await read_stream_writer.send(
                                    SessionMessage(message=message)
                                )
                        except _OversizedMcpRequest as error:
                            await read_stream_writer.send(error)
                except anyio.ClosedResourceError:  # pragma: no cover
                    await anyio.lowlevel.checkpoint()

            async def stdout_writer() -> None:
                try:
                    async with write_stream_reader:
                        async for session_message in write_stream_reader:
                            serialized = session_message.message.model_dump_json(
                                by_alias=True,
                                exclude_unset=True,
                            )
                            await stdout.write(serialized + "\n")
                            await stdout.flush()
                except anyio.ClosedResourceError:  # pragma: no cover
                    await anyio.lowlevel.checkpoint()

            async with anyio.create_task_group() as task_group:
                task_group.start_soon(stdin_reader)
                task_group.start_soon(stdout_writer)
                bounded_read_stream = _BoundedReadStream(read_stream, write_stream)
                await self._lowlevel_server.run(
                    bounded_read_stream,
                    write_stream,
                    self._lowlevel_server.create_initialization_options(),
                )
        finally:
            restore_stdout()
            restore_stdin()


def _strip_generated_titles(value: Any) -> Any:
    """Return schema data without generated string title annotations."""
    if isinstance(value, dict):
        return {
            key: _strip_generated_titles(item)
            for key, item in value.items()
            if not (key == "title" and isinstance(item, str))
        }
    if isinstance(value, list):
        return [_strip_generated_titles(item) for item in value]
    return value


def register_tool(
    app,
    fn,
    *,
    name: str,
    output_schema: dict[str, Any] | None = None,
    validation_scope: Callable[[], Any] | None = None,
    validation_observer: Callable[[], None] | None = None,
) -> None:
    """Register a tool, publish its optional schema, and add validation metrics."""
    if output_schema is None:
        app.add_tool(fn, name=name)
    else:
        # Keep SDK output-model validation disabled: runtime payload validation
        # happens at the transport boundary, while this schema is published to
        # clients for discovery and their own validation/code generation.
        app.add_tool(fn, name=name, structured_output=False)
        try:
            tool = app._tool_manager._tools[name]
            tool.fn_metadata.output_model = None
            tool.fn_metadata.output_schema = output_schema
            tool.__dict__.pop("output_schema", None)
        except Exception as exc:
            raise RuntimeError(
                "MCP output schema could not be installed through the SDK adapter"
            ) from exc
    try:
        registered_tool = app._tool_manager._tools[name]
        registered_tool.parameters = _strip_generated_titles(registered_tool.parameters)
    except Exception as exc:
        _LOGGER.warning(
            "mcp_input_schema_normalization_failed tool=%s error_type=%s",
            name,
            type(exc).__name__,
        )
    if validation_scope is None or validation_observer is None:
        return

    try:
        _check_supported_validation_hook()
        # MCPServer exposes no registration hook for validation observations.
        # Keep this narrowly scoped SDK access here; registration has already
        # succeeded, so any incompatibility leaves ordinary dispatch intact.
        tool = app._tool_manager._tools[name]
        tool.fn_metadata = _ObservedFuncMetadata.from_metadata(
            tool.fn_metadata,
            tool_name=name,
            validation_scope=validation_scope,
            validation_observer=validation_observer,
        )
    except Exception as exc:
        _record_validation_limitation(name, type(exc).__name__)


def _check_supported_validation_hook() -> None:
    parameters = tuple(inspect.signature(FuncMetadata.validate_arguments).parameters)
    expected = ("self", "arguments_to_validate")
    if parameters != expected:
        raise RuntimeError("unsupported argument-validation signature")


def refresh_instructions(app, instructions: str) -> bool:
    """Update client instructions through a supported setter or contained shim."""
    global _INSTRUCTION_REFRESH_LIMITATION

    try:
        app.instructions = instructions
        with _STATE_LOCK:
            _INSTRUCTION_REFRESH_LIMITATION = None
        return True
    except Exception:
        pass

    try:
        # MCPServer 2.3.0 exposes a read-only instructions property. Isolate
        # the backing-server update here until the SDK offers a setter.
        app._lowlevel_server.instructions = instructions
        with _STATE_LOCK:
            _INSTRUCTION_REFRESH_LIMITATION = None
        return True
    except Exception as exc:
        reason = type(exc).__name__
        with _STATE_LOCK:
            _INSTRUCTION_REFRESH_LIMITATION = reason
        _LOGGER.warning(
            "mcpserver_instruction_refresh_unavailable error_type=%s", reason
        )
        return False


def compatibility_diagnostics() -> dict[str, Any]:
    """Return content-free SDK capability status for runtime diagnostics."""
    try:
        sdk_version = version("mcp")
    except PackageNotFoundError:
        sdk_version = "unknown"

    with _STATE_LOCK:
        limitations = dict(sorted(_VALIDATION_LIMITATIONS.items()))
        observation_failures = dict(sorted(_VALIDATION_OBSERVATION_FAILURES.items()))
        instruction_limitation = _INSTRUCTION_REFRESH_LIMITATION

    return {
        "sdk_version": sdk_version,
        "validation_metrics": (
            "partial" if limitations or observation_failures else "available"
        ),
        "tools_without_validation_metrics": list(limitations),
        "validation_observation_failures": observation_failures,
        "instruction_refresh": "unavailable" if instruction_limitation else "available",
        "instruction_refresh_error_type": instruction_limitation,
    }


def _record_validation_limitation(tool_name: str, error_type: str) -> None:
    with _STATE_LOCK:
        _VALIDATION_LIMITATIONS[tool_name] = error_type
    _LOGGER.warning(
        "mcpserver_validation_metrics_unavailable tool=%s error_type=%s",
        tool_name,
        error_type,
    )


def _record_validation_observation_failure(tool_name: str, error_type: str) -> None:
    with _STATE_LOCK:
        _VALIDATION_OBSERVATION_FAILURES[tool_name] = error_type
    _LOGGER.warning(
        "mcpserver_validation_observation_failed tool=%s error_type=%s",
        tool_name,
        error_type,
    )
