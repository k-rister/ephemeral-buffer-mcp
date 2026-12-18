"""MCP transport assembly, middleware, and protocol result conversion."""

from __future__ import annotations

import importlib
import inspect
import json
import logging
import sys
import threading
import time
import uuid
import weakref
from collections import OrderedDict
from contextlib import contextmanager
from functools import wraps
from typing import Any

import anyio
from mcp.server import CacheHint, MCPServer
from mcp.server.context import ServerRequestContext
from mcp.server.stdio import (
    _UnownedTextWrapper,
    _claim_fd,
    _open_stdin_diversion,
    _open_stdout_diversion,
)
from mcp.shared._context_streams import create_context_streams
from mcp.shared.exceptions import INVALID_REQUEST
from mcp.shared.message import SessionMessage
from mcp.types import CallToolResult, ErrorData, JSONRPCError, TextContent
from mcp.types import JSONRPCRequest, jsonrpc_message_adapter

from .admission import admission_gate
from .config import startup_settings
from .logging_utils import get_logger, log_event
from .mcp_response import (
    ToolErrorEnvelope,
    ToolResponseEnvelope,
    structured_tool_output_schema,
)
from .mcp_response import (
    call_tool_result_bytes as _call_tool_result_bytes,
)
from .mcp_response import (
    compact_tool_text as _compact_tool_text,
)
from .mcp_response import (
    structured_content as _structured_content,
)
from .mcpserver_adapter import (
    refresh_instructions as _refresh_mcpserver_instructions,
)
from .mcpserver_adapter import (
    register_tool as _register_mcpserver_tool,
)
from .response_formatting import truncate_utf8_with_marker
from .response_limits import (
    MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
    MCP_REQUEST_ID_MAX_BYTES,
    MCP_TOOL_RESPONSE_MAX_BYTES,
)
from .server import (
    DEFAULT_SERVICES,
    ServiceContext,
    _activate_service_context,
    _active_metrics,
    _run_admitted_thread,
    _run_admitted_tool_call,
    _write_metrics_snapshot,
    socket_isolation_configured,
    socket_isolation_required,
)
from .tools import load_tool_handlers
from .tools.registry import (
    get_tool_registration,
)
from .tools.request_context import (
    current_mcp_request_shape,
    reset_mcp_supplied_arguments,
)

load_tool_handlers()

_LOGGER = get_logger("server")

_MCP_SESSION_SCOPE_LOCK = threading.Lock()
_MCP_SESSION_SCOPES: weakref.WeakKeyDictionary[Any, tuple[str, dict[str, str]]] = (
    weakref.WeakKeyDictionary()
)
MAX_MCP_SESSION_SCOPE_FALLBACK = 128
MCP_TOOL_LIST_CACHE_TTL_MS = 300_000
MCP_TOOL_LIST_CACHE_HINTS = {
    "tools/list": CacheHint(ttl_ms=MCP_TOOL_LIST_CACHE_TTL_MS, scope="public"),
}
_MCP_SESSION_SCOPE_FALLBACK: OrderedDict[
    int, tuple[Any, tuple[str, dict[str, str]]]
] = OrderedDict()


@contextmanager
def _bind_mcp_metrics_scope(
    session: Any = None,
    service_context: "ServiceContext | None" = None,
) -> Any:
    """Bind metrics to a stable MCP connection object when the transport has one."""
    if session is None:
        yield
        return

    with _MCP_SESSION_SCOPE_LOCK:
        try:
            scope = _MCP_SESSION_SCOPES.get(session)
            if scope is None:
                scope_id = f"mcp_{uuid.uuid4().hex[:16]}"
                attribution = {"kind": "mcp_session", "mode": "private", "id": scope_id}
                scope = (scope_id, attribution)
                _MCP_SESSION_SCOPES[session] = scope
        except TypeError:
            # Keep compatibility with transports whose connection object is not
            # weak-referenceable or hashable. Retain the actual session object
            # so a reused id cannot inherit a prior client's scope; bound this
            # fallback because such objects cannot provide a cleanup callback.
            session_key = id(session)
            entry = _MCP_SESSION_SCOPE_FALLBACK.get(session_key)
            if entry is not None and entry[0] is session:
                _MCP_SESSION_SCOPE_FALLBACK.move_to_end(session_key)
                scope = entry[1]
            else:
                scope_id = f"mcp_{uuid.uuid4().hex[:16]}"
                attribution = {"kind": "mcp_session", "mode": "private", "id": scope_id}
                scope = (scope_id, attribution)
                _MCP_SESSION_SCOPE_FALLBACK[session_key] = (session, scope)
                _MCP_SESSION_SCOPE_FALLBACK.move_to_end(session_key)
                while len(_MCP_SESSION_SCOPE_FALLBACK) > MAX_MCP_SESSION_SCOPE_FALLBACK:
                    _MCP_SESSION_SCOPE_FALLBACK.popitem(last=False)

    metrics = (
        service_context.metrics
        if service_context is not None and service_context is not DEFAULT_SERVICES
        else _active_metrics()
    )
    with metrics.bind_scope(scope[0], attribution=scope[1]):
        yield


def _mcp_metrics_scope_key(request_context: ServerRequestContext) -> Any:
    """Return the stable connection identity used for request-scoped metrics."""
    session = getattr(request_context, "session", None)
    # MCPServer 2.3.0 creates one ServerSession proxy per request; its
    # connection is the lifetime-stable identity on stateful transports.
    return getattr(session, "_connection", session)


class _MCPRequestMetricsMiddleware:
    """Bind MCP tool calls to their isolated metrics scope."""

    def __init__(self, service_context: "ServiceContext") -> None:
        self._service_context = service_context

    async def __call__(self, request_context, call_next):
        if request_context.method != "tools/call":
            return await call_next(request_context)
        with _activate_service_context(self._service_context):
            with _bind_mcp_metrics_scope(
                _mcp_metrics_scope_key(request_context), self._service_context
            ):
                return await call_next(request_context)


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
    if len(encoded) > MCP_REQUEST_ID_MAX_BYTES:
        return JSONRPCError(
            jsonrpc="2.0",
            id=None,
            error=ErrorData(
                code=INVALID_REQUEST,
                message=f"request id exceeds {MCP_REQUEST_ID_MAX_BYTES} bytes",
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


def _call_tool_result(envelope: ToolResponseEnvelope) -> CallToolResult:
    """Create an MCP result with readable text and its structured envelope."""
    return CallToolResult(
        content=[TextContent(type="text", text=envelope.text or "")],
        structured_content=_structured_content(envelope),
        is_error=envelope.status == "error",
    )


def _legacy_text_result(result: Any) -> Any:
    """Flag legacy JSON operation errors while preserving their text body."""
    if not isinstance(result, str):
        return result
    try:
        payload = json.loads(result)
    except (TypeError, ValueError):
        return result
    if not isinstance(payload, dict) or payload.get("status") != "error":
        return result
    return CallToolResult(
        content=[TextContent(type="text", text=result)],
        is_error=True,
    )


def _legacy_tool_envelope(
    tool: str,
    result: Any,
    *,
    compact_text: bool = False,
    defer_fit: bool = False,
    legacy_error_code: str | None = None,
) -> ToolResponseEnvelope:
    """Wrap an existing Python text result in the versioned MCP result shape."""
    text = result if isinstance(result, str) else str(result)
    if legacy_error_code is None:
        try:
            registration = get_tool_registration(tool)
        except KeyError:
            registration = None
        if registration is not None:
            legacy_error_code = registration.legacy_error_code
    data: dict[str, Any] = {}
    error = None
    status = "ok"
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        payload = None

    if isinstance(payload, dict):
        if payload.get("status") == "capture_failed":
            status = "error"
            data = payload
            error = ToolErrorEnvelope(
                code="capture_failed",
                message=str(
                    payload.get("capture_error")
                    or "Command output could not be retained."
                ),
            )
        elif payload.get("status") == "error":
            status = "error"
            payload_error = payload.get("error")
            if isinstance(payload_error, dict):
                data = payload
                error_code = str(payload_error.get("code") or "operation_failed")
                error_message = str(
                    payload_error.get("message") or "The operation failed."
                )
                error_details = payload_error.get("details")
                if not isinstance(error_details, dict):
                    error_details = None
            elif payload.get("error_code"):
                error_code = str(payload["error_code"])
                error_message = str(payload.get("message") or "The operation failed.")
                error_details = None
            else:
                error_code = legacy_error_code or "operation_failed"
                error_message = str(payload.get("message") or "The operation failed.")
                error_details = None
            error = ToolErrorEnvelope(
                code=error_code,
                message=error_message,
                details=error_details,
            )
        else:
            data = payload
    elif text.startswith(("Error", "Search Error")):
        status = "error"
        code = legacy_error_code or "operation_failed"
        error = ToolErrorEnvelope(code=code, message=text)
    else:
        data = {"message": text}

    envelope = ToolResponseEnvelope(status=status, data=data, error=error, text=text)
    if defer_fit:
        return envelope
    return _fit_tool_envelope(envelope, compact_text=compact_text)


def _validate_registered_payload(
    response: ToolResponseEnvelope,
    payload_model,
    payload_schema_version,
) -> ToolResponseEnvelope:
    """Validate nonempty contract data and attach its independent version."""
    if payload_model is not None and (response.status == "ok" or response.data):
        payload_model.validate_python(response.data, strict=True)
    if payload_schema_version is not None:
        response = response.model_copy(
            update={"payload_schema_version": payload_schema_version}
        )
    return response


def _fit_tool_envelope(
    envelope: ToolResponseEnvelope,
    max_bytes: int = MCP_TOOL_RESPONSE_MAX_BYTES - MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
    *,
    compact_text: bool = False,
) -> ToolResponseEnvelope:
    """Keep the complete structured MCP result within the configured byte budget."""
    if compact_text:
        envelope = envelope.model_copy(update={"text": _compact_tool_text(envelope)})
    if _call_tool_result_bytes(envelope) <= max_bytes:
        return envelope

    marker = "\n... [response truncated; use the structured status and follow-up tools]"
    shortened = envelope.model_copy(update={"data": {}, "truncated": True})
    low = 0
    high = max_bytes
    best = shortened.model_copy(update={"text": marker[: max(0, max_bytes // 4)]})
    while low <= high:
        middle = (low + high) // 2
        candidate_text = truncate_utf8_with_marker(envelope.text or "", middle, marker)
        if candidate_text is None:
            candidate_text = ""
        candidate = shortened.model_copy(update={"text": candidate_text})
        if _call_tool_result_bytes(candidate) <= max_bytes:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def _service_rejection_result(
    code: str,
    message: str,
    *,
    call_id: str,
    structured: bool,
    compact_text: bool = False,
    payload_schema_version: int | None = None,
) -> CallToolResult | str:
    """Return a consistent JSON error body for busy and shutdown failures."""
    details = {"call_id": call_id}
    error_text = json.dumps(
        {
            "status": "error",
            "error": {"code": code, "message": message, "details": details},
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    if not structured:
        return _legacy_text_result(error_text)
    response = ToolResponseEnvelope(
        status="error",
        payload_schema_version=payload_schema_version,
        error=ToolErrorEnvelope(code=code, message=message, details=details),
        text=error_text,
    )
    return _call_tool_result(_fit_tool_envelope(response, compact_text=compact_text))


def _correlate_tool_error(
    response: ToolResponseEnvelope,
    call_id: str,
) -> ToolResponseEnvelope:
    """Attach the lifecycle call ID to a returned structured tool error."""
    if response.status != "error" or response.error is None:
        return response
    details = dict(response.error.details or {})
    details["call_id"] = call_id
    return response.model_copy(
        update={
            "error": response.error.model_copy(update={"details": details}),
        }
    )


def _correlate_json_error(text: Any, call_id: str) -> Any:
    """Add the lifecycle call ID to a legacy JSON error result when present."""
    if not isinstance(text, str):
        return text
    try:
        payload = json.loads(text)
    except (TypeError, ValueError):
        return text
    if (
        not isinstance(payload, dict)
        or payload.get("status") != "error"
        or not isinstance(payload.get("error"), dict)
    ):
        return text
    details = payload["error"].get("details")
    details = dict(details) if isinstance(details, dict) else {}
    details["call_id"] = call_id
    payload["error"]["details"] = details
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def create_mcp_server(context: "ServiceContext | None" = None):
    """Build an MCP application from the shared domain-tool registry."""
    service_context = context or DEFAULT_SERVICES
    app = _BoundedMCPServer(
        "ephemeral-buffer",
        instructions=_mcp_instructions(service_context),
        cache_hints=MCP_TOOL_LIST_CACHE_HINTS,
        middleware=[
            _MCPRequestMetricsMiddleware(service_context),
        ],
    )
    for registration in load_tool_handlers():
        _register_mcp_tool_for_app(
            app,
            registration.function,
            registration.name,
            registration.category,
            registration.structured_result_factory,
            service_context,
            result_policy=registration.result_policy,
            text_policy=registration.text_policy,
            payload_model=registration.payload_model,
            payload_schema_version=registration.payload_schema_version,
            mcp_response_fitter=registration.mcp_response_fitter,
            mcp_admission_lane=registration.mcp_admission_lane,
            background_execution=registration.background_execution,
            legacy_error_code=registration.legacy_error_code,
        )
    return app


def _record_tool_response_bytes(service_context, name: str, text: Any) -> None:
    """Record the final MCP response text after transport fitting."""
    if isinstance(text, str):
        response_bytes = len(text.encode("utf-8"))
        metrics = service_context.metrics
        metrics.record_bytes("tool_response_bytes", response_bytes)
        if name == "search_capture":
            metrics.record_bytes("search_response_bytes", response_bytes)
        elif name in {"get_capture_slice", "get_capture_summary"}:
            metrics.record_bytes("retrieval_response_bytes", response_bytes)


def _reset_supplied_arguments_after_adapter(function):
    @wraps(function)
    async def wrapper(*args, **kwargs):
        try:
            return await function(*args, **kwargs)
        finally:
            reset_mcp_supplied_arguments()

    return wrapper


def _register_mcp_tool_for_app(
    app,
    function,
    name,
    category,
    structured_result_factory,
    service_context,
    *,
    result_policy=None,
    text_policy=None,
    payload_model=None,
    payload_schema_version=None,
    mcp_response_fitter=None,
    mcp_admission_lane=None,
    background_execution=None,
    legacy_error_code=None,
):
    """Register one shared tool implementation with context-bound adapters."""
    try:
        registration = get_tool_registration(name)
    except KeyError:
        registration = None
    if registration is not None:
        if result_policy is None:
            result_policy = registration.result_policy
        if text_policy is None:
            text_policy = registration.text_policy
        if payload_model is None:
            payload_model = registration.payload_model
        if payload_schema_version is None:
            payload_schema_version = registration.payload_schema_version
        if mcp_response_fitter is None:
            mcp_response_fitter = registration.mcp_response_fitter
        if mcp_admission_lane is None:
            mcp_admission_lane = registration.mcp_admission_lane
        if background_execution is None:
            background_execution = registration.background_execution
        if legacy_error_code is None:
            legacy_error_code = registration.legacy_error_code
    mcp_admission_lane = mcp_admission_lane or "mcp"
    if result_policy is None:
        raise ValueError(f"tool {name!r} must declare an explicit result_policy")
    if result_policy not in {"structured_envelope", "legacy_text"}:
        raise ValueError(f"unknown tool result policy: {result_policy}")
    if text_policy is None:
        text_policy = "compact"
    background_execution = bool(background_execution)

    # Reuse the registration behavior installed by the decorator factory.
    @_reset_supplied_arguments_after_adapter
    @wraps(function)
    async def adapter(*args, **kwargs):
        with _activate_service_context(service_context):
            compact_text = text_policy == "compact" and bool(
                getattr(
                    getattr(
                        getattr(service_context, "settings", None),
                        "compact_tool_results_enabled",
                        None,
                    ),
                    "value",
                    False,
                )
            )
            structured = result_policy == "structured_envelope"

            async def on_rejection(code, message, call_id):
                return _service_rejection_result(
                    code,
                    message,
                    call_id=call_id,
                    structured=structured,
                    compact_text=compact_text,
                    payload_schema_version=payload_schema_version,
                )

            async def on_admission_error(exc):
                raise exc

            async def unexpected_tool_failure(ticket, call_id):
                message = "The operation failed unexpectedly."
                details = {"call_id": call_id}
                if structured:
                    response = ToolResponseEnvelope(
                        status="error",
                        payload_schema_version=payload_schema_version,
                        error=ToolErrorEnvelope(
                            code="operation_failed",
                            message=message,
                            details=details,
                        ),
                        text=message,
                    )
                    fitted = _fit_tool_envelope(
                        response,
                        compact_text=compact_text,
                    )
                    _record_tool_response_bytes(service_context, name, fitted.text)
                    await _run_admitted_thread(
                        ticket,
                        _write_metrics_snapshot,
                        service_context,
                        _service_context=service_context,
                        _call_id=call_id,
                    )
                    return _call_tool_result(fitted)

                error_text = json.dumps(
                    {
                        "status": "error",
                        "error": {
                            "code": "operation_failed",
                            "message": message,
                            "details": details,
                        },
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                _record_tool_response_bytes(service_context, name, error_text)
                await _run_admitted_thread(
                    ticket,
                    _write_metrics_snapshot,
                    service_context,
                    _service_context=service_context,
                    _call_id=call_id,
                )
                return _legacy_text_result(error_text)

            async def invoke(ticket, call_id):
                if structured_result_factory is not None:
                    factory_kwargs = kwargs
                    if getattr(
                        structured_result_factory,
                        "_supports_invocation_mode",
                        False,
                    ):
                        factory_kwargs = {**kwargs, "__invocation_mode": "mcp"}
                    if getattr(structured_result_factory, "_supports_call_id", False):
                        factory_kwargs = {**factory_kwargs, "__call_id": call_id}
                    try:
                        response = await _run_admitted_thread(
                            ticket,
                            structured_result_factory,
                            *args,
                            _service_context=service_context,
                            _call_id=call_id,
                            **factory_kwargs,
                        )
                    except Exception:
                        return await unexpected_tool_failure(ticket, call_id)
                    if not isinstance(response, ToolResponseEnvelope):
                        raise TypeError(
                            "structured_result_factory must return ToolResponseEnvelope"
                        )
                else:
                    dispatch_function = function
                    dispatch_kwargs = kwargs
                    if getattr(dispatch_function, "_supports_invocation_mode", False):
                        dispatch_kwargs = {**kwargs, "__invocation_mode": "mcp"}
                    if getattr(dispatch_function, "_supports_call_id", False):
                        dispatch_kwargs = {**dispatch_kwargs, "__call_id": call_id}
                    if background_execution:
                        dispatch_kwargs = {**dispatch_kwargs, "__background": True}
                    try:
                        result = await _run_admitted_thread(
                            ticket,
                            dispatch_function,
                            *args,
                            _service_context=service_context,
                            _call_id=call_id,
                            **dispatch_kwargs,
                        )
                    except Exception:
                        return await unexpected_tool_failure(ticket, call_id)
                    if not structured:
                        result = _correlate_json_error(result, call_id)
                        _record_tool_response_bytes(service_context, name, result)
                        await _run_admitted_thread(
                            ticket,
                            _write_metrics_snapshot,
                            service_context,
                            _service_context=service_context,
                            _call_id=call_id,
                        )
                        return _legacy_text_result(result)
                    if payload_model is not None:
                        result = _correlate_json_error(result, call_id)
                    response = _legacy_tool_envelope(
                        name,
                        result,
                        compact_text=compact_text,
                        defer_fit=payload_model is not None,
                        legacy_error_code=legacy_error_code,
                    )
                try:
                    response = _validate_registered_payload(
                        response,
                        payload_model,
                        payload_schema_version,
                    )
                    response = _correlate_tool_error(response, call_id)
                    if mcp_response_fitter is not None:
                        response = mcp_response_fitter(name, response)
                        if not isinstance(response, ToolResponseEnvelope):
                            raise TypeError(
                                "mcp_response_fitter must return ToolResponseEnvelope"
                            )
                        response = _validate_registered_payload(
                            response,
                            payload_model,
                            payload_schema_version,
                        )
                except Exception:
                    return await unexpected_tool_failure(ticket, call_id)
                fitted = _fit_tool_envelope(response, compact_text=compact_text)
                _record_tool_response_bytes(service_context, name, fitted.text)
                await _run_admitted_thread(
                    ticket,
                    _write_metrics_snapshot,
                    service_context,
                    _service_context=service_context,
                    _call_id=call_id,
                )
                return _call_tool_result(fitted)

            return await _run_admitted_tool_call(
                service_context,
                name,
                mcp_admission_lane,
                invoke,
                admission_gate_factory=admission_gate,
                work_type=name,
                on_rejection=on_rejection,
                on_admission_error=on_admission_error,
                shutdown_message="The service is shutting down; retry after it restarts.",
                busy_message="Foreground work capacity is full; retry this tool call shortly.",
            )

    if result_policy == "structured_envelope":
        signature = inspect.signature(function)
        return_annotation = (
            inspect.Signature.empty
            if payload_model is not None
            else ToolResponseEnvelope
        )
        adapter.__signature__ = signature.replace(return_annotation=return_annotation)
        adapter.__annotations__ = {
            **getattr(function, "__annotations__", {}),
        }
        if payload_model is None:
            adapter.__annotations__["return"] = return_annotation
        else:
            adapter.__annotations__.pop("return", None)

    @contextmanager
    def validation_scope():
        with _activate_service_context(service_context):
            yield

    def observe_validation_failure():
        started = time.perf_counter()
        request_shape = current_mcp_request_shape() or {}
        with _active_metrics().measure(name) as state:
            state["success"] = False
            state["failure_category"] = "validation"
        log_event(
            _LOGGER,
            logging.WARNING,
            "mcp_tool_result_failed",
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            error_code="input_validation",
            failure_category="validation",
            failure_kind="exception",
            request_shape=request_shape,
            result_status="exception",
            capture_id_supplied="capture_id" in request_shape,
            cursor_supplied="cursor" in request_shape,
            tool=name,
        )
        _write_metrics_snapshot(service_context)

    output_schema = None
    if payload_model is not None:
        output_schema = structured_tool_output_schema(
            payload_model.json_schema(mode="validation"),
            payload_schema_version,
        )

    _register_mcpserver_tool(
        app,
        adapter,
        name=name,
        output_schema=output_schema,
        validation_scope=validation_scope,
        validation_observer=observe_validation_failure,
    )


def _mcp_instructions(context: "ServiceContext | None" = None) -> str:
    """Return the session-specific socket state for client initialization."""
    if context is None:
        isolation_required = socket_isolation_required()
        isolation_configured = socket_isolation_configured()
    else:
        isolation_required = context.settings.socket_require_isolation.value
        isolation_configured = context.settings.identity.isolation_configured
    if isolation_required and not isolation_configured:
        isolation = (
            "Socket isolation is required but not configured; startup must fail."
        )
    elif isolation_configured:
        isolation = "Socket isolation is configured for this session."
    else:
        isolation = "This is legacy single-session mode; configure EPHEMERAL_SESSION_ID or EPHEMERAL_SOCKET_PATH for concurrency."
    socket_transport = importlib.import_module(".socket_transport", __package__)
    socket_state, socket_failure = socket_transport._socket_lifecycle()
    if socket_state == "failed":
        socket_status = f"Socket lifecycle is failed ({socket_failure})."
    else:
        socket_status = f"Socket lifecycle is {socket_state}."
    return f"{isolation} {socket_status}"


def _refresh_mcp_instructions(
    app=None, context: "ServiceContext | None" = None
) -> None:
    """Refresh client guidance immediately before MCP request serving."""
    target = app or mcp
    _refresh_mcpserver_instructions(target, _mcp_instructions(context))


mcp = create_mcp_server()
