"""Content-free tool metrics and lifecycle logging."""

from __future__ import annotations

import inspect
import itertools
import json
import logging
import re
import subprocess
import time
from functools import wraps
from typing import Any

from ..logging_utils import get_logger, log_event
from ..mcp_response import ToolResponseEnvelope
from ._context import (
    active_metrics,
    current_request_cancel_event,
    write_metrics_snapshot,
)
from .request_context import current_mcp_supplied_arguments

LOGGER = get_logger("server")
_TOOL_CALL_IDS = itertools.count(1)
_TIMEOUT_RESULT_TOOLS = {
    "execute_and_capture",
    "start_execution",
    "resume_execution",
}
_SAFE_ERROR_CODE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")


def _safe_type_name(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bytes):
        return "bytes"
    if isinstance(value, (list, tuple)):
        return "array"
    if isinstance(value, dict):
        return "object"
    return "other"


def _request_shape(supplied_arguments, supplied_names=None) -> dict[str, str]:
    supplied = supplied_arguments
    shape = {
        name: _safe_type_name(value)
        for name, value in supplied.items()
        if name.isidentifier() and not name.startswith("_")
    }
    if supplied_names is not None:
        shape = {name: value for name, value in shape.items() if name in supplied_names}
    return shape


def _safe_error_code(value: Any, fallback: str) -> str:
    return (
        value
        if isinstance(value, str) and _SAFE_ERROR_CODE.fullmatch(value)
        else fallback
    )


def _classify_failure_text(text: str) -> str:
    """Map an internal error description to a content-free failure category."""
    normalized = text.lower()
    if any(marker in normalized for marker in ("timeout", "timed out", "deadline")):
        return "timeout"
    if any(
        marker in normalized
        for marker in (
            "socket",
            "connection refused",
            "connection reset",
            "connection aborted",
            "broken pipe",
            "econn",
        )
    ):
        return "socket"
    if any(
        marker in normalized
        for marker in (
            "embedding",
            "semantic index",
            "fastembed",
            "onnx",
        )
    ):
        return "embedding"
    if any(marker in normalized for marker in ("evict", "eviction")):
        return "eviction"
    if any(
        marker in normalized
        for marker in (
            "invalid",
            "must ",
            "unsupported",
            "not found",
            "does not exist",
            "exceeds",
            "at least",
            "disabled",
            "cannot ",
            "no capture",
        )
    ):
        return "validation"
    return "other"


def _classify_tool_exception(tool: str, exc: Exception, kwargs: dict) -> str:
    """Classify exceptions without exposing their messages in metrics."""
    if type(exc).__name__.lower().find("evict") >= 0:
        return "eviction"
    if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired)):
        return "timeout"
    if isinstance(
        exc,
        (
            ConnectionError,
            BrokenPipeError,
            ConnectionAbortedError,
            ConnectionRefusedError,
            ConnectionResetError,
        ),
    ):
        return "socket"
    if tool == "search_capture" and kwargs.get("mode", "hybrid") in {
        "hybrid",
        "semantic",
    }:
        return "embedding"
    if isinstance(exc, (ValueError, TypeError)):
        return "validation"
    return "other"


def _tool_result_diagnostics(tool: str, result) -> tuple[str, str, str] | None:
    """Classify tool errors without retaining payloads or argument values."""
    if isinstance(result, ToolResponseEnvelope):
        if result.status == "error" and result.error is not None:
            return (
                _classify_failure_text(f"{result.error.code} {result.error.message}"),
                _safe_error_code(result.error.code, "operation_failed"),
                "error",
            )
        return None
    if isinstance(result, str):
        try:
            payload = json.loads(result)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict):
            payload_error = payload.get("error")
            phases = payload.get("phases", ())
            if not isinstance(phases, list):
                phases = ()
            if tool in _TIMEOUT_RESULT_TOOLS and (
                payload.get("timed_out") is True
                or payload.get("execution_status") in {"timed_out", "timeout"}
                or any(
                    isinstance(phase, dict)
                    and (
                        phase.get("timed_out") is True
                        or phase.get("status") in {"timed_out", "timeout"}
                        or (
                            isinstance(phase.get("result"), dict)
                            and (
                                phase["result"].get("timed_out") is True
                                or phase["result"].get("status")
                                in {"timed_out", "timeout"}
                            )
                        )
                    )
                    for phase in phases
                )
            ):
                category = "timeout"
            elif payload.get("status") in {"error", "capture_failed"}:
                message = str(
                    payload.get("message") or payload.get("capture_error", "")
                )
                if isinstance(payload_error, dict) and isinstance(
                    payload_error.get("message"), str
                ):
                    nested_message = payload_error["message"]
                    message = (
                        f"{message} {nested_message}" if message else nested_message
                    )
                category = _classify_failure_text(message)
            else:
                return None
            code = (
                payload_error.get("code")
                if isinstance(payload_error, dict)
                else payload.get("error_code")
            )
            if code is None and payload.get("status") == "capture_failed":
                code = "capture_failed"
            return category, _safe_error_code(code, "operation_failed"), "error"
        if result.startswith(("Error", "Search Error")):
            return _classify_failure_text(result), "operation_failed", "text_error"
    return None


def _instrument_tool(name):
    """Decorate a tool with opt-in content-free call metrics and timing logs."""

    def decorator(function):
        @wraps(function)
        def wrapper(*args, **kwargs):
            function_signature = inspect.signature(function)
            invocation_mode = kwargs.pop("__invocation_mode", "direct")
            supplied_call_id = kwargs.pop("__call_id", None)
            persist_snapshot = invocation_mode != "mcp"
            if "__invocation_mode" in function_signature.parameters:
                kwargs["__invocation_mode"] = invocation_mode
            call_id = (
                supplied_call_id
                if supplied_call_id is not None
                else next(_TOOL_CALL_IDS)
            )
            supplied_names = (
                current_mcp_supplied_arguments() if invocation_mode == "mcp" else None
            )
            try:
                supplied_arguments = function_signature.bind_partial(
                    *args, **kwargs
                ).arguments
            except TypeError:
                supplied_arguments = kwargs
            request_shape = _request_shape(supplied_arguments, supplied_names)
            capture_id_supplied = "capture_id" in request_shape
            cursor_supplied = "cursor" in request_shape
            started = time.perf_counter()
            failure_category = None
            error_code = None
            failure_kind = None
            result_status = None
            log_event(
                LOGGER, logging.INFO, "mcp_tool_started", call_id=call_id, tool=name
            )
            try:
                metrics = active_metrics()
                with metrics.measure(name) as state:
                    try:
                        result = function(*args, **kwargs)
                    except Exception as exc:
                        failure_category = _classify_tool_exception(
                            name, exc, supplied_arguments
                        )
                        error_code = f"exception_{failure_category}"
                        failure_kind = "exception"
                        result_status = "exception"
                        state["failure_category"] = failure_category
                        raise
                    response_text = (
                        result.text
                        if isinstance(result, ToolResponseEnvelope)
                        else result
                    )
                    if invocation_mode != "mcp" and isinstance(response_text, str):
                        response_bytes = len(response_text.encode("utf-8"))
                        metrics.record_bytes("tool_response_bytes", response_bytes)
                        if name == "search_capture":
                            metrics.record_bytes(
                                "search_response_bytes", response_bytes
                            )
                        elif name in {"get_capture_slice", "get_capture_summary"}:
                            metrics.record_bytes(
                                "retrieval_response_bytes", response_bytes
                            )
                    result_diagnostics = _tool_result_diagnostics(name, result)
                    if result_diagnostics is not None:
                        failure_category, error_code, result_status = result_diagnostics
                        failure_kind = "result"
                        state["success"] = False
                        state["failure_category"] = failure_category
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                if failure_category is not None:
                    log_event(
                        LOGGER,
                        logging.WARNING,
                        "mcp_tool_result_failed",
                        call_id=call_id,
                        duration_ms=duration_ms,
                        error_code=error_code,
                        failure_category=failure_category,
                        failure_kind=failure_kind,
                        request_shape=request_shape,
                        result_status=result_status,
                        capture_id_supplied=capture_id_supplied,
                        cursor_supplied=cursor_supplied,
                        tool=name,
                    )
                log_event(
                    LOGGER,
                    logging.INFO,
                    "mcp_tool_completed",
                    call_id=call_id,
                    duration_ms=duration_ms,
                    success=state["success"],
                    failure_category=failure_category,
                    tool=name,
                )
                return result
            except Exception as exc:
                persist_snapshot = True
                duration_ms = round((time.perf_counter() - started) * 1000, 3)
                log_event(
                    LOGGER,
                    logging.ERROR,
                    "mcp_tool_failed",
                    call_id=call_id,
                    duration_ms=duration_ms,
                    error_code=error_code or "exception_other",
                    error_type=type(exc).__name__,
                    failure_category=failure_category or "other",
                    failure_kind=failure_kind or "exception",
                    request_shape=request_shape,
                    result_status=result_status or "exception",
                    capture_id_supplied=capture_id_supplied,
                    cursor_supplied=cursor_supplied,
                    tool=name,
                )
                raise
            finally:
                cancel_event = current_request_cancel_event()
                if cancel_event is not None and cancel_event.is_set():
                    persist_snapshot = True
                if persist_snapshot:
                    # MCP adapters persist successful calls after response fitting.
                    # Direct calls and worker failures persist here.
                    write_metrics_snapshot()

        wrapper._supports_invocation_mode = True
        wrapper._supports_call_id = True
        return wrapper

    return decorator
