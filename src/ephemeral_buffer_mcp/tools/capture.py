"""Capture domain handlers."""

import inspect
import json
import logging
import os
import stat
import time
from typing import Any, Dict, List, Literal, Optional

from ..capture_utils import read_file_bounded, run_command_bounded
from ..engine import normalize_structured_metrics
from ..logging_utils import get_logger, log_event
from ..response_budgets import (
    CONSOLIDATION_CAPTURE_ID_MAX_BYTES,
    CONSOLIDATION_MAX_CAPTURES,
    SUMMARY_COMMAND_MAX_BYTES,
    SUMMARY_COMMAND_TRUNCATION_MARKER,
    SUMMARY_LABEL_MAX_BYTES,
)
from ..response_budgets import (
    SUMMARY_DIFF_FILE_MAP_MAX_BYTES as SUMMARY_DIFF_FILE_MAP_MAX_BYTES,
)
from ..response_budgets import (
    SUMMARY_DIFF_FILE_MAP_MAX_ENTRIES as SUMMARY_DIFF_FILE_MAP_MAX_ENTRIES,
)
from ..transport_bindings import bind_mcp_tool, bind_socket_tool
from ._context import active_engine as _active_engine
from ._context import current_request_cancel_event
from .capture_responses import fit_capture_response
from .formatting import (
    bounded_summary_text,
    summary_payload,
)
from .instrumentation import _instrument_tool
from .payloads import PAYLOAD_CONTRACTS, PAYLOAD_SCHEMA_VERSIONS
from .registry import register_tool
from .summary import summary_json

LOGGER = get_logger("server")

CaptureContentType = Literal["auto", "diff", "log", "text"]
CAPTURE_CONTENT_TYPES = ("auto", "diff", "log", "text")
_summary_json = summary_json
CAPTURE_ERROR_MAX_BYTES = 1024
CAPTURE_ERROR_TRUNCATION_MARKER = "... [truncated]"


def _content_type_error(content_type: object) -> Optional[str]:
    """Return a stable error when a caller supplies an unsupported hint."""
    if isinstance(content_type, str) and content_type in CAPTURE_CONTENT_TYPES:
        return None
    return "Error: content_type must be one of: auto, diff, log, or text."


def _bounded_command(command: str) -> tuple[str, bool]:
    """Bound command metadata included alongside an execution summary."""
    return bounded_summary_text(
        command,
        SUMMARY_COMMAND_MAX_BYTES,
        SUMMARY_COMMAND_TRUNCATION_MARKER,
    )


def _command_status(exit_code: Optional[int], timed_out: bool, cancelled: bool) -> str:
    """Name the command outcome independently from whether its output was retained."""
    if cancelled:
        return "cancelled"
    if timed_out:
        return "timed_out"
    return "completed"


def _bounded_capture_error(error: Exception) -> str:
    """Keep capture failure details useful without returning unbounded text."""
    return bounded_summary_text(
        f"{type(error).__name__}: {error}",
        CAPTURE_ERROR_MAX_BYTES,
        CAPTURE_ERROR_TRUNCATION_MARKER,
    )[0]


def _capture_failed_payload(
    error: Exception,
    *,
    exit_code: Optional[int] = None,
    timed_out: bool = False,
    command_cancelled: bool = False,
    duration_ms: Optional[float] = None,
    cleanup_confirmed: Optional[bool] = None,
    command: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a bounded response without including command output that was not retained."""
    payload: Dict[str, Any] = {
        "status": "capture_failed",
        "capture_status": "failed",
        "capture_error": _bounded_capture_error(error),
    }
    if exit_code is not None:
        payload.update(
            {
                "command_status": _command_status(
                    exit_code, timed_out, command_cancelled
                ),
                "exit_code": exit_code,
                "timed_out": timed_out,
                "command_cancelled": command_cancelled,
                "duration_ms": duration_ms,
                "cleanup_confirmed": cleanup_confirmed,
            }
        )
    if command is not None:
        bounded_command, command_truncated = _bounded_command(command)
        payload["command"] = bounded_command
        payload["command_truncated"] = command_truncated
    return payload


def _with_socket_command_outcome(
    result: str,
    metadata: Dict[str, Any],
) -> str:
    """Add command/capture outcome fields to a CLI capture summary or failure."""
    exit_code = metadata.get("command_exit_code")
    if exit_code is None:
        return result
    try:
        payload = json.loads(result)
    except (TypeError, ValueError):
        return result
    if not isinstance(payload, dict):
        return result
    timed_out = bool(metadata.get("timed_out", False))
    command_cancelled = bool(metadata.get("command_cancelled", False))
    payload.update(
        {
            "command_status": _command_status(exit_code, timed_out, command_cancelled),
            "capture_status": "failed"
            if payload.get("status") == "capture_failed"
            else "captured",
            "exit_code": exit_code,
            "timed_out": timed_out,
            "command_cancelled": command_cancelled,
            "duration_ms": metadata.get("duration_ms"),
            "cleanup_confirmed": metadata.get("cleanup_confirmed"),
        }
    )
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def _capture_text(
    content: str,
    label: str = "",
    content_type: CaptureContentType = "auto",
    source: str = "capture_text",
    duration_ms: Optional[float] = None,
    structured_metrics: Optional[Dict[str, Any]] = None,
    truncated: bool = False,
    original_byte_size: Optional[int] = None,
    command_exit_code: Optional[int] = None,
    timed_out: bool = False,
) -> str:
    """
    Ingests raw text output directly into the ephemeral search index.
    Automatically detects diffs, logs, and text structures.
    Returns a compact JSON summary while preserving the complete capture for later retrieval.
    """
    content_type_error = _content_type_error(content_type)
    if content_type_error:
        return content_type_error
    try:
        structured_metrics = normalize_structured_metrics(structured_metrics)
    except ValueError as exc:
        return f"Error: invalid structured_metrics: {exc}"
    cap, summary = _active_engine().ingest_with_summary(
        content,
        label=label,
        content_type=content_type,
        truncated=truncated,
        original_byte_size=original_byte_size,
        command_exit_code=command_exit_code,
        timed_out=timed_out,
        source=source,
        duration_ms=duration_ms,
        structured_metrics=structured_metrics,
    )
    return json.dumps(
        summary_payload(summary),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _socket_capture_arguments(request):
    """Map the framed socket request onto the registered capture handler."""
    metrics = normalize_structured_metrics(request["structured_metrics"])
    return (request["text"],), {
        "label": request["label"],
        "content_type": request["content_type"],
        "structured_metrics": metrics,
        "__ingest_metadata": {
            "source": "socket",
            "duration_ms": request["duration_ms"],
            "truncated": request["truncated"],
            "original_byte_size": request["original_byte_size"],
            "command_exit_code": request["command_exit_code"],
            "timed_out": request["timed_out"],
            "command_cancelled": request["command_cancelled"],
            "cleanup_confirmed": request["cleanup_confirmed"],
        },
    }


def _socket_capture_response(result):
    """Project the registered capture result into the existing socket shape."""
    try:
        payload = json.loads(result)
    except (TypeError, ValueError) as exc:
        raise ValueError("capture handler returned invalid summary JSON") from exc
    if isinstance(payload, dict) and payload.get("status") == "capture_failed":
        response = {
            "status": "error",
            "code": "capture_failed",
            "message": payload.get(
                "capture_error", "Command output could not be retained."
            ),
        }
        for field in (
            "command_status",
            "capture_status",
            "capture_error",
            "exit_code",
            "timed_out",
            "command_cancelled",
            "duration_ms",
            "cleanup_confirmed",
        ):
            if field in payload:
                response[field] = payload[field]
        return response
    if not isinstance(payload, dict) or "capture_id" not in payload:
        message = (
            payload.get("message", "capture summary is unavailable")
            if isinstance(payload, dict)
            else "capture summary is unavailable"
        )
        raise RuntimeError(str(message))
    return {
        "status": "ok",
        "capture_id": payload["capture_id"],
        "label": payload["label"],
        "line_count": payload["total_lines"],
        "byte_size": payload["byte_size"],
        "summary": payload,
    }


def _capture_text_core(
    content: str,
    label: str = "",
    content_type: CaptureContentType = "auto",
    structured_metrics: Optional[Dict[str, Any]] = None,
    __ingest_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Ingest text and add command-outcome metadata without tool instrumentation."""
    metadata = __ingest_metadata or {}
    result = _capture_text(
        content,
        label=label,
        content_type=content_type,
        structured_metrics=structured_metrics,
        source=metadata.get("source", "capture_text"),
        duration_ms=metadata.get("duration_ms"),
        truncated=metadata.get("truncated", False),
        original_byte_size=metadata.get("original_byte_size"),
        command_exit_code=metadata.get("command_exit_code"),
        timed_out=metadata.get("timed_out", False),
    )
    return _with_socket_command_outcome(result, metadata)


def _capture_text_guarded(
    content: str,
    label: str = "",
    content_type: CaptureContentType = "auto",
    structured_metrics: Optional[Dict[str, Any]] = None,
    __ingest_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Return a capture failure envelope instead of an unhandled exception."""
    try:
        return _capture_text_core(
            content,
            label=label,
            content_type=content_type,
            structured_metrics=structured_metrics,
            __ingest_metadata=__ingest_metadata,
        )
    except Exception as exc:
        return json.dumps(
            _capture_failed_payload(exc),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )


@_instrument_tool("capture_text")
def _socket_capture_text(
    content: str,
    label: str = "",
    content_type: CaptureContentType = "auto",
    structured_metrics: Optional[Dict[str, Any]] = None,
    __ingest_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Keep the legacy socket failure envelope inside capture instrumentation."""
    metadata = __ingest_metadata or {}
    result = _capture_text_guarded(
        content,
        label=label,
        content_type=content_type,
        structured_metrics=structured_metrics,
        __ingest_metadata=__ingest_metadata,
    )
    return _with_socket_command_outcome(result, metadata)


@bind_mcp_tool(
    "capture_text",
    legacy_error_code="capture_failed",
    response_fitter=fit_capture_response,
)
@bind_socket_tool(
    "capture_text",
    request_adapter=_socket_capture_arguments,
    response_adapter=_socket_capture_response,
    function=_socket_capture_text,
)
@register_tool(
    "capture_text",
    "capture",
    result_policy="structured_envelope",
    payload_model=PAYLOAD_CONTRACTS["capture_text"],
    payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["capture_text"],
)
@_instrument_tool("capture_text")
def capture_text(
    content: str,
    label: str = "",
    content_type: CaptureContentType = "auto",
    structured_metrics: Optional[Dict[str, Any]] = None,
    __ingest_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Ingest already-collected text and return capture metadata.

    Use this when the caller already has output to index. For a noisy or
    potentially long command, use ``execute_and_capture`` so output remains
    bounded before it reaches the agent context. The return value is a compact
    versioned JSON summary; optional named metrics are retained in
    ``structured_metrics``.
    """
    return _capture_text_guarded(
        content,
        label=label,
        content_type=content_type,
        structured_metrics=structured_metrics,
        __ingest_metadata=__ingest_metadata,
    )


_capture_text_signature = inspect.signature(capture_text)
capture_text.__signature__ = _capture_text_signature.replace(
    parameters=tuple(
        parameter
        for parameter in _capture_text_signature.parameters.values()
        if parameter.name != "__ingest_metadata"
    )
)


@bind_mcp_tool(
    "capture_file",
    legacy_error_code="capture_failed",
    response_fitter=fit_capture_response,
)
@register_tool(
    "capture_file",
    "capture",
    result_policy="structured_envelope",
    payload_model=PAYLOAD_CONTRACTS["capture_file"],
    payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["capture_file"],
)
@_instrument_tool("capture_file")
def capture_file(
    file_path: str,
    label: str = "",
    content_type: CaptureContentType = "auto",
    max_bytes: Optional[int] = None,
    structured_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """Index a file and return a compact versioned JSON summary.

    Verify the path before reading. Symlinks are followed; pipes and devices are
    rejected. Resolve symlinks when path identity matters, confirm the expected
    workspace, and set max_bytes for large or untrusted files. Capture limits do
    not validate filesystem intent. Optional structured_metrics are retained.
    """
    content_type_error = _content_type_error(content_type)
    if content_type_error:
        return content_type_error
    try:
        structured_metrics = normalize_structured_metrics(structured_metrics)
    except ValueError as exc:
        return f"Error: invalid structured_metrics: {exc}"
    try:
        file_path = os.fsdecode(os.fspath(file_path))
        if not os.path.exists(file_path):
            return f"Error: File '{file_path}' does not exist."
        active_engine = _active_engine()
        if max_bytes is not None and max_bytes > active_engine.max_buffer_bytes:
            log_event(
                LOGGER,
                logging.WARNING,
                "capture_file_limit_rejected",
                requested_bytes=max_bytes,
                max_buffer_bytes=active_engine.max_buffer_bytes,
            )
            return (
                f"Error: max_bytes ({max_bytes:,}) exceeds the configured "
                f"buffer limit ({active_engine.max_buffer_bytes:,})."
            )
        read_limit = active_engine.max_buffer_bytes if max_bytes is None else max_bytes
        if read_limit < 1:
            return "Error: max_bytes must be at least 1."
        if not stat.S_ISREG(os.stat(file_path).st_mode):
            return f"Error: File '{file_path}' is not a regular file."
        content = read_file_bounded(file_path, read_limit)
        if not label:
            label = os.path.basename(file_path)
        return _capture_text(
            content,
            label=label,
            content_type=content_type,
            source="file",
            structured_metrics=structured_metrics,
        )
    except Exception as e:
        return f"Error reading file '{file_path}': {str(e)}"


@bind_mcp_tool(
    "execute_and_capture",
    legacy_error_code="capture_failed",
    response_fitter=fit_capture_response,
)
@register_tool(
    "execute_and_capture",
    "capture",
    result_policy="structured_envelope",
    payload_model=PAYLOAD_CONTRACTS["execute_and_capture"],
    payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["execute_and_capture"],
)
@_instrument_tool("execute_and_capture")
def execute_and_capture(
    command: str,
    cwd: Optional[str] = None,
    label: str = "",
    content_type: CaptureContentType = "auto",
    max_output_bytes: Optional[int] = None,
    timeout_seconds: Optional[float] = None,
    structured_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    """Run a command and return compact JSON with status, duration, sizes, token
    estimates, truncation, signals, previews, and optional metrics. Log and
    text previews show bounded head/tail lines. Review them first and
    preserve requested signals, test names, line numbers, and assertion text
    verbatim. Search missing details and slice only if evidence is absent or truncated.

    Use for commands expected to finish within the MCP client's tool-call window.
    Use start_execution when duration may approach or exceed that window; direct
    execution for short checks. Choose by duration independently of output size.

    Verify command, repository, and working directory. Omitted cwd inherits the server process directory.
    Symlinks or shell expansion can target another path; output limits do not ensure filesystem safety.

    Labels default to the command. content_type accepts auto, diff, log, or text.
    max_output_bytes cannot exceed the buffer limit. Timeout retains output and
    returns 124 on confirmed cleanup or 125 on unconfirmed cleanup.
    structured_metrics accepts JSON-compatible named metrics.
    """
    content_type_error = _content_type_error(content_type)
    if content_type_error:
        return content_type_error
    if not label:
        label = command[:40] + ("..." if len(command) > 40 else "")

    try:
        structured_metrics = normalize_structured_metrics(structured_metrics)
    except ValueError as exc:
        return f"Error: invalid structured_metrics: {exc}"

    try:
        active_engine = _active_engine()
        if (
            max_output_bytes is not None
            and max_output_bytes > active_engine.max_buffer_bytes
        ):
            log_event(
                LOGGER,
                logging.WARNING,
                "command_output_limit_rejected",
                requested_bytes=max_output_bytes,
                max_buffer_bytes=active_engine.max_buffer_bytes,
            )
            return (
                f"Error: max_output_bytes ({max_output_bytes:,}) exceeds the configured "
                f"buffer limit ({active_engine.max_buffer_bytes:,})."
            )
        output_limit = (
            active_engine.max_buffer_bytes
            if max_output_bytes is None
            else max_output_bytes
        )
        command_started = time.perf_counter()
        command_result = run_command_bounded(
            command,
            cwd,
            output_limit,
            timeout_seconds,
            cancellation_event=current_request_cancel_event(),
        )
        output, exit_code, truncated, original_byte_size, timed_out = command_result
        command_cancelled = bool(getattr(command_result, "cancelled", False))
        runner_cleanup_confirmed = getattr(command_result, "cleanup_confirmed", None)
        cleanup_confirmed = (
            runner_cleanup_confirmed
            if isinstance(runner_cleanup_confirmed, bool)
            else None
        )
        duration_ms = round((time.perf_counter() - command_started) * 1000, 3)

        try:
            _capture, summary = active_engine.ingest_with_summary(
                output,
                include_previews=True,
                label=f"cmd: {label}",
                content_type=content_type,
                truncated=truncated,
                original_byte_size=original_byte_size if truncated else None,
                command_exit_code=exit_code,
                timed_out=timed_out,
                source="command",
                duration_ms=duration_ms,
                structured_metrics=structured_metrics,
            )
        except Exception as capture_error:
            log_event(
                LOGGER,
                logging.ERROR,
                "command_capture_failed",
                error_type=type(capture_error).__name__,
            )
            return json.dumps(
                _capture_failed_payload(
                    capture_error,
                    exit_code=exit_code,
                    timed_out=timed_out,
                    command_cancelled=command_cancelled,
                    duration_ms=duration_ms,
                    cleanup_confirmed=cleanup_confirmed,
                    command=command,
                ),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        payload = summary_payload(
            summary,
            include_previews=summary.get("content_type") in {"log", "text"},
        )
        bounded_command, command_truncated = _bounded_command(command)
        payload["command"] = bounded_command
        payload["command_truncated"] = command_truncated
        payload["command_cancelled"] = command_cancelled
        payload["command_status"] = _command_status(
            exit_code, timed_out, command_cancelled
        )
        payload["capture_status"] = "captured"
        payload["cleanup_confirmed"] = cleanup_confirmed
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    except Exception as e:
        log_event(
            LOGGER,
            logging.ERROR,
            "command_execution_failed",
            error_type=type(e).__name__,
        )
        return f"Error executing command: {str(e)}"


def _consolidated_jsonl(
    capture_ids: Optional[List[str]],
    max_captures: int,
    max_bytes: int,
) -> Dict[str, Any]:
    """Compatibility wrapper around the engine's consolidation implementation."""
    return _active_engine().consolidate(capture_ids, max_captures, max_bytes)


@bind_mcp_tool(
    "consolidate_captures",
    legacy_error_code="consolidate_captures_failed",
    response_fitter=fit_capture_response,
)
@register_tool(
    "consolidate_captures",
    "capture",
    result_policy="structured_envelope",
    payload_model=PAYLOAD_CONTRACTS["consolidate_captures"],
    payload_schema_version=PAYLOAD_SCHEMA_VERSIONS["consolidate_captures"],
)
@_instrument_tool("consolidate_captures")
def consolidate_captures(
    capture_ids: Optional[List[str]] = None,
    label: str = "consolidated captures",
    max_captures: int = 25,
    max_bytes: Optional[int] = None,
) -> str:
    """Create one bounded, searchable JSON capture from multiple captures.

    The consolidated capture keeps source capture IDs and source line numbers.
    If records do not fit, the complete source captures remain available through
    their original IDs until normal LRU eviction. The operation fails if the
    consolidated capture cannot be admitted while retaining those sources.
    """
    try:
        if max_captures > CONSOLIDATION_MAX_CAPTURES:
            return (
                f"Error consolidating captures: max_captures must be at most "
                f"{CONSOLIDATION_MAX_CAPTURES}"
            )
        if capture_ids is not None:
            if not isinstance(capture_ids, list):
                return (
                    "Error consolidating captures: capture_ids must be a list or null"
                )
            if len(capture_ids) > CONSOLIDATION_MAX_CAPTURES:
                return (
                    f"Error consolidating captures: at most "
                    f"{CONSOLIDATION_MAX_CAPTURES} capture IDs may be requested"
                )
            for capture_id in capture_ids:
                if not isinstance(capture_id, str):
                    return (
                        "Error consolidating captures: capture_ids must contain strings"
                    )
                if len(capture_id.encode("utf-8")) > CONSOLIDATION_CAPTURE_ID_MAX_BYTES:
                    return "Error consolidating captures: capture ID exceeds the 256-byte limit"
        active_engine = _active_engine()
        result = active_engine.consolidate(capture_ids, max_captures, max_bytes)
        capture, summary = active_engine.ingest_with_summary(
            result["content"],
            label=label,
            content_type="text",
            source="consolidated",
            protected_capture_ids=result["source_capture_ids"],
        )
        payload = summary_payload(summary)
        payload.update(
            {
                "source_capture_ids": result["source_capture_ids"],
                "requested_capture_count": result["requested_capture_count"],
                "selected_capture_count": result["selected_capture_count"],
                "source_count": result["source_count"],
                "record_count": result["record_count"],
                "omitted_record_count": result["omitted_record_count"],
                "missing_capture_ids": result["missing_capture_ids"],
                "next_steps": {
                    "search": f"search_capture(query='...', capture_id='{capture.capture_id}')",
                    "slice": f"get_capture_slice(start_line=..., end_line=..., capture_id='{capture.capture_id}')",
                    "source_detail": "Use the original source capture IDs for complete omitted records.",
                },
            }
        )
        return json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
    except Exception as exc:
        log_event(
            LOGGER,
            logging.ERROR,
            "capture_consolidation_failed",
            error_type=type(exc).__name__,
        )
        message, _ = bounded_summary_text(
            str(exc),
            SUMMARY_LABEL_MAX_BYTES,
            "... [error truncated]",
        )
        return f"Error consolidating captures: {message}"
