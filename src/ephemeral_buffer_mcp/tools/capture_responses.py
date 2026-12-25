"""Capture response helpers used by capture and lifecycle tool handlers."""

from __future__ import annotations

import json
from typing import Any, Dict

from ..tool_response import ToolErrorEnvelope, ToolResponseEnvelope
from .formatting import bounded_summary_text
from .request_context import current_request_context

_SUMMARY_DEFAULTS: Dict[str, Any] = {
    "schema_version": 1,
    "capture_id": "",
    "label": "",
    "label_truncated": False,
    "source": "capture",
    "status": "captured",
    "partial": False,
    "content_type": "text",
    "timestamp": None,
    "duration_ms": None,
    "exit_code": None,
    "timed_out": False,
    "total_lines": 0,
    "byte_size": 0,
    "original_byte_size": None,
    "estimated_tokens": None,
    "original_estimated_tokens": None,
    "truncated": False,
    "signals": {},
    "errors": [],
    "warnings": [],
    "structured_metrics": {},
    "evicted_captures": [],
    "evicted_captures_omitted": 0,
    "retrieval": {},
}

_COMMAND_KEYS = (
    "command",
    "command_truncated",
    "command_cancelled",
    "command_status",
    "capture_status",
    "cleanup_confirmed",
)

_CONSOLIDATION_KEYS = (
    "source_capture_ids",
    "requested_capture_count",
    "selected_capture_count",
    "source_count",
    "record_count",
    "omitted_record_count",
    "missing_capture_ids",
    "next_steps",
)


def _compact_summary_payload(
    payload: Dict[str, Any],
    *,
    preserve_details: bool = True,
) -> Dict[str, Any]:
    compact = {
        key: payload.get(key, default) for key, default in _SUMMARY_DEFAULTS.items()
    }
    compact["response_truncated"] = True
    if preserve_details:
        return compact

    evicted_captures = payload.get("evicted_captures", [])
    evicted_omitted = payload.get("evicted_captures_omitted", 0)
    evicted_count = len(evicted_captures) if isinstance(evicted_captures, list) else 0
    if type(evicted_omitted) is not int or evicted_omitted < 0:
        evicted_omitted = 0
    compact.update(
        {
            "signals": {},
            "errors": [],
            "warnings": [],
            "structured_metrics": {},
            "evicted_captures": [],
            "evicted_captures_omitted": evicted_omitted + evicted_count,
        }
    )
    return compact


def _summary_compact_candidates(payload: Dict[str, Any]) -> list[Dict[str, Any]]:
    first = _compact_summary_payload(payload)
    second = dict(first)
    second["structured_metrics"] = {}
    third = _compact_summary_payload(payload, preserve_details=False)
    return [first, second, third]


def _command_compact_candidates(payload: Dict[str, Any]) -> list[Dict[str, Any]]:
    candidates = []
    for candidate in _summary_compact_candidates(payload):
        candidate.update({key: payload[key] for key in _COMMAND_KEYS if key in payload})
        candidates.append(candidate)
    return candidates


def _consolidation_compact_candidates(
    payload: Dict[str, Any],
) -> list[Dict[str, Any]]:
    base_candidates = []
    for candidate in _summary_compact_candidates(payload):
        candidate.update(
            {key: payload[key] for key in _CONSOLIDATION_KEYS if key in payload}
        )
        candidate["source_capture_ids_omitted"] = 0
        candidate["missing_capture_ids_omitted"] = 0
        base_candidates.append(candidate)

    source_ids = payload.get("source_capture_ids", [])
    missing_ids = payload.get("missing_capture_ids", [])
    source_ids = source_ids if isinstance(source_ids, list) else []
    missing_ids = missing_ids if isinstance(missing_ids, list) else []

    without_missing = []
    for candidate in base_candidates:
        compact = dict(candidate)
        compact["missing_capture_ids"] = []
        compact["missing_capture_ids_omitted"] = len(missing_ids)
        without_missing.append(compact)

    candidates = [*base_candidates, *without_missing]
    for retained_count in (12, 6, 0):
        compact = dict(without_missing[-1])
        retained_source_ids = source_ids[:retained_count]
        compact["source_capture_ids"] = retained_source_ids
        compact["source_capture_ids_omitted"] = len(source_ids) - len(
            retained_source_ids
        )
        candidates.append(compact)
    return candidates


def _clear_compact_candidates(payload: Dict[str, Any]) -> list[Dict[str, Any]]:
    message, _ = bounded_summary_text(
        str(payload.get("message", "")),
        512,
        "... [message truncated]",
    )
    return [{"message": message, "response_truncated": True}]


def _capture_compact_candidates(
    tool_name: str,
    payload: Dict[str, Any],
) -> list[Dict[str, Any]]:
    """Return typed capture summaries ordered from richest to smallest."""
    if tool_name in {"capture_text", "capture_file"}:
        return _summary_compact_candidates(payload)
    if tool_name == "execute_and_capture":
        return _command_compact_candidates(payload)
    if tool_name == "consolidate_captures":
        return _consolidation_compact_candidates(payload)
    if tool_name == "clear_captures":
        return _clear_compact_candidates(payload)
    return []


def _capture_identity_details(payload: Dict[str, Any]) -> Dict[str, Any]:
    details: Dict[str, Any] = {}
    for key in ("capture_id", "command_status"):
        value = payload.get(key)
        if isinstance(value, str):
            details[key] = value
    for key in (
        "exit_code",
        "requested_capture_count",
        "selected_capture_count",
        "source_count",
        "record_count",
        "omitted_record_count",
    ):
        value = payload.get(key)
        if type(value) is int:
            details[key] = value
    for key in ("timed_out", "command_cancelled", "cleanup_confirmed"):
        value = payload.get(key)
        if isinstance(value, bool):
            details[key] = value
    for key in ("source_capture_ids", "missing_capture_ids"):
        value = payload.get(key)
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            details[key] = value
    return details


def _compact_capture_error_response(
    response: ToolResponseEnvelope,
) -> ToolResponseEnvelope:
    """Replace an oversized capture result with a small typed error."""
    payload = response.data if isinstance(response.data, dict) else {}
    details = dict(response.error.details or {}) if response.error is not None else {}
    details.update(_capture_identity_details(payload))
    if response.next_cursor is not None:
        details["next_cursor"] = response.next_cursor
    code = response.error.code if response.error is not None else "response_too_large"
    message = (
        response.error.message
        if response.error is not None
        else "Capture response exceeds the tool result byte budget."
    )
    message, _ = bounded_summary_text(
        message,
        512,
        "... [message truncated]",
    )
    error_payload = {"code": code, "message": message}
    if details:
        error_payload["details"] = details
    data = {"status": "error", "error": error_payload}
    text = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return response.model_copy(
        update={
            "status": "error",
            "data": data,
            "error": ToolErrorEnvelope(
                code=code,
                message=message,
                details=details or None,
            ),
            "text": text,
            "truncated": True,
        }
    )


def _candidate_response(
    response: ToolResponseEnvelope,
    payload: Dict[str, Any],
) -> ToolResponseEnvelope:
    text = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return response.model_copy(
        update={"data": payload, "text": text, "truncated": True}
    )


def fit_capture_response(
    tool_name: str,
    response: ToolResponseEnvelope,
) -> ToolResponseEnvelope:
    """Fit a typed capture result before generic transport truncation runs."""
    context = current_request_context()
    policy = context.response_budget_policy
    if policy.fits(response, compact_text=context.compact_text):
        return response

    if response.status == "ok":
        for payload in _capture_compact_candidates(tool_name, response.data):
            candidate = _candidate_response(response, payload)
            if policy.fits(candidate, compact_text=context.compact_text):
                return candidate

    compact_error = _compact_capture_error_response(response)
    if policy.fits(compact_error, compact_text=context.compact_text):
        return compact_error

    fallback_payload = {
        "status": "error",
        "error": {
            "code": "response_too_large",
            "message": "Capture response exceeds the tool result byte budget.",
        },
    }
    fallback_text = json.dumps(
        fallback_payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return response.model_copy(
        update={
            "status": "error",
            "data": fallback_payload,
            "error": ToolErrorEnvelope(
                code="response_too_large",
                message=fallback_payload["error"]["message"],
            ),
            "text": fallback_text,
            "truncated": True,
        }
    )
