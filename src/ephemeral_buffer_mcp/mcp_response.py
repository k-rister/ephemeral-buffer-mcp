"""Compatibility imports and MCP-specific result schema assembly."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any, Dict

from .schema_versions import TOOL_RESPONSE_SCHEMA_VERSION
from .response_budgets import ResponseBudget, ResponseBudgetPolicy
from .response_limits import (
    MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
    MCP_TOOL_RESPONSE_MAX_BYTES,
)
from .tool_response import (
    COMPACT_MATCH_LIMIT,
    COMPACT_MATCH_SNIPPET_MAX_BYTES,
    COMPACT_PREVIEW_MAX_BYTES,
    COMPACT_RESULT_SUMMARY_FIELDS,
    COMPACT_SLICE_CONTENT_MAX_BYTES,
    ToolErrorEnvelope,
    ToolResponseEnvelope,
    compact_tool_text,
    structured_content,
)

__all__ = [
    "COMPACT_MATCH_LIMIT",
    "COMPACT_MATCH_SNIPPET_MAX_BYTES",
    "COMPACT_PREVIEW_MAX_BYTES",
    "COMPACT_RESULT_SUMMARY_FIELDS",
    "COMPACT_SLICE_CONTENT_MAX_BYTES",
    "ToolErrorEnvelope",
    "ToolResponseEnvelope",
    "call_tool_result_bytes",
    "compact_tool_text",
    "structured_content",
    "structured_tool_output_schema",
]


def call_tool_result_bytes(
    envelope: ToolResponseEnvelope,
    *,
    compact_text: bool = False,
) -> int:
    """Measure the complete serialized MCP ``CallToolResult`` wire shape."""
    text = compact_tool_text(envelope) if compact_text else (envelope.text or "")
    result = {
        "_meta": None,
        "content": [{"type": "text", "text": text, "annotations": None, "_meta": None}],
        "structuredContent": structured_content(envelope),
        "isError": envelope.status == "error",
        "resultType": "complete",
    }
    return len(
        json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


DEFAULT_MCP_RESPONSE_BUDGET_POLICY = ResponseBudgetPolicy(
    ResponseBudget(MCP_TOOL_RESPONSE_MAX_BYTES, MCP_JSONRPC_ENVELOPE_RESERVE_BYTES),
    measure=call_tool_result_bytes,
)


def _strip_envelope_schema_titles(schema: Any) -> None:
    """Drop title metadata from generated MCP envelope schemas only."""
    if isinstance(schema, dict):
        schema.pop("title", None)
        for value in schema.values():
            _strip_envelope_schema_titles(value)
    elif isinstance(schema, list):
        for value in schema:
            _strip_envelope_schema_titles(value)


def structured_tool_output_schema(
    payload_schema: Dict[str, Any],
    payload_schema_version: int,
) -> Dict[str, Any]:
    """Describe the complete structured MCP result around one tool payload."""
    payload = deepcopy(payload_schema)
    definitions = payload.pop("$defs", {})
    error_schema = ToolErrorEnvelope.model_json_schema()
    _strip_envelope_schema_titles(error_schema)

    schema: Dict[str, Any] = {
        "additionalProperties": False,
        "properties": {
            "schema_version": {
                "const": TOOL_RESPONSE_SCHEMA_VERSION,
                "type": "integer",
            },
            "payload_schema_version": {
                "const": payload_schema_version,
                "type": "integer",
            },
            "status": {
                "enum": ["ok", "error"],
                "type": "string",
            },
            "data": {
                "anyOf": [
                    {
                        "additionalProperties": False,
                        "maxProperties": 0,
                        "type": "object",
                    },
                ],
            },
            "error": {
                "anyOf": [error_schema, {"type": "null"}],
            },
            "truncated": {"type": "boolean"},
            "next_cursor": {
                "anyOf": [{"type": "string"}, {"type": "null"}],
            },
        },
        "required": [
            "schema_version",
            "payload_schema_version",
            "status",
            "data",
            "error",
            "truncated",
            "next_cursor",
        ],
        "type": "object",
    }
    _strip_envelope_schema_titles(schema)
    schema["properties"]["data"]["anyOf"].insert(0, payload)
    if definitions:
        schema["$defs"] = definitions
    return schema
