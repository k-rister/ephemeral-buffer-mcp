"""Configuration domain handlers."""

import inspect
import json

from ..config import runtime_index_budget_adjustment_enabled
from ._context import active_engine as _active_engine
from .execution_responses import _execution_error_json
from .instrumentation import _instrument_tool
from .registry import register_tool


@register_tool(
    "set_semantic_index_budget", "configuration", result_policy="legacy_text"
)
@_instrument_tool("set_semantic_index_budget")
def set_semantic_index_budget(
    max_indexed_chunks: int,
    __invocation_mode: str = "direct",
) -> str:
    """Adjust the session's lexical BM25 chunk budget when explicitly enabled."""
    if not runtime_index_budget_adjustment_enabled():
        mcp_message = (
            "runtime lexical-index budget adjustment is disabled; set "
            "EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET=1 for this adjustment request to enable it."
        )
        direct_message = (
            "runtime semantic-index budget adjustment is disabled; set "
            "EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET=1 for this adjustment request to enable it."
        )
        if __invocation_mode == "mcp":
            return _execution_error_json("index_budget_disabled", mcp_message)
        return f"Error: {direct_message}"
    try:
        return json.dumps(
            _active_engine().set_max_indexed_chunks(max_indexed_chunks), sort_keys=True
        )
    except (TypeError, ValueError) as exc:
        if __invocation_mode == "mcp":
            return _execution_error_json("invalid_index_budget", str(exc))
        return f"Error adjusting semantic-index budget: {exc}"


_set_semantic_index_budget_signature = inspect.signature(set_semantic_index_budget)
set_semantic_index_budget.__signature__ = _set_semantic_index_budget_signature.replace(
    parameters=tuple(
        parameter
        for parameter in _set_semantic_index_budget_signature.parameters.values()
        if parameter.name != "__invocation_mode"
    )
)
