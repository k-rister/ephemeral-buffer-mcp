"""Neutral response budgets and shared result-fitting policy."""

from __future__ import annotations

from dataclasses import dataclass
from .response_formatting import truncate_utf8_with_marker
from .tool_response import (
    ToolResponseEnvelope,
    compact_tool_text,
    neutral_result_bytes,
    ResponseMeasurer,
)

EXECUTION_OUTPUT_MAX_BYTES = 64 * 1024
TOOL_RESULT_MAX_BYTES = 64 * 1024
TOOL_RESULT_OVERHEAD_BYTES = 1024
TOOL_REQUEST_ID_MAX_BYTES = 256
TOOL_RESULT_EFFECTIVE_MAX_BYTES = TOOL_RESULT_MAX_BYTES - TOOL_RESULT_OVERHEAD_BYTES
SEARCH_RESULT_MAX_BYTES = TOOL_RESULT_EFFECTIVE_MAX_BYTES
SEARCH_QUERY_MAX_BYTES = 1024
SEARCH_QUERY_TRUNCATION_MARKER = "... [query truncated]"
SEARCH_STRUCTURED_MATCH_MAX_BYTES = 2 * 1024
SEARCH_STRUCTURED_CONTEXT_MAX_BYTES = 1024
SEARCH_SNIPPET_TRUNCATION_MARKER = "... [snippet truncated; use the Context range above to get_capture_slice for full content]"
SEARCH_MATCHES_OMITTED_MARKER = (
    "... [Additional matches omitted; the search response reached its byte budget]"
)
SEARCH_SNIPPET_AND_MATCHES_TRUNCATION_MARKER = (
    "... [snippet truncated; Additional matches omitted. "
    "Use the Context range above to get_capture_slice for full content] "
)
SUMMARY_COMMAND_MAX_BYTES = 1024
SUMMARY_COMMAND_TRUNCATION_MARKER = "... [command truncated]"
SUMMARY_LABEL_MAX_BYTES = 1024
SUMMARY_LABEL_TRUNCATION_MARKER = "... [label truncated]"
SUMMARY_DIFF_FILE_MAP_MAX_BYTES = 8 * 1024
SUMMARY_DIFF_FILE_MAP_MAX_ENTRIES = 100

CONSOLIDATION_MAX_CAPTURES = 25
CONSOLIDATION_CAPTURE_ID_MAX_BYTES = 256


@dataclass(frozen=True)
class ResponseBudget:
    """Describe a transport result budget before protocol serialization."""

    max_bytes: int
    overhead_bytes: int = 0

    @property
    def effective_max_bytes(self) -> int:
        return max(0, self.max_bytes - self.overhead_bytes)


def fit_tool_result(
    envelope: ToolResponseEnvelope,
    max_bytes: int,
    *,
    compact_text: bool = False,
    measure: ResponseMeasurer = neutral_result_bytes,
) -> ToolResponseEnvelope:
    """Fit a structured result while preserving continuation metadata."""
    if compact_text:
        envelope = envelope.model_copy(update={"text": compact_tool_text(envelope)})
    if measure(envelope) <= max_bytes:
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
        if measure(candidate) <= max_bytes:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


class ResponseBudgetPolicy:
    """Apply one shared budget policy to neutral tool results."""

    def __init__(
        self,
        budget: ResponseBudget,
        *,
        measure: ResponseMeasurer = neutral_result_bytes,
    ) -> None:
        self.budget = budget
        self.measure = measure

    def fits(
        self,
        envelope: ToolResponseEnvelope,
        *,
        compact_text: bool = False,
    ) -> bool:
        return (
            self.measure(envelope, compact_text=compact_text)
            <= self.budget.effective_max_bytes
        )

    def fit(
        self,
        envelope: ToolResponseEnvelope,
        *,
        compact_text: bool = False,
    ) -> ToolResponseEnvelope:
        return fit_tool_result(
            envelope,
            self.budget.effective_max_bytes,
            compact_text=compact_text,
            measure=self.measure,
        )


DEFAULT_RESPONSE_BUDGET_POLICY = ResponseBudgetPolicy(
    ResponseBudget(TOOL_RESULT_MAX_BYTES, TOOL_RESULT_OVERHEAD_BYTES)
)
