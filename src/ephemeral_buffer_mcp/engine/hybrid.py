"""Hybrid search ranking and result assembly."""

import logging
from typing import (
    Any,
    Dict,
    Optional,
    Tuple,
)

from .. import semantic_index
from ..logging_utils import log_event
from ..semantic_index import (
    Chunk,
    SemanticBackendUnavailableError,
    SemanticIndexBudgetExceededError,
)


from .common import (
    HYBRID_LEXICAL_WEIGHT,
    LOGGER,
    MAX_SEARCH_CONTEXT_LINES,
    MAX_SEARCH_TOP_K,
    SEARCH_MATCH_CONTEXT_MAX_BYTES,
    SEARCH_MATCH_SNIPPET_MAX_BYTES,
    SEARCH_MODES,
    SEARCH_SNIPPET_MAX_BYTES,
    SEARCH_SNIPPET_TRUNCATION_MARKER,
    _CaptureState,
    _bounded_join_lines,
    _bounded_preview,
    _fts5_tokens,
)


class HybridSearchMixin:
    def search(
        self,
        query: str,
        mode: str = "hybrid",
        capture_id: str = "latest",
        top_k: int = 5,
        context_lines: int = 3,
        response_budget_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Performs BM25, Semantic, or Hybrid (Reciprocal Rank Fusion) search across the capture.
        """
        if mode not in SEARCH_MODES:
            return {
                "status": "error",
                "error_code": "unsupported_search_mode",
                "message": f"Unsupported search mode '{mode}'. Choose one of: {', '.join(SEARCH_MODES)}.",
            }
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            return {
                "status": "error",
                "error_code": "invalid_top_k",
                "message": "top_k must be at least 1.",
            }
        if top_k > MAX_SEARCH_TOP_K:
            return {
                "status": "error",
                "error_code": "top_k_limit_exceeded",
                "message": f"top_k must not exceed {MAX_SEARCH_TOP_K}.",
            }
        if (
            isinstance(context_lines, bool)
            or not isinstance(context_lines, int)
            or context_lines < 0
        ):
            return {
                "status": "error",
                "error_code": "invalid_context_lines",
                "message": "context_lines must be non-negative.",
            }
        if context_lines > MAX_SEARCH_CONTEXT_LINES:
            return {
                "status": "error",
                "error_code": "context_limit_exceeded",
                "message": f"context_lines must not exceed {MAX_SEARCH_CONTEXT_LINES}.",
            }
        if response_budget_bytes is not None and (
            isinstance(response_budget_bytes, bool)
            or not isinstance(response_budget_bytes, int)
            or response_budget_bytes < 1
        ):
            return {
                "status": "error",
                "error_code": "invalid_response_budget",
                "message": "response_budget_bytes must be a positive integer or null.",
            }

        capture = self._acquire_capture_reader(capture_id)
        if not capture:
            with self._lock:
                buffer_is_empty = not self._captures
            buffer_detail = (
                "Buffer is currently empty. Capture content before searching."
                if buffer_is_empty
                else (
                    "Other captures remain in the buffer. Use 'latest' or a "
                    "capture_id from the current list_captures result."
                )
            )
            return {
                "status": "error",
                "error_code": "capture_not_found",
                "message": f"No capture found for ID '{capture_id}'. {buffer_detail}",
            }

        try:
            return self._search_capture(
                capture,
                query,
                mode,
                top_k,
                context_lines,
                response_budget_bytes,
            )
        finally:
            self._release_capture_reader(capture)

    def _search_capture(
        self,
        capture: _CaptureState,
        query: str,
        mode: str,
        top_k: int,
        context_lines: int,
        response_budget_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Run search while the caller retains the capture storage lease."""

        if (
            mode in ("semantic", "hybrid")
            and not self._semantic_index.semantic_backend_available
        ):
            return {
                "status": "error",
                "error_code": "semantic_backend_unavailable",
                "message": semantic_index._SEMANTIC_INSTALL_GUIDANCE,
            }

        if capture.line_count == 0:
            self.metrics.record_search(capture.capture_id, 0)
            # No lines means no semantic windows to index, so a semantic or
            # hybrid request is trivially complete rather than pending.
            return {
                "status": "ok",
                "capture_id": capture.capture_id,
                "label": capture.label,
                "total_lines": 0,
                "mode": mode,
                "matches": [],
                "semantic_coverage": "complete"
                if mode in ("semantic", "hybrid")
                else "not-requested",
                "message": "Capture is empty (0 lines).",
            }

        bm25_results = []
        semantic_results = []

        if mode in ("bm25", "hybrid"):
            bm25_results = self.search_bm25(capture, query, top_k=top_k * 3)

        semantic_fallback = None
        semantic_coverage = "not-requested"
        if mode in ("semantic", "hybrid"):
            semantic_coverage = "complete"
            try:
                # Hybrid has lexical results to fall back on, so it waits only
                # up to the budget; semantic mode has nothing else to return
                # and waits for the index.
                if mode == "hybrid":
                    index_state = self._semantic_index.await_semantic_index(
                        capture, self._semantic_index.config.semantic_wait_seconds
                    )
                else:
                    index_state = self._semantic_index.await_semantic_index(capture)
                if index_state == "ready":
                    semantic_results = self.search_semantic(
                        capture, query, top_k=top_k * 3
                    )
                else:
                    semantic_coverage = "pending"
                    self.metrics.record_semantic_search("pending_hybrid_responses")
                    log_event(
                        LOGGER,
                        logging.INFO,
                        "hybrid_search_semantic_pending",
                        capture_id=capture.capture_id,
                        line_count=capture.line_count,
                        wait_seconds=self._semantic_index.config.semantic_wait_seconds,
                    )
            except SemanticIndexBudgetExceededError as exc:
                semantic_fallback = type(exc).__name__
                semantic_coverage = "unavailable"
                self.metrics.record_semantic_search("semantic_fallbacks")
                if mode == "semantic":
                    bm25_results = self.search_bm25(capture, query, top_k=top_k * 3)
                log_event(
                    LOGGER,
                    logging.INFO,
                    "semantic_search_budget_fallback",
                    capture_id=capture.capture_id,
                    error_type=semantic_fallback,
                )
            except SemanticBackendUnavailableError:
                self._semantic_index.semantic_backend_available = False
                return {
                    "status": "error",
                    "error_code": "semantic_backend_unavailable",
                    "message": semantic_index._SEMANTIC_INSTALL_GUIDANCE,
                }
            except Exception as exc:
                if mode == "semantic":
                    raise
                semantic_fallback = type(exc).__name__
                semantic_coverage = "unavailable"
                self.metrics.record_semantic_search("semantic_fallbacks")
                log_event(
                    LOGGER,
                    logging.WARNING,
                    "hybrid_search_lexical_fallback",
                    error_type=semantic_fallback,
                )

        # Lexical and semantic hits come from different chunk grids, so fusion
        # happens in line space: a semantic hit boosts lexical windows whose
        # first line it contains. With overlapping semantic windows, the first
        # ranked matching window owns each lexical boost. A semantic hit stands
        # on its own only when no lexical windows belong to it.
        k_const = 60.0
        candidates: Dict[Tuple[str, int], Dict[str, Any]] = {}

        def add_candidate(index: str, chunk: Chunk, score: float) -> None:
            key = (index, chunk.chunk_id)
            entry = candidates.get(key)
            if entry is None:
                candidates[key] = {"index": index, "chunk": chunk, "score": score}
            else:
                entry["score"] += score

        if mode == "bm25":
            for cid, score in bm25_results:
                add_candidate("lexical", capture.chunks[cid], score)
        elif mode == "semantic":
            if semantic_fallback:
                for cid, score in bm25_results:
                    add_candidate("lexical", capture.chunks[cid], score)
            else:
                for sid, score in semantic_results:
                    add_candidate("semantic", capture.semantic_chunks[sid], score)
        else:  # hybrid
            for rank, (cid, _) in enumerate(bm25_results):
                add_candidate(
                    "lexical",
                    capture.chunks[cid],
                    HYBRID_LEXICAL_WEIGHT / (k_const + rank + 1),
                )
            boosted_lexical_ids: set[int] = set()
            for rank, (sid, _) in enumerate(semantic_results):
                semantic_chunk = capture.semantic_chunks[sid]
                contribution = 1.0 / (k_const + rank + 1)
                members = [
                    entry
                    for entry in candidates.values()
                    if entry["index"] == "lexical"
                    and semantic_chunk.start_line
                    <= entry["chunk"].start_line
                    <= semantic_chunk.end_line
                ]
                if members:
                    for entry in members:
                        chunk_id = entry["chunk"].chunk_id
                        if chunk_id not in boosted_lexical_ids:
                            entry["score"] += contribution
                            boosted_lexical_ids.add(chunk_id)
                else:
                    add_candidate("semantic", semantic_chunk, contribution)

        # Deduplicate before applying top_k: a candidate adds nothing when its
        # matched lines overlap an earlier match's matched lines or are already
        # fully visible inside an earlier match's context.  The search backends
        # intentionally over-fetch candidates so a sliding window cannot consume
        # the result quota with duplicate context, while adjacent windows that
        # would reveal new lines are still returned.
        ranked = sorted(
            candidates.values(), key=lambda entry: entry["score"], reverse=True
        )
        lexical_query_terms = set(_fts5_tokens(query))

        matches = []
        seen_line_ranges = []
        materialization_budget = (
            None if response_budget_bytes is None else response_budget_bytes // 2
        )
        response_matches_omitted = False

        for entry in ranked:
            chunk = entry["chunk"]
            score = entry["score"]
            ctx_start = max(1, chunk.start_line - context_lines)
            ctx_end = min(capture.line_count, chunk.end_line + context_lines)

            redundant = any(
                (chunk.start_line <= core_e and core_s <= chunk.end_line)
                or (prev_s <= chunk.start_line and chunk.end_line <= prev_e)
                for core_s, core_e, prev_s, prev_e in seen_line_ranges
            )
            if redundant:
                continue

            line_count = ctx_end - ctx_start + 1
            if materialization_budget is None:
                snippet_budget = SEARCH_MATCH_SNIPPET_MAX_BYTES
                context_budget = SEARCH_MATCH_CONTEXT_MAX_BYTES
                per_line_budget = SEARCH_SNIPPET_MAX_BYTES
            else:
                # The MCP response contains structured data and rendered text.
                # Reserve half of the wire budget for those two copies plus
                # metadata, and stop before constructing another raw context
                # when the remaining construction allowance is too small.
                if materialization_budget < 2 * line_count + 128:
                    response_matches_omitted = True
                    break
                snippet_budget = min(
                    SEARCH_MATCH_SNIPPET_MAX_BYTES,
                    materialization_budget // 2,
                )
                context_budget = min(
                    SEARCH_MATCH_CONTEXT_MAX_BYTES,
                    materialization_budget - snippet_budget,
                )
                if snippet_budget < 2 * line_count or context_budget < 64:
                    response_matches_omitted = True
                    break
                per_line_budget = max(1, (snippet_budget - line_count) // line_count)

            lines_with_numbers = []
            matched_line_numbers = []
            if entry["index"] == "lexical" and lexical_query_terms:
                matched_line_numbers = [
                    line_no
                    for line_no in range(chunk.start_line, chunk.end_line + 1)
                    if lexical_query_terms.intersection(
                        _fts5_tokens(capture.raw_lines[line_no - 1])
                    )
                ]
            matched_line_set = set(matched_line_numbers)
            for line_no in range(ctx_start, ctx_end + 1):
                raw = capture.raw_lines[line_no - 1]
                is_match_core = chunk.start_line <= line_no <= chunk.end_line
                prefix = (
                    ">>"
                    if line_no in matched_line_set
                    else ">"
                    if is_match_core
                    else " "
                )
                lines_with_numbers.append(
                    _bounded_preview(
                        f"{prefix} {line_no:5d} | {raw}",
                        max_bytes=per_line_budget,
                        marker=SEARCH_SNIPPET_TRUNCATION_MARKER,
                    )
                )
            snippet, snippet_truncated = _bounded_join_lines(
                lines_with_numbers,
                snippet_budget,
                "... [snippet truncated; use get_capture_slice for full content] ...",
            )
            raw_context, context_truncated = _bounded_join_lines(
                capture.raw_lines[ctx_start - 1 : ctx_end],
                context_budget,
                "... [raw context truncated; use get_capture_slice for full content] ...",
            )
            seen_line_ranges.append(
                (chunk.start_line, chunk.end_line, ctx_start, ctx_end)
            )
            matches.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "chunk_index": entry["index"],
                    "score": round(score, 4),
                    "matched_range": f"L{chunk.start_line}-L{chunk.end_line}",
                    "matched_line_numbers": matched_line_numbers,
                    "context_range": f"L{ctx_start}-L{ctx_end}",
                    "context_start_line": ctx_start,
                    "context_end_line": ctx_end,
                    "context": raw_context,
                    "context_truncated": context_truncated,
                    "snippet": snippet,
                    "snippet_truncated": snippet_truncated,
                }
            )
            if materialization_budget is not None:
                # Debit the materialized strings rather than their maximum
                # allowances so short matches do not consume unused budget.
                materialization_budget -= (
                    len(snippet.encode("utf-8"))
                    + len(raw_context.encode("utf-8"))
                    + 256
                )
            if len(matches) >= top_k:
                break

        self.metrics.record_search(capture.capture_id, len(matches))
        result = {
            "status": "ok",
            "capture_id": capture.capture_id,
            "label": capture.label,
            "total_lines": capture.line_count,
            "mode": mode,
            "query": query,
            "match_count": len(matches),
            "matches": matches,
            "semantic_coverage": semantic_coverage,
            "response_matches_omitted": response_matches_omitted,
        }
        if semantic_fallback:
            result["semantic_fallback"] = semantic_fallback
            if mode == "semantic":
                result["message"] = (
                    "Semantic indexing exceeded its work budget; returning BM25 results."
                )
        if semantic_coverage == "pending":
            result["semantic_index_state"] = capture.semantic_index_state
            result["semantic_wait_seconds"] = (
                self._semantic_index.config.semantic_wait_seconds
            )
            result["message"] = (
                "Semantic index still building for this capture; results are lexical "
                "(BM25) only. Repeat the search for hybrid ranking."
            )
        return result
