"""Lexical indexing and BM25 search."""

import logging
import sqlite3
from collections import Counter
from typing import (
    List,
    Tuple,
)

from ..logging_utils import log_event


from .common import (
    LOGGER,
    _CaptureState,
    _fallback_tokens,
    _fts5_tokens,
    synchronized,
)


class LexicalSearchMixin:
    @synchronized
    def search_bm25(
        self, capture: _CaptureState, query: str, top_k: int = 10
    ) -> List[Tuple[int, float]]:
        """
        Search using SQLite FTS5 BM25. Query punctuation is treated as a
        separator; terms are combined with OR. Returns (chunk_id, score).
        """
        if not capture.chunks:
            return []

        # FTS5 syntax is intentionally not exposed: regex-like characters,
        # quotes, and operators are treated as punctuation rather than query
        # language. This keeps keyword search predictable and injection-safe.
        tokens = _fts5_tokens(query)
        if not tokens:
            return []

        fts_query = " OR ".join(f'"{t}"' for t in tokens)

        if not capture.fts_conn:
            return self._search_lexical_fallback(capture, tokens, top_k)

        cur = capture.fts_conn.cursor()
        try:
            cur.execute(
                """
                SELECT chunk_id, bm25(chunks_fts) as score
                FROM chunks_fts
                WHERE chunks_fts MATCH ?
                ORDER BY score ASC
                LIMIT ?
            """,
                (fts_query, top_k),
            )
            results = cur.fetchall()
            return [(int(row[0]), -float(row[1])) for row in results]
        except sqlite3.OperationalError as exc:
            log_event(
                LOGGER,
                logging.WARNING,
                "bm25_search_sqlite_failed",
                capture_id=capture.capture_id,
                error_type=type(exc).__name__,
            )
            return self._search_lexical_fallback(capture, tokens, top_k)

    @staticmethod
    def _search_lexical_fallback(
        capture: _CaptureState, tokens: List[str], top_k: int
    ) -> List[Tuple[int, float]]:
        """Search chunks with complete token matching when SQLite lacks FTS5."""
        query_terms = set(tokens)
        ranked: List[Tuple[int, float]] = []
        for chunk in capture.chunks:
            chunk_terms = Counter(_fallback_tokens(chunk.text))
            matched_terms = query_terms.intersection(chunk_terms)
            if not matched_terms:
                continue
            score = sum(chunk_terms[term] for term in matched_terms) / max(
                sum(chunk_terms.values()), 1
            )
            ranked.append((chunk.chunk_id, score))
        ranked.sort(key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]
