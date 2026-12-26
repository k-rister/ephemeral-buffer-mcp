"""Capture storage, retrieval, lifecycle, and statistics."""

import base64
import binascii
import copy
import hashlib
import hmac
import json
import logging
import math
import secrets
import sqlite3
import threading
import time
import uuid
from collections import OrderedDict
from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Tuple,
)

from .. import semantic_index
from ..admission import admission_snapshot
from ..config import (
    SettingsSnapshot,
    load_settings,
)
from ..logging_utils import log_event
from ..metrics import (
    CAPTURE_REJECTION_REASONS,
    CAPTURE_REMOVAL_REASONS,
    LocalMetrics,
)
from ..schema_versions import (
    CAPTURE_SUMMARY_SCHEMA_VERSION,
    CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
)
from ..semantic_index import (
    Chunk,
    SemanticIndexBudgetExceededError,
    SemanticIndexConfig,
    SemanticIndexCoordinator,
    _embedding_nbytes,
)


from .common import (
    CAPTURE_SLICE_SEGMENT_MAX_BYTES,
    CaptureDiagnostics,
    CaptureView,
    LOGGER,
    MAX_CAPTURE_EVICTION_DETAILS,
    MAX_CAPTURE_LIST_LIMIT,
    MAX_CAPTURE_SLICE_CONTENT_BYTES,
    _CaptureState,
    _bounded_preview,
    _capture_execution_status,
    _freeze_public_value,
    _fts5_tokens,
    _signal_details,
    detect_content_type,
    detect_signals,
    estimate_tokens_from_bytes,
    normalize_structured_metrics,
    process_rss_bytes,
    sqlite_fts5_available,
    synchronized,
)


class CaptureStorageMixin:
    def __init__(
        self,
        max_captures: Optional[int] = None,
        max_buffer_bytes: Optional[int] = None,
        max_indexed_chunks: Optional[int] = None,
        embedding_model_name: Optional[str] = None,
        embedding_cache_path: Optional[str] = None,
        embedding_warmup: Optional[bool] = None,
        embedding_threads: Optional[int] = None,
        embedding_batch_size: Optional[int] = None,
        embedding_max_batch_tokens: Optional[int] = None,
        embedding_cpu_mem_arena_enabled: Optional[bool] = None,
        semantic_max_index_input_bytes: Optional[int] = None,
        metrics: Optional[LocalMetrics] = None,
        semantic_prefetch: Optional[bool] = None,
        semantic_prefetch_workers: Optional[int] = None,
        semantic_chunk_lines: Optional[int] = None,
        semantic_chunk_bytes: Optional[int] = None,
        semantic_chunk_overlap: Optional[int] = None,
        semantic_wait_seconds: Optional[float] = None,
        settings: Optional[SettingsSnapshot] = None,
    ):
        settings = settings or load_settings()
        max_captures = (
            settings.max_captures.value if max_captures is None else max_captures
        )
        max_buffer_bytes = (
            settings.max_buffer_bytes.value
            if max_buffer_bytes is None
            else max_buffer_bytes
        )
        self._lock = threading.RLock()
        self._slice_cursor_secret = secrets.token_bytes(32)
        if max_captures < 1:
            raise ValueError("max_captures must be at least 1")
        if max_buffer_bytes < 1:
            raise ValueError("max_buffer_bytes must be at least 1")
        self.max_indexed_chunks = (
            settings.max_indexed_chunks.value
            if max_indexed_chunks is None
            else max_indexed_chunks
        )
        if self.max_indexed_chunks < 1:
            raise ValueError("max_indexed_chunks must be at least 1")
        self.max_captures = max_captures
        self.max_buffer_bytes = max_buffer_bytes
        self._captures: Dict[str, _CaptureState] = {}
        self.capture_order: OrderedDict[str, None] = OrderedDict()
        self.session_id = uuid.uuid4().hex
        self._total_bytes = 0
        self._indexed_chunks = 0
        self._deferred_storage_capture_count = 0
        self._deferred_storage_readers = 0
        self._deferred_storage_bytes = 0
        self._last_index_budget_adjustment = {
            "status": "startup",
            "previous": self.max_indexed_chunks,
            "effective": self.max_indexed_chunks,
            "evicted_captures": 0,
            "evicted_capture_details": [],
            "evicted_capture_details_omitted": 0,
        }
        self._next_id = 1
        self._next_capture_sequence = 1
        self.lexical_backend = "fts5" if sqlite_fts5_available() else "python-fallback"

        resolved_embedding_model_name = (
            embedding_model_name or settings.embedding_model_name.value
        )
        resolved_embedding_threads = (
            settings.embedding_threads.value
            if embedding_threads is None
            else embedding_threads
        )
        if resolved_embedding_threads is not None and resolved_embedding_threads < 1:
            raise ValueError("embedding_threads must be at least 1")
        resolved_embedding_batch_size = (
            settings.embedding_batch_size.value
            if embedding_batch_size is None
            else embedding_batch_size
        )
        if resolved_embedding_batch_size < 1:
            raise ValueError("embedding_batch_size must be at least 1")
        resolved_embedding_max_batch_tokens = (
            settings.embedding_max_batch_tokens.value
            if embedding_max_batch_tokens is None
            else embedding_max_batch_tokens
        )
        if resolved_embedding_max_batch_tokens < 1:
            raise ValueError("embedding_max_batch_tokens must be at least 1")
        resolved_embedding_cpu_mem_arena_enabled = (
            settings.embedding_cpu_mem_arena_enabled.value
            if embedding_cpu_mem_arena_enabled is None
            else embedding_cpu_mem_arena_enabled
        )
        resolved_semantic_max_index_input_bytes = (
            settings.semantic_max_index_input_bytes.value
            if semantic_max_index_input_bytes is None
            else semantic_max_index_input_bytes
        )
        if resolved_semantic_max_index_input_bytes < 1:
            raise ValueError("semantic_max_index_input_bytes must be at least 1")
        resolved_semantic_chunk_lines = (
            settings.semantic_chunk_lines.value
            if semantic_chunk_lines is None
            else semantic_chunk_lines
        )
        resolved_semantic_chunk_bytes = (
            settings.semantic_chunk_bytes.value
            if semantic_chunk_bytes is None
            else semantic_chunk_bytes
        )
        resolved_semantic_chunk_overlap = (
            settings.semantic_chunk_overlap.value
            if semantic_chunk_overlap is None
            else semantic_chunk_overlap
        )
        if resolved_semantic_chunk_lines < 1:
            raise ValueError("semantic_chunk_lines must be at least 1")
        if resolved_semantic_chunk_bytes < 1:
            raise ValueError("semantic_chunk_bytes must be at least 1")
        if not 0 <= resolved_semantic_chunk_overlap < resolved_semantic_chunk_lines:
            raise ValueError(
                "semantic_chunk_overlap must be non-negative and smaller than semantic_chunk_lines"
            )
        resolved_embedding_cache_path = (
            embedding_cache_path or settings.embedding_cache_dir.value
        )
        semantic_backend_available = semantic_index._semantic_dependencies_available()
        resolved_embedding_warmup_enabled = (
            settings.embedding_warmup_enabled.value
            if embedding_warmup is None
            else embedding_warmup
        )
        embedding_warmup_state = (
            "not-started"
            if resolved_embedding_warmup_enabled and semantic_backend_available
            else "unavailable"
            if resolved_embedding_warmup_enabled
            else "disabled"
        )
        self.metrics = metrics or LocalMetrics(enabled=False)
        self._capture_removals_by_reason = dict.fromkeys(CAPTURE_REMOVAL_REASONS, 0)
        self._capture_rejections_by_reason = dict.fromkeys(CAPTURE_REJECTION_REASONS, 0)
        self._metrics_snapshot_callback: Optional[Callable[[], None]] = None
        self._metrics_snapshot_pending = False
        resolved_semantic_prefetch_enabled = (
            settings.semantic_prefetch_enabled.value
            if semantic_prefetch is None
            else semantic_prefetch
        )
        resolved_semantic_prefetch_workers = (
            settings.semantic_prefetch_workers.value
            if semantic_prefetch_workers is None
            else semantic_prefetch_workers
        )
        if resolved_semantic_prefetch_workers < 1:
            raise ValueError("semantic_prefetch_workers must be at least 1")
        resolved_semantic_wait_seconds = (
            settings.semantic_wait_seconds.value
            if semantic_wait_seconds is None
            else semantic_wait_seconds
        )
        if (
            math.isnan(resolved_semantic_wait_seconds)
            or resolved_semantic_wait_seconds < 0
        ):
            raise ValueError("semantic_wait_seconds must be non-negative")
        semantic_config = SemanticIndexConfig(
            embedding_model_name=resolved_embedding_model_name,
            embedding_cache_path=resolved_embedding_cache_path,
            embedding_threads=resolved_embedding_threads,
            embedding_batch_size=resolved_embedding_batch_size,
            embedding_max_batch_tokens=resolved_embedding_max_batch_tokens,
            embedding_cpu_mem_arena_enabled=resolved_embedding_cpu_mem_arena_enabled,
            semantic_max_index_input_bytes=resolved_semantic_max_index_input_bytes,
            semantic_chunk_lines=resolved_semantic_chunk_lines,
            semantic_chunk_bytes=resolved_semantic_chunk_bytes,
            semantic_chunk_overlap=resolved_semantic_chunk_overlap,
            embedding_warmup_enabled=resolved_embedding_warmup_enabled,
            semantic_prefetch_enabled=resolved_semantic_prefetch_enabled,
            semantic_prefetch_workers=resolved_semantic_prefetch_workers,
            semantic_wait_seconds=resolved_semantic_wait_seconds,
        )
        self._semantic_index = SemanticIndexCoordinator(
            lock=self._lock,
            metrics=self.metrics,
            capture_store=self,
            mark_metrics_snapshot_pending=self._mark_metrics_snapshot_pending,
            flush_metrics_snapshot=self._flush_metrics_snapshot,
            config=semantic_config,
            semantic_backend_available=semantic_backend_available,
            embedding_warmup_state=embedding_warmup_state,
            embedding_warmup_failure=None,
        )

    def set_metrics_snapshot_callback(
        self, callback: Optional[Callable[[], None]]
    ) -> None:
        """Set a best-effort callback for persisting asynchronous metric updates."""
        with self._lock:
            self._metrics_snapshot_callback = callback

    def _flush_metrics_snapshot(self) -> None:
        """Run a deferred metrics persistence callback after releasing the engine lock."""
        with self._lock:
            if not self._metrics_snapshot_pending:
                return
            self._metrics_snapshot_pending = False
            callback = self._metrics_snapshot_callback
        if callback is None:
            return
        try:
            callback()
        except Exception:
            log_event(
                LOGGER,
                logging.WARNING,
                "metrics_snapshot_callback_failed",
            )

    def _mark_metrics_snapshot_pending(self) -> None:
        """Mark that an asynchronous semantic metric update needs persistence."""
        with self._lock:
            self._metrics_snapshot_pending = True

    def get_retained_capture(self, capture_id: str) -> Optional[_CaptureState]:
        """Return the engine-owned capture for a semantic retention check."""
        return self._captures.get(capture_id)

    def _chunk_lines(
        self, lines: List[str], window_size: int = 4, step_size: int = 2
    ) -> List[Chunk]:
        """
        Creates sliding window chunks over lines with line numbers preserved.
        For short outputs (<= window_size), creates a single chunk.
        """
        if not lines:
            return []

        chunks: List[Chunk] = []
        n = len(lines)

        if n <= window_size:
            text = "\n".join(lines)
            return [Chunk(chunk_id=0, start_line=1, end_line=n, text=text)]

        chunk_idx = 0
        i = 0
        while i < n:
            end = min(i + window_size, n)
            chunk_text = "\n".join(lines[i:end])
            chunks.append(
                Chunk(
                    chunk_id=chunk_idx, start_line=i + 1, end_line=end, text=chunk_text
                )
            )
            chunk_idx += 1
            if end == n:
                break
            i += step_size

        return chunks

    @staticmethod
    def _chunk_count(line_count: int, window_size: int = 4, step_size: int = 2) -> int:
        """Return the number of sliding chunks without materializing them."""
        if line_count <= 0:
            return 0
        if line_count <= window_size:
            return 1
        return ((line_count - window_size + step_size - 1) // step_size) + 1

    def ingest(
        self,
        text: str,
        label: str = "",
        content_type: str = "auto",
        truncated: bool = False,
        original_byte_size: Optional[int] = None,
        command_exit_code: Optional[int] = None,
        timed_out: bool = False,
        protected_capture_ids: Optional[List[str]] = None,
        *,
        source: str = "capture",
        duration_ms: Optional[float] = None,
        structured_metrics: Optional[Dict[str, Any]] = None,
    ) -> CaptureView:
        """Ingest text and return a detached, read-only metadata view."""
        state = self._ingest_state(
            text,
            label=label,
            content_type=content_type,
            truncated=truncated,
            original_byte_size=original_byte_size,
            command_exit_code=command_exit_code,
            timed_out=timed_out,
            protected_capture_ids=protected_capture_ids,
            source=source,
            duration_ms=duration_ms,
            structured_metrics=structured_metrics,
        )
        return self._capture_view(state)

    def ingest_with_summary(
        self,
        text: str,
        *,
        include_previews: bool = False,
        **ingest_options: Any,
    ) -> Tuple[CaptureView, Dict[str, Any]]:
        """Ingest text and atomically retain the summary needed by a caller.

        This avoids a lookup race if another ingestion evicts the capture
        before the caller serializes its response.
        """
        state = self._ingest_state(text, **ingest_options)
        view = self._capture_view(state)
        summary = self._build_summary(state, include_previews=include_previews)
        return view, summary

    def _ingest_state(
        self,
        text: str,
        label: str = "",
        content_type: str = "auto",
        truncated: bool = False,
        original_byte_size: Optional[int] = None,
        command_exit_code: Optional[int] = None,
        timed_out: bool = False,
        protected_capture_ids: Optional[List[str]] = None,
        *,
        source: str = "capture",
        duration_ms: Optional[float] = None,
        structured_metrics: Optional[Dict[str, Any]] = None,
    ) -> _CaptureState:
        """
        Ingests text, chunks it, and builds the SQLite FTS5 BM25 index.
        Dense vector embeddings are materialized lazily when semantic
        or hybrid search first needs them. Automatically classifies content
        type (diff, log, text) and extracts structural metadata.
        """
        ingest_started = time.perf_counter()
        lines = text.splitlines()
        capture_bytes = len(text.encode("utf-8"))
        if original_byte_size is not None:
            if isinstance(original_byte_size, bool) or not isinstance(
                original_byte_size, int
            ):
                raise ValueError(
                    "original_byte_size must be a non-negative integer or null"
                )
            if original_byte_size < 0:
                raise ValueError(
                    "original_byte_size must be a non-negative integer or null"
                )
        if duration_ms is not None:
            if isinstance(duration_ms, bool) or not isinstance(
                duration_ms, (int, float)
            ):
                raise ValueError(
                    "duration_ms must be a non-negative finite number or null"
                )
            if not math.isfinite(duration_ms) or duration_ms < 0:
                raise ValueError(
                    "duration_ms must be a non-negative finite number or null"
                )
        if not isinstance(source, str) or not source:
            raise ValueError("source must be a non-empty string")
        normalized_metrics = normalize_structured_metrics(structured_metrics)
        with self._lock:
            capture_number = self._next_id
            capture_id = f"cap_{capture_number}"
            self._next_id += 1

        if not label:
            label = f"Capture #{capture_number}"

        with self._lock:
            max_buffer_bytes = self.max_buffer_bytes
        label_bytes = len(label.encode("utf-8"))
        retained_bytes = capture_bytes + label_bytes
        if retained_bytes > max_buffer_bytes:
            self._record_capture_rejection(("bytes",))
            log_event(
                LOGGER,
                logging.WARNING,
                "capture_rejected_limit",
                capture_id=capture_id,
                capture_bytes=capture_bytes,
                label_bytes=label_bytes,
                retained_bytes=retained_bytes,
                max_buffer_bytes=max_buffer_bytes,
            )
            raise ValueError(
                f"Capture content and label use {retained_bytes:,} bytes, exceeding the "
                f"{max_buffer_bytes:,}-byte buffer limit"
            )

        classified_type, diff_meta = detect_content_type(
            lines, label=label, content_type_hint=content_type
        )
        required_chunks = self._chunk_count(len(lines))
        if required_chunks > self.max_indexed_chunks:
            self._record_capture_rejection(("chunks",))
            raise ValueError(
                f"Capture requires {required_chunks:,} indexed chunks, exceeding the "
                f"{self.max_indexed_chunks:,}-chunk index budget"
            )
        chunks = self._chunk_lines(lines)
        semantic_chunks = self._semantic_index.semantic_chunk_lines(lines)

        # Semantic embeddings are materialized lazily by the first semantic or
        # hybrid search. Ingestion remains useful for fast BM25 search without
        # paying the model/indexing cost when semantic ranking is unnecessary.
        embeddings = [] if not semantic_chunks else None

        capture = _CaptureState(
            capture_id=capture_id,
            label=label,
            timestamp=time.time(),
            raw_lines=lines,
            input_byte_size=capture_bytes,
            chunks=chunks,
            semantic_chunks=semantic_chunks,
            embeddings=embeddings,
            fts_conn=None,
            content_type=classified_type,
            diff_meta=diff_meta,
            truncated=truncated,
            original_byte_size=original_byte_size,
            command_exit_code=command_exit_code,
            timed_out=timed_out,
            source=source,
            duration_ms=duration_ms,
            structured_metrics=normalized_metrics,
        )

        with self._lock:
            protected_ids = set(protected_capture_ids or [])
            missing_protected_ids = sorted(protected_ids.difference(self._captures))
            if missing_protected_ids:
                raise ValueError(
                    "Cannot admit capture while retaining unavailable source captures: "
                    + ", ".join(missing_protected_ids)
                )

            # Plan LRU eviction before mutating state. Protected captures are
            # skipped so a consolidation can never evict its own sources.
            projected_count = len(self.capture_order) + 1
            projected_bytes = self._total_bytes + capture.retained_byte_size
            projected_chunks = self._indexed_chunks + len(capture.chunks)

            def exceeded_reasons() -> Tuple[str, ...]:
                return tuple(
                    reason
                    for reason, exceeded in (
                        ("count", projected_count > self.max_captures),
                        ("bytes", projected_bytes > self.max_buffer_bytes),
                        ("chunks", projected_chunks > self.max_indexed_chunks),
                    )
                    if exceeded
                )

            for candidate_id in self.capture_order:
                if not exceeded_reasons():
                    break
                if candidate_id in protected_ids:
                    continue
                old_cap = self._captures[candidate_id]
                projected_count -= 1
                projected_bytes -= old_cap.retained_byte_size
                projected_chunks -= len(old_cap.chunks)

            if (
                projected_count > self.max_captures
                or projected_bytes > self.max_buffer_bytes
                or projected_chunks > self.max_indexed_chunks
            ):
                self._record_capture_rejection(
                    tuple(
                        reason
                        for reason, exceeded in (
                            ("bytes", projected_bytes > self.max_buffer_bytes),
                            ("chunks", projected_chunks > self.max_indexed_chunks),
                        )
                        if exceeded
                    )
                )
                raise ValueError(
                    "Cannot admit capture while retaining protected source captures "
                    f"(count={len(protected_ids)})"
                )

            if self.lexical_backend == "fts5":
                # Captures may be ingested by the CLI socket listener thread
                # and queried by the MCP thread, so allow this connection to
                # cross threads. Build the index before destructive LRU
                # eviction so an indexing failure preserves the prior capture
                # set; the preflight admission check already proved the new
                # capture fits.
                fts_conn = sqlite3.connect(":memory:", check_same_thread=False)
                cur = fts_conn.cursor()
                cur.execute(
                    "CREATE VIRTUAL TABLE chunks_fts USING fts5(chunk_id UNINDEXED, content, tokenize='unicode61')"
                )
                for chunk in capture.chunks:
                    cur.execute(
                        "INSERT INTO chunks_fts (chunk_id, content) VALUES (?, ?)",
                        (chunk.chunk_id, " ".join(_fts5_tokens(chunk.text))),
                    )
                fts_conn.commit()
                capture.fts_conn = fts_conn

            # The preflight pass proved admission can succeed. Repeat the LRU
            # selection while removing captures, retaining only bounded public
            # details instead of a second unbounded eviction plan.
            projected_count = len(self.capture_order) + 1
            projected_bytes = self._total_bytes + capture.retained_byte_size
            projected_chunks = self._indexed_chunks + len(capture.chunks)
            evicted_details: List[Tuple[str, Tuple[str, ...]]] = []
            evicted_count = 0
            while exceeded_reasons():
                evicted_id = next(
                    (
                        candidate_id
                        for candidate_id in self.capture_order
                        if candidate_id not in protected_ids
                    )
                )
                reasons = exceeded_reasons()
                old_cap = self._captures[evicted_id]
                self._evict_capture_locked(evicted_id, reasons)
                evicted_count += 1
                if len(evicted_details) < MAX_CAPTURE_EVICTION_DETAILS:
                    evicted_details.append((evicted_id, reasons))
                projected_count -= 1
                projected_bytes -= old_cap.retained_byte_size
                projected_chunks -= len(old_cap.chunks)

            capture.evicted_captures = tuple(evicted_details)
            capture.evicted_captures_omitted = evicted_count - len(evicted_details)

            if capture.duration_ms is None:
                capture.duration_ms = round(
                    (time.perf_counter() - ingest_started) * 1000, 3
                )
            capture.creation_sequence = self._next_capture_sequence
            self._next_capture_sequence += 1
            self._captures[capture_id] = capture
            self.capture_order[capture_id] = None
            self._total_bytes += capture.retained_byte_size
            self._indexed_chunks += len(capture.chunks)
            self.metrics.record_capture(capture_id)
            self.metrics.record_bytes("capture_input_bytes", capture.byte_size)
            self.metrics.record_bytes(
                "capture_retained_bytes", capture.retained_byte_size
            )
            self.metrics.record_bytes(
                "capture_original_bytes",
                capture.original_byte_size
                if capture.original_byte_size is not None
                else capture.byte_size,
            )
        self._semantic_index.schedule_semantic_prefetch(capture)
        return capture

    def _record_capture_rejection(self, reasons: Tuple[str, ...]) -> None:
        """Record fixed capacity reasons for one rejected ingestion attempt."""
        reason_names = tuple(dict.fromkeys(reasons))
        if not reason_names:
            return
        with self._lock:
            for reason in reason_names:
                self._capture_rejections_by_reason[reason] += 1
            self.metrics.record_capture_rejection(reason_names)

    def _record_capture_removal_locked(
        self,
        capture_id: str,
        capture: _CaptureState,
        reasons: Tuple[str, ...],
        *,
        event_name: str,
    ) -> None:
        """Record bounded reasons for one removed capture under ``self._lock``."""
        for reason in reasons:
            self._capture_removals_by_reason[reason] += 1
        self.metrics.record_capture_removal(reasons)
        log_event(
            LOGGER,
            logging.INFO,
            event_name,
            capture_id=capture_id,
            capture_bytes=capture.byte_size,
            label_bytes=capture.label_byte_size,
            retained_bytes=capture.retained_byte_size,
            removal_reasons=list(reasons),
        )

    def _evict_capture_locked(
        self,
        capture_id: str,
        reasons: Tuple[str, ...],
    ) -> bool:
        """Evict one capture; the caller must hold ``self._lock``."""
        self.capture_order.pop(capture_id, None)
        old_cap = self._captures.pop(capture_id, None)
        if old_cap is None:
            return False
        self._total_bytes -= old_cap.retained_byte_size
        self._indexed_chunks -= len(old_cap.chunks)
        self._record_capture_removal_locked(
            capture_id,
            old_cap,
            reasons,
            event_name="capture_evicted",
        )
        old_cap.semantic_index_state = "evicted"
        self._semantic_index.capture_removed_locked(capture_id, "evicted")
        self._close_capture_storage(old_cap)
        self.metrics.record_event("evictions")
        self.metrics.forget_capture(capture_id)
        return True

    @synchronized
    def set_max_indexed_chunks(self, new_limit: int) -> Dict[str, Any]:
        """Adjust the session index budget and evict oldest captures if needed."""
        if (
            isinstance(new_limit, bool)
            or not isinstance(new_limit, int)
            or new_limit < 1
        ):
            raise ValueError("max_indexed_chunks must be a positive integer")
        previous = self.max_indexed_chunks
        self.max_indexed_chunks = new_limit
        evicted_count = 0
        evicted_details: List[Dict[str, Any]] = []
        while self._indexed_chunks > new_limit and self.capture_order:
            candidate_id = next(iter(self.capture_order))
            if self._evict_capture_locked(candidate_id, ("budget",)):
                evicted_count += 1
                if len(evicted_details) < MAX_CAPTURE_EVICTION_DETAILS:
                    evicted_details.append(
                        {"capture_id": candidate_id, "reasons": ["budget"]}
                    )
        result = {
            "status": "unchanged" if previous == new_limit else "updated",
            "previous": previous,
            "effective": new_limit,
            "indexed_chunks": self._indexed_chunks,
            "remaining_indexed_chunks": new_limit - self._indexed_chunks,
            "evicted_captures": evicted_count,
            "evicted_capture_details": evicted_details,
            "evicted_capture_details_omitted": max(
                0, evicted_count - len(evicted_details)
            ),
        }
        self._last_index_budget_adjustment = result
        return copy.deepcopy(result)

    def _close_capture_storage(self, capture: _CaptureState) -> None:
        """Close per-capture search storage and report cleanup failures."""
        if capture.active_readers:
            if not capture.deferred_storage_tracked:
                capture.deferred_storage_tracked = True
                self._deferred_storage_capture_count += 1
                self._deferred_storage_readers += capture.active_readers
                capture.deferred_storage_accounted_bytes = capture.retained_byte_size
                if capture.embeddings is not None:
                    capture.deferred_storage_accounted_bytes += _embedding_nbytes(
                        capture.embeddings
                    )
                self._deferred_storage_bytes += capture.deferred_storage_accounted_bytes
            capture.storage_close_pending = True
            return
        if not capture.fts_conn:
            return
        try:
            capture.fts_conn.close()
            capture.fts_conn = None
        except Exception:
            log_event(
                LOGGER,
                logging.ERROR,
                "capture_storage_cleanup_failed",
                capture_id=capture.capture_id,
            )
            LOGGER.exception("capture_storage_cleanup_exception")

    def _acquire_capture_reader(self, capture_id: str) -> Optional[_CaptureState]:
        """Return a capture while retaining its storage for one search reader."""
        with self._lock:
            if not self._captures:
                return None
            if capture_id == "latest" or not capture_id:
                capture = self._captures[next(reversed(self.capture_order))]
            else:
                capture = self._captures.get(capture_id)
            if capture:
                self._touch_capture(capture.capture_id)
                capture.active_readers += 1
            return capture

    def _release_capture_reader(self, capture: _CaptureState) -> None:
        """Release a search reader and finish deferred storage cleanup."""
        with self._lock:
            capture.active_readers = max(0, capture.active_readers - 1)
            if capture.deferred_storage_tracked:
                self._deferred_storage_readers = max(
                    0, self._deferred_storage_readers - 1
                )
                if capture.active_readers == 0:
                    self._deferred_storage_capture_count = max(
                        0, self._deferred_storage_capture_count - 1
                    )
                    self._deferred_storage_bytes = max(
                        0,
                        self._deferred_storage_bytes
                        - capture.deferred_storage_accounted_bytes,
                    )
                    capture.deferred_storage_tracked = False
                    capture.deferred_storage_accounted_bytes = 0
            if capture.active_readers == 0 and capture.storage_close_pending:
                capture.storage_close_pending = False
                self._close_capture_storage(capture)

    @synchronized
    def _get_capture_state(self, capture_id: str = "latest") -> Optional[_CaptureState]:
        """Resolve engine-owned storage for internal engine operations only."""
        if not self._captures:
            return None
        if capture_id == "latest" or not capture_id:
            capture = self._captures[next(reversed(self.capture_order))]
        else:
            capture = self._captures.get(capture_id)
        if capture:
            self._touch_capture(capture.capture_id)
        return capture

    @staticmethod
    def _capture_view(capture: _CaptureState) -> CaptureView:
        """Create a detached, recursively read-only capture metadata view."""
        diff_meta = (
            _freeze_public_value(capture.diff_meta)
            if capture.diff_meta is not None
            else None
        )
        structured_metrics = _freeze_public_value(capture.structured_metrics)
        return CaptureView(
            capture_id=capture.capture_id,
            label=capture.label,
            timestamp=capture.timestamp,
            line_count=capture.line_count,
            input_byte_size=capture.input_byte_size,
            content_type=capture.content_type,
            diff_meta=diff_meta,
            truncated=capture.truncated,
            original_byte_size=capture.original_byte_size,
            command_exit_code=capture.command_exit_code,
            timed_out=capture.timed_out,
            semantic_index_state=capture.semantic_index_state,
            source=capture.source,
            duration_ms=capture.duration_ms,
            structured_metrics=structured_metrics,
            evicted_captures=capture.evicted_captures,
            evicted_captures_omitted=capture.evicted_captures_omitted,
        )

    @synchronized
    def get_capture_view(self, capture_id: str = "latest") -> Optional[CaptureView]:
        """Return immutable metadata without exposing capture storage or leases."""
        capture = self._get_capture_state(capture_id)
        return self._capture_view(capture) if capture is not None else None

    def get_capture(self, capture_id: str = "latest") -> Optional[CaptureView]:
        """Compatibility wrapper returning the supported read-only capture view.

        Callers that previously read ``raw_lines`` should use
        ``get_capture_slice``; indexing and storage fields are engine-owned.
        """
        return self.get_capture_view(capture_id)

    def index_capture(self, capture_id: str = "latest") -> str:
        """Ensure one capture's semantic index and return its supported status.

        Returns ``ready`` or ``budget_exceeded``. Other indexing failures are
        represented by the capture's ``failed`` diagnostic state.
        """
        capture = self._acquire_capture_reader(capture_id)
        if capture is None:
            return "not-found"
        try:
            if not capture.semantic_chunks:
                return "ready"
            try:
                self._semantic_index.ensure_embeddings(capture)
            except SemanticIndexBudgetExceededError:
                return "budget_exceeded"
            return (
                "ready"
                if capture.semantic_index_state == "ready"
                else capture.semantic_index_state
            )
        except Exception:
            with self._lock:
                if (
                    self._captures.get(capture.capture_id) is capture
                    and capture.embeddings is None
                ):
                    capture.semantic_index_state = "failed"
            return "failed"
        finally:
            self._release_capture_reader(capture)

    def wait_for_capture_index(
        self,
        capture_id: str = "latest",
        timeout: Optional[float] = None,
    ) -> str:
        """Wait for indexing by capture ID without exposing capture state."""
        capture = self._acquire_capture_reader(capture_id)
        if capture is None:
            return "not-found"
        try:
            return self._semantic_index.wait_for_state_index(capture, timeout)
        finally:
            self._release_capture_reader(capture)

    @synchronized
    def get_capture_diagnostics(
        self, capture_id: str = "latest"
    ) -> Optional[CaptureDiagnostics]:
        """Return stable, supported semantic-index measurements for a capture."""
        capture = self._get_capture_state(capture_id)
        if capture is None:
            return None
        semantic_input_bytes, embedding_bytes = (
            self._semantic_index.capture_diagnostics(capture)
        )
        return CaptureDiagnostics(
            capture_id=capture.capture_id,
            semantic_index_state=capture.semantic_index_state,
            lexical_chunk_count=len(capture.chunks),
            semantic_chunk_count=len(capture.semantic_chunks),
            semantic_input_bytes=semantic_input_bytes,
            retained_embedding_bytes=embedding_bytes,
        )

    def _touch_capture(self, capture_id: str) -> None:
        """Marks a capture as recently used for LRU eviction."""
        if capture_id in self.capture_order:
            self.capture_order.move_to_end(capture_id)

    def _encode_slice_cursor(
        self,
        *,
        capture_id: str,
        start_line: int,
        end_line: int,
        line: int,
        character_offset: int,
        utf8_byte_offset: int,
    ) -> str:
        payload = json.dumps(
            {
                "v": 1,
                "capture_id": capture_id,
                "start_line": start_line,
                "end_line": end_line,
                "line": line,
                "character_offset": character_offset,
                "utf8_byte_offset": utf8_byte_offset,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        signature = hmac.new(
            self._slice_cursor_secret, payload, hashlib.sha256
        ).digest()[:16]
        token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        token += "." + base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
        return token

    def _decode_slice_cursor(
        self,
        cursor: str,
        *,
        capture_id: str,
        start_line: int,
        end_line: int,
    ) -> Optional[Dict[str, Any]]:
        if not isinstance(cursor, str) or len(cursor) > 2048:
            return None
        try:
            payload_part, signature_part = cursor.split(".", 1)
            payload_bytes = base64.urlsafe_b64decode(
                payload_part + "=" * (-len(payload_part) % 4)
            )
            signature = base64.urlsafe_b64decode(
                signature_part + "=" * (-len(signature_part) % 4)
            )
            expected = hmac.new(
                self._slice_cursor_secret, payload_bytes, hashlib.sha256
            ).digest()[:16]
            if not hmac.compare_digest(signature, expected):
                return None
            payload = json.loads(payload_bytes.decode("utf-8"))
        except (
            ValueError,
            TypeError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            binascii.Error,
        ):
            return None

        if not isinstance(payload, dict):
            return None
        if (
            payload.get("v") != 1
            or payload.get("capture_id") != capture_id
            or payload.get("start_line") != start_line
            or payload.get("end_line") != end_line
        ):
            return None
        line = payload.get("line")
        character_offset = payload.get("character_offset")
        utf8_byte_offset = payload.get("utf8_byte_offset")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (line, character_offset, utf8_byte_offset)
        ):
            return None
        return payload

    def get_slice_page(
        self,
        start_line: int,
        end_line: int,
        capture_id: str = "latest",
        max_content_bytes: int = MAX_CAPTURE_SLICE_CONTENT_BYTES,
        cursor: Optional[str] = None,
        max_segment_bytes: int = CAPTURE_SLICE_SEGMENT_MAX_BYTES,
    ) -> Dict[str, Any]:
        """Build one bounded, lossless page from the retained line representation.

        Cursor offsets are zero-based UTF-8 byte offsets within a line. The token
        also carries a character offset so continuation can seek without copying or
        re-encoding a very long retained line.
        """
        if isinstance(max_content_bytes, bool) or not isinstance(
            max_content_bytes, int
        ):
            return {
                "status": "error",
                "error_code": "invalid_byte_budget",
                "message": "max_content_bytes must be an integer.",
            }
        if max_content_bytes < 4 or max_content_bytes > MAX_CAPTURE_SLICE_CONTENT_BYTES:
            return {
                "status": "error",
                "error_code": "invalid_byte_budget",
                "message": (
                    f"max_content_bytes must be between 4 and "
                    f"{MAX_CAPTURE_SLICE_CONTENT_BYTES:,}."
                ),
            }
        if (
            isinstance(max_segment_bytes, bool)
            or not isinstance(max_segment_bytes, int)
            or max_segment_bytes < 4
            or max_segment_bytes > CAPTURE_SLICE_SEGMENT_MAX_BYTES
        ):
            return {
                "status": "error",
                "error_code": "invalid_byte_budget",
                "message": (
                    f"max_segment_bytes must be between 4 and "
                    f"{CAPTURE_SLICE_SEGMENT_MAX_BYTES:,}."
                ),
            }

        # Resolve private storage while holding the engine lock. The retained
        # raw lines are immutable, so page construction can run outside it.
        capture = self._get_capture_state(capture_id)
        if not capture:
            return {
                "status": "error",
                "error_code": "capture_not_found",
                "message": f"Capture '{capture_id}' not found.",
            }

        start = max(1, start_line)
        end = min(capture.line_count, end_line)
        if start > end or start > capture.line_count:
            return {
                "status": "error",
                "error_code": "invalid_range",
                "message": f"Invalid range {start_line}-{end_line} for capture with {capture.line_count} lines.",
            }

        if cursor is None:
            line_number = start
            character_offset = 0
            utf8_byte_offset = 0
        else:
            cursor_data = self._decode_slice_cursor(
                cursor,
                capture_id=capture.capture_id,
                start_line=start,
                end_line=end,
            )
            if cursor_data is None:
                return {
                    "status": "error",
                    "error_code": "invalid_cursor",
                    "message": (
                        "The continuation cursor is invalid or belongs to another "
                        "capture range. Use next_cursor from the immediately "
                        "previous response for the same capture and line range, or "
                        "omit cursor to restart."
                    ),
                }
            line_number = cursor_data["line"]
            character_offset = cursor_data["character_offset"]
            utf8_byte_offset = cursor_data["utf8_byte_offset"]
            if (
                line_number < start
                or line_number > end
                or character_offset < 0
                or utf8_byte_offset < 0
                or character_offset > len(capture.raw_lines[line_number - 1])
            ):
                return {
                    "status": "error",
                    "error_code": "invalid_cursor",
                    "message": (
                        "The continuation cursor points outside the requested "
                        "capture range. Keep the same line range or omit cursor to "
                        "restart."
                    ),
                }

        segments: List[Dict[str, Any]] = []
        used_bytes = 0
        has_more = False
        while line_number <= end:
            raw = capture.raw_lines[line_number - 1]
            starts_at = character_offset
            remaining_bytes = max_content_bytes - used_bytes
            needs_separator = line_number < end
            # Reserve the line separator before consuming the last character of a
            # non-final line so concatenated page content exactly recreates the
            # retained newline-joined representation.
            text_budget = min(max_segment_bytes, remaining_bytes)
            if needs_separator:
                text_budget -= 1

            text_chars: List[str] = []
            text_bytes = 0
            next_character_offset = starts_at
            while next_character_offset < len(raw):
                char = raw[next_character_offset]
                char_bytes = len(char.encode("utf-8"))
                if text_bytes + char_bytes > text_budget:
                    break
                text_chars.append(char)
                text_bytes += char_bytes
                next_character_offset += 1

            line_complete = next_character_offset == len(raw)
            made_progress = next_character_offset > starts_at or line_complete
            if not made_progress:
                has_more = True
                if not segments:
                    return {
                        "status": "error",
                        "error_code": "response_budget_too_small",
                        "message": "The byte budget is too small to return the next Unicode character and its line metadata.",
                    }
                break

            separator_after = line_complete and needs_separator
            piece = "".join(text_chars) + ("\n" if separator_after else "")
            next_byte_offset = utf8_byte_offset + text_bytes
            if line_complete and needs_separator:
                next_line = line_number + 1
                next_character_offset = 0
                next_byte_offset = 0
            elif line_complete:
                next_line = end + 1
                next_character_offset = 0
                next_byte_offset = 0
            else:
                next_line = line_number

            cursor_after = None
            if next_line <= end:
                cursor_after = self._encode_slice_cursor(
                    capture_id=capture.capture_id,
                    start_line=start,
                    end_line=end,
                    line=next_line,
                    character_offset=next_character_offset,
                    utf8_byte_offset=next_byte_offset,
                )

            segments.append(
                {
                    "line": line_number,
                    "text": "".join(text_chars),
                    "byte_offset": utf8_byte_offset,
                    "byte_length": text_bytes,
                    "line_complete": line_complete,
                    "separator_after": separator_after,
                    "content_piece": piece,
                    "cursor_after": cursor_after,
                }
            )
            used_bytes += text_bytes + (1 if separator_after else 0)
            if not line_complete:
                has_more = True
                line_number = next_line
                character_offset = next_character_offset
                utf8_byte_offset = next_byte_offset
                if used_bytes >= max_content_bytes:
                    break
                continue
            if line_complete and needs_separator and used_bytes >= max_content_bytes:
                has_more = True
                break
            line_number = next_line
            character_offset = next_character_offset
            utf8_byte_offset = next_byte_offset

        self.metrics.record_retrieval(capture.capture_id)
        last_segment = segments[-1]
        next_cursor = last_segment["cursor_after"] if has_more else None
        content = "".join(segment["content_piece"] for segment in segments)
        return {
            "status": "ok",
            "capture_id": capture.capture_id,
            "label": capture.label,
            "requested_start_line": start,
            "requested_end_line": end,
            "start_line": segments[0]["line"],
            "end_line": segments[-1]["line"],
            "total_lines": capture.line_count,
            "content": content,
            "content_bytes": used_bytes,
            "segments": segments,
            "truncated": next_cursor is not None,
            "next_cursor": next_cursor,
        }

    def get_slice(
        self,
        start_line: int,
        end_line: int,
        capture_id: str = "latest",
        max_bytes: int = MAX_CAPTURE_SLICE_CONTENT_BYTES,
        cursor: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return a readable, byte-bounded page of numbered capture lines."""
        page = self.get_slice_page(
            start_line,
            end_line,
            capture_id=capture_id,
            max_content_bytes=max_bytes,
            cursor=cursor,
        )
        if page.get("status") != "ok":
            return page

        lines_with_numbers = []
        current_line = None
        current_text: List[str] = []
        current_complete = False
        for segment in page["segments"]:
            if current_line is not None and segment["line"] != current_line:
                suffix = "" if current_complete else " [continued]"
                lines_with_numbers.append(
                    f"  {current_line:5d} | {''.join(current_text)}{suffix}"
                )
                current_text = []
            current_line = segment["line"]
            current_text.append(segment["text"])
            current_complete = segment["line_complete"]
        if current_line is not None:
            suffix = "" if current_complete else " [continued]"
            lines_with_numbers.append(
                f"  {current_line:5d} | {''.join(current_text)}{suffix}"
            )
        content = "\n".join(lines_with_numbers)
        if page["truncated"]:
            content += "\n... [slice truncated; continue with next_cursor]"
        return {**page, "content": content, "raw_content": page["content"]}

    def _build_summary(
        self, capture: _CaptureState, include_previews: bool = True
    ) -> Dict[str, Any]:
        """Build a summary from a captured object without looking it up by ID."""
        signals, signals_str = detect_signals(
            capture.raw_lines,
            capture.content_type,
            capture.diff_meta,
            capture.command_exit_code,
            capture.timed_out,
        )

        file_map_str = ""
        diff_stats_str = ""
        if capture.content_type == "diff" and capture.diff_meta:
            meta = capture.diff_meta
            diff_stats_str = f"{meta['total_files']} file(s) changed, +{meta['total_additions']}, -{meta['total_deletions']}"
            files_lines = []
            for f in meta["files"]:
                status_tag = (
                    f" [{f['status'].upper()}]" if f["status"] != "modified" else ""
                )
                files_lines.append(
                    f"  - {f['path']}{status_tag} (+{f['additions']}, -{f['deletions']}) | Buffer Lines: L{f['start_line']}-L{f['end_line']}"
                )
            file_map_str = "\n".join(files_lines)

        summary = {
            "status": "ok",
            "schema_version": CAPTURE_SUMMARY_SCHEMA_VERSION,
            "capture_id": capture.capture_id,
            "label": capture.label,
            "source": capture.source,
            "content_type": capture.content_type,
            "diff_stats": diff_stats_str,
            "file_map": file_map_str,
            "diff_meta": capture.diff_meta,
            "timestamp": time.strftime(
                "%Y-%m-%d %H:%M:%S", time.localtime(capture.timestamp)
            ),
            "total_lines": capture.line_count,
            "byte_size": capture.byte_size,
            "truncated": capture.truncated,
            "original_byte_size": capture.original_byte_size,
            "command_exit_code": capture.command_exit_code,
            "timed_out": capture.timed_out,
            "execution_status": _capture_execution_status(capture),
            "partial": capture.timed_out,
            "duration_ms": capture.duration_ms,
            "estimated_tokens": estimate_tokens_from_bytes(capture.byte_size),
            "original_estimated_tokens": (
                estimate_tokens_from_bytes(capture.original_byte_size)
                if capture.original_byte_size is not None
                else None
            ),
            "keyword_signals": signals,
            "signals_summary": signals_str,
            "errors": _signal_details(
                signals, {"error", "exception", "failure", "timeout", "conflicts"}
            ),
            "warnings": _signal_details(signals, {"warning"}),
            "structured_metrics": dict(capture.structured_metrics),
            "evicted_captures": [
                {"capture_id": capture_id, "reasons": list(reasons)}
                for capture_id, reasons in capture.evicted_captures
            ],
            "evicted_captures_omitted": capture.evicted_captures_omitted,
        }
        if include_previews:
            summary["head_preview"] = _bounded_preview(
                "\n".join(
                    f"  {i + 1:5d} | {line}"
                    for i, line in enumerate(capture.raw_lines[:5])
                )
            )
            summary["tail_preview"] = _bounded_preview(
                "\n".join(
                    f"  {capture.line_count - len(capture.raw_lines[-5:]) + i + 1:5d} | {line}"
                    for i, line in enumerate(capture.raw_lines[-5:])
                )
            )
        return summary

    def get_summary(
        self, capture_id: str = "latest", include_previews: bool = True
    ) -> Dict[str, Any]:
        """Generate a quick diagnostic summary for an active capture."""
        try:
            with self._lock:
                capture = self._get_capture_state(capture_id)
                # Summary inputs are immutable after ingestion. Keep the state
                # alive across concurrent eviction, then scan its raw lines
                # after releasing the engine-wide lock.
                capture_snapshot = copy.copy(capture) if capture is not None else None
            if capture_snapshot is None:
                return {
                    "status": "error",
                    "error_code": "capture_not_found",
                    "message": f"Capture '{capture_id}' not found.",
                }
            return self._build_summary(
                capture_snapshot, include_previews=include_previews
            )
        finally:
            self._flush_metrics_snapshot()

    def get_summary_for_capture(
        self,
        capture: Any,
        include_previews: bool = True,
    ) -> Dict[str, Any]:
        """Build a summary from a capture or its read-only metadata view.

        Internal callers may pass a private state snapshot. A ``CaptureView``
        is resolved through the engine while active and never exposes backing
        storage. Use ``ingest_with_summary`` when an eviction-safe summary is
        required as part of ingestion.
        """
        if isinstance(capture, CaptureView):
            state = self._get_capture_state(capture.capture_id)
            if state is None:
                return {
                    "status": "error",
                    "error_code": "capture_not_found",
                    "message": f"Capture '{capture.capture_id}' not found.",
                }
            capture = state
        return self._build_summary(capture, include_previews=include_previews)

    def _encode_capture_list_cursor(
        self, snapshot_sequence: int, before_sequence: int
    ) -> str:
        payload = json.dumps(
            {"v": 1, "snapshot": snapshot_sequence, "before": before_sequence},
            separators=(",", ":"),
        ).encode("utf-8")
        signature = hmac.new(
            self._slice_cursor_secret, payload, hashlib.sha256
        ).digest()[:16]
        token = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
        return (
            token
            + "."
            + base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
        )

    def _decode_capture_list_cursor(self, cursor: str) -> Optional[Tuple[int, int]]:
        if not isinstance(cursor, str) or len(cursor) > 512:
            return None
        try:
            payload_part, signature_part = cursor.split(".", 1)
            payload_bytes = base64.urlsafe_b64decode(
                payload_part + "=" * (-len(payload_part) % 4)
            )
            signature = base64.urlsafe_b64decode(
                signature_part + "=" * (-len(signature_part) % 4)
            )
            expected = hmac.new(
                self._slice_cursor_secret, payload_bytes, hashlib.sha256
            ).digest()[:16]
            if not hmac.compare_digest(signature, expected):
                return None
            payload = json.loads(payload_bytes.decode("utf-8"))
        except (
            ValueError,
            TypeError,
            UnicodeDecodeError,
            json.JSONDecodeError,
            binascii.Error,
        ):
            return None
        if not isinstance(payload, dict) or payload.get("v") != 1:
            return None
        snapshot = payload.get("snapshot")
        before = payload.get("before")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in (snapshot, before)
        ):
            return None
        if before > snapshot:
            return None
        return snapshot, before

    @synchronized
    def list_captures_page(
        self, limit: int = MAX_CAPTURE_LIST_LIMIT, cursor: Optional[str] = None
    ) -> Dict[str, Any]:
        """Return one newest-first page of active captures.

        Cursor boundaries are based on immutable creation sequences, so LRU
        touches and captures added after page one cannot shift later pages.
        Entries evicted before a page is read are naturally omitted.
        """
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or not 1 <= limit <= MAX_CAPTURE_LIST_LIMIT
        ):
            return {
                "status": "error",
                "error_code": "invalid_limit",
                "message": f"limit must be between 1 and {MAX_CAPTURE_LIST_LIMIT}.",
            }
        if cursor is None:
            snapshot_sequence = max(
                (cap.creation_sequence for cap in self._captures.values()), default=0
            )
            # The boundary is exclusive for every page, so use one past the
            # newest sequence for the initial page.
            before_sequence = snapshot_sequence + 1
        else:
            decoded = self._decode_capture_list_cursor(cursor)
            if decoded is None:
                return {
                    "status": "error",
                    "error_code": "invalid_cursor",
                    "message": "The capture-list cursor is invalid. Restart listing to refresh.",
                }
            snapshot_sequence, before_sequence = decoded

        eligible = sorted(
            (
                cap
                for cap in self._captures.values()
                if cap.creation_sequence <= snapshot_sequence
                and cap.creation_sequence < before_sequence
            ),
            key=lambda cap: cap.creation_sequence,
            reverse=True,
        )
        page = eligible[:limit]
        has_more = len(eligible) > len(page)
        result = [
            {
                "capture_id": cap.capture_id,
                "label": cap.label,
                "timestamp": time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.localtime(cap.timestamp)
                ),
                "total_lines": cap.line_count,
                "byte_size": cap.byte_size,
            }
            for cap in page
        ]
        next_cursor = (
            self._encode_capture_list_cursor(
                snapshot_sequence, page[-1].creation_sequence
            )
            if has_more and page
            else None
        )
        return {
            "status": "ok",
            "captures": result,
            "page_count": len(result),
            "capture_count": len(self._captures),
            "next_cursor": next_cursor,
            "truncated": next_cursor is not None,
        }

    @synchronized
    def list_captures(self) -> List[Dict[str, Any]]:
        """List active captures in their current most-recent-first LRU order."""
        result = []
        for capture_id in reversed(self.capture_order):
            cap = self._captures[capture_id]
            result.append(
                {
                    "capture_id": cap.capture_id,
                    "label": cap.label,
                    "timestamp": time.strftime(
                        "%Y-%m-%d %H:%M:%S", time.localtime(cap.timestamp)
                    ),
                    "total_lines": cap.line_count,
                    "byte_size": cap.byte_size,
                }
            )
        return result

    def consolidate(
        self,
        capture_ids: Optional[List[str]] = None,
        max_captures: int = 25,
        max_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Build a bounded, searchable JSON view over active captures."""
        if max_captures < 1:
            raise ValueError("max_captures must be at least 1")
        output_limit = self.max_buffer_bytes if max_bytes is None else max_bytes
        if output_limit < 512:
            raise ValueError(
                f"effective output limit ({output_limit}) must be at least 512 bytes"
            )
        if output_limit > self.max_buffer_bytes:
            raise ValueError(
                f"max_bytes ({output_limit:,}) exceeds the configured buffer limit "
                f"({self.max_buffer_bytes:,})"
            )

        # Capture content and chunks are immutable after ingestion. Keep source
        # references alive and snapshot their metadata under the lock, then walk
        # only the bounded record prefix outside it.
        with self._lock:
            requested_ids = (
                list(capture_ids)
                if capture_ids is not None
                else list(reversed(self.capture_order))
            )
            selected_ids = list(dict.fromkeys(requested_ids))[:max_captures]
            sources: List[Dict[str, Any]] = []
            source_lines: List[Tuple[str, List[str]]] = []
            missing_ids: List[str] = []
            total_record_count = 0
            capture_state: Optional[_CaptureState] = None
            for capture_id in selected_ids:
                capture_state = self._captures.get(capture_id)
                if not capture_state:
                    missing_ids.append(capture_id)
                    continue
                line_count = capture_state.line_count
                sources.append(
                    {
                        "capture_id": capture_state.capture_id,
                        "label": capture_state.label,
                        "content_type": capture_state.content_type,
                        "total_lines": line_count,
                        "byte_size": capture_state.byte_size,
                        "truncated": capture_state.truncated,
                        "original_byte_size": capture_state.original_byte_size,
                        "command_exit_code": capture_state.command_exit_code,
                        "timed_out": capture_state.timed_out,
                    }
                )
                source_lines.append((capture_state.capture_id, capture_state.raw_lines))
                total_record_count += line_count
            # Keep just the source text needed for serialization alive after
            # eviction; the full capture can own sizable index allocations.
            capture_state = None

        metadata_before_records = (
            json.dumps(
                {
                    "schema_version": CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
                    "sources": sources,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            )[:-1]
            + ',"records":['
        )

        def compact_suffix(omitted_count: int, record_count: int) -> str:
            metadata_after_records = {
                "requested_capture_count": len(requested_ids),
                "selected_capture_count": len(selected_ids),
                "missing_capture_ids": missing_ids,
                "omitted_record_count": omitted_count,
            }
            closing = "\n]," if record_count else "],"
            return (
                closing
                + json.dumps(
                    metadata_after_records,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )[1:]
            )

        metadata_bytes = len(metadata_before_records.encode("utf-8"))
        record_bytes = 0
        included_count = 0
        records: List[Dict[str, Any]] = []
        encoded_records: List[str] = []
        stopped_at_limit = False
        for capture_id, raw_lines in source_lines:
            for line_number, line in enumerate(raw_lines, start=1):
                record = {
                    "capture_id": capture_id,
                    "source_line": line_number,
                    "text": line,
                }
                encoded_record = json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                candidate_record_bytes = record_bytes + len(
                    encoded_record.encode("utf-8")
                )
                if included_count:
                    candidate_record_bytes += 2  # comma and newline between records
                candidate_count = included_count + 1
                candidate_omitted_count = total_record_count - candidate_count
                candidate_bytes = (
                    metadata_bytes
                    + candidate_record_bytes
                    + len(
                        compact_suffix(candidate_omitted_count, candidate_count).encode(
                            "utf-8"
                        )
                    )
                )
                if candidate_bytes > output_limit:
                    stopped_at_limit = True
                    break
                records.append(record)
                encoded_records.append(encoded_record)
                record_bytes = candidate_record_bytes
                included_count = candidate_count
            if stopped_at_limit:
                break

        omitted_count = total_record_count - included_count
        encoded = (
            metadata_before_records
            + ",\n".join(encoded_records)
            + compact_suffix(omitted_count, included_count)
        )
        payload: Dict[str, Any] = {
            "schema_version": CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
            "sources": sources,
            "records": records,
            "requested_capture_count": len(requested_ids),
            "selected_capture_count": len(selected_ids),
            "missing_capture_ids": missing_ids,
            "omitted_record_count": omitted_count,
        }
        pretty_encoded = json.dumps(payload, ensure_ascii=False, indent=2)
        if len(pretty_encoded.encode("utf-8")) <= output_limit:
            encoded = pretty_encoded
        if len(encoded.encode("utf-8")) > output_limit:
            # Source metadata can be arbitrarily large (for example, a user
            # supplied label). Keep the consolidated capture valid and bounded
            # rather than returning content that the caller cannot ingest.
            payload = {
                "schema_version": CONSOLIDATED_CAPTURE_SCHEMA_VERSION,
                "records": [],
                "omitted_record_count": total_record_count,
                "metadata_omitted": True,
            }
            encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        return {
            "content": encoded,
            "source_capture_ids": [item["capture_id"] for item in sources],
            "source_count": len(sources),
            "record_count": len(payload["records"]),
            "omitted_record_count": payload["omitted_record_count"],
            "missing_capture_ids": missing_ids,
            "requested_capture_count": len(requested_ids),
            "selected_capture_count": len(selected_ids),
        }

    @synchronized
    def get_buffer_stats(self) -> Dict[str, Any]:
        """Returns aggregate capture and memory-accounting metrics."""
        total_lines = sum(cap.line_count for cap in self._captures.values())
        total_chunks = sum(len(cap.chunks) for cap in self._captures.values())
        total_semantic_chunks = sum(
            len(cap.semantic_chunks) for cap in self._captures.values()
        )
        semantic_diagnostics = self._semantic_index.diagnostics(self._captures.values())
        embedding_bytes = semantic_diagnostics["embedding_bytes"]
        accounted_bytes = (
            self._total_bytes + self._deferred_storage_bytes + embedding_bytes
        )
        rss_bytes = process_rss_bytes()
        admission = admission_snapshot()
        return {
            "capture_count": len(self._captures),
            "capture_removals_by_reason": dict(self._capture_removals_by_reason),
            "capture_rejections_by_reason": dict(self._capture_rejections_by_reason),
            "max_captures": self.max_captures,
            "total_lines": total_lines,
            "total_chunks": total_chunks,
            "total_semantic_chunks": total_semantic_chunks,
            "semantic_chunk_lines": self._semantic_index.config.semantic_chunk_lines,
            "semantic_chunk_bytes": self._semantic_index.config.semantic_chunk_bytes,
            "semantic_chunk_overlap": self._semantic_index.config.semantic_chunk_overlap,
            "indexed_chunks": self._indexed_chunks,
            "max_indexed_chunks": self.max_indexed_chunks,
            "last_index_budget_adjustment": copy.deepcopy(
                self._last_index_budget_adjustment
            ),
            "remaining_indexed_chunks": self.max_indexed_chunks - self._indexed_chunks,
            "total_bytes": self._total_bytes,
            "max_buffer_bytes": self.max_buffer_bytes,
            "deferred_storage_capture_count": self._deferred_storage_capture_count,
            "deferred_storage_readers": self._deferred_storage_readers,
            "deferred_storage_bytes": self._deferred_storage_bytes,
            "embedding_bytes": embedding_bytes,
            "embedding_model": self._semantic_index.config.embedding_model_name,
            "semantic_backend_available": self._semantic_index.semantic_backend_available,
            "embedding_model_loaded": self._semantic_index.embedding_model is not None,
            "embedding_model_load_failure": semantic_diagnostics[
                "embedding_model_load_failure"
            ],
            "embedding_model_retry_after_seconds": semantic_diagnostics[
                "embedding_model_retry_after_seconds"
            ],
            "embedding_threads": self._semantic_index.config.embedding_threads,
            "embedding_batch_size": self._semantic_index.config.embedding_batch_size,
            "embedding_max_batch_tokens": self._semantic_index.config.embedding_max_batch_tokens,
            "embedding_cpu_mem_arena_enabled": self._semantic_index.config.embedding_cpu_mem_arena_enabled,
            "semantic_max_index_input_bytes": self._semantic_index.config.semantic_max_index_input_bytes,
            "embedding_warmup_enabled": self._semantic_index.config.embedding_warmup_enabled,
            "embedding_warmup_state": self._semantic_index.embedding_warmup_state,
            "embedding_warmup_failure": self._semantic_index.embedding_warmup_failure,
            "lexical_backend": self.lexical_backend,
            "embedding_cache_dir": self._semantic_index.config.embedding_cache_path,
            "semantic_prefetch_enabled": self._semantic_index.config.semantic_prefetch_enabled,
            "semantic_prefetch_workers": self._semantic_index.config.semantic_prefetch_workers,
            "semantic_prefetch_pending": semantic_diagnostics[
                "semantic_prefetch_pending"
            ],
            "semantic_prefetch_queued": semantic_diagnostics[
                "semantic_prefetch_queued"
            ],
            "semantic_prefetch_running": semantic_diagnostics[
                "semantic_prefetch_running"
            ],
            "semantic_index_on_demand_running": semantic_diagnostics[
                "semantic_index_on_demand_running"
            ],
            "semantic_index_on_demand_queued": semantic_diagnostics[
                "semantic_index_on_demand_queued"
            ],
            "semantic_wait_seconds": self._semantic_index.config.semantic_wait_seconds,
            "semantic_prefetch_failed": semantic_diagnostics[
                "semantic_prefetch_failed"
            ],
            "semantic_index_budget_exceeded": semantic_diagnostics[
                "semantic_index_budget_exceeded"
            ],
            "accounted_bytes": accounted_bytes,
            **admission,
            "process_rss_bytes": rss_bytes,
            "unaccounted_rss_bytes": (
                max(0, rss_bytes - accounted_bytes) if rss_bytes is not None else None
            ),
        }

    def _clear_result_locked(self, capture_id: str) -> Dict[str, Any]:
        """Clear captures while the engine lock is held and retain error identity."""
        if capture_id == "all":
            capture_ids = list(self._captures)
            for cap in self._captures.values():
                self._record_capture_removal_locked(
                    cap.capture_id,
                    cap,
                    ("clear",),
                    event_name="capture_cleared",
                )
                self._semantic_index.capture_removed_locked(cap.capture_id, "cleared")
                cap.semantic_index_state = "evicted"
                self._close_capture_storage(cap)
            self._captures.clear()
            self.capture_order.clear()
            self._total_bytes = 0
            self._indexed_chunks = 0
            self.metrics.record_event("cleanups")
            for current_id in capture_ids:
                self.metrics.forget_capture(current_id)
            return {
                "status": "ok",
                "message": "Cleared all captures from ephemeral buffer.",
            }
        elif capture_id in self._captures:
            cap = self._captures.pop(capture_id)
            self._record_capture_removal_locked(
                capture_id,
                cap,
                ("clear",),
                event_name="capture_cleared",
            )
            self._semantic_index.capture_removed_locked(capture_id, "cleared")
            cap.semantic_index_state = "evicted"
            self._total_bytes -= cap.retained_byte_size
            self._indexed_chunks -= len(cap.chunks)
            self._close_capture_storage(cap)
            self.capture_order.pop(capture_id, None)
            self.metrics.record_event("cleanups")
            self.metrics.forget_capture(capture_id)
            return {"status": "ok", "message": f"Cleared capture '{capture_id}'."}
        else:
            return {
                "status": "error",
                "error_code": "capture_not_found",
                "message": f"Capture '{capture_id}' not found.",
            }

    @synchronized
    def clear_result(self, capture_id: str = "all") -> Dict[str, Any]:
        """Clear captures and return a typed status for transport adapters."""
        return self._clear_result_locked(capture_id)

    @synchronized
    def clear(self, capture_id: str = "all") -> str:
        """Clear one or all captures while preserving the historical text result."""
        return self._clear_result_locked(capture_id)["message"]
