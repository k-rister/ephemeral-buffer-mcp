"""Shared constants, data classes, and helpers for the engine seams."""

import base64
import binascii
import copy
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import sys
import threading
import time
import unicodedata
import uuid
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from functools import wraps
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    ContextManager,
    Dict,
    List,
    Mapping,
    Optional,
    Tuple,
    cast,
)

from .. import semantic_index
from ..admission import admission_snapshot
from ..config import (
    SettingsSnapshot,
    load_settings,
)
from ..logging_utils import get_logger, log_event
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
    SemanticBackendUnavailableError,
    SemanticCaptureLease,
    SemanticIndexBudgetExceededError,
    SemanticIndexConfig,
    SemanticIndexCoordinator,
)

__all__ = [
    "Any",
    "BENIGN_SIGNAL_RE",
    "CAPTURE_REJECTION_REASONS",
    "CAPTURE_REMOVAL_REASONS",
    "CAPTURE_SLICE_SEGMENT_MAX_BYTES",
    "CAPTURE_SUMMARY_SCHEMA_VERSION",
    "CONFLICT_END_RE",
    "CONFLICT_SEPARATOR_RE",
    "CONFLICT_START_RE",
    "CONSOLIDATED_CAPTURE_SCHEMA_VERSION",
    "Callable",
    "Capture",
    "CaptureDiagnostics",
    "CaptureView",
    "Chunk",
    "ContextManager",
    "Counter",
    "DIFF_GIT_RE",
    "DIFF_PATH_TOKEN_RE",
    "Dict",
    "GitPathDecodeError",
    "HUNK_RE",
    "HYBRID_LEXICAL_WEIGHT",
    "LOGGER",
    "LOG_SIGNAL_PATTERNS",
    "List",
    "LocalMetrics",
    "MAX_CAPTURE_EVICTION_DETAILS",
    "MAX_CAPTURE_LIST_LIMIT",
    "MAX_CAPTURE_SLICE_CONTENT_BYTES",
    "MAX_SEARCH_CONTEXT_LINES",
    "MAX_SEARCH_TOP_K",
    "MAX_STRUCTURED_METRICS_BYTES",
    "Mapping",
    "MappingProxyType",
    "NONZERO_TEST_FAILURE_RE",
    "Optional",
    "OrderedDict",
    "PREVIEW_MAX_BYTES",
    "PREVIEW_TRUNCATION_MARKER",
    "SEARCH_MATCH_CONTEXT_MAX_BYTES",
    "SEARCH_MATCH_SNIPPET_MAX_BYTES",
    "SEARCH_MODES",
    "SEARCH_SNIPPET_MAX_BYTES",
    "SEARCH_SNIPPET_TRUNCATION_MARKER",
    "SUCCESS_TEST_RE",
    "SemanticBackendUnavailableError",
    "SemanticCaptureLease",
    "SemanticIndexBudgetExceededError",
    "SemanticIndexConfig",
    "SemanticIndexCoordinator",
    "SettingsSnapshot",
    "TOKEN_ESTIMATE_BYTES_PER_TOKEN",
    "Tuple",
    "admission_snapshot",
    "base64",
    "binascii",
    "cast",
    "copy",
    "dataclass",
    "detect_content_type",
    "detect_signals",
    "estimate_tokens",
    "estimate_tokens_from_bytes",
    "field",
    "get_logger",
    "hashlib",
    "hmac",
    "json",
    "load_settings",
    "log_event",
    "logging",
    "math",
    "normalize_structured_metrics",
    "os",
    "parse_unified_diff",
    "process_peak_rss_bytes",
    "process_rss_bytes",
    "re",
    "secrets",
    "semantic_index",
    "sqlite3",
    "sqlite_fts5_available",
    "synchronized",
    "sys",
    "threading",
    "time",
    "unicodedata",
    "uuid",
    "wraps",
]

LOGGER = get_logger("engine")
SEARCH_MODES = ("hybrid", "bm25", "semantic")
HYBRID_LEXICAL_WEIGHT = 2.0
PREVIEW_MAX_BYTES = 4 * 1024
PREVIEW_TRUNCATION_MARKER = (
    "\n... [preview truncated; use get_capture_slice for full content] ..."
)
SEARCH_SNIPPET_MAX_BYTES = 8 * 1024
SEARCH_SNIPPET_TRUNCATION_MARKER = (
    "... [search line truncated; use get_capture_slice for full content] ..."
)
SEARCH_MATCH_CONTEXT_MAX_BYTES = 4 * 1024
SEARCH_MATCH_SNIPPET_MAX_BYTES = 16 * 1024
MAX_SEARCH_TOP_K = 20
MAX_SEARCH_CONTEXT_LINES = 100
MAX_CAPTURE_SLICE_CONTENT_BYTES = 64 * 1024
CAPTURE_SLICE_SEGMENT_MAX_BYTES = 4 * 1024
MAX_CAPTURE_EVICTION_DETAILS = 25
MAX_CAPTURE_LIST_LIMIT = 25
TOKEN_ESTIMATE_BYTES_PER_TOKEN = 4


MAX_STRUCTURED_METRICS_BYTES = 16 * 1024


def sqlite_fts5_available() -> bool:
    """Return whether this Python build's SQLite library supports FTS5."""
    connection = None
    try:
        connection = sqlite3.connect(":memory:")
        connection.execute(
            "CREATE VIRTUAL TABLE fts5_capability_probe USING fts5(content)"
        )
        return True
    except sqlite3.Error:
        return False
    finally:
        if connection is not None:
            connection.close()


def _fts5_tokens(text: str) -> List[str]:
    """Tokenize like FTS5 unicode61 with case- and diacritic-insensitive terms."""
    normalized = "".join(
        char
        for char in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(char)
    )
    # unicode61 treats underscores and punctuation as token separators while
    # retaining Unicode letters and numbers.
    tokens = re.findall(r"[^\W_]+", normalized, flags=re.UNICODE)
    return [token.casefold() for token in tokens]


def _fallback_tokens(text: str) -> List[str]:
    """Tokenize fallback documents with the same rules as FTS5 unicode61."""
    return _fts5_tokens(text)


def _bounded_preview(
    content: str,
    max_bytes: int = PREVIEW_MAX_BYTES,
    marker: str = PREVIEW_TRUNCATION_MARKER,
) -> str:
    """Return a UTF-8 bounded preview without encoding a potentially huge line."""
    if max_bytes <= 0:
        return ""

    # Short ASCII lines fit whenever their character count fits. Checking this
    # in C avoids the Python-level per-character loop for normal log snippets.
    if len(content) <= max_bytes and content.isascii():
        return content

    total_bytes = 0
    is_truncated = False
    for char in content:
        total_bytes += len(char.encode("utf-8"))
        if total_bytes > max_bytes:
            is_truncated = True
            break
    if not is_truncated:
        return content

    marker_bytes = marker.encode("utf-8")
    if len(marker_bytes) >= max_bytes:
        kept = []
        kept_bytes = 0
        for char in marker:
            char_bytes = len(char.encode("utf-8"))
            if kept_bytes + char_bytes > max_bytes:
                break
            kept.append(char)
            kept_bytes += char_bytes
        return "".join(kept)

    prefix_budget = max_bytes - len(marker_bytes)
    prefix = []
    prefix_bytes = 0
    for char in content:
        char_bytes = len(char.encode("utf-8"))
        if prefix_bytes + char_bytes > prefix_budget:
            break
        prefix.append(char)
        prefix_bytes += char_bytes
    return "".join(prefix) + marker


def _bounded_join_lines(
    lines: List[str],
    max_bytes: int,
    marker: str,
) -> Tuple[str, bool]:
    """Join lines with newlines while bounding work and retained UTF-8 bytes."""
    marker_bytes = marker.encode("utf-8")
    if max_bytes <= 0:
        return "", bool(lines)
    if len(marker_bytes) >= max_bytes:
        bounded_marker = _bounded_preview(marker, max_bytes=max_bytes, marker="")
        return bounded_marker, bool(lines)

    content_budget = max_bytes - len(marker_bytes)
    character_count = sum(len(line) for line in lines) + max(0, len(lines) - 1)
    if character_count <= content_budget and all(line.isascii() for line in lines):
        joined = "\n".join(lines)
        return joined, False

    pieces: List[str] = []
    used_bytes = 0
    for line_index, line in enumerate(lines):
        if line_index:
            if used_bytes + 1 > content_budget:
                return "".join(pieces) + marker, True
            pieces.append("\n")
            used_bytes += 1
        line_prefix: List[str] = []
        for char in line:
            char_bytes = len(char.encode("utf-8"))
            if used_bytes + char_bytes > content_budget:
                pieces.append("".join(line_prefix))
                return "".join(pieces) + marker, True
            line_prefix.append(char)
            used_bytes += char_bytes
        pieces.append("".join(line_prefix))
    return "".join(pieces), False


def estimate_tokens(text: str) -> int:
    """Return a deterministic approximate token count for retained text.

    This intentionally avoids a provider-specific tokenizer. Four UTF-8 bytes
    per token is a conservative planning estimate, not a billable token count.
    """
    if not text:
        return 0
    return estimate_tokens_from_bytes(len(text.encode("utf-8")))


def estimate_tokens_from_bytes(byte_count: Optional[int]) -> Optional[int]:
    """Return the approximate token count for a byte count, preserving null."""
    if byte_count is None:
        return None
    if byte_count <= 0:
        return 0
    return math.ceil(byte_count / TOKEN_ESTIMATE_BYTES_PER_TOKEN)


def normalize_structured_metrics(metrics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate and detach bounded JSON-compatible tool metrics."""
    if metrics is None:
        return {}
    if not isinstance(metrics, dict):
        raise ValueError("structured_metrics must be a JSON object or null")
    try:
        encoded = json.dumps(
            metrics,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "structured_metrics must contain JSON-compatible values"
        ) from exc
    if len(encoded) > MAX_STRUCTURED_METRICS_BYTES:
        raise ValueError(
            f"structured_metrics exceeds the {MAX_STRUCTURED_METRICS_BYTES:,}-byte limit"
        )
    return json.loads(encoded.decode("utf-8"))


def _capture_execution_status(capture: "_CaptureState") -> str:
    """Return the stable execution status exposed by the summary schema."""
    if capture.timed_out:
        return "timed_out"
    if capture.command_exit_code is None:
        return "captured"
    return "success" if capture.command_exit_code == 0 else "failed"


def _signal_details(
    signals: Dict[str, int], names: set[str]
) -> List[Dict[str, int | str]]:
    """Return stable typed signal details for the public summary."""
    return [
        {"type": name, "count": signals[name]}
        for name in sorted(names)
        if name in signals
    ]


def process_rss_bytes() -> Optional[int]:
    """Return current process RSS, when the host exposes it."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as stream:
            resident_pages = int(stream.read().split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (OSError, IndexError, ValueError):
        return None


def process_peak_rss_bytes() -> Optional[int]:
    """Return the process high-water RSS, when the host exposes it."""
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss if sys.platform == "darwin" else rss * 1024)
    except (ImportError, OSError, ValueError):
        return None


def synchronized(method):
    """Serialize access to shared engine state, including nested calls."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        try:
            with self._lock:
                return method(self, *args, **kwargs)
        finally:
            self._flush_metrics_snapshot()

    return wrapper


DIFF_GIT_RE = re.compile(r"^diff --git (.+)$")
DIFF_PATH_TOKEN_RE = re.compile(r'"(?:\\.|[^"])*"|[^\s]+')
HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")


class GitPathDecodeError(ValueError):
    """Raised when a Git-quoted path contains an invalid byte escape."""


BENIGN_SIGNAL_RE = re.compile(
    r"(\b0\s*(errors?|failures?|failed|warnings?)\b|"
    r"\b(errors?|failures?|failed|warnings?)\s*[:=]\s*0\b|"
    r"\bno\s+(?:errors?|warnings?)\b)",
    re.IGNORECASE,
)
LOG_SIGNAL_PATTERNS = {
    "error": re.compile(r"\b(ERROR|FATAL|PANIC|CRITICAL)\b", re.IGNORECASE),
    "exception": re.compile(r"\b(EXCEPTION|TRACEBACK)\b", re.IGNORECASE),
    "failure": re.compile(r"\b(FAILED|FAILURES?)\b", re.IGNORECASE),
    "timeout": re.compile(r"\b(TIMED\s*OUT|TIMEOUT)\b", re.IGNORECASE),
    "warning": re.compile(r"\b(WARN(?:ING)?S?)\b", re.IGNORECASE),
}
SUCCESS_TEST_RE = re.compile(
    r"(?:^\s*OK\s*$|\b\d+\s+(?:tests?|cases?)\s+.*\bOK\b|\b\d+\s+(?:tests?|cases?)\s+passed\b|\b\d+\s+passed\b)",
    re.IGNORECASE,
)
NONZERO_TEST_FAILURE_RE = re.compile(
    r"(?:\b[1-9]\d*\s+(?:failed|failures?|errors?)\b|\b(?:failed|failures?|errors?)\s*[:=]\s*[1-9]\d*)",
    re.IGNORECASE,
)
CONFLICT_START_RE = re.compile(r"^<<<<<<<(?:\s.*)?$")
CONFLICT_SEPARATOR_RE = re.compile(r"^=======$")
CONFLICT_END_RE = re.compile(r"^>>>>>>>(?:\s.*)?$")


def _diff_content_for_conflict_check(line: str) -> Optional[str]:
    """Return diff content while excluding removed lines and file headers."""
    if line.startswith(("diff --git", "@@ ", "--- ", "+++ ")):
        return None
    if line.startswith("-"):
        return None
    if line.startswith(("+", " ")):
        return line[1:]
    return line


def _contains_conflict_marker(line: str) -> bool:
    content = _diff_content_for_conflict_check(line)
    if content is None:
        return False
    content = content.rstrip()
    return bool(
        CONFLICT_START_RE.match(content)
        or CONFLICT_SEPARATOR_RE.match(content)
        or CONFLICT_END_RE.match(content)
    )


def _decode_git_path(token: str) -> str:
    """Decode a Git-quoted path, including octal C-style escapes."""
    if len(token) >= 2 and token[0] == '"' and token[-1] == '"':
        token = token[1:-1]

    decoded = bytearray()
    index = 0
    escape_bytes = {"a": 7, "b": 8, "t": 9, "n": 10, "v": 11, "f": 12, "r": 13}
    while index < len(token):
        if token[index] != "\\":
            decoded.extend(token[index].encode("utf-8"))
            index += 1
            continue
        index += 1
        if index >= len(token):
            decoded.extend(b"\\")
            break
        if token[index] in "01234567" and index + 2 < len(token):
            octal = token[index : index + 3]
            if all(char in "01234567" for char in octal):
                byte_value = int(octal, 8)
                if byte_value > 255:
                    raise GitPathDecodeError(f"octal escape \\{octal} is not a byte")
                decoded.append(byte_value)
                index += 3
                continue
        byte_value = escape_bytes.get(token[index], ord(token[index]))
        if byte_value > 255:
            raise GitPathDecodeError(f"escape \\{token[index]} is not a byte")
        decoded.append(byte_value)
        index += 1
    return decoded.decode("utf-8", errors="replace")


def _normalize_diff_path_pair(
    old_path: str,
    new_path: str,
    *,
    allow_custom_prefixes: bool = False,
) -> Tuple[str, str]:
    """Remove paired Git diff prefixes without mistaking paths for renames."""
    if old_path == "/dev/null":
        if new_path.startswith("b/"):
            new_path = new_path[2:]
        return old_path, new_path
    if new_path == "/dev/null":
        if old_path.startswith("a/"):
            old_path = old_path[2:]
        return old_path, new_path

    if old_path.startswith("a/") and new_path.startswith("b/"):
        return old_path[2:], new_path[2:]

    old_prefix, old_separator, old_suffix = old_path.partition("/")
    new_prefix, new_separator, new_suffix = new_path.partition("/")
    if old_separator and new_separator:
        if old_path == new_path and old_prefix in {"a", "b"}:
            return old_suffix, new_suffix
        if (
            allow_custom_prefixes
            and old_prefix != new_prefix
            and old_suffix == new_suffix
        ):
            return old_suffix, new_suffix
    return old_path, new_path


def _parse_git_diff_paths(line: str) -> Optional[Tuple[str, str]]:
    """Return decoded old/new paths from a ``diff --git`` header."""
    match = DIFF_GIT_RE.match(line)
    if not match:
        return None
    header = match.group(1)
    tokens = DIFF_PATH_TOKEN_RE.findall(header)
    if len(tokens) != 2:
        # Git leaves ordinary spaces unquoted. A path-like token boundary
        # separates the two names in the usual case; paired ---/+++ headers
        # later resolve ambiguous names containing the same delimiter.
        candidates = []
        for delimiter in re.finditer(r" (?=[^/\s]+/)", header):
            old_token = header[: delimiter.start()]
            new_token = header[delimiter.start() + 1 :]
            if old_token and new_token:
                try:
                    old_path = _decode_git_path(old_token)
                    new_path = _decode_git_path(new_token)
                except GitPathDecodeError:
                    continue
                candidates.append((old_path, new_path))
        matching_paths = [
            candidate
            for candidate in candidates
            if _normalize_diff_path_pair(
                *candidate,
                allow_custom_prefixes=True,
            )[0]
            == _normalize_diff_path_pair(
                *candidate,
                allow_custom_prefixes=True,
            )[1]
        ]
        if len(matching_paths) == 1:
            return matching_paths[0]
        if len(candidates) == 1:
            return candidates[0]
        return None
    try:
        return _decode_git_path(tokens[0]), _decode_git_path(tokens[1])
    except GitPathDecodeError:
        return None


def _parse_unified_file_path(line: str, header: str) -> Optional[str]:
    """Parse one ---/+++ path, discarding an optional tab-separated timestamp."""
    if not line.startswith(header):
        return None
    value = line[len(header) :].rstrip("\r\n")
    if value.startswith('"'):
        match = re.match(r'"(?:\\.|[^"])*"', value)
        if not match:
            return None
        value = match.group(0)
    else:
        value = value.partition("\t")[0]
    if not value:
        return None
    try:
        return _decode_git_path(value)
    except GitPathDecodeError:
        return None


_DIFF_MARKER_PREFIXES = ("diff --git", "@@ ", "--- ", "+++ ")


def _has_diff_marker(lines: List[str], limit: int = 50) -> bool:
    return any(line.startswith(_DIFF_MARKER_PREFIXES) for line in lines[:limit])


def parse_unified_diff(lines: List[str]) -> Optional[Dict[str, Any]]:
    """
    Parses unified diff lines to extract structured file-level metadata and line boundaries.
    """
    if not lines:
        return None

    has_diff_marker = any(line.startswith(_DIFF_MARKER_PREFIXES) for line in lines)
    if not has_diff_marker:
        return None

    files: List[Dict[str, Any]] = []
    current_file: Optional[Dict[str, Any]] = None
    in_hunk = False
    hunk_old_remaining = 0
    hunk_new_remaining = 0
    pending_git_header = False
    pending_git_start_line = 0
    has_conflicts = False

    def new_file(
        old_path: str,
        new_path: str,
        start_line: int,
        *,
        allow_custom_prefixes: bool = False,
    ) -> Dict[str, Any]:
        old_path, new_path = _normalize_diff_path_pair(
            old_path,
            new_path,
            allow_custom_prefixes=allow_custom_prefixes,
        )
        path = new_path if new_path != "/dev/null" else old_path
        if old_path == "/dev/null":
            status = "added"
        elif new_path == "/dev/null":
            status = "deleted"
        elif old_path != new_path:
            status = "renamed"
        else:
            status = "modified"
        return {
            "path": path,
            "old_path": old_path,
            "new_path": new_path,
            "status": status,
            "start_line": start_line,
            "end_line": len(lines),
            "additions": 0,
            "deletions": 0,
            "hunks": 0,
        }

    def set_file_paths(file: Dict[str, Any], old_path: str, new_path: str) -> None:
        if old_path == "/dev/null" and file["new_path"] != "/dev/null":
            new_path = file["new_path"]
        elif new_path == "/dev/null" and file["old_path"] != "/dev/null":
            old_path = file["old_path"]
        else:
            old_path, new_path = _normalize_diff_path_pair(
                old_path,
                new_path,
                allow_custom_prefixes=True,
            )
        file["old_path"] = old_path
        file["new_path"] = new_path
        file["path"] = new_path if new_path != "/dev/null" else old_path
        if old_path == "/dev/null":
            file["status"] = "added"
        elif new_path == "/dev/null":
            file["status"] = "deleted"
        elif old_path != new_path and file["status"] == "modified":
            file["status"] = "renamed"

    for idx, line in enumerate(lines, start=1):
        if _contains_conflict_marker(line):
            has_conflicts = True

        if line.startswith("diff --git "):
            if current_file:
                current_file["end_line"] = idx - 1
                files.append(current_file)
            git_paths = _parse_git_diff_paths(line)
            current_file = (
                new_file(
                    git_paths[0],
                    git_paths[1],
                    idx,
                    allow_custom_prefixes=True,
                )
                if git_paths
                else None
            )
            pending_git_header = True
            pending_git_start_line = idx
            in_hunk = False
            hunk_old_remaining = 0
            hunk_new_remaining = 0
            continue

        if (
            not in_hunk
            and line.startswith("--- ")
            and idx < len(lines)
            and lines[idx].startswith("+++ ")
        ):
            old_path = _parse_unified_file_path(line, "--- ")
            new_path = _parse_unified_file_path(lines[idx], "+++ ")
            if old_path is not None and new_path is not None:
                if pending_git_header:
                    if current_file is None:
                        current_file = new_file(
                            old_path,
                            new_path,
                            pending_git_start_line or idx,
                            allow_custom_prefixes=True,
                        )
                    else:
                        set_file_paths(current_file, old_path, new_path)
                else:
                    if current_file:
                        current_file["end_line"] = idx - 1
                        files.append(current_file)
                    current_file = new_file(old_path, new_path, idx)
                pending_git_header = False
                in_hunk = False
                hunk_old_remaining = 0
                hunk_new_remaining = 0
                continue

        if current_file:
            if line.startswith("new file mode"):
                current_file["status"] = "added"
            elif line.startswith("deleted file mode"):
                current_file["status"] = "deleted"
            elif line.startswith("similarity index") or line.startswith("rename from"):
                current_file["status"] = "renamed"
            elif hunk_match := HUNK_RE.match(line):
                current_file["hunks"] += 1
                in_hunk = True
                hunk_old_remaining = int(hunk_match.group(1) or 1)
                hunk_new_remaining = int(hunk_match.group(2) or 1)
                if hunk_old_remaining == 0 and hunk_new_remaining == 0:
                    in_hunk = False
            elif in_hunk and line.startswith("+"):
                current_file["additions"] += 1
                hunk_new_remaining -= 1
            elif in_hunk and line.startswith("-"):
                current_file["deletions"] += 1
                hunk_old_remaining -= 1
            elif in_hunk and line.startswith(" "):
                hunk_old_remaining -= 1
                hunk_new_remaining -= 1
            if in_hunk and hunk_old_remaining <= 0 and hunk_new_remaining <= 0:
                in_hunk = False

    if current_file:
        current_file["end_line"] = len(lines)
        files.append(current_file)

    if not files:
        return None

    total_add = sum(f["additions"] for f in files)
    total_del = sum(f["deletions"] for f in files)

    return {
        "total_files": len(files),
        "total_additions": total_add,
        "total_deletions": total_del,
        "files": files,
        "has_conflicts": has_conflicts,
    }


def detect_content_type(
    lines: List[str], label: str = "", content_type_hint: str = "auto"
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Classifies output content type: 'diff', 'log', or 'text'.
    Returns (content_type, diff_metadata).
    """
    if content_type_hint in ("diff", "log", "text"):
        if content_type_hint == "diff":
            diff_meta = parse_unified_diff(lines)
            return ("diff", diff_meta)
        return (content_type_hint, None)

    label_lower = label.lower()
    is_diff_command = any(
        k in label_lower for k in ["diff", "patch", "git show", "git log -p", "pr diff"]
    )
    diff_meta = parse_unified_diff(lines) if _has_diff_marker(lines) else None

    if diff_meta or is_diff_command:
        if diff_meta:
            return ("diff", diff_meta)
        return ("diff", None)

    is_log = any(
        k in label_lower
        for k in [
            "log",
            "test",
            "build",
            "make",
            "cargo",
            "pytest",
            "mvn",
            "gcc",
            "clang",
            "compile",
        ]
    )
    if is_log:
        return ("log", None)

    return ("text", None)


def detect_signals(
    lines: List[str],
    content_type: str,
    diff_meta: Optional[Dict[str, Any]] = None,
    command_exit_code: Optional[int] = None,
    timed_out: bool = False,
) -> Tuple[Dict[str, int], str]:
    """
    Extracts high-signal diagnostic indicators according to content type.
    Avoids false alarms on code/diff lines.
    """
    if content_type == "diff":
        if diff_meta and diff_meta.get("has_conflicts"):
            return ({"conflicts": 1}, "Conflict markers detected (<<<<<<< / >>>>>>>)!")
        return ({}, "None (Clean patch)")

    # Keyword signals are meaningful for command/test/build logs. Scanning
    # arbitrary text (for example source files or README content) produces
    # noisy matches for words such as "error" and "failure".
    if content_type != "log":
        return ({}, "None (non-log content)")

    if (
        not timed_out
        and command_exit_code in (None, 0)
        and any(SUCCESS_TEST_RE.search(line) for line in lines)
        and not any(NONZERO_TEST_FAILURE_RE.search(line) for line in lines)
    ):
        warning_hits = 0
        for line in lines:
            signal_line = BENIGN_SIGNAL_RE.sub("", line)
            if LOG_SIGNAL_PATTERNS["warning"].search(signal_line):
                warning_hits += 1
        if warning_hits:
            return ({"warning": warning_hits}, f"warning: {warning_hits}")
        return ({}, "None (successful test run)")

    detected = {}
    for name, pat in LOG_SIGNAL_PATTERNS.items():
        hits = 0
        for line in lines:
            # Remove only benign zero-valued phrases.  A summary line may
            # contain both a zero-valued category and a real failure, such as
            # ``FAILED: 1 failure, 0 errors``.
            signal_line = BENIGN_SIGNAL_RE.sub("", line)
            if not signal_line.strip():
                continue
            if pat.search(signal_line):
                hits += 1
        if hits > 0:
            detected[name] = hits

    if not detected:
        summary_str = "None detected"
    else:
        summary_str = ", ".join(f"{k}: {v}" for k, v in detected.items())

    return (detected, summary_str)


@dataclass
class _CaptureState:
    capture_id: str
    label: str
    timestamp: float
    raw_lines: List[str]
    input_byte_size: int
    chunks: List[Chunk] = field(default_factory=list)
    embeddings: Optional[Any] = None
    fts_conn: Optional[sqlite3.Connection] = None
    content_type: str = "text"
    diff_meta: Optional[Dict[str, Any]] = None
    truncated: bool = False
    original_byte_size: Optional[int] = None
    command_exit_code: Optional[int] = None
    timed_out: bool = False
    semantic_index_state: str = "not-requested"
    active_readers: int = 0
    storage_close_pending: bool = False
    # Append summary metadata after the legacy fields so positional state
    # construction remains compatible with the pre-summary data model.
    source: str = "capture"
    duration_ms: Optional[float] = None
    structured_metrics: Dict[str, Any] = field(default_factory=dict)
    # Semantic windows are packed separately from the lexical sliding windows
    # so embedding cost is bounded by line and byte caps rather than tied to
    # the overlap BM25 uses for exact line ranges.
    semantic_chunks: List[Chunk] = field(default_factory=list)
    # Internal reader-lease accounting is appended to preserve positional
    # construction compatibility for the state record.
    deferred_storage_tracked: bool = False
    deferred_storage_accounted_bytes: int = 0
    # Admission details are retained with the new capture so its immediate
    # response can identify exactly which captures were displaced.
    evicted_captures: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    evicted_captures_omitted: int = 0
    # Monotonic ingestion sequence keeps inventory pagination stable even when
    # the LRU order changes or newer captures arrive between pages.
    creation_sequence: int = 0

    @property
    def line_count(self) -> int:
        return len(self.raw_lines)

    @property
    def byte_size(self) -> int:
        return self.input_byte_size

    @property
    def label_byte_size(self) -> int:
        """Return the UTF-8 bytes retained for the capture label."""
        return len(self.label.encode("utf-8"))

    @property
    def retained_byte_size(self) -> int:
        """Return content plus label bytes counted against the buffer limit."""
        return self.byte_size + self.label_byte_size


def _freeze_public_value(value: Any) -> Any:
    """Copy nested metadata into containers that cannot mutate engine state."""
    if isinstance(value, dict):
        return MappingProxyType(
            {key: _freeze_public_value(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_public_value(item) for item in value)
    if isinstance(value, set):
        return frozenset(_freeze_public_value(item) for item in value)
    return value


@dataclass(frozen=True)
class CaptureView:
    """Read-only public metadata for an engine-owned capture.

    Capture text is retrieved through the bounded slice and search APIs. This
    view intentionally has no raw lines, chunks, embedding arrays, SQLite
    connections, or reader and deferred-close bookkeeping.
    """

    capture_id: str
    label: str
    timestamp: float
    line_count: int
    input_byte_size: int
    content_type: str
    diff_meta: Optional[Mapping[str, Any]]
    truncated: bool
    original_byte_size: Optional[int]
    command_exit_code: Optional[int]
    timed_out: bool
    semantic_index_state: str
    source: str
    duration_ms: Optional[float]
    structured_metrics: Mapping[str, Any]
    evicted_captures: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    evicted_captures_omitted: int = 0

    @property
    def byte_size(self) -> int:
        return self.input_byte_size

    @property
    def label_byte_size(self) -> int:
        return len(self.label.encode("utf-8"))

    @property
    def retained_byte_size(self) -> int:
        return self.byte_size + self.label_byte_size


@dataclass(frozen=True)
class CaptureDiagnostics:
    """Supported semantic-index statistics for diagnostics and benchmarks."""

    capture_id: str
    semantic_index_state: str
    lexical_chunk_count: int
    semantic_chunk_count: int
    semantic_input_bytes: int
    retained_embedding_bytes: int


# Keep the public type name pointed at the safe metadata view. Live storage is
# represented only by the private _CaptureState class.
Capture = CaptureView
