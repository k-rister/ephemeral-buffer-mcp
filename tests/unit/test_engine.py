"""
Comprehensive unit & integration tests for EphemeralEngine and MCP Server tools.
"""

import base64
import gc
import hashlib
import hmac
import io
import json
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import ephemeral_buffer_mcp.engine as engine_module
import ephemeral_buffer_mcp.semantic_index as semantic_index
from ephemeral_buffer_mcp.config import (
    CATALOGUE_EMBEDDING_MODEL,
    DEFAULT_MAX_CAPTURES,
    FP32_EMBEDDING_MODEL,
    load_settings,
)
from ephemeral_buffer_mcp.engine import (
    HYBRID_LEXICAL_WEIGHT,
    MAX_CAPTURE_EVICTION_DETAILS,
    MAX_SEARCH_CONTEXT_LINES,
    MAX_SEARCH_TOP_K,
    PREVIEW_MAX_BYTES,
    SEARCH_MATCH_CONTEXT_MAX_BYTES,
    SEARCH_MATCH_SNIPPET_MAX_BYTES,
    SEARCH_SNIPPET_MAX_BYTES,
    CaptureView,
    Chunk,
    EphemeralEngine,
    SemanticIndexBudgetExceededError,
    _bounded_join_lines,
    _bounded_preview,
    _CaptureState,
    _decode_git_path,
    GitPathDecodeError,
    _parse_git_diff_paths,
    _parse_unified_file_path,
    detect_content_type,
    detect_signals,
    estimate_tokens,
    estimate_tokens_from_bytes,
    parse_unified_diff,
    process_peak_rss_bytes,
    process_rss_bytes,
    sqlite_fts5_available,
)
from ephemeral_buffer_mcp.schema_versions import CAPTURE_SUMMARY_SCHEMA_VERSION


LEGACY_ENGINE_EXPORTS = frozenset(
    {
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
        "EphemeralEngine",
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
    }
)

PRIVATE_ENGINE_HELPERS = frozenset(
    {
        "_CaptureState",
        "_bounded_join_lines",
        "_bounded_preview",
        "_decode_git_path",
        "_parse_git_diff_paths",
        "_parse_unified_file_path",
    }
)


def _semantic_index_threads():
    """Return the live on-demand semantic index pool threads, by their public names."""
    return {
        thread
        for thread in threading.enumerate()
        if thread.name.startswith("semantic-index")
    }


class TestEngineCompatibility(unittest.TestCase):
    def test_all_matches_legacy_surface(self):
        self.assertEqual(set(engine_module.__all__), LEGACY_ENGINE_EXPORTS)

    def test_wildcard_import_matches_legacy_surface(self):
        namespace = {}
        exec("from ephemeral_buffer_mcp.engine import *", namespace)
        self.assertEqual(set(namespace) - {"__builtins__"}, LEGACY_ENGINE_EXPORTS)

    def test_private_helpers_remain_directly_importable(self):
        for name in PRIVATE_ENGINE_HELPERS:
            with self.subTest(name=name):
                self.assertTrue(hasattr(engine_module, name))

        self.assertFalse(PRIVATE_ENGINE_HELPERS & set(engine_module.__all__))


class TestEngineClassification(unittest.TestCase):
    def test_capture_preserves_legacy_positional_field_order(self):
        capture = _CaptureState(
            "cap-legacy",
            "legacy",
            0.0,
            [],
            0,
            [],
            None,
            None,
            "text",
            None,
            False,
            None,
            None,
            False,
            "not-requested",
            0,
            False,
        )
        self.assertEqual(capture.semantic_index_state, "not-requested")
        self.assertEqual(capture.active_readers, 0)
        self.assertFalse(capture.storage_close_pending)
        self.assertEqual(capture.source, "capture")
        self.assertIsNone(capture.duration_ms)
        self.assertEqual(capture.structured_metrics, {})

    def test_preview_budget_smaller_than_marker_remains_bounded(self):
        preview = _bounded_preview("content", max_bytes=1)
        self.assertLessEqual(len(preview.encode("utf-8")), 1)

    def test_sqlite_fts5_probe_reports_missing_capability(self):
        class BrokenConnection:
            def __init__(self):
                self.closed = False

            def execute(self, _statement):
                raise sqlite3.OperationalError("fts5 unavailable")

            def close(self):
                self.closed = True

        connection = BrokenConnection()
        with patch(
            "ephemeral_buffer_mcp.engine.sqlite3.connect", return_value=connection
        ):
            self.assertFalse(sqlite_fts5_available())
        self.assertTrue(connection.closed)

    def test_empty_and_non_diff_input_has_no_diff_metadata(self):
        self.assertIsNone(parse_unified_diff([]))
        self.assertIsNone(
            parse_unified_diff(["ordinary text", "with no patch markers"])
        )
        self.assertIsNone(
            parse_unified_diff(["@@ -1 +1 @@", "context without a file header"])
        )

    def test_parse_unified_diff_accepts_long_preambles(self):
        parsed = parse_unified_diff(
            ["ordinary preamble"] * 51
            + [
                "--- a/example.py",
                "+++ b/example.py",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )

        self.assertEqual(parsed["total_files"], 1)
        self.assertEqual(parsed["total_additions"], 1)
        self.assertEqual(parsed["total_deletions"], 1)

    def test_explicit_diff_hint_accepts_long_preambles(self):
        lines = ["ordinary preamble"] * 51 + [
            "--- a/example.py",
            "+++ b/example.py",
            "@@ -1 +1 @@",
            "-old",
            "+new",
        ]

        content_type, diff_meta = detect_content_type(lines, content_type_hint="diff")

        self.assertEqual(content_type, "diff")
        self.assertEqual(diff_meta["total_files"], 1)
        self.assertEqual(diff_meta["total_additions"], 1)
        self.assertEqual(diff_meta["total_deletions"], 1)

    def test_auto_detection_does_not_parse_large_non_diff_content(self):
        lines = ["ordinary command output without diff markers"] * 1000

        with patch(
            "ephemeral_buffer_mcp.engine.common.parse_unified_diff"
        ) as parse_diff:
            content_type, diff_meta = detect_content_type(lines)

        parse_diff.assert_not_called()
        self.assertEqual(content_type, "text")
        self.assertIsNone(diff_meta)

    def test_auto_detection_uses_diff_like_label_without_full_parse(self):
        lines = ["ordinary command output"] * 1000

        with patch(
            "ephemeral_buffer_mcp.engine.common.parse_unified_diff"
        ) as parse_diff:
            content_type, diff_meta = detect_content_type(lines, label="git diff")

        parse_diff.assert_not_called()
        self.assertEqual(content_type, "diff")
        self.assertIsNone(diff_meta)

    def test_auto_detection_parses_diff_marker_in_bounded_prefix(self):
        lines = [
            "--- a/example.py",
            "+++ b/example.py",
            "@@ -1 +1 @@",
            "-old",
            "+new",
        ]

        content_type, diff_meta = detect_content_type(lines)

        self.assertEqual(content_type, "diff")
        self.assertEqual(diff_meta["total_files"], 1)
        self.assertEqual(diff_meta["total_additions"], 1)
        self.assertEqual(diff_meta["total_deletions"], 1)

    def test_parse_unified_diff_handles_fallback_and_file_statuses(self):
        fallback = parse_unified_diff(
            [
                "--- a/fallback.py",
                "+++ b/fallback.py",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )
        self.assertEqual(fallback["total_files"], 1)
        self.assertEqual(fallback["files"][0]["path"], "fallback.py")
        self.assertEqual(fallback["total_additions"], 1)
        self.assertEqual(fallback["total_deletions"], 1)

        statuses = parse_unified_diff(
            [
                "diff --git a/added.py b/added.py",
                "new file mode 100644",
                "--- /dev/null",
                "+++ b/added.py",
                "@@ -0,0 +1 @@",
                "+added",
                "diff --git a/deleted.py b/deleted.py",
                "deleted file mode 100644",
                "--- a/deleted.py",
                "+++ /dev/null",
                "@@ -1 +0,0 @@",
                "-deleted",
                "diff --git a/old.py b/new.py",
                "similarity index 90%",
                "rename from old.py",
                "rename to new.py",
            ]
        )
        self.assertEqual(
            [item["status"] for item in statuses["files"]],
            ["added", "deleted", "renamed"],
        )
        self.assertEqual(statuses["files"][0]["path"], "added.py")
        self.assertEqual(statuses["files"][1]["path"], "deleted.py")

    def test_parse_unified_diff_normalizes_paired_git_prefixes(self):
        for old_path, new_path, expected_path in (
            ("i/src/file.txt", "w/src/file.txt", "src/file.txt"),
            ("source/src/file.txt", "target/src/file.txt", "src/file.txt"),
            (
                "source/first file.txt",
                "target/first file.txt",
                "first file.txt",
            ),
        ):
            with self.subTest(old_path=old_path, new_path=new_path):
                parsed = parse_unified_diff(
                    [
                        f"diff --git {old_path} {new_path}",
                        f"--- {old_path}",
                        f"+++ {new_path}",
                        "@@ -1 +1 @@",
                        "-old",
                        "+new",
                    ]
                )

                self.assertEqual(parsed["total_files"], 1)
                self.assertEqual(parsed["files"][0]["path"], expected_path)
                self.assertEqual(parsed["files"][0]["old_path"], expected_path)
                self.assertEqual(parsed["files"][0]["new_path"], expected_path)
                self.assertEqual(parsed["files"][0]["status"], "modified")

    def test_parse_plain_unified_diff_strips_matching_git_style_prefixes(self):
        parsed = parse_unified_diff(
            [
                "--- a/foo.txt",
                "+++ a/foo.txt",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )

        self.assertEqual(parsed["total_files"], 1)
        self.assertEqual(parsed["files"][0]["path"], "foo.txt")
        self.assertEqual(parsed["files"][0]["old_path"], "foo.txt")
        self.assertEqual(parsed["files"][0]["new_path"], "foo.txt")
        self.assertEqual(parsed["files"][0]["status"], "modified")

        renamed = parse_unified_diff(
            [
                "--- source/foo.txt",
                "+++ target/foo.txt",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )
        self.assertEqual(renamed["files"][0]["old_path"], "source/foo.txt")
        self.assertEqual(renamed["files"][0]["new_path"], "target/foo.txt")
        self.assertEqual(renamed["files"][0]["status"], "renamed")

    def test_diff_path_helpers_handle_malformed_headers_and_spaced_renames(self):
        self.assertIsNone(_parse_git_diff_paths("ordinary text"))
        self.assertEqual(
            _parse_git_diff_paths("diff --git a/old file.txt b/new file.txt"),
            ("a/old file.txt", "b/new file.txt"),
        )
        self.assertIsNone(_parse_unified_file_path("+++ file.txt", "--- "))
        self.assertIsNone(_parse_unified_file_path('--- "unterminated', "--- "))
        self.assertIsNone(_parse_unified_file_path("--- ", "--- "))

    def test_parse_plain_added_and_deleted_unified_diff_paths(self):
        parsed = parse_unified_diff(
            [
                "--- /dev/null",
                "+++ b/added file.txt",
                "@@ -0,0 +1 @@",
                "+new content",
                "--- a/deleted file.txt",
                "+++ /dev/null",
                "@@ -1 +0,0 @@",
                "-old content",
            ]
        )

        self.assertEqual(
            [(item["path"], item["status"]) for item in parsed["files"]],
            [("added file.txt", "added"), ("deleted file.txt", "deleted")],
        )

    def test_parse_git_diff_falls_back_to_paired_headers_and_handles_empty_hunks(self):
        parsed = parse_unified_diff(
            [
                "diff --git malformed-header",
                "--- a/file.txt",
                "+++ b/file.txt",
                "@@ -1 +1 @@",
                "-old",
                "+new",
                "diff --git a/empty.txt b/empty.txt",
                "--- a/empty.txt",
                "+++ b/empty.txt",
                "@@ -0,0 +0,0 @@",
            ]
        )

        self.assertEqual(parsed["total_files"], 2)
        self.assertEqual(
            [(item["path"], item["status"], item["hunks"]) for item in parsed["files"]],
            [
                ("file.txt", "modified", 1),
                ("empty.txt", "modified", 1),
            ],
        )

    def test_paired_headers_reclassify_ambiguous_spaced_git_rename(self):
        parsed = parse_unified_diff(
            [
                "diff --git a/name b/file b/name b/file",
                "--- a/name b/file b/name",
                "+++ b/file",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )

        self.assertEqual(parsed["total_files"], 1)
        self.assertEqual(parsed["files"][0]["old_path"], "name b/file b/name")
        self.assertEqual(parsed["files"][0]["new_path"], "file")
        self.assertEqual(parsed["files"][0]["path"], "file")
        self.assertEqual(parsed["files"][0]["status"], "renamed")

    def test_parse_real_git_diff_preserves_multiple_filenames_with_spaces(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, content in (
                ("first file.txt", "first\n"),
                ("second file.txt", "second\n"),
            ):
                with open(f"{directory}/{name}", "w", encoding="utf-8") as stream:
                    stream.write(content)
            subprocess.run(["git", "init", "-q"], cwd=directory, check=True)
            subprocess.run(
                ["git", "add", "--", "first file.txt", "second file.txt"],
                cwd=directory,
                check=True,
            )
            diff_commands = (
                [
                    "git",
                    "-c",
                    "core.quotePath=false",
                    "diff",
                    "--cached",
                    "--no-ext-diff",
                    "--",
                ],
                [
                    "git",
                    "-c",
                    "core.quotePath=false",
                    "-c",
                    "diff.mnemonicPrefix=true",
                    "diff",
                    "--cached",
                    "--no-ext-diff",
                    "--",
                ],
                [
                    "git",
                    "-c",
                    "core.quotePath=false",
                    "diff",
                    "--cached",
                    "--no-ext-diff",
                    "--src-prefix=source/",
                    "--dst-prefix=target/",
                    "--",
                ],
            )
            diffs = [
                subprocess.run(
                    command,
                    cwd=directory,
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout.splitlines()
                for command in diff_commands
            ]

        for diff in diffs:
            with self.subTest(diff_header=diff[0]):
                parsed = parse_unified_diff(diff)
                self.assertEqual(parsed["total_files"], 2)
                self.assertEqual(parsed["total_additions"], 2)
                self.assertEqual(parsed["total_deletions"], 0)
                self.assertEqual(
                    [
                        (
                            item["path"],
                            item["status"],
                            item["additions"],
                            item["deletions"],
                        )
                        for item in parsed["files"]
                    ],
                    [
                        ("first file.txt", "added", 1, 0),
                        ("second file.txt", "added", 1, 0),
                    ],
                )

    def test_parse_plain_multi_file_unified_diff_with_timestamps(self):
        parsed = parse_unified_diff(
            [
                "--- first file.txt\t2026-10-01 12:00:00",
                "+++ first file.txt\t2026-10-01 12:00:01",
                "@@ -1 +1 @@",
                "-first old",
                "+first new",
                "--- second file.txt\t2026-10-01 12:00:00",
                "+++ second file.txt\t2026-10-01 12:00:01",
                "@@ -1 +1 @@",
                "-second old",
                "+second new",
            ]
        )

        self.assertEqual(parsed["total_files"], 2)
        self.assertEqual(parsed["total_additions"], 2)
        self.assertEqual(parsed["total_deletions"], 2)
        self.assertEqual(
            [
                (item["path"], item["additions"], item["deletions"])
                for item in parsed["files"]
            ],
            [("first file.txt", 1, 1), ("second file.txt", 1, 1)],
        )

    def test_parse_unified_diff_keeps_header_like_hunk_content_in_current_file(self):
        parsed = parse_unified_diff(
            [
                "--- source file.txt",
                "+++ source file.txt",
                "@@ -1 +1 @@",
                "--- old content that resembles a file header",
                "+++ new content that resembles a file header",
            ]
        )

        self.assertEqual(parsed["total_files"], 1)
        self.assertEqual(parsed["files"][0]["path"], "source file.txt")
        self.assertEqual(parsed["files"][0]["additions"], 1)
        self.assertEqual(parsed["files"][0]["deletions"], 1)

    def test_parse_unified_diff_counts_header_like_hunk_content(self):
        parsed = parse_unified_diff(
            [
                "diff --git a/loop.c b/loop.c",
                "--- a/loop.c",
                "+++ b/loop.c",
                "@@ -1 +1 @@",
                "---i;",
                "+++i;",
                "diff --git a/other.c b/other.c",
                "--- a/other.c",
                "+++ b/other.c",
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )

        self.assertEqual(parsed["total_additions"], 2)
        self.assertEqual(parsed["total_deletions"], 2)
        self.assertEqual(parsed["files"][0]["additions"], 1)
        self.assertEqual(parsed["files"][0]["deletions"], 1)

    def test_parse_unified_diff_decodes_git_quoted_paths(self):
        parsed = parse_unified_diff(
            [
                'diff --git "a/src/caf\\303\\251 notes.txt" "b/src/caf\\303\\251 notes.txt"',
                '--- "a/src/caf\\303\\251 notes.txt"',
                '+++ "b/src/caf\\303\\251 notes.txt"',
                "@@ -1 +1 @@",
                "-old",
                "+new",
            ]
        )

        self.assertEqual(parsed["files"][0]["path"], "src/café notes.txt")
        self.assertEqual(parsed["files"][0]["old_path"], "src/café notes.txt")
        self.assertEqual(parsed["files"][0]["new_path"], "src/café notes.txt")

    def test_git_path_decoder_handles_malformed_and_unknown_escapes(self):
        self.assertEqual(_decode_git_path("trailing\\"), "trailing\\")
        self.assertEqual(_decode_git_path(r"unknown\q"), "unknownq")
        self.assertIsNone(_parse_git_diff_paths("diff --git a/only-one-path"))

    def test_invalid_git_path_escapes_do_not_crash_diff_parsers(self):
        for token in (r"octal\777", r"unicode\€"):
            with self.subTest(token=token):
                with self.assertRaises(GitPathDecodeError):
                    _decode_git_path(token)
        self.assertIsNone(_parse_git_diff_paths(r'diff --git "\777" "\777"'))
        self.assertIsNone(_parse_git_diff_paths(r'diff --git "\777" old file b/new'))
        self.assertIsNone(_parse_unified_file_path(r'--- "\777"', "--- "))
        self.assertIsNone(
            parse_unified_diff(
                [
                    r'diff --git "\777" "\777"',
                    "@@ -1 +1 @@",
                    "-old",
                    "+new",
                ]
            )
        )

    def test_content_type_hints_and_label_detection(self):
        self.assertEqual(
            detect_content_type(["error"], content_type_hint="log"), ("log", None)
        )
        self.assertEqual(
            detect_content_type(["source"], content_type_hint="text"), ("text", None)
        )
        self.assertEqual(
            detect_content_type(["not a patch"], label="git diff command")[0], "diff"
        )
        self.assertEqual(
            detect_content_type(["build complete"], label="nightly build")[0], "log"
        )
        self.assertEqual(detect_content_type(["plain source"])[0], "text")

    def test_signal_detection_covers_success_timeout_and_non_log_paths(self):
        self.assertEqual(
            detect_signals(["2 tests passed", "OK"], "log"),
            ({}, "None (successful test run)"),
        )
        self.assertEqual(
            detect_signals(["2 tests passed", "WARNING: slow test", "OK"], "log"),
            ({"warning": 1}, "warning: 1"),
        )
        self.assertEqual(
            detect_signals(["2 tests passed", "2 warnings", "OK"], "log"),
            ({"warning": 1}, "warning: 1"),
        )
        self.assertEqual(
            detect_signals(["2 tests passed", "0 warnings", "OK"], "log"),
            ({}, "None (successful test run)"),
        )
        timeout_signals, timeout_summary = detect_signals(
            ["command stopped"], "log", command_exit_code=0, timed_out=True
        )
        self.assertEqual(timeout_signals, {})
        self.assertEqual(timeout_summary, "None detected")
        self.assertEqual(
            detect_signals(["error in source"], "text"),
            ({}, "None (non-log content)"),
        )

        signals, summary = detect_signals(["0 errors", "ERROR: command crashed"], "log")
        self.assertEqual(signals, {"error": 1})
        self.assertEqual(summary, "error: 1")

        mixed_signals, mixed_summary = detect_signals(
            ["FAILED: 1 failure, 0 errors"], "log"
        )
        self.assertEqual(mixed_signals, {"failure": 1})
        self.assertEqual(mixed_summary, "failure: 1")

    def test_token_estimates_are_deterministic_and_null_safe(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)
        self.assertEqual(estimate_tokens_from_bytes(None), None)
        self.assertEqual(estimate_tokens_from_bytes(0), 0)
        self.assertEqual(estimate_tokens_from_bytes(9), 3)

    def test_storage_cleanup_ignores_captures_without_storage(self):
        engine = EphemeralEngine(max_captures=1)
        self.addCleanup(engine.shutdown)
        capture = engine._ingest_state("no storage payload", label="no-storage")
        capture.fts_conn = None

        engine._close_capture_storage(capture)
        self.assertIsNone(capture.fts_conn)

    def test_storage_cleanup_logs_and_swallows_close_failure(self):
        engine = EphemeralEngine(max_captures=1)
        self.addCleanup(engine.shutdown)
        capture = engine._ingest_state(
            "cleanup failure payload", label="cleanup-failure"
        )

        class BrokenStorage:
            def close(self):
                raise RuntimeError("close failed")

        capture.fts_conn = BrokenStorage()
        with self.assertLogs("ephemeral_buffer.engine", level="ERROR") as events:
            engine._close_capture_storage(capture)

        self.assertTrue(
            any("capture_storage_cleanup_failed" in event for event in events.output)
        )


class TestEphemeralEngine(unittest.TestCase):
    def _new_engine(self, *args, **kwargs):
        engine = EphemeralEngine(*args, **kwargs)
        self.addCleanup(engine.shutdown)
        return engine

    def test_semantic_coordinator_owns_state_and_embedding_publication_guards(self):
        self.assertNotIn("embedding_model", EphemeralEngine.__dict__)
        engine = self._new_engine(embedding_warmup=False, semantic_prefetch=False)
        self.assertNotIn("embedding_model", engine.__dict__)
        missing = SimpleNamespace(
            capture_id="missing",
            active_readers=0,
            embeddings=None,
        )
        vectors = np.zeros((1, 384), dtype=np.float32)
        self.assertFalse(engine.publish_embeddings(missing, vectors))

        view = engine.ingest("retained capture")
        capture = engine._get_capture_state(view.capture_id)
        capture.embeddings = vectors
        self.assertFalse(engine.publish_embeddings(capture, vectors))

    def test_semantic_dependency_helpers_report_unavailable_backend(self):
        with patch(
            "ephemeral_buffer_mcp.semantic_index.importlib.util.find_spec",
            side_effect=ValueError("module has no import specification"),
        ):
            self.assertFalse(semantic_index._semantic_dependencies_available())

        with (
            patch.object(semantic_index, "np", object()),
            patch.object(semantic_index, "TextEmbedding", None),
            patch(
                "builtins.__import__", side_effect=ImportError("ONNX backend missing")
            ),
        ):
            with self.assertRaisesRegex(
                engine_module.SemanticBackendUnavailableError, "full distribution"
            ):
                semantic_index._load_semantic_dependencies()

    def test_lazy_semantic_backend_import_failure_returns_typed_search_error(self):
        with (
            patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}),
            patch(
                "ephemeral_buffer_mcp.semantic_index._semantic_dependencies_available",
                return_value=True,
            ),
        ):
            engine = self._new_engine(embedding_warmup=False, semantic_prefetch=False)
        try:
            unavailable = engine_module.SemanticBackendUnavailableError(
                "missing dependency"
            )
            with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}):
                with patch(
                    "ephemeral_buffer_mcp.semantic_index._load_semantic_dependencies",
                    side_effect=unavailable,
                ):
                    with self.assertRaises(
                        engine_module.SemanticBackendUnavailableError
                    ):
                        engine._semantic_index._get_embedding_model()
            self.assertFalse(engine._semantic_index.semantic_backend_available)

            engine._semantic_index.semantic_backend_available = True
            capture = engine.ingest("semantic dependency probe content")
            with patch.object(
                engine._semantic_index, "await_semantic_index", side_effect=unavailable
            ):
                result = engine.search(
                    "dependency probe", mode="semantic", capture_id=capture.capture_id
                )
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["error_code"], "semantic_backend_unavailable")
            self.assertFalse(engine._semantic_index.semantic_backend_available)
        finally:
            engine.shutdown()

    def test_lexical_search_works_without_semantic_dependencies(self):
        with patch(
            "ephemeral_buffer_mcp.semantic_index._semantic_dependencies_available",
            return_value=False,
        ):
            engine = self._new_engine(
                max_captures=1,
                embedding_warmup=True,
                semantic_prefetch=True,
            )
        try:
            capture = engine.ingest("needle in lexical content", label="lexical-only")
            bm25 = engine.search("needle", mode="bm25", capture_id=capture.capture_id)
            self.assertEqual(bm25["status"], "ok")
            self.assertTrue(bm25["matches"])

            for mode in ("hybrid", "semantic"):
                result = engine.search(
                    "needle", mode=mode, capture_id=capture.capture_id
                )
                self.assertEqual(result["status"], "error")
                self.assertEqual(result["error_code"], "semantic_backend_unavailable")
                self.assertIn("ephemeral-buffer-mcp", result["message"])

            stats = engine.get_buffer_stats()
            self.assertFalse(stats["semantic_backend_available"])
            self.assertEqual(stats["embedding_warmup_state"], "unavailable")
            self.assertFalse(engine.start_embedding_warmup())
        finally:
            engine.shutdown()

    @classmethod
    def setUpClass(cls):
        cls.engine = EphemeralEngine(max_captures=3)

    @classmethod
    def tearDownClass(cls):
        try:
            cls.engine.shutdown()
        finally:
            super().tearDownClass()

    def test_01_ingest_and_bm25_search(self):
        sample_log = """
2026-08-26 09:00:01 [INFO] Server starting up on port 8080...
2026-08-26 09:00:02 [INFO] Initializing authentication middleware
2026-08-26 09:00:03 [DEBUG] Connecting to redis cache at 127.0.0.1:6379
2026-08-26 09:00:04 [INFO] Ready to receive traffic
2026-08-26 09:05:12 [WARN] High latency detected in worker-thread-4
2026-08-26 09:05:13 [ERROR] Unhandled exception occurred:
java.lang.NullPointerException: Cannot invoke "UserSession.getRoles()" because "session" is null
    at com.example.auth.SecurityFilter.doFilter(SecurityFilter.java:142)
    at org.apache.catalina.core.ApplicationFilterChain.internalDoFilter(ApplicationFilterChain.java:189)
2026-08-26 09:05:14 [INFO] Request completed with status HTTP 500
2026-08-26 09:05:15 [INFO] Worker healthcheck OK
"""
        cap = self.engine._ingest_state(sample_log.strip(), label="auth-service-log")
        self.assertEqual(cap.label, "auth-service-log")
        self.assertGreater(cap.line_count, 0)

        # 1. Exact BM25 keyword query
        res_bm25 = self.engine.search("NullPointerException UserSession", mode="bm25")
        self.assertEqual(res_bm25["status"], "ok")
        self.assertGreater(len(res_bm25["matches"]), 0)
        best_match = res_bm25["matches"][0]
        self.assertIn("NullPointerException", best_match["snippet"])
        self.assertIn(
            "SecurityFilter.java:142",
            best_match["snippet"],
            msg="BM25 search should retrieve the exact exception context",
        )

    def test_02_semantic_search(self):
        sample_log = """
[10:00:00] Ingesting telemetry data batch #440
[10:00:01] Worker pool health check: 8/8 nodes healthy
[10:00:02] Initiating replication sync across cluster nodes
[10:00:03] Node us-west-2b reported: IO stream unexpectedly terminated; remote host closed TCP connection
[10:00:04] Fallback to secondary read replica initiated
[10:00:05] Resuming telemetry pipeline batch #441
"""
        self.engine._ingest_state(sample_log.strip(), label="cluster-telemetry")

        # Query uses semantic phrasing without using the literal words "TCP connection" or "unexpectedly terminated"
        res_sem = self.engine.search(
            "where did the network disconnect?", mode="semantic"
        )
        self.assertEqual(res_sem["status"], "ok")
        self.assertGreater(len(res_sem["matches"]), 0)
        best_match = res_sem["matches"][0]
        self.assertIn(
            "remote host closed TCP connection",
            best_match["snippet"],
            msg="Semantic search should retrieve the network disconnect context",
        )

    def test_03_hybrid_search(self):
        sample_log = """
STEP 1: Compiling typescript sources...
[TS] src/index.ts: Compilation succeeded.
STEP 2: Running integration tests...
[TEST] TestSuite 'PaymentGateway' started.
[TEST] Testing Stripe webhook handler...
[FAIL] PaymentGateway: Expected status 200 but received 402 Payment Required.
       Details: The customer's credit card was declined by the cardholder bank.
STEP 3: Summary
2 tests passed, 1 test failed.
"""
        self.engine._ingest_state(sample_log.strip(), label="ci-test-run")

        res_hybrid = self.engine.search(
            "why did payment test fail card declined?", mode="hybrid"
        )
        self.assertEqual(res_hybrid["status"], "ok")
        self.assertGreater(len(res_hybrid["matches"]), 0)
        best = res_hybrid["matches"][0]
        self.assertIn(
            "Payment Required",
            best["snippet"],
            msg="Hybrid search should retrieve the failing payment-test context",
        )

    def test_search_query_semantics_and_mode_validation(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state(
            "alpha beta\nECONNREFUSED: port=5432\nfoo.bar literal\n",
            label="query-semantics",
        )

        self.assertGreater(len(engine.search_bm25(capture, "foo.*")), 0)
        self.assertGreater(len(engine.search_bm25(capture, "foo.bar")), 0)
        self.assertEqual(engine.search_bm25(capture, "!!!"), [])

        invalid = engine.search("alpha", mode="regex")
        self.assertEqual(invalid["status"], "error")
        self.assertIn("Unsupported search mode", invalid["message"])

    def test_hybrid_prioritizes_lexical_matches(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state("noise line\n" * 8, label="hybrid-ranking")

        with (
            patch.object(engine, "search_bm25", return_value=[(1, 0.1)]),
            patch.object(engine, "search_semantic", return_value=[(0, 0.9)]),
        ):
            result = engine.search(
                "exact error", mode="hybrid", capture_id=capture.capture_id, top_k=1
            )

        self.assertEqual(result["matches"][0]["chunk_id"], 1)

    def test_search_context_is_exact_and_bounded(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state(
            "first\nMATCH alpha\nthird\nfourth\nfifth", label="context-boundaries"
        )

        result = engine.search(
            "MATCH",
            mode="bm25",
            capture_id=capture.capture_id,
            top_k=1,
            context_lines=0,
        )
        match = result["matches"][0]
        self.assertEqual(match["context_start_line"], 1)
        self.assertEqual(match["context_end_line"], 4)
        self.assertEqual(match["context"], "first\nMATCH alpha\nthird\nfourth")

        edge = engine.search(
            "fifth",
            mode="bm25",
            capture_id=capture.capture_id,
            top_k=1,
            context_lines=1,
        )
        self.assertEqual(edge["matches"][0]["context_start_line"], 2)
        self.assertEqual(edge["matches"][0]["context_end_line"], 5)
        self.assertEqual(
            edge["matches"][0]["context"], "MATCH alpha\nthird\nfourth\nfifth"
        )

        self.assertEqual(engine.search("MATCH", context_lines=-1)["status"], "error")
        self.assertEqual(engine.search("MATCH", top_k=0)["status"], "error")
        self.assertEqual(
            engine.search("MATCH", top_k=MAX_SEARCH_TOP_K + 1)["error_code"],
            "top_k_limit_exceeded",
        )
        self.assertEqual(
            engine.search("MATCH", context_lines=MAX_SEARCH_CONTEXT_LINES + 1)[
                "error_code"
            ],
            "context_limit_exceeded",
        )

    def test_search_reports_exact_lexical_hit_lines_separately_from_chunk_range(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state(
            "unrelated\nprefix needle suffix\nother\nneedle_inside\nend",
            label="exact-lexical-lines",
        )

        result = engine.search(
            "needle",
            mode="bm25",
            capture_id=capture.capture_id,
            top_k=1,
            context_lines=0,
        )

        match = result["matches"][0]
        self.assertEqual(match["matched_range"], "L1-L4")
        self.assertEqual(match["matched_line_numbers"], [2, 4])
        self.assertIn(">>     2 | prefix needle suffix", match["snippet"])
        self.assertIn(">>     4 | needle_inside", match["snippet"])

    def test_search_context_and_snippet_are_bounded_for_wide_ranges(self):
        engine = self._new_engine(max_captures=1)
        content = "\n".join(["needle", *("x" * 20_000 for _ in range(80))])
        capture = engine._ingest_state(content, label="wide-context")

        result = engine.search(
            "needle",
            mode="bm25",
            capture_id=capture.capture_id,
            top_k=1,
            context_lines=MAX_SEARCH_CONTEXT_LINES,
        )

        match = result["matches"][0]
        self.assertLessEqual(
            len(match["context"].encode("utf-8")), SEARCH_MATCH_CONTEXT_MAX_BYTES
        )
        self.assertLessEqual(
            len(match["snippet"].encode("utf-8")), SEARCH_MATCH_SNIPPET_MAX_BYTES
        )
        self.assertTrue(match["context_truncated"])
        self.assertTrue(match["snippet_truncated"])
        self.assertEqual(
            engine.search("needle", context_lines=MAX_SEARCH_CONTEXT_LINES + 1)[
                "error_code"
            ],
            "context_limit_exceeded",
        )

    def test_search_deduplicates_overlapping_contexts_before_top_k(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state(
            "\n".join(f"line {i}" for i in range(1, 11)), label="overlap-ranking"
        )

        with patch.object(
            engine,
            "search_bm25",
            return_value=[(0, 1.0), (1, 0.9), (3, 0.8)],
        ):
            result = engine.search(
                "line",
                mode="bm25",
                capture_id=capture.capture_id,
                top_k=2,
                context_lines=0,
            )

        self.assertEqual([match["chunk_id"] for match in result["matches"]], [0, 3])

    def test_search_dedup_keeps_matches_that_reveal_new_lines(self):
        engine = self._new_engine(max_captures=1, semantic_chunk_lines=8)
        capture = engine._ingest_state(
            "\n".join(f"line {i}" for i in range(1, 17)), label="dedup-visibility"
        )
        # Semantic windows L1-8 and L9-16: contexts overlap, but the second reveals lines 12-16.
        with patch.object(engine, "search_semantic", return_value=[(0, 0.9), (1, 0.8)]):
            result = engine.search(
                "line",
                mode="semantic",
                capture_id=capture.capture_id,
                top_k=5,
                context_lines=3,
            )
        self.assertEqual(
            [m["matched_range"] for m in result["matches"]], ["L1-L8", "L9-L16"]
        )

        # Lexical windows L9-12, L13-16, L7-10: L7-10 overlaps the first match's lines, and
        # L13-16 is dropped only when the first match's context already shows all of it.
        with patch.object(
            engine, "search_bm25", return_value=[(4, 1.0), (6, 0.9), (3, 0.8)]
        ):
            wide = engine.search(
                "line",
                mode="bm25",
                capture_id=capture.capture_id,
                top_k=5,
                context_lines=4,
            )
            narrow = engine.search(
                "line",
                mode="bm25",
                capture_id=capture.capture_id,
                top_k=5,
                context_lines=1,
            )
        self.assertEqual([m["matched_range"] for m in wide["matches"]], ["L9-L12"])
        self.assertEqual(
            [m["matched_range"] for m in narrow["matches"]], ["L9-L12", "L13-L16"]
        )

    def test_search_snippet_bounds_long_utf8_lines(self):
        engine = self._new_engine(max_captures=1)
        long_line = "MATCH " + "é" * (SEARCH_SNIPPET_MAX_BYTES * 2)
        capture = engine._ingest_state(long_line, label="long-search-line")

        result = engine.search(
            "MATCH", mode="bm25", capture_id=capture.capture_id, top_k=1
        )
        snippet = result["matches"][0]["snippet"]

        self.assertLessEqual(len(snippet.encode("utf-8")), SEARCH_SNIPPET_MAX_BYTES)
        self.assertIn("search line truncated", snippet)

    def test_search_reader_defers_storage_close_during_eviction(self):
        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        capture = engine._ingest_state(
            "target value\nsecond line", label="reader-lifetime"
        )
        capture.embeddings = np.zeros((1, 384), dtype=np.float32)
        view = engine.get_capture()
        self.assertIsInstance(view, CaptureView)
        self.assertEqual(view.capture_id, capture.capture_id)
        self.assertFalse(hasattr(view, "raw_lines"))
        self.assertFalse(hasattr(view, "embeddings"))
        with self.assertRaises(AttributeError):
            view.label = "changed"
        entered = threading.Event()
        proceed = threading.Event()
        original_search = engine._search_capture

        def blocked_search(*args, **kwargs):
            entered.set()
            self.assertTrue(proceed.wait(timeout=2))
            return original_search(*args, **kwargs)

        with patch.object(engine, "_search_capture", side_effect=blocked_search):
            result_holder = {}
            search_thread = threading.Thread(
                target=lambda: result_holder.setdefault(
                    "result",
                    engine.search("target", mode="bm25", capture_id=capture.capture_id),
                )
            )
            search_thread.start()
            self.assertTrue(entered.wait(timeout=2))

            engine._ingest_state("replacement capture", label="replacement")
            self.assertNotIn(capture.capture_id, engine._captures)
            self.assertTrue(capture.storage_close_pending)
            self.assertIsNotNone(capture.fts_conn)
            deferred = engine.get_buffer_stats()
            self.assertEqual(deferred["deferred_storage_capture_count"], 1)
            self.assertEqual(deferred["deferred_storage_readers"], 1)
            self.assertEqual(
                deferred["deferred_storage_bytes"],
                capture.retained_byte_size + capture.embeddings.nbytes,
            )
            self.assertEqual(
                deferred["accounted_bytes"],
                deferred["total_bytes"] + deferred["deferred_storage_bytes"],
            )

            proceed.set()
            search_thread.join(timeout=2)

        self.assertFalse(search_thread.is_alive())
        self.assertEqual(result_holder["result"]["status"], "ok")
        self.assertEqual(
            result_holder["result"]["matches"][0]["context"],
            "target value\nsecond line",
        )
        self.assertIsNone(capture.fts_conn)
        released = engine.get_buffer_stats()
        self.assertEqual(released["deferred_storage_capture_count"], 0)
        self.assertEqual(released["deferred_storage_readers"], 0)
        self.assertEqual(released["deferred_storage_bytes"], 0)

    def test_deferred_storage_accounting_tracks_embeddings_published_by_reader(self):
        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        engine._semantic_index.embedding_model = type(
            "TestEmbedding",
            (),
            {"embed": lambda _self, texts: [[1.0] * 384 for _ in texts]},
        )()
        capture = engine._ingest_state("needle\n" * 24, label="deferred-semantic")
        entered = threading.Event()
        proceed = threading.Event()
        original_search = engine._search_capture
        snapshots = {}

        def blocked_search(*args, **kwargs):
            entered.set()
            self.assertTrue(proceed.wait(timeout=2))
            result = original_search(*args, **kwargs)
            snapshots["during"] = engine.get_buffer_stats()
            return result

        try:
            with patch.object(engine, "_search_capture", side_effect=blocked_search):
                result_holder = {}
                search_thread = threading.Thread(
                    target=lambda: result_holder.setdefault(
                        "result",
                        engine.search(
                            "needle", mode="semantic", capture_id=capture.capture_id
                        ),
                    )
                )
                search_thread.start()
                self.assertTrue(entered.wait(timeout=2))
                engine._ingest_state("replacement capture", label="replacement")
                self.assertEqual(
                    engine.get_buffer_stats()["deferred_storage_bytes"],
                    capture.retained_byte_size,
                )

                proceed.set()
                search_thread.join(timeout=5)

            self.assertFalse(search_thread.is_alive())
            self.assertEqual(result_holder["result"]["status"], "ok")
            during = snapshots["during"]
            self.assertGreater(capture.embeddings.nbytes, 0)
            self.assertEqual(
                during["deferred_storage_bytes"],
                capture.retained_byte_size + capture.embeddings.nbytes,
            )
            self.assertEqual(during["deferred_storage_readers"], 1)
            self.assertEqual(
                during["accounted_bytes"],
                during["total_bytes"] + during["deferred_storage_bytes"],
            )
            self.assertEqual(engine.get_buffer_stats()["deferred_storage_bytes"], 0)
        finally:
            engine.shutdown()

    def test_search_response_budget_bounds_materialized_matches(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state("needle\n" * 32, label="search-response-budget")
        with patch.object(
            engine, "search_bm25", return_value=[(0, 1.0), (5, 0.9), (10, 0.8)]
        ):
            result = engine.search(
                "needle",
                mode="bm25",
                capture_id=capture.capture_id,
                top_k=5,
                context_lines=0,
                response_budget_bytes=300,
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["matches"]), 1)
        self.assertTrue(result["response_matches_omitted"])
        self.assertLessEqual(len(result["matches"][0]["snippet"].encode("utf-8")), 75)
        self.assertLessEqual(len(result["matches"][0]["context"].encode("utf-8")), 75)

        with patch.object(engine, "search_bm25", return_value=[(0, 1.0)]):
            for invalid in (0, -1, True, "260"):
                invalid_result = engine.search(
                    "needle",
                    mode="bm25",
                    capture_id=capture.capture_id,
                    response_budget_bytes=invalid,
                )
                self.assertEqual(
                    invalid_result["error_code"], "invalid_response_budget"
                )

        with (
            patch.object(engine, "search_bm25", return_value=[(0, 1.0)]),
            patch(
                "ephemeral_buffer_mcp.engine.hybrid.SEARCH_MATCH_CONTEXT_MAX_BYTES",
                10,
            ),
        ):
            too_small = engine.search(
                "needle",
                mode="bm25",
                capture_id=capture.capture_id,
                context_lines=0,
                response_budget_bytes=300,
            )
        self.assertEqual(too_small["matches"], [])
        self.assertTrue(too_small["response_matches_omitted"])

    def test_search_response_budget_debits_actual_short_match_bytes(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state("needle\n" * 40, label="short-search-matches")
        with patch.object(
            engine,
            "search_bm25",
            return_value=[(0, 1.0), (2, 0.9), (4, 0.8), (6, 0.7), (8, 0.6)],
        ):
            result = engine.search(
                "needle",
                mode="bm25",
                capture_id=capture.capture_id,
                top_k=5,
                context_lines=0,
                response_budget_bytes=64 * 1024,
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(len(result["matches"]), 5)
        self.assertFalse(result["response_matches_omitted"])

    def test_lazy_semantic_search_survives_capture_eviction(self):
        class BlockingEmbedding:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def embed(self, texts):
                self.started.set()
                self.release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        embedding = BlockingEmbedding()
        engine._semantic_index.embedding_model = embedding
        capture = engine._ingest_state("semantic payload", label="lazy-eviction")
        result_holder = {}
        search_thread = threading.Thread(
            target=lambda: result_holder.setdefault(
                "result",
                engine.search(
                    "payload", mode="semantic", capture_id=capture.capture_id
                ),
            )
        )
        search_thread.start()
        self.assertTrue(embedding.started.wait(timeout=2))

        engine._ingest_state("replacement", label="evicts-lazy-search")
        self.assertNotIn(capture.capture_id, engine._captures)

        embedding.release.set()
        search_thread.join(timeout=2)
        self.assertFalse(search_thread.is_alive())
        self.assertEqual(result_holder["result"]["status"], "ok")
        self.assertEqual(result_holder["result"]["match_count"], 1)

    def test_summary_for_capture_survives_lru_eviction(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state("first capture", label="first")

        engine._ingest_state("replacement capture", label="replacement")

        self.assertEqual(engine.get_summary(capture.capture_id)["status"], "error")
        summary = engine.get_summary_for_capture(capture, include_previews=False)
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["capture_id"], capture.capture_id)
        self.assertEqual(summary["label"], "first")

    def test_get_summary_releases_engine_lock_before_scanning_signals(self):
        capture = self.engine._ingest_state("ERROR\n" * 10, content_type="log")
        scan_started = threading.Event()
        release_scan = threading.Event()
        list_finished = threading.Event()
        summary_result = {}
        failures = []
        original_detector = detect_signals

        def blocked_detector(*args, **kwargs):
            scan_started.set()
            release_scan.wait(timeout=2)
            return original_detector(*args, **kwargs)

        def summarize():
            try:
                summary_result["value"] = self.engine.get_summary(capture.capture_id)
            except BaseException as exc:
                failures.append(exc)

        def list_captures():
            try:
                self.engine.list_captures()
            except BaseException as exc:
                failures.append(exc)
            finally:
                list_finished.set()

        summary_thread = threading.Thread(target=summarize)
        list_thread = threading.Thread(target=list_captures)
        with patch(
            "ephemeral_buffer_mcp.engine.captures.detect_signals",
            side_effect=blocked_detector,
        ):
            summary_thread.start()
            self.assertTrue(scan_started.wait(timeout=1))
            list_thread.start()
            try:
                self.assertTrue(
                    list_finished.wait(timeout=1),
                    "list_captures waited for the summary scan to finish",
                )
            finally:
                release_scan.set()
            summary_thread.join(timeout=2)
            list_thread.join(timeout=2)

        self.assertFalse(summary_thread.is_alive())
        self.assertFalse(list_thread.is_alive())
        if failures:
            raise failures[0]
        self.assertEqual(summary_result["value"]["status"], "ok")

    def test_04_slice_and_summary(self):
        lines = [f"Log line number {i}" for i in range(1, 101)]
        lines[49] = "FATAL: System ran out of file descriptors"
        cap = self.engine._ingest_state("\n".join(lines), label="100-lines-log")

        # Test summary
        summary = self.engine.get_summary(cap.capture_id)
        self.assertEqual(summary["total_lines"], 100)
        self.assertIn("error", summary["keyword_signals"])
        self.assertEqual(summary["keyword_signals"]["error"], 1)
        self.assertEqual(summary["schema_version"], CAPTURE_SUMMARY_SCHEMA_VERSION)
        self.assertEqual(summary["execution_status"], "captured")
        self.assertEqual(summary["partial"], False)
        self.assertIsInstance(summary["duration_ms"], float)
        self.assertGreater(summary["estimated_tokens"], 0)
        self.assertEqual(summary["errors"], [{"type": "error", "count": 1}])
        compact = self.engine.get_summary(cap.capture_id, include_previews=False)
        self.assertNotIn("head_preview", compact)
        self.assertNotIn("tail_preview", compact)

        # Test slice around line 50
        slice_res = self.engine.get_slice(48, 52, capture_id=cap.capture_id)
        self.assertEqual(slice_res["status"], "ok")
        self.assertIn(
            "FATAL: System ran out of file descriptors",
            slice_res["content"],
            msg="Slice should retrieve the fatal log line",
        )

    def test_consolidate_reports_effective_limit_below_floor(self):
        engine = self._new_engine(max_buffer_bytes=256)
        try:
            with self.assertRaisesRegex(
                ValueError,
                r"effective output limit \(256\) must be at least 512 bytes",
            ):
                engine.consolidate()
        finally:
            engine.shutdown()

    def test_consolidate_explicit_empty_capture_list_selects_no_captures(self):
        engine = self._new_engine(
            max_buffer_bytes=16 * 1024,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        engine._ingest_state("first", label="first")
        engine._ingest_state("second", label="second")

        try:
            empty_result = engine.consolidate([], max_bytes=2048)
            self.assertEqual(empty_result["source_count"], 0)
            self.assertEqual(empty_result["source_capture_ids"], [])
            self.assertEqual(empty_result["record_count"], 0)

            all_result = engine.consolidate(None, max_bytes=2048)
            self.assertEqual(all_result["source_count"], 2)
            self.assertEqual(all_result["record_count"], 2)
        finally:
            engine.shutdown()

    def test_consolidate_stops_processing_at_first_non_fitting_record(self):
        engine = self._new_engine(
            max_buffer_bytes=64 * 1024,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        source_lines = ["λ", "界" * 2048, *(f"later-{index}" for index in range(2000))]
        capture = engine._ingest_state("\n".join(source_lines), label="bounded-work")
        counts = {"lines": 0, "record_encodings": 0}

        class CountingLines(list):
            def __iter__(self):
                for line in super().__iter__():
                    counts["lines"] += 1
                    yield line

        capture.raw_lines = CountingLines(capture.raw_lines)
        original_dumps = engine_module.json.dumps

        def counting_dumps(value, *args, **kwargs):
            if isinstance(value, dict) and set(value) == {
                "capture_id",
                "source_line",
                "text",
            }:
                counts["record_encodings"] += 1
            return original_dumps(value, *args, **kwargs)

        with patch.object(engine_module.json, "dumps", side_effect=counting_dumps):
            result = engine.consolidate(
                [capture.capture_id], max_captures=1, max_bytes=512
            )

        payload = json.loads(result["content"])
        self.assertLessEqual(len(result["content"].encode("utf-8")), 512)
        self.assertEqual(payload["sources"][0]["capture_id"], capture.capture_id)
        self.assertEqual(payload["sources"][0]["total_lines"], len(source_lines))
        self.assertEqual(
            payload["records"],
            [
                {"capture_id": capture.capture_id, "source_line": 1, "text": "λ"},
            ],
        )
        self.assertEqual(payload["omitted_record_count"], len(source_lines) - 1)
        self.assertEqual(result["source_capture_ids"], [capture.capture_id])
        self.assertEqual(result["record_count"], 1)
        self.assertEqual(result["omitted_record_count"], len(source_lines) - 1)
        self.assertEqual(counts["lines"], 2)
        self.assertEqual(counts["record_encodings"], 2)

    def test_consolidate_reports_no_fitting_records_with_multibyte_text(self):
        engine = self._new_engine(
            max_buffer_bytes=16 * 1024,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        capture = engine._ingest_state("界" * 2048, label="no-fitting-record")

        result = engine.consolidate([capture.capture_id], max_captures=1, max_bytes=512)

        payload = json.loads(result["content"])
        self.assertLessEqual(len(result["content"].encode("utf-8")), 512)
        self.assertEqual(payload["records"], [])
        self.assertEqual(payload["omitted_record_count"], 1)
        self.assertEqual(result["record_count"], 0)
        self.assertEqual(result["omitted_record_count"], 1)

    def test_consolidate_does_not_retain_evicted_capture_state(self):
        engine = self._new_engine(
            max_captures=1,
            max_buffer_bytes=16 * 1024,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        capture = engine._ingest_state(
            "retained source line", label="consolidation-reader"
        )
        capture.embeddings = np.zeros((1, 384), dtype=np.float32)
        capture_id = capture.capture_id
        capture_ref = weakref.ref(capture)
        embeddings_ref = weakref.ref(capture.embeddings)
        entered = threading.Event()
        proceed = threading.Event()
        result_holder = {}
        failures = []
        original_dumps = engine_module.json.dumps

        def blocked_dumps(value, *args, **kwargs):
            if isinstance(value, dict) and set(value) == {
                "capture_id",
                "source_line",
                "text",
            }:
                entered.set()
                if not proceed.wait(timeout=3):
                    raise TimeoutError("consolidation test was not released")
            return original_dumps(value, *args, **kwargs)

        def consolidate():
            try:
                result_holder["result"] = engine.consolidate(
                    [capture_id], max_captures=1, max_bytes=1024
                )
            except BaseException as exc:
                failures.append(exc)

        worker = threading.Thread(target=consolidate)
        with patch.object(engine_module.json, "dumps", side_effect=blocked_dumps):
            worker.start()
            try:
                self.assertTrue(
                    entered.wait(timeout=2),
                    "consolidation did not reach record encoding",
                )
                engine._ingest_state("replacement capture", label="replacement")
                self.assertNotIn(capture_id, engine._captures)
                deferred = engine.get_buffer_stats()
                self.assertEqual(deferred["deferred_storage_capture_count"], 0)
                self.assertEqual(deferred["deferred_storage_bytes"], 0)

                del capture
                gc.collect()
                self.assertIsNone(capture_ref())
                self.assertIsNone(embeddings_ref())
            finally:
                proceed.set()
                worker.join(timeout=3)

        self.assertFalse(worker.is_alive(), "consolidation worker did not finish")
        if failures:
            raise failures[0]

        result = result_holder["result"]
        payload = json.loads(result["content"])
        self.assertEqual(result["source_capture_ids"], [capture_id])
        self.assertEqual(
            payload["records"],
            [
                {
                    "capture_id": capture_id,
                    "source_line": 1,
                    "text": "retained source line",
                }
            ],
        )
        self.assertLessEqual(len(result["content"].encode("utf-8")), 1024)

    def test_04a_previews_are_utf8_bounded_without_changing_retained_content(self):
        long_line = "界" * 10_000
        cap = self.engine._ingest_state(long_line, label="long-unicode-line")

        summary = self.engine.get_summary(cap.capture_id)
        self.assertLessEqual(
            len(summary["head_preview"].encode("utf-8")), PREVIEW_MAX_BYTES
        )
        self.assertLessEqual(
            len(summary["tail_preview"].encode("utf-8")), PREVIEW_MAX_BYTES
        )
        self.assertIn("preview truncated", summary["head_preview"])
        self.assertIn("preview truncated", summary["tail_preview"])
        self.assertEqual(cap.raw_lines, [long_line])
        page = self.engine.get_slice_page(
            1,
            1,
            capture_id=cap.capture_id,
            max_content_bytes=1024,
        )
        self.assertEqual(page["status"], "ok")
        self.assertLessEqual(page["content_bytes"], 1024)
        self.assertTrue(page["truncated"])
        self.assertEqual(page["content"], long_line[: len(page["content"])])

    def test_slice_pages_reconstruct_long_unicode_lines_and_line_boundaries(self):
        long_line = "λ" * 180
        source = long_line + "\nsecond line\n最後"
        capture = self.engine._ingest_state(source, label="paged-unicode")

        page_contents = []
        cursor = None
        page_count = 0
        while True:
            page = self.engine.get_slice_page(
                1,
                3,
                capture_id=capture.capture_id,
                max_content_bytes=64,
                cursor=cursor,
            )
            self.assertEqual(page["status"], "ok")
            self.assertLessEqual(page["content_bytes"], 64)
            self.assertLessEqual(len(page["content"].encode("utf-8")), 64)
            page_contents.append(page["content"])
            page_count += 1
            cursor = page["next_cursor"]
            if cursor is None:
                break
            self.assertLessEqual(len(cursor), 2048)

        self.assertGreater(page_count, 3)
        self.assertEqual("".join(page_contents), source)

    def test_slice_page_returns_stable_errors_for_ranges_and_cursors(self):
        capture = self.engine._ingest_state("first\nsecond", label="paged-errors")
        missing = self.engine.get_slice_page(1, 1, capture_id="missing")
        invalid_range = self.engine.get_slice_page(3, 3, capture_id=capture.capture_id)
        first_page = self.engine.get_slice_page(
            1, 2, capture_id=capture.capture_id, max_content_bytes=4
        )
        invalid_cursor = self.engine.get_slice_page(
            1,
            2,
            capture_id=capture.capture_id,
            max_content_bytes=4,
            cursor="not-a-valid-cursor",
        )

        self.assertEqual(missing["error_code"], "capture_not_found")
        self.assertEqual(invalid_range["error_code"], "invalid_range")
        self.assertEqual(first_page["status"], "ok")
        self.assertEqual(invalid_cursor["error_code"], "invalid_cursor")

    def test_slice_page_validates_cursor_signatures_and_fields(self):
        capture = self.engine._ingest_state(
            "abcdefgh\nsecond", label="cursor-validation"
        )
        first = self.engine.get_slice_page(
            1,
            2,
            capture_id=capture.capture_id,
            max_content_bytes=8,
            max_segment_bytes=4,
        )
        cursor = first["next_cursor"]
        payload_part, signature_part = cursor.split(".", 1)
        replacement = "A" if signature_part[0] != "A" else "B"
        tampered = payload_part + "." + replacement + signature_part[1:]

        def signed_payload(payload):
            payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            signature = hmac.new(
                self.engine._slice_cursor_secret,
                payload_bytes,
                hashlib.sha256,
            ).digest()[:16]
            encoded_payload = (
                base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
            )
            encoded_signature = (
                base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
            )
            return encoded_payload + "." + encoded_signature

        wrong_shape = signed_payload([])
        wrong_types = self.engine._encode_slice_cursor(
            capture_id=capture.capture_id,
            start_line=1,
            end_line=2,
            line=1,
            character_offset=True,
            utf8_byte_offset=0,
        )
        mismatched_range = self.engine._encode_slice_cursor(
            capture_id=capture.capture_id,
            start_line=1,
            end_line=1,
            line=1,
            character_offset=0,
            utf8_byte_offset=0,
        )
        out_of_range = self.engine._encode_slice_cursor(
            capture_id=capture.capture_id,
            start_line=1,
            end_line=2,
            line=3,
            character_offset=0,
            utf8_byte_offset=0,
        )

        invalid_tokens = [
            "x" * 2049,
            tampered,
            wrong_shape,
            wrong_types,
            mismatched_range,
            out_of_range,
        ]
        results = [
            self.engine.get_slice_page(
                1, 2, capture_id=capture.capture_id, cursor=token
            )
            for token in invalid_tokens
        ]
        self.assertTrue(
            all(result["error_code"] == "invalid_cursor" for result in results)
        )

    def test_slice_page_budget_boundaries_and_legacy_truncation_text(self):
        capture = self.engine._ingest_state("abc\ndef", label="page-boundaries")
        errors = [
            self.engine.get_slice_page(
                1, 1, capture.capture_id, max_content_bytes=False
            ),
            self.engine.get_slice_page(1, 1, capture.capture_id, max_content_bytes=3),
            self.engine.get_slice_page(
                1, 1, capture.capture_id, max_content_bytes=4, max_segment_bytes=True
            ),
            self.engine.get_slice_page(
                1, 1, capture.capture_id, max_content_bytes=4, max_segment_bytes=4097
            ),
        ]
        self.assertTrue(
            all(result["error_code"] == "invalid_byte_budget" for result in errors)
        )

        separator_boundary = self.engine.get_slice_page(
            1, 2, capture.capture_id, max_content_bytes=4, max_segment_bytes=4
        )
        self.assertEqual(separator_boundary["content"], "abc\n")
        self.assertIsNotNone(separator_boundary["next_cursor"])

        long_capture = self.engine._ingest_state(
            "abcdefghijkl", label="partial-boundary"
        )
        full_page = self.engine.get_slice_page(
            1, 1, long_capture.capture_id, max_content_bytes=8, max_segment_bytes=4
        )
        self.assertEqual(full_page["content"], "abcdefgh")
        self.assertIsNotNone(full_page["next_cursor"])
        legacy_page = self.engine.get_slice(
            1, 1, capture_id=long_capture.capture_id, max_bytes=8
        )
        self.assertIn("slice truncated", legacy_page["content"])

        four_byte_capture = self.engine._ingest_state(
            "🙂\nsecond", label="minimum-page"
        )
        too_small = self.engine.get_slice_page(
            1, 2, four_byte_capture.capture_id, max_content_bytes=4, max_segment_bytes=4
        )
        self.assertEqual(too_small["error_code"], "response_budget_too_small")

    def test_bounded_helpers_handle_empty_and_tiny_budgets(self):
        self.assertEqual(_bounded_preview("value", max_bytes=0), "")
        self.assertEqual(_bounded_preview("value", max_bytes=2, marker="..."), "..")
        self.assertEqual(_bounded_join_lines(["line"], 0, "..."), ("", True))
        self.assertEqual(_bounded_join_lines(["line"], 2, "..."), ("..", True))
        self.assertEqual(_bounded_join_lines(["ab", "c"], 5, "..."), ("ab...", True))

    def test_bounded_join_lines_fast_path_preserves_utf8_and_truncation(self):
        self.assertEqual(
            _bounded_join_lines(["plain", "text"], 64, "..."),
            ("plain\ntext", False),
        )
        self.assertEqual(
            _bounded_join_lines(["plain", "café", "🙂"], 64, "..."),
            ("plain\ncafé\n🙂", False),
        )
        self.assertEqual(_bounded_join_lines(["🙂🙂"], 10, "..."), ("🙂...", True))

    def test_bounded_preview_does_not_truncate_text_that_fits_with_marker_reserve(self):
        marker = "..."
        content = "x" * 90
        self.assertEqual(
            _bounded_preview(content, max_bytes=100, marker=marker), content
        )
        self.assertEqual(_bounded_preview("café", max_bytes=8), "café")

    def test_ingest_validates_and_preserves_structured_metrics(self):
        engine = self._new_engine(max_captures=2)
        capture = engine._ingest_state(
            "metric output",
            source="command",
            duration_ms=12.5,
            structured_metrics={"tests": {"passed": 2}},
        )
        summary = engine.get_summary(capture.capture_id)
        self.assertEqual(summary["source"], "command")
        self.assertEqual(summary["duration_ms"], 12.5)
        self.assertEqual(summary["structured_metrics"], {"tests": {"passed": 2}})

        with self.assertRaisesRegex(ValueError, "JSON object"):
            engine._ingest_state("invalid", structured_metrics=[])
        with self.assertRaisesRegex(ValueError, "JSON-compatible"):
            engine._ingest_state("invalid", structured_metrics={"value": float("nan")})
        with self.assertRaisesRegex(ValueError, "exceeds"):
            engine._ingest_state("invalid", structured_metrics={"value": "x" * 17_000})
        with self.assertRaisesRegex(ValueError, "duration_ms"):
            engine._ingest_state("invalid", duration_ms="12")
        with self.assertRaisesRegex(ValueError, "duration_ms"):
            engine._ingest_state("invalid", duration_ms=-1)
        with self.assertRaisesRegex(ValueError, "source"):
            engine._ingest_state("invalid", source="")

    def test_ingest_preserves_positional_protected_capture_compatibility(self):
        engine = self._new_engine(max_captures=2)
        source = engine._ingest_state("source capture")
        combined = engine._ingest_state(
            "combined capture",
            "combined",
            "text",
            False,
            None,
            None,
            False,
            [source.capture_id],
        )
        self.assertEqual(combined.label, "combined")
        self.assertIn(source.capture_id, engine._captures)

    def test_05_lru_buffer_eviction(self):
        # max_captures is 3 for this focused eviction test
        previous_count_evictions = self.engine.get_buffer_stats()[
            "capture_removals_by_reason"
        ]["count"]
        self.engine.clear("all")
        self.assertEqual(len(self.engine._captures), 0)

        initial_captures = []
        for i in range(1, 4):
            initial_captures.append(
                self.engine._ingest_state(
                    f"Content for run {i}\nDone {i}", label=f"Run {i}"
                )
            )

        # Refresh Run 1 so Run 2 becomes the least recently used capture.
        self.engine.get_summary(initial_captures[0].capture_id)
        with patch("ephemeral_buffer_mcp.engine.captures.log_event") as logged_events:
            self.engine._ingest_state("Content for run 4\nDone 4", label="Run 4")
            self.engine._ingest_state("Content for run 5\nDone 5", label="Run 5")

        active_caps = self.engine.list_captures()
        self.assertEqual(len(active_caps), 3)
        # Run 2 and then Run 3 should be evicted; recently used Run 1 remains.
        labels = [c["label"] for c in active_caps]
        self.assertIn("Run 5", labels)
        self.assertIn("Run 4", labels)
        self.assertIn("Run 1", labels)
        self.assertNotIn("Run 2", labels)
        self.assertNotIn("Run 3", labels)
        eviction_events = [
            event
            for event in logged_events.call_args_list
            if event.args[2] == "capture_evicted"
        ]
        self.assertGreaterEqual(len(eviction_events), 2)
        self.assertTrue(
            any("count" in event.kwargs["removal_reasons"] for event in eviction_events)
        )
        self.assertEqual(
            self.engine.get_buffer_stats()["capture_removals_by_reason"]["count"]
            - previous_count_evictions,
            2,
            msg="LRU eviction should remove the two least recently used captures",
        )

    def test_06_non_log_text_does_not_emit_keyword_signals(self):
        source_text = """
        # Handle an error response and report a failure to the caller.
        def parse_result(value):
            return value
        """
        cap = self.engine._ingest_state(
            source_text.strip(), label="README and source excerpt"
        )

        summary = self.engine.get_summary(cap.capture_id)
        self.assertEqual(cap.content_type, "text")
        self.assertEqual(summary["keyword_signals"], {})
        self.assertEqual(summary["signals_summary"], "None (non-log content)")

    def test_07_diff_parsing_and_file_mapping(self):
        diff_output = """diff --git a/tool-kernel/src/main.c b/tool-kernel/src/main.c
index 1234567..89abcdef 100644
--- a/tool-kernel/src/main.c
+++ b/tool-kernel/src/main.c
@@ -10,6 +10,8 @@ int main() {
     if (err != 0) {
+        char *msg = os.strerror(err);
+        except Exception as e:
         return -1;
     }
 }
diff --git a/tests/test_kernel.py b/tests/test_kernel.py
new file mode 100644
--- /dev/null
+++ b/tests/test_kernel.py
@@ -0,0 +1,5 @@
+def test_something():
+    # test error handling routines
+    assert True
"""
        cap = self.engine._ingest_state(diff_output.strip(), label="gh pr diff 68")
        self.assertEqual(cap.content_type, "diff")
        self.assertIsNotNone(cap.diff_meta)
        self.assertEqual(cap.diff_meta["total_files"], 2)
        self.assertEqual(cap.diff_meta["total_additions"], 5)
        self.assertEqual(cap.diff_meta["total_deletions"], 0)

        summary = self.engine.get_summary(cap.capture_id)
        # Verify false-positive signals on code keywords (error, exception, strerror) are suppressed!
        self.assertEqual(summary["signals_summary"], "None (Clean patch)")
        self.assertEqual(len(summary["keyword_signals"]), 0)
        self.assertIn("tool-kernel/src/main.c", summary["file_map"])
        self.assertIn("tests/test_kernel.py [ADDED]", summary["file_map"])

        # Verify buffer line mapping for second file
        f2 = cap.diff_meta["files"][1]
        slice_res = self.engine.get_slice(
            f2["start_line"], f2["end_line"], capture_id=cap.capture_id
        )
        self.assertIn("tests/test_kernel.py", slice_res["content"])
        self.assertIn(
            "+def test_something():",
            slice_res["content"],
            msg="Diff slice should map the added test file",
        )

    def test_08_diff_conflict_detection(self):
        conflict_diff = """diff --git a/src/config.py b/src/config.py
--- a/src/config.py
+++ b/src/config.py
@@ -1,3 +1,7 @@
<<<<<<< HEAD
 PORT = 8080
=======
 PORT = 9090
>>>>>>> main
"""
        cap = self.engine._ingest_state(
            conflict_diff.strip(), label="git diff with conflicts"
        )
        self.assertEqual(cap.content_type, "diff")
        self.assertTrue(cap.diff_meta["has_conflicts"])
        summary = self.engine.get_summary(cap.capture_id)
        self.assertIn(
            "Conflict markers detected",
            summary["signals_summary"],
            msg="Diff summary should flag merge conflict markers",
        )

    def test_diff_conflict_detection_interprets_hunk_prefixes(self):
        added_marker_diff = """diff --git a/config.py b/config.py
--- a/config.py
+++ b/config.py
@@ -1,3 +1,7 @@
+<<<<<<< HEAD
 PORT = 8080
+=======
 PORT = 9090
+>>>>>>> main
"""
        removed_marker_diff = """diff --git a/config.py b/config.py
--- a/config.py
+++ b/config.py
@@ -1,7 +1,3 @@
-<<<<<<< HEAD
-PORT = 8080
-=======
-PORT = 9090
->>>>>>> main
 PORT = 8080
"""

        added = self.engine._ingest_state(
            added_marker_diff.strip(), label="added-conflicts"
        )
        removed = self.engine._ingest_state(
            removed_marker_diff.strip(), label="removed-conflicts"
        )

        self.assertTrue(added.diff_meta["has_conflicts"])
        self.assertFalse(removed.diff_meta["has_conflicts"])

    def test_08_log_signal_filtering_and_benign_suppression(self):
        # 1. Clean run with benign zeros
        clean_log = """
============================= test session starts ==============================
collected 25 items
tests/test_api.py .........................                              [100%]
============================== 25 passed in 0.42s ==============================
passed: 25, failed: 0, errors: 0
no errors encountered.
"""
        cap_clean = self.engine._ingest_state(
            clean_log.strip(), label="pytest-clean-run", command_exit_code=0
        )
        summary_clean = self.engine.get_summary(cap_clean.capture_id)
        self.assertEqual(summary_clean["signals_summary"], "None (successful test run)")
        self.assertEqual(len(summary_clean["keyword_signals"]), 0)

        # 2. Failing run with actual errors
        failing_log = """
============================= test session starts ==============================
collected 25 items
tests/test_api.py ...........F.............                              [100%]
=================================== FAILURES ===================================
_________________________________ test_timeout _________________________________
E   ConnectionError: ERROR: Connection timed out after 10000ms
=========================== 1 failed, 24 passed in 1.12s ===========================
"""
        cap_fail = self.engine._ingest_state(
            failing_log.strip(), label="pytest-failing-run"
        )
        summary_fail = self.engine.get_summary(cap_fail.capture_id)
        self.assertIn("failure", summary_fail["keyword_signals"])
        self.assertIn("error", summary_fail["keyword_signals"])
        self.assertIn(
            "timeout",
            summary_fail["keyword_signals"],
            msg="Failing log signals should include the connection timeout",
        )

    def test_09_thread_safe_ingest_and_reads(self):
        self.engine.clear("all")

        def ingest_capture(index):
            return self.engine._ingest_state(
                f"Concurrent capture {index}\nDone", label=f"thread-{index}"
            ).capture_id

        with ThreadPoolExecutor(max_workers=8) as executor:
            capture_ids = list(executor.map(ingest_capture, range(12)))

        self.assertEqual(len(capture_ids), len(set(capture_ids)))
        self.assertEqual(len(self.engine.list_captures()), 3)

        latest_id = self.engine.list_captures()[0]["capture_id"]
        with ThreadPoolExecutor(max_workers=8) as executor:
            statuses = list(
                executor.map(
                    lambda _: self.engine.get_summary(latest_id)["status"], range(16)
                )
            )
        self.assertEqual(
            statuses,
            ["ok"] * 16,
            msg="Concurrent summary reads should all succeed",
        )

    def test_10_byte_budget_and_buffer_stats(self):
        self.engine.clear("all")
        original_limit = self.engine.max_buffer_bytes
        self.engine.max_buffer_bytes = 50
        try:
            first = self.engine._ingest_state("a" * 20, label="a")
            second = self.engine._ingest_state("b" * 20, label="b")
            third = self.engine._ingest_state("c" * 20, label="c")

            stats = self.engine.get_buffer_stats()
            self.assertEqual(
                stats["capture_count"],
                2,
                msg="Byte budget should retain exactly two captures",
            )
            self.assertEqual(
                stats["total_bytes"],
                second.retained_byte_size + third.retained_byte_size,
            )
            self.assertEqual(stats["max_buffer_bytes"], 50)
            self.assertNotIn(first.capture_id, self.engine._captures)
            self.assertGreaterEqual(stats["capture_removals_by_reason"]["bytes"], 1)

            with self.assertRaises(ValueError):
                self.engine._ingest_state("x" * 100, label="oversized")
        finally:
            self.engine.max_buffer_bytes = original_limit
            self.engine.clear("all")

    def test_default_capture_capacity_and_lru_eviction(self):
        engine = self._new_engine(
            settings=load_settings(environ={}),
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        try:
            captures = [
                engine._ingest_state(f"capture {index}", label=f"capture-{index}")
                for index in range(DEFAULT_MAX_CAPTURES)
            ]

            stats = engine.get_buffer_stats()
            self.assertEqual(stats["max_captures"], DEFAULT_MAX_CAPTURES)
            self.assertEqual(stats["capture_count"], DEFAULT_MAX_CAPTURES)
            self.assertLess(stats["total_bytes"], stats["max_buffer_bytes"])

            # Refresh the oldest capture; the next-oldest must be evicted at capacity.
            engine.get_summary(captures[0].capture_id)
            newest = engine._ingest_state(
                f"capture {DEFAULT_MAX_CAPTURES}",
                label=f"capture-{DEFAULT_MAX_CAPTURES}",
            )

            active_ids = {capture["capture_id"] for capture in engine.list_captures()}
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["capture_count"], DEFAULT_MAX_CAPTURES)
            self.assertLess(stats["total_bytes"], stats["max_buffer_bytes"])
            self.assertIn(captures[0].capture_id, active_ids)
            self.assertNotIn(captures[1].capture_id, active_ids)
            self.assertIn(newest.capture_id, active_ids)
        finally:
            engine.shutdown()

    def test_byte_budget_uses_actual_utf8_input_bytes(self):
        engine = self._new_engine(max_captures=3, max_buffer_bytes=7)
        try:
            no_trailing_newline = engine._ingest_state("abc", label="a")
            multibyte = engine._ingest_state("é", label="b")

            self.assertEqual(no_trailing_newline.byte_size, len("abc".encode("utf-8")))
            self.assertEqual(multibyte.byte_size, len("é".encode("utf-8")))
            self.assertEqual(engine.get_buffer_stats()["total_bytes"], 7)
            self.assertEqual(len(engine._captures), 2)

            with self.assertRaises(ValueError):
                engine._ingest_state("ééé", label="over")
        finally:
            engine.shutdown()

    def test_byte_budget_includes_utf8_label_bytes(self):
        engine = self._new_engine(max_captures=2, max_buffer_bytes=10)
        try:
            capture = engine._ingest_state("1234", label="ééé")
            self.assertEqual(capture.byte_size, 4)
            self.assertEqual(capture.label_byte_size, 6)
            self.assertEqual(capture.retained_byte_size, 10)
            self.assertEqual(engine.get_buffer_stats()["total_bytes"], 10)
            with self.assertRaisesRegex(ValueError, "content and label use 11 bytes"):
                engine._ingest_state("1234", label="éééx")
            self.assertEqual(
                engine.get_buffer_stats()["capture_rejections_by_reason"],
                {"bytes": 1, "chunks": 0},
            )
            self.assertEqual(len(engine._captures), 1)
        finally:
            engine.clear("all")

    def test_11_buffer_stats_separate_accounted_and_process_memory(self):
        self.engine._ingest_state("stats payload", label="stats")

        stats = self.engine.get_buffer_stats()

        self.assertEqual(
            stats["accounted_bytes"],
            stats["total_bytes"] + stats["embedding_bytes"],
        )
        self.assertIn("process_rss_bytes", stats)
        self.assertIn("unaccounted_rss_bytes", stats)
        if stats["process_rss_bytes"] is not None:
            self.assertGreater(stats["process_rss_bytes"], 0)
            self.assertGreaterEqual(stats["unaccounted_rss_bytes"], 0)

    def test_index_chunk_budget_evicts_lru_and_rejects_oversized_capture(self):
        engine = self._new_engine(max_captures=3, max_indexed_chunks=3)
        first = engine._ingest_state(
            "one\ntwo\nthree\nfour\nfive\nsix\nseven", label="first"
        )
        second = engine._ingest_state(
            "eight\nnine\nten\neleven\ntwelve\nthirteen\nfourteen", label="second"
        )

        self.assertNotIn(first.capture_id, engine._captures)
        self.assertIn(second.capture_id, engine._captures)
        stats = engine.get_buffer_stats()
        self.assertEqual(stats["indexed_chunks"], 3)
        self.assertEqual(stats["remaining_indexed_chunks"], 0)
        self.assertGreaterEqual(stats["capture_removals_by_reason"]["chunks"], 1)

        rejecting = self._new_engine(max_captures=1, max_indexed_chunks=2)
        with self.assertRaisesRegex(ValueError, "indexed chunks"):
            rejecting._ingest_state(
                "one\ntwo\nthree\nfour\nfive\nsix\nseven", label="too-large"
            )
        self.assertEqual(rejecting._captures, {})
        self.assertEqual(
            rejecting.get_buffer_stats()["capture_rejections_by_reason"],
            {"bytes": 0, "chunks": 1},
        )

    def test_capacity_rejections_update_usage_metric_task_window_once(self):
        from ephemeral_buffer_mcp.metrics import LocalMetrics

        metrics = LocalMetrics(enabled=True)
        byte_limited = self._new_engine(
            max_buffer_bytes=4,
            metrics=metrics,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        baseline = metrics.snapshot(include_snapshot_token=True)
        with self.assertRaisesRegex(ValueError, "buffer limit"):
            byte_limited._ingest_state("oversized", label="x")
        byte_delta = metrics.snapshot(since_snapshot=baseline["snapshot_token"])
        self.assertEqual(
            byte_limited.get_buffer_stats()["capture_rejections_by_reason"],
            {"bytes": 1, "chunks": 0},
        )
        self.assertEqual(byte_limited._captures, {})
        self.assertEqual(
            byte_delta["capture_rejections_by_reason"],
            {"bytes": 1, "chunks": 0},
        )

        chunk_limited = self._new_engine(
            max_indexed_chunks=1,
            metrics=metrics,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        baseline = metrics.snapshot(include_snapshot_token=True)
        with self.assertRaisesRegex(ValueError, "indexed chunks"):
            chunk_limited._ingest_state(
                "one\ntwo\nthree\nfour\nfive",
                label="too-many-chunks",
            )
        chunk_delta = metrics.snapshot(since_snapshot=baseline["snapshot_token"])
        self.assertEqual(
            chunk_limited.get_buffer_stats()["capture_rejections_by_reason"],
            {"bytes": 0, "chunks": 1},
        )
        self.assertEqual(chunk_limited._captures, {})
        self.assertEqual(
            chunk_delta["capture_rejections_by_reason"],
            {"bytes": 0, "chunks": 1},
        )

    def test_runtime_index_budget_decrease_evicts_oldest_captures(self):
        engine = self._new_engine(max_captures=3, max_indexed_chunks=6)
        first = engine._ingest_state(
            "one\ntwo\nthree\nfour\nfive\nsix\nseven", label="first"
        )
        second = engine._ingest_state(
            "eight\nnine\nten\neleven\ntwelve\nthirteen\nfourteen", label="second"
        )
        third = engine._ingest_state(
            "fifteen\nsixteen\nseventeen\neighteen\nnineteen\ntwenty\ntwenty-one",
            label="third",
        )

        result = engine.set_max_indexed_chunks(3)

        self.assertEqual(result["status"], "updated")
        self.assertEqual(result["effective"], 3)
        self.assertEqual(result["evicted_captures"], 1)
        self.assertEqual(
            result["evicted_capture_details"],
            [{"capture_id": second.capture_id, "reasons": ["budget"]}],
        )
        result["evicted_capture_details"][0]["reasons"].append("caller-mutation")
        self.assertEqual(
            engine.get_buffer_stats()["last_index_budget_adjustment"][
                "evicted_capture_details"
            ],
            [{"capture_id": second.capture_id, "reasons": ["budget"]}],
        )
        self.assertNotIn(first.capture_id, engine._captures)
        self.assertNotIn(second.capture_id, engine._captures)
        self.assertIn(third.capture_id, engine._captures)
        stats = engine.get_buffer_stats()
        self.assertEqual(stats["indexed_chunks"], 3)
        self.assertEqual(stats["capture_removals_by_reason"]["budget"], 1)

    def test_runtime_index_budget_rejects_invalid_values(self):
        engine = self._new_engine(max_indexed_chunks=3)
        for value in (0, -1, True, "3"):
            with self.assertRaises(ValueError):
                engine.set_max_indexed_chunks(value)

    def test_runtime_budget_adjustment_bounds_eviction_details(self):
        engine = self._new_engine(
            max_captures=100,
            max_indexed_chunks=100,
            semantic_prefetch=False,
            embedding_warmup=False,
        )
        for index in range(40):
            engine._ingest_state("payload", label=f"capture-{index}")

        result = engine.set_max_indexed_chunks(1)

        self.assertEqual(result["evicted_captures"], 39)
        self.assertEqual(
            len(result["evicted_capture_details"]),
            MAX_CAPTURE_EVICTION_DETAILS,
        )
        self.assertEqual(result["evicted_capture_details_omitted"], 14)
        self.assertEqual(
            engine.get_buffer_stats()["last_index_budget_adjustment"][
                "evicted_capture_details_omitted"
            ],
            14,
        )

    def test_eviction_of_missing_capture_is_reported_without_mutation(self):
        engine = self._new_engine(max_indexed_chunks=3, embedding_warmup=False)
        with engine._lock:
            self.assertFalse(engine._evict_capture_locked("missing", ("count",)))

    def test_eviction_records_every_limit_exceeded_for_each_removed_capture(self):
        engine = self._new_engine(
            max_captures=1,
            max_buffer_bytes=50,
            embedding_warmup=False,
        )
        first = engine._ingest_state("a" * 30, label="first")
        with patch("ephemeral_buffer_mcp.engine.captures.log_event") as logged_events:
            second, summary = engine.ingest_with_summary("b" * 30, label="second")

        self.assertNotIn(first.capture_id, engine._captures)
        self.assertIn(second.capture_id, engine._captures)
        self.assertEqual(
            second.evicted_captures,
            ((first.capture_id, ("count", "bytes")),),
        )
        expected_details = [
            {"capture_id": first.capture_id, "reasons": ["count", "bytes"]}
        ]
        self.assertEqual(summary["evicted_captures"], expected_details)
        self.assertEqual(
            engine.get_summary(second.capture_id)["evicted_captures"],
            expected_details,
        )
        reasons = engine.get_buffer_stats()["capture_removals_by_reason"]
        self.assertEqual(reasons["count"], 1)
        self.assertEqual(reasons["bytes"], 1)
        self.assertEqual(reasons["chunks"], 0)
        self.assertEqual(reasons["clear"], 0)
        self.assertEqual(reasons["budget"], 0)
        eviction_events = [
            event
            for event in logged_events.call_args_list
            if event.args[2] == "capture_evicted"
        ]
        self.assertEqual(len(eviction_events), 1)
        self.assertEqual(
            eviction_events[0].kwargs["removal_reasons"],
            ["count", "bytes"],
        )

    @unittest.skipUnless(
        sqlite_fts5_available(), "requires SQLite FTS5 lexical backend"
    )
    def test_fts_creation_failure_preserves_existing_captures(self):
        for failure_mode in ("connect", "create", "insert", "commit"):
            with self.subTest(failure_mode=failure_mode):
                engine = self._new_engine(
                    max_captures=1,
                    embedding_warmup=False,
                    semantic_prefetch=False,
                )
                first = engine.ingest("existing capture", label="first")
                stats_before = engine.get_buffer_stats()

                with patch(
                    "ephemeral_buffer_mcp.engine.sqlite3.connect"
                ) as mock_connect:
                    if failure_mode == "connect":
                        mock_connect.side_effect = sqlite3.OperationalError(
                            "FTS connect failed"
                        )
                    else:
                        mock_conn = mock_connect.return_value
                        mock_cursor = mock_conn.cursor.return_value
                        if failure_mode == "create":

                            def fail_create(sql, *_args, **_kwargs):
                                if "CREATE VIRTUAL TABLE" in sql:
                                    raise sqlite3.OperationalError("FTS create failed")

                            mock_cursor.execute.side_effect = fail_create
                        elif failure_mode == "insert":

                            def fail_insert(sql, *_args, **_kwargs):
                                if "INSERT INTO" in sql:
                                    raise sqlite3.OperationalError("FTS insert failed")

                            mock_cursor.execute.side_effect = fail_insert
                        elif failure_mode == "commit":
                            mock_conn.commit.side_effect = sqlite3.OperationalError(
                                "FTS commit failed"
                            )

                    with self.assertRaisesRegex(
                        sqlite3.OperationalError, f"FTS {failure_mode} failed"
                    ):
                        engine.ingest("replacement capture", label="second")

                self.assertIn(first.capture_id, engine._captures)
                self.assertIn(first.capture_id, engine.capture_order)
                self.assertNotIn(
                    "second",
                    [capture.label for capture in engine._captures.values()],
                )
                stats_after = engine.get_buffer_stats()
                self.assertEqual(
                    stats_after["capture_count"], stats_before["capture_count"]
                )
                self.assertEqual(
                    stats_after["total_bytes"], stats_before["total_bytes"]
                )
                self.assertEqual(
                    stats_after["indexed_chunks"], stats_before["indexed_chunks"]
                )
                self.assertEqual(
                    stats_after["capture_rejections_by_reason"],
                    stats_before["capture_rejections_by_reason"],
                )

    def test_runtime_index_budget_adjustment_serializes_with_ingest(self):
        engine = self._new_engine(max_indexed_chunks=6, embedding_warmup=False)
        barrier = threading.Barrier(2)

        def ingest():
            barrier.wait()
            return engine._ingest_state("one\ntwo\nthree\nfour\nfive\nsix\nseven")

        def adjust():
            barrier.wait()
            return engine.set_max_indexed_chunks(3)

        with ThreadPoolExecutor(max_workers=2) as pool:
            ingest_future = pool.submit(ingest)
            adjust_future = pool.submit(adjust)
            ingest_future.result()
            adjust_future.result()
        engine.set_max_indexed_chunks(3)
        self.assertLessEqual(engine.get_buffer_stats()["indexed_chunks"], 3)

    def test_protected_ingest_evicts_only_unrelated_captures(self):
        engine = self._new_engine(max_captures=2)
        source = engine._ingest_state("source payload", label="source")
        unrelated = engine._ingest_state("unrelated payload", label="unrelated")

        admitted = engine._ingest_state(
            "consolidated payload",
            label="consolidated",
            protected_capture_ids=[source.capture_id],
        )

        self.assertIn(source.capture_id, engine._captures)
        self.assertNotIn(unrelated.capture_id, engine._captures)
        self.assertIn(admitted.capture_id, engine._captures)

    def test_protected_ingest_rejects_without_evicting_sources(self):
        engine = self._new_engine(max_captures=1)
        source = engine._ingest_state("source payload", label="source")

        with self.assertRaisesRegex(ValueError, "protected source captures"):
            engine._ingest_state(
                "consolidated payload",
                label="consolidated",
                protected_capture_ids=[source.capture_id],
            )

        self.assertEqual(list(engine._captures), [source.capture_id])
        self.assertEqual(engine.get_capture(source.capture_id).label, "source")

    def test_capture_view_freezes_nested_metadata_and_diagnostics_are_supported(self):
        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        try:
            capture = engine.ingest(
                "one\ntwo",
                label="read-only-view",
                structured_metrics={"items": ["kept"]},
            )
            self.assertIsInstance(capture, CaptureView)
            self.assertFalse(hasattr(capture, "raw_lines"))
            self.assertFalse(hasattr(capture, "embeddings"))
            self.assertFalse(hasattr(engine, "captures"))
            self.assertEqual(capture.byte_size, capture.input_byte_size)
            self.assertEqual(
                capture.label_byte_size, len(capture.label.encode("utf-8"))
            )
            self.assertEqual(
                capture.retained_byte_size, capture.byte_size + capture.label_byte_size
            )

            engine._get_capture_state(capture.capture_id).structured_metrics[
                "set_values"
            ] = {"kept"}
            view = engine.get_capture(capture.capture_id)
            self.assertEqual(view.line_count, 2)
            self.assertEqual(view.structured_metrics["items"], ("kept",))
            self.assertEqual(view.structured_metrics["set_values"], frozenset({"kept"}))
            with self.assertRaises(TypeError):
                view.structured_metrics["new"] = True

            diagnostics = engine.get_capture_diagnostics(capture.capture_id)
            self.assertEqual(diagnostics.capture_id, capture.capture_id)
            self.assertGreater(diagnostics.semantic_chunk_count, 0)
            self.assertEqual(diagnostics.retained_embedding_bytes, 0)
            with patch.object(
                engine._semantic_index, "_get_embedding_model"
            ) as load_model:
                engine.load_embedding_model()
            load_model.assert_called_once_with()
        finally:
            engine.shutdown()

    def test_summary_for_capture_accepts_and_rejects_public_views(self):
        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        try:
            view = engine.ingest("summary payload", label="summary-view")
            summary = engine.get_summary_for_capture(view, include_previews=False)
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["capture_id"], view.capture_id)

            engine.clear(view.capture_id)
            missing = engine.get_summary_for_capture(view, include_previews=False)
            self.assertEqual(missing["status"], "error")
            self.assertEqual(missing["error_code"], "capture_not_found")
        finally:
            engine.shutdown()

    def test_public_indexing_and_wait_apis_report_supported_statuses(self):
        engine = self._new_engine(max_captures=2, semantic_prefetch=False)
        try:
            self.assertEqual(engine.index_capture("missing"), "not-found")
            self.assertEqual(engine.wait_for_capture_index("missing"), "not-found")
            self.assertIsNone(engine.get_capture_diagnostics("missing"))

            capture = engine.ingest("semantic index ready", label="ready-index")
            self.assertEqual(
                engine.wait_for_semantic_index(capture, timeout=2), "ready"
            )
            self.assertEqual(
                engine.wait_for_semantic_index(capture.capture_id, timeout=2), "ready"
            )
            self.assertEqual(engine.index_capture(capture.capture_id), "ready")

            state = engine._get_capture_state(capture.capture_id)
            state.semantic_chunks.clear()
            self.assertEqual(engine.index_capture(capture.capture_id), "ready")

            over_budget = engine.ingest(
                "semantic index too large", label="budget-index"
            )
            engine._semantic_index.config = replace(
                engine._semantic_index.config,
                semantic_max_index_input_bytes=1,
            )
            self.assertEqual(
                engine.index_capture(over_budget.capture_id), "budget_exceeded"
            )
            self.assertEqual(
                engine.get_capture_diagnostics(
                    over_budget.capture_id
                ).semantic_index_state,
                "budget-exceeded",
            )
            self.assertEqual(engine.wait_for_semantic_index(object()), "failed")
        finally:
            engine.shutdown()

    def test_direct_index_failure_is_recorded_in_capture_diagnostics(self):
        class FailingEmbedding:
            def embed(self, _texts):
                raise RuntimeError("embedding unavailable")

        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        engine._semantic_index.embedding_model = FailingEmbedding()
        try:
            capture = engine.ingest("indexing failure", label="failed-index")
            self.assertEqual(
                engine.get_capture_diagnostics(capture.capture_id).semantic_index_state,
                "not-requested",
            )

            self.assertEqual(engine.index_capture(capture.capture_id), "failed")

            diagnostics = engine.get_capture_diagnostics(capture.capture_id)
            self.assertEqual(diagnostics.semantic_index_state, "failed")
        finally:
            engine.shutdown()

    def test_protected_ingest_rejects_missing_source_ids(self):
        engine = self._new_engine(max_captures=1)

        with self.assertRaisesRegex(ValueError, "unavailable source captures"):
            engine._ingest_state(
                "consolidated payload",
                label="consolidated",
                protected_capture_ids=["cap-missing"],
            )

        self.assertEqual(engine._captures, {})

    def test_protected_ingest_rejects_when_bytes_or_chunks_cannot_fit(self):
        byte_limited = self._new_engine(max_captures=2, max_buffer_bytes=25)
        byte_source = byte_limited._ingest_state("source payload", label="source")
        with self.assertRaisesRegex(ValueError, "protected source captures"):
            byte_limited._ingest_state(
                "consolidated payload",
                label="c",
                protected_capture_ids=[byte_source.capture_id],
            )
        self.assertIn(byte_source.capture_id, byte_limited._captures)

        chunk_limited = self._new_engine(max_captures=2, max_indexed_chunks=1)
        chunk_source = chunk_limited._ingest_state("source payload", label="source")
        with self.assertRaisesRegex(ValueError, "protected source captures"):
            chunk_limited._ingest_state(
                "consolidated payload",
                label="consolidated",
                protected_capture_ids=[chunk_source.capture_id],
            )
        self.assertIn(chunk_source.capture_id, chunk_limited._captures)

    def test_12_reads_are_not_blocked_by_embedding(self):
        class BlockingEmbedding:
            def __init__(self):
                self.started = threading.Event()
                self.release = threading.Event()

            def embed(self, texts):
                self.started.set()
                self.release.wait()
                return [[0.0] * 384 for _ in texts]

        original_model = self.engine._semantic_index.embedding_model
        blocker = BlockingEmbedding()
        self.engine._semantic_index.embedding_model = blocker
        capture = self.engine._ingest_state("blocked embedding")
        worker = threading.Thread(
            target=self.engine.search_semantic, args=(capture, "blocked")
        )
        read_workers = []

        def read_in_worker(operation):
            finished = threading.Event()
            result = {}

            def read():
                try:
                    result["value"] = operation()
                except BaseException as exc:
                    result["error"] = exc
                finally:
                    finished.set()

            read_worker = threading.Thread(target=read, daemon=True)
            read_workers.append(read_worker)
            read_worker.start()
            self.assertTrue(
                finished.wait(timeout=30),
                "read did not finish while embedding was blocked",
            )
            read_worker.join(timeout=30)
            self.assertFalse(
                read_worker.is_alive(), "read worker remained alive after completion"
            )
            if "error" in result:
                raise result["error"]
            return result["value"]

        try:
            worker.start()
            self.assertTrue(blocker.started.wait(timeout=30))
            stats = read_in_worker(self.engine.get_buffer_stats)
            self.assertIn("capture_count", stats)
            concurrent_capture = read_in_worker(
                lambda: self.engine._ingest_state("concurrent capture")
            )
            self.assertIn(concurrent_capture.capture_id, self.engine._captures)
        finally:
            blocker.release.set()
            worker.join(timeout=30)
            for read_worker in read_workers:
                read_worker.join(timeout=30)
            self.engine._semantic_index.embedding_model = original_model
        self.assertFalse(
            worker.is_alive(), "embedding worker did not stop after release"
        )

    def test_13_rejects_invalid_buffer_limits(self):
        with self.assertRaisesRegex(ValueError, "max_captures"):
            self._new_engine(max_captures=0)
        with self.assertRaisesRegex(ValueError, "max_buffer_bytes"):
            self._new_engine(max_buffer_bytes=0)
        with self.assertRaisesRegex(ValueError, "max_indexed_chunks"):
            self._new_engine(max_indexed_chunks=0)

    def test_ingest_rejects_invalid_original_byte_sizes_before_admission(self):
        engine = self._new_engine(max_captures=1)
        try:
            for invalid in (True, "12", -1):
                with self.subTest(original_byte_size=invalid):
                    with self.assertRaisesRegex(ValueError, "original_byte_size"):
                        engine._ingest_state("payload", original_byte_size=invalid)
            self.assertEqual(engine._captures, {})
            self.assertEqual(engine._next_id, 1)

            decoded = "\ufffd" * 171
            capture = engine._ingest_state(
                decoded,
                truncated=True,
                original_byte_size=300,
            )
            self.assertEqual(capture.original_byte_size, 300)
            self.assertGreater(capture.byte_size, capture.original_byte_size)
        finally:
            engine.shutdown()

    def test_14_empty_and_missing_capture_paths(self):
        empty = self._new_engine(max_captures=1)
        capture = empty._ingest_state("", label="empty")

        self.assertEqual(empty.search("anything")["status"], "ok")
        self.assertEqual(empty.search_bm25(capture, "anything"), [])
        self.assertEqual(empty.search_bm25(capture, '"'), [])
        self.assertEqual(empty.search_semantic(capture, "anything"), [])
        self.assertEqual(empty.get_slice(1, 1, capture_id="missing")["status"], "error")
        self.assertEqual(
            empty.get_slice(2, 1, capture_id=capture.capture_id)["status"], "error"
        )
        self.assertEqual(empty.get_summary("missing")["status"], "error")

    def test_15_embedding_failure_is_not_cached_as_ready(self):
        class FailingEmbedding:
            def embed(self, _texts):
                raise RuntimeError("model unavailable")

        engine = self._new_engine(max_captures=1)
        engine._semantic_index.embedding_model = FailingEmbedding()
        capture = engine._ingest_state("payload", label="embedding-failure")
        with self.assertRaisesRegex(RuntimeError, "model unavailable"):
            engine.search_semantic(capture, "payload")
        self.assertIn(capture.capture_id, engine._captures)

    def test_lazy_embedding_cache_and_empty_embedding_paths(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state("searchable payload", label="lazy-embedding")
        capture.embeddings = np.empty((0, 384), dtype=np.float32)
        self.assertEqual(engine.search_semantic(capture, "payload"), [])

        capture.embeddings = np.ones((1, 384), dtype=np.float32)
        engine._semantic_index.ensure_embeddings(capture)

        class EmbeddingPublishedWhileWaiting:
            def __enter__(self):
                capture.embeddings = np.ones((1, 384), dtype=np.float32)
                return self

            def __exit__(self, *_args):
                return False

        capture.embeddings = None
        original_lock = engine._semantic_index._embedding_lock
        engine._semantic_index._embedding_lock = EmbeddingPublishedWhileWaiting()
        try:
            engine._semantic_index.ensure_embeddings(capture)
        finally:
            engine._semantic_index._embedding_lock = original_lock

    def test_embedding_snapshot_aborts_when_capture_is_not_current(self):
        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        engine._semantic_index.ensure_embeddings(
            SimpleNamespace(capture_id="missing", embeddings=None, chunks=[])
        )
        capture = engine._ingest_state("evicted before embedding", label="evicted")

        class EvictOnEnter:
            def __enter__(self):
                engine._captures.pop(capture.capture_id)
                return self

            def __exit__(self, *_args):
                return False

        original_lock = engine._semantic_index._embedding_lock
        engine._semantic_index._embedding_lock = EvictOnEnter()
        try:
            engine._semantic_index.ensure_embeddings(capture)
        finally:
            engine._semantic_index._embedding_lock = original_lock
        self.assertIsNone(capture.embeddings)

    def test_async_semantic_prefetch_materializes_once_and_search_waits(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=2, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            capture = engine._ingest_state("prefetch payload", label="prefetch")
            self.assertTrue(started.wait(timeout=2))
            self.assertEqual(capture.semantic_index_state, "pending")
            self.assertIsNone(capture.embeddings)
            self.assertIn(capture.capture_id, engine._semantic_index._prefetch_running)
            engine._semantic_index.schedule_semantic_prefetch(capture)
            self.assertEqual(engine._semantic_index._prefetch_queue, {})
            stats = engine.get_buffer_stats()
            self.assertEqual(
                (stats["semantic_prefetch_queued"], stats["semantic_prefetch_running"]),
                (0, 1),
            )

            release.set()
            self.assertTrue(engine.search_semantic(capture, "payload"))
            self.assertEqual(capture.semantic_index_state, "ready")
            self.assertIsNotNone(capture.embeddings)
            engine._semantic_index.schedule_semantic_prefetch(capture)
            self.assertEqual(engine._semantic_index._prefetch_queue, {})
        finally:
            release.set()
            engine.shutdown()

    def test_async_semantic_prefetch_failure_is_reported_and_lazy_search_retries(self):
        class FailingEmbedding:
            def embed(self, _texts):
                raise RuntimeError("prefetch unavailable")

        engine = self._new_engine(
            max_captures=1, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        engine._semantic_index.embedding_model = FailingEmbedding()
        try:
            capture = engine._ingest_state("prefetch failure", label="prefetch-failure")
            deadline = time.time() + 2
            while capture.semantic_index_state == "pending" and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(capture.semantic_index_state, "failed")
            self.assertEqual(engine.wait_for_semantic_index(capture), "failed")
            self.assertEqual(capture.semantic_index_state, "failed")
            with self.assertRaisesRegex(RuntimeError, "prefetch unavailable"):
                engine.search_semantic(capture, "failure")
            # A failed on-demand retry surfaces as a lexical fallback in hybrid mode.
            result = engine.search(
                "failure", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(result["semantic_coverage"], "unavailable")
            self.assertEqual(result["semantic_fallback"], "RuntimeError")
            with self.assertRaisesRegex(RuntimeError, "prefetch unavailable"):
                engine.search("failure", mode="semantic", capture_id=capture.capture_id)
        finally:
            engine.shutdown()

    def test_semantic_index_metrics_distinguish_on_demand_completion(self):
        from ephemeral_buffer_mcp.metrics import LocalMetrics

        metrics = LocalMetrics(enabled=True)
        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            embedding_model_name="test",
            metrics=metrics,
        )
        engine._semantic_index.embedding_model = type(
            "TestEmbedding",
            (),
            {"embed": lambda _self, texts: [[1.0] + [0.0] * 383 for _ in texts]},
        )()
        try:
            capture = engine._ingest_state("on demand payload", label="private")
            result = engine.search(
                "payload", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(result["semantic_coverage"], "complete")

            source = metrics.snapshot()["semantic_index"]["on_demand"]
            self.assertEqual(source["queued"], 1)
            self.assertEqual(source["completed"], 1)
            self.assertEqual(source["failed"], 0)
            self.assertEqual(source["indexed_chunks"], len(capture.semantic_chunks))
            self.assertEqual(source["queue_wait_ms"]["count"], 1)
            self.assertEqual(source["indexing_duration_ms"]["count"], 1)
        finally:
            engine.shutdown()

        submit_metrics = LocalMetrics(enabled=True)
        submit_engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            metrics=submit_metrics,
        )
        try:
            capture = submit_engine._ingest_state("submit failure", label="private")
            with patch.object(
                submit_engine._semantic_index._on_demand_executor,
                "submit",
                side_effect=RuntimeError("executor closed"),
            ):
                result = submit_engine.search(
                    "failure",
                    mode="hybrid",
                    capture_id=capture.capture_id,
                )
            self.assertEqual(result["semantic_coverage"], "unavailable")
            self.assertEqual(
                submit_metrics.snapshot()["semantic_index"]["on_demand"]["failed"],
                1,
            )
        finally:
            submit_engine.shutdown()

    def test_async_semantic_jobs_stay_in_initiating_task_window(self):
        from ephemeral_buffer_mcp.metrics import LocalMetrics

        metrics = LocalMetrics(enabled=True)
        baseline = metrics.snapshot(include_snapshot_token=True)
        started = threading.Event()
        release = threading.Event()
        parent_ready = threading.Event()
        capture_holder = []

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=True,
            semantic_prefetch_workers=1,
            metrics=metrics,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()

        def capture_task():
            with metrics.measure("capture_text"):
                capture_holder.append(
                    engine._ingest_state("prefetch payload", label="private")
                )
                parent_ready.set()
                started.wait(timeout=2)
                release.wait(timeout=2)

        capture_thread = threading.Thread(target=capture_task)
        capture_thread.start()
        try:
            self.assertTrue(parent_ready.wait(timeout=2))
            self.assertTrue(started.wait(timeout=2))
            prefetch_delta = metrics.snapshot(
                since_snapshot=baseline["snapshot_token"],
                include_snapshot_token=True,
            )
            self.assertEqual(prefetch_delta["semantic_index"]["prefetch"]["queued"], 0)
            self.assertEqual(
                prefetch_delta["semantic_index"]["prefetch"]["completed"], 0
            )

            with engine._lock:
                prefetch_done = engine._semantic_index._prefetch_running[
                    capture_holder[0].capture_id
                ]
            release.set()
            self.assertTrue(prefetch_done.wait(timeout=2))
            capture_thread.join(timeout=2)
            self.assertFalse(capture_thread.is_alive())
            prefetch_following = metrics.snapshot(
                since_snapshot=prefetch_delta["snapshot_token"],
            )
            self.assertEqual(
                prefetch_following["semantic_index"]["prefetch"]["queued"], 1
            )
            self.assertEqual(
                prefetch_following["semantic_index"]["prefetch"]["completed"], 1
            )
        finally:
            release.set()
            capture_thread.join(timeout=2)
            engine.shutdown()

        on_demand_metrics = LocalMetrics(enabled=True)
        on_demand_baseline = on_demand_metrics.snapshot(include_snapshot_token=True)
        on_demand_started = threading.Event()
        on_demand_release = threading.Event()
        on_demand_parent_ready = threading.Event()

        class BlockingOnDemandEmbedding:
            def embed(self, texts):
                on_demand_started.set()
                on_demand_release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        on_demand_engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            metrics=on_demand_metrics,
        )
        on_demand_engine._semantic_index.embedding_model = BlockingOnDemandEmbedding()
        capture = on_demand_engine._ingest_state("on demand payload", label="private")

        def search_task():
            with on_demand_metrics.measure("search_capture"):
                on_demand_parent_ready.set()
                on_demand_engine.search(
                    "payload",
                    mode="semantic",
                    capture_id=capture.capture_id,
                )

        search_thread = threading.Thread(target=search_task)
        search_thread.start()
        try:
            self.assertTrue(on_demand_parent_ready.wait(timeout=2))
            self.assertTrue(on_demand_started.wait(timeout=2))
            on_demand_delta = on_demand_metrics.snapshot(
                since_snapshot=on_demand_baseline["snapshot_token"],
                include_snapshot_token=True,
            )
            self.assertEqual(
                on_demand_delta["semantic_index"]["on_demand"]["queued"], 0
            )
            self.assertEqual(
                on_demand_delta["semantic_index"]["on_demand"]["completed"], 0
            )

            on_demand_release.set()
            search_thread.join(timeout=2)
            self.assertFalse(search_thread.is_alive())
            on_demand_following = on_demand_metrics.snapshot(
                since_snapshot=on_demand_delta["snapshot_token"],
            )
            self.assertEqual(
                on_demand_following["semantic_index"]["on_demand"]["queued"], 1
            )
            self.assertEqual(
                on_demand_following["semantic_index"]["on_demand"]["completed"], 1
            )
        finally:
            on_demand_release.set()
            search_thread.join(timeout=2)
            on_demand_engine.shutdown()

    def test_semantic_metrics_snapshot_callback_failure_does_not_break_metrics(self):
        from ephemeral_buffer_mcp.metrics import LocalMetrics

        metrics = LocalMetrics(enabled=True)
        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            metrics=metrics,
        )

        callback_lock_owned = []

        def failing_callback():
            callback_lock_owned.append(engine._lock._is_owned())
            raise RuntimeError("snapshot unavailable")

        engine.set_metrics_snapshot_callback(failing_callback)
        try:
            with self.assertLogs("ephemeral_buffer.engine", level="WARNING") as logs:
                with engine._lock:
                    engine._semantic_index._record_semantic_job_metrics_locked(
                        "on_demand", "failed"
                    )
                engine._flush_metrics_snapshot()
            self.assertIn("metrics_snapshot_callback_failed", "\n".join(logs.output))
            self.assertEqual(callback_lock_owned, [False])
            self.assertEqual(
                metrics.snapshot()["semantic_index"]["on_demand"]["failed"], 1
            )
        finally:
            engine.shutdown()

    def test_semantic_metrics_snapshot_flush_without_callback_is_safe(self):
        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        try:
            with engine._lock:
                engine._metrics_snapshot_pending = True
            engine._flush_metrics_snapshot()
            self.assertFalse(engine._metrics_snapshot_pending)
        finally:
            engine.shutdown()

    def test_semantic_index_metrics_count_pending_and_fallback_searches(self):
        from ephemeral_buffer_mcp.metrics import LocalMetrics

        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        metrics = LocalMetrics(enabled=True)
        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            semantic_wait_seconds=0.01,
            metrics=metrics,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            capture = engine._ingest_state("pending payload", label="private")
            result = engine.search(
                "payload", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(result["semantic_coverage"], "pending")
            self.assertTrue(started.wait(timeout=2))
            self.assertEqual(
                metrics.snapshot()["semantic_index"]["search"][
                    "pending_hybrid_responses"
                ],
                1,
            )
        finally:
            release.set()
            engine.shutdown()

        fallback_metrics = LocalMetrics(enabled=True)
        fallback_engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            metrics=fallback_metrics,
        )

        class FailingEmbedding:
            def embed(self, _texts):
                raise RuntimeError("private embedding failure")

        fallback_engine._semantic_index.embedding_model = FailingEmbedding()
        try:
            capture = fallback_engine._ingest_state("fallback payload", label="private")
            result = fallback_engine.search(
                "payload",
                mode="hybrid",
                capture_id=capture.capture_id,
            )
            self.assertEqual(result["semantic_coverage"], "unavailable")
            self.assertEqual(
                fallback_metrics.snapshot()["semantic_index"]["search"][
                    "semantic_fallbacks"
                ],
                1,
            )
            self.assertEqual(
                fallback_metrics.snapshot()["semantic_index"]["on_demand"]["failed"],
                1,
            )
        finally:
            fallback_engine.shutdown()

    def test_semantic_index_metrics_count_evicted_and_cleared_jobs(self):
        from ephemeral_buffer_mcp.metrics import LocalMetrics

        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        metrics = LocalMetrics(enabled=True)
        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=True,
            semantic_prefetch_workers=1,
            metrics=metrics,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            first = engine._ingest_state("first payload", label="first")
            self.assertTrue(started.wait(timeout=2))
            second = engine._ingest_state("second payload", label="second")
            self.assertIn(second.capture_id, engine._semantic_index._prefetch_queue)
            self.assertEqual(
                engine.clear(second.capture_id),
                f"Cleared capture '{second.capture_id}'.",
            )

            release.set()
            deadline = time.time() + 2
            while engine._semantic_index._prefetch_running and time.time() < deadline:
                time.sleep(0.01)

            source = metrics.snapshot()["semantic_index"]["prefetch"]
            self.assertEqual(source["queued"], 2)
            self.assertEqual(source["evicted"], 1)
            self.assertEqual(source["cleared"], 1)
            self.assertEqual(source["completed"], 0)
            self.assertEqual(first.semantic_index_state, "evicted")
        finally:
            release.set()
            engine.shutdown()

    def test_async_prefetch_burst_is_queued_newest_first_and_clear_drops_queued_work(
        self,
    ):
        started = threading.Event()
        release = threading.Event()
        embedded_order = []

        class BlockingEmbedding:
            def embed(self, texts):
                embedded_order.append(texts[0])
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=8, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            first = engine._ingest_state("first payload", label="first")
            self.assertTrue(started.wait(timeout=2))
            second = engine._ingest_state("second payload", label="second")
            third = engine._ingest_state("third payload", label="third")
            fourth = engine._ingest_state("fourth payload", label="fourth")
            # A burst never drops eligible captures: every one is queued behind the running job.
            self.assertEqual(
                list(engine._semantic_index._prefetch_queue),
                [second.capture_id, third.capture_id, fourth.capture_id],
            )
            self.assertEqual(engine.get_buffer_stats()["semantic_prefetch_queued"], 3)
            self.assertEqual(
                engine.clear(second.capture_id), "Cleared capture 'cap_2'."
            )
            self.assertNotIn(second.capture_id, engine._semantic_index._prefetch_queue)
            self.assertEqual(second.semantic_index_state, "evicted")
            self.assertEqual(first.semantic_index_state, "pending")

            release.set()
            deadline = time.time() + 2
            while (
                engine._semantic_index._prefetch_queue
                or engine._semantic_index._prefetch_running
            ) and time.time() < deadline:
                time.sleep(0.01)
            self.assertEqual(
                embedded_order, ["first payload", "fourth payload", "third payload"]
            )
            self.assertEqual(
                [cap.semantic_index_state for cap in (first, third, fourth)],
                ["ready", "ready", "ready"],
            )
            self.assertEqual(engine._semantic_index._prefetch_workers_active, 0)
        finally:
            release.set()
            engine.shutdown()

    def test_search_on_queued_capture_dequeues_it_and_indexes_on_demand(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                if texts[0] == "first payload":
                    started.set()
                    release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=4, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            engine._ingest_state("first payload", label="first")
            self.assertTrue(started.wait(timeout=2))
            queued = engine._ingest_state("queued payload", label="queued")
            self.assertIn(queued.capture_id, engine._semantic_index._prefetch_queue)

            # The on-demand job is blocked behind the running prefetch job's
            # model lock, so a bounded wait reports pending without dequeuing twice.
            self.assertEqual(
                engine._semantic_index.await_semantic_index(queued, 0.05), "pending"
            )
            self.assertNotIn(queued.capture_id, engine._semantic_index._prefetch_queue)
            self.assertIn(queued.capture_id, engine._semantic_index._on_demand_jobs)
            self.assertEqual(queued.semantic_index_state, "pending")
            engine._semantic_index.schedule_semantic_prefetch(queued)
            self.assertNotIn(queued.capture_id, engine._semantic_index._prefetch_queue)
            self.assertEqual(
                engine.get_buffer_stats()["semantic_index_on_demand_running"], 1
            )
            release.set()
            self.assertTrue(engine.search_semantic(queued, "payload"))
            self.assertEqual(queued.semantic_index_state, "ready")
            self.assertEqual(engine._semantic_index._on_demand_jobs, {})
        finally:
            release.set()
            engine.shutdown()

    def test_hybrid_search_answers_lexical_first_within_wait_budget(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=5)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=2, semantic_prefetch=False, semantic_wait_seconds=0.05
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            capture = engine._ingest_state("alpha needle\nbeta line", label="budget")
            self.assertEqual(capture.semantic_index_state, "not-requested")

            started_at = time.monotonic()
            result = engine.search(
                "needle", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertLess(time.monotonic() - started_at, 1.0)
            self.assertTrue(started.wait(timeout=2))
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["semantic_coverage"], "pending")
            self.assertEqual(result["semantic_index_state"], "pending")
            self.assertEqual(result["semantic_wait_seconds"], 0.05)
            self.assertIn("lexical (BM25) only", result["message"])
            self.assertNotIn("semantic_fallback", result)
            self.assertEqual([m["chunk_index"] for m in result["matches"]], ["lexical"])
            self.assertEqual(result["matches"][0]["matched_range"], "L1-L2")
            self.assertEqual(
                engine.get_buffer_stats()["semantic_index_on_demand_running"], 1
            )

            # BM25-only mode never touches the semantic index.
            lexical = engine.search(
                "needle", mode="bm25", capture_id=capture.capture_id
            )
            self.assertEqual(lexical["semantic_coverage"], "not-requested")
            self.assertNotIn("message", lexical)

            # Once indexing finishes, the same query is fully hybrid and stable.
            release.set()
            self.assertEqual(
                engine.wait_for_semantic_index(capture, timeout=2), "ready"
            )
            self.assertEqual(engine.wait_for_semantic_index(capture), "ready")
            complete = engine.search(
                "needle", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(complete["semantic_coverage"], "complete")
            self.assertNotIn("message", complete)
            self.assertNotIn("semantic_wait_seconds", complete)
            self.assertEqual(
                complete["matches"][0]["matched_range"],
                result["matches"][0]["matched_range"],
            )
            self.assertGreater(
                complete["matches"][0]["score"], result["matches"][0]["score"]
            )
        finally:
            release.set()
            engine.shutdown()

    def test_semantic_mode_waits_for_index_beyond_hybrid_budget(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=5)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=2, semantic_prefetch=False, semantic_wait_seconds=0
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            capture = engine._ingest_state("semantic payload", label="semantic-wait")
            outcome = {}

            def run_semantic():
                outcome["result"] = engine.search(
                    "payload", mode="semantic", capture_id=capture.capture_id
                )

            worker = threading.Thread(target=run_semantic)
            worker.start()
            self.assertTrue(started.wait(timeout=2))
            worker.join(timeout=0.2)
            self.assertTrue(worker.is_alive())
            # A hybrid search issued meanwhile shares the job and answers immediately.
            hybrid = engine.search(
                "payload", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(hybrid["semantic_coverage"], "pending")
            self.assertEqual(len(engine._semantic_index._on_demand_jobs), 1)
            release.set()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(outcome["result"]["semantic_coverage"], "complete")
            self.assertEqual(outcome["result"]["match_count"], 1)
        finally:
            release.set()
            engine.shutdown()

    def test_hybrid_and_semantic_wait_deadline_contracts(self):
        engine = self._new_engine(
            max_captures=1,
            embedding_warmup=False,
            semantic_prefetch=False,
            semantic_wait_seconds=0.125,
        )
        capture = engine._ingest_state(
            "hybrid and semantic wait payload", label="wait-contract"
        )
        await_index = Mock(return_value="ready")
        with (
            patch.object(
                engine._semantic_index,
                "semantic_backend_available",
                True,
            ),
            patch.object(engine._semantic_index, "await_semantic_index", await_index),
            patch.object(engine, "search_semantic", return_value=[]),
        ):
            hybrid = engine.search(
                "payload", mode="hybrid", capture_id=capture.capture_id
            )
            semantic = engine.search(
                "payload", mode="semantic", capture_id=capture.capture_id
            )

        self.assertEqual(hybrid["status"], "ok")
        self.assertEqual(semantic["status"], "ok")
        self.assertEqual(await_index.call_count, 2)
        self.assertEqual(await_index.call_args_list[0].args[1], 0.125)
        self.assertEqual(len(await_index.call_args_list[1].args), 1)
        self.assertNotIn("timeout", await_index.call_args_list[1].kwargs)

    def test_wait_budget_validation_and_unbounded_wait(self):
        for invalid in (-1, float("nan")):
            with self.assertRaisesRegex(ValueError, "semantic_wait_seconds"):
                self._new_engine(semantic_prefetch=False, semantic_wait_seconds=invalid)
        with patch.dict(
            "os.environ", {"EPHEMERAL_SEMANTIC_WAIT_SECONDS": "2.5"}, clear=False
        ):
            configured = self._new_engine(semantic_prefetch=False)
        try:
            self.assertEqual(
                configured._semantic_index.config.semantic_wait_seconds, 2.5
            )
            self.assertEqual(
                configured.get_buffer_stats()["semantic_wait_seconds"], 2.5
            )
        finally:
            configured.shutdown()

        unbounded = self._new_engine(
            max_captures=2, semantic_prefetch=False, semantic_wait_seconds=float("inf")
        )
        try:
            capture = unbounded._ingest_state("unbounded payload", label="unbounded")
            result = unbounded.search(
                "payload", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(result["semantic_coverage"], "complete")
            self.assertEqual(capture.semantic_index_state, "ready")
            # Empty captures have no semantic windows to index, so they report
            # complete coverage for semantic and hybrid requests.
            empty = unbounded._ingest_state("", label="empty")
            for mode, coverage in (
                ("hybrid", "complete"),
                ("semantic", "complete"),
                ("bm25", "not-requested"),
            ):
                result = unbounded.search("x", mode=mode, capture_id=empty.capture_id)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["matches"], [])
                self.assertEqual(result["semantic_coverage"], coverage)
                self.assertEqual(result["message"], "Capture is empty (0 lines).")
        finally:
            unbounded.shutdown()

    def test_await_semantic_index_recovers_from_unpublished_job_and_eviction(self):
        engine = self._new_engine(
            max_captures=1, semantic_prefetch=False, semantic_wait_seconds=0
        )
        try:
            capture = engine._ingest_state("recover payload", label="recover")
            # A finished prefetch job that could not publish leaves the capture
            # to inline indexing so the waiter still gets a ready index.
            finished = threading.Event()
            finished.set()
            engine._semantic_index._prefetch_running[capture.capture_id] = finished
            self.assertEqual(
                engine._semantic_index.await_semantic_index(capture, 1.0), "ready"
            )
            self.assertIsNotNone(capture.embeddings)
            engine._semantic_index._prefetch_running.clear()

            # An on-demand job whose capture was evicted mid-flight leaves it lazily indexable.
            started = threading.Event()
            release = threading.Event()

            class BlockingEmbedding:
                def embed(self, texts):
                    started.set()
                    release.wait(timeout=2)
                    return [[1.0] + [0.0] * 383 for _ in texts]

            engine._semantic_index.embedding_model = BlockingEmbedding()
            stale = engine._ingest_state("stale payload", label="stale")
            self.assertEqual(
                engine._semantic_index.await_semantic_index(stale, 0), "pending"
            )
            self.assertTrue(started.wait(timeout=2))
            engine.clear(stale.capture_id)
            self.assertEqual(stale.semantic_index_state, "evicted")
            stale.semantic_index_state = "pending"
            release.set()
            deadline = time.time() + 2
            while (
                stale.capture_id in engine._semantic_index._on_demand_jobs
                and time.time() < deadline
            ):
                time.sleep(0.01)
            self.assertEqual(stale.semantic_index_state, "not-requested")
            self.assertIsNone(stale.embeddings)
            # A bounded wait on an evicted capture reports pending rather than
            # indexing inline; an unbounded one takes the lazy path, where
            # without a reader lease nothing indexes an evicted capture and
            # semantic search over it is simply empty.
            self.assertEqual(
                engine.wait_for_semantic_index(stale, timeout=2), "pending"
            )
            self.assertEqual(engine.wait_for_semantic_index(stale), "ready")
            self.assertIsNone(stale.embeddings)
            self.assertEqual(engine.search_semantic(stale, "stale"), [])
        finally:
            engine.shutdown()

    def test_shutdown_reports_running_on_demand_index_threads_without_joining(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=2,
            semantic_prefetch=False,
            semantic_prefetch_workers=1,
            semantic_wait_seconds=0,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        other_pools = _semantic_index_threads()
        capture = engine._ingest_state("shutdown payload", label="on-demand-shutdown")
        self.assertEqual(
            engine.search("payload", mode="hybrid", capture_id=capture.capture_id)[
                "semantic_coverage"
            ],
            "pending",
        )
        self.assertTrue(started.wait(timeout=2))
        # A second search queues behind the single pool worker.
        queued = engine._ingest_state("queued payload", label="queued-at-shutdown")
        self.assertEqual(
            engine.search("payload", mode="hybrid", capture_id=queued.capture_id)[
                "semantic_coverage"
            ],
            "pending",
        )
        queued_job = engine._semantic_index._on_demand_jobs[queued.capture_id]
        self.assertFalse(queued_job.future.running())
        shutdown_report = engine.shutdown(timeout_seconds=0)
        self.assertIn("semantic_index:1", shutdown_report["unfinished_work"])
        self.assertTrue(
            engine._semantic_index._on_demand_jobs[capture.capture_id].future.running()
        )
        # Shutdown cancels queued work and reports the running job.
        self.assertTrue(queued_job.done.wait(timeout=2))
        self.assertTrue(queued_job.future.cancelled())
        self.assertEqual(queued.semantic_index_state, "not-requested")
        self.assertNotIn(queued.capture_id, engine._semantic_index._on_demand_jobs)
        release.set()
        deadline = time.monotonic() + 2
        while (
            capture.capture_id in engine._semantic_index._on_demand_jobs
            or _semantic_index_threads() - other_pools
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertEqual(_semantic_index_threads() - other_pools, set())
        self.assertEqual(engine._semantic_index._on_demand_jobs, {})
        self.assertEqual(capture.semantic_index_state, "ready")
        self.assertIsNone(queued.embeddings)
        # The cancelled capture is still buffered and indexes inline on demand.
        self.assertEqual(
            engine.search("payload", mode="hybrid", capture_id=queued.capture_id)[
                "semantic_coverage"
            ],
            "complete",
        )
        self.assertEqual(queued.semantic_index_state, "ready")
        # After shutdown no thread may start, so an unindexed capture is indexed inline.
        late = engine._ingest_state("late payload", label="after-shutdown")
        self.assertEqual(late.semantic_index_state, "not-requested")
        result = engine.search("payload", mode="hybrid", capture_id=late.capture_id)
        self.assertEqual(result["semantic_coverage"], "complete")
        self.assertEqual(late.semantic_index_state, "ready")
        self.assertEqual(_semantic_index_threads() - other_pools, set())
        self.assertEqual(engine._semantic_index._on_demand_jobs, {})

    def test_on_demand_indexing_stays_bounded_under_capture_churn(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=5)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            semantic_prefetch_workers=1,
            semantic_wait_seconds=0,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        other_pools = _semantic_index_threads()
        try:
            captures = []
            for index in range(20):
                capture = engine._ingest_state(
                    f"churn payload {index}", label=f"churn-{index}"
                )
                result = engine.search(
                    "payload", mode="hybrid", capture_id=capture.capture_id
                )
                self.assertEqual(result["semantic_coverage"], "pending")
                captures.append(capture)
                if index == 0:
                    # Pin the first job as the one holding the model before
                    # eviction can cancel it while still queued.
                    self.assertTrue(started.wait(timeout=2))

            # The pool, not the number of timed-out searches, bounds live
            # indexing threads; the buffer holds one capture, yet twenty
            # searches started indexing work.
            self.assertEqual(len(_semantic_index_threads() - other_pools), 1)
            # Only the job that already holds the model (its capture was
            # evicted mid-flight) and the live capture's job remain: every
            # other evicted capture's job was cancelled while still queued.
            self.assertEqual(
                set(engine._semantic_index._on_demand_jobs),
                {captures[0].capture_id, captures[-1].capture_id},
            )
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["semantic_index_on_demand_running"], 1)
            self.assertEqual(stats["semantic_index_on_demand_queued"], 1)
            for stale in captures[:-1]:
                self.assertEqual(stale.semantic_index_state, "evicted")

            release.set()
            self.assertEqual(
                engine.wait_for_semantic_index(captures[-1], timeout=5), "ready"
            )
            self.assertEqual(engine._semantic_index._on_demand_jobs, {})
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["semantic_index_on_demand_running"], 0)
            self.assertEqual(stats["semantic_index_on_demand_queued"], 0)
            self.assertEqual(len(_semantic_index_threads() - other_pools), 1)
            # Neither the cancelled jobs nor the one that ran materialized
            # embeddings for evicted captures.
            for stale in captures[:-1]:
                self.assertIsNone(stale.embeddings)
            complete = engine.search(
                "payload", mode="hybrid", capture_id=captures[-1].capture_id
            )
            self.assertEqual(complete["semantic_coverage"], "complete")
        finally:
            release.set()
            engine.shutdown()
        self.assertEqual(_semantic_index_threads() - other_pools, set())

    def test_cancelled_on_demand_job_releases_a_blocked_waiter(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=5)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=2,
            semantic_prefetch=False,
            semantic_prefetch_workers=1,
            semantic_wait_seconds=5,
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            blocker = engine._ingest_state("blocker payload", label="blocker")
            self.assertEqual(
                engine._semantic_index.await_semantic_index(blocker, 0), "pending"
            )
            self.assertTrue(started.wait(timeout=2))
            queued = engine._ingest_state("queued payload", label="queued")
            outcome = {}

            def run_hybrid():
                outcome["hybrid"] = engine.search(
                    "payload", mode="hybrid", capture_id=queued.capture_id
                )

            def run_semantic():
                outcome["semantic"] = engine.search(
                    "payload", mode="semantic", capture_id=queued.capture_id
                )

            hybrid_waiter = threading.Thread(target=run_hybrid)
            semantic_waiter = threading.Thread(target=run_semantic)
            hybrid_waiter.start()
            semantic_waiter.start()
            deadline = time.time() + 2
            while queued.active_readers < 2 and time.time() < deadline:
                time.sleep(0.01)
            job = engine._semantic_index._on_demand_jobs[queued.capture_id]
            self.assertFalse(job.future.running())
            self.assertEqual(
                engine.get_buffer_stats()["semantic_index_on_demand_queued"], 1
            )

            # Clearing the capture cancels its queued job and wakes both
            # waiters.  The hybrid one is within its 5 s budget, so it answers
            # lexical-first at once rather than indexing the evicted capture
            # inline behind the model lock; the semantic one has no fallback
            # and indexes under its reader lease once the model is free.
            cleared_at = time.monotonic()
            engine.clear(queued.capture_id)
            self.assertTrue(job.done.wait(timeout=2))
            self.assertTrue(job.cancelled)
            self.assertTrue(job.future.cancelled())
            self.assertNotIn(queued.capture_id, engine._semantic_index._on_demand_jobs)
            hybrid_waiter.join(timeout=2)
            self.assertFalse(hybrid_waiter.is_alive())
            self.assertLess(time.monotonic() - cleared_at, 2)
            self.assertEqual(outcome["hybrid"]["semantic_coverage"], "pending")
            self.assertEqual(
                [m["chunk_index"] for m in outcome["hybrid"]["matches"]], ["lexical"]
            )
            self.assertIsNone(queued.embeddings)
            semantic_waiter.join(timeout=0.2)
            self.assertTrue(semantic_waiter.is_alive())
            release.set()
            semantic_waiter.join(timeout=5)
            self.assertFalse(semantic_waiter.is_alive())
            self.assertEqual(outcome["semantic"]["semantic_coverage"], "complete")
            self.assertEqual(outcome["semantic"]["match_count"], 1)
        finally:
            release.set()
            engine.shutdown()

    def test_queued_capture_that_fails_inline_is_marked_failed_and_retries_lazily(self):
        started = threading.Event()
        release = threading.Event()
        attempts = []

        class FlakyEmbedding:
            def embed(self, texts):
                if texts[0] == "first payload":
                    started.set()
                    release.wait(timeout=2)
                elif texts[0] == "queued payload":
                    attempts.append(texts[0])
                    if len(attempts) == 1:
                        raise RuntimeError("embedding backend unavailable")
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=4,
            semantic_prefetch=True,
            semantic_prefetch_workers=1,
            semantic_wait_seconds=0,
        )
        engine._semantic_index.embedding_model = FlakyEmbedding()
        try:
            engine._ingest_state("first payload", label="first")
            self.assertTrue(started.wait(timeout=2))
            queued = engine._ingest_state("queued payload", label="queued")
            self.assertIn(queued.capture_id, engine._semantic_index._prefetch_queue)
            self.assertEqual(queued.semantic_index_state, "pending")

            # A search pulls the capture out of the prefetch queue; its job is
            # blocked behind the running prefetch job's model lock.
            result = engine.search(
                "payload", mode="hybrid", capture_id=queued.capture_id
            )
            self.assertEqual(result["semantic_coverage"], "pending")
            self.assertNotIn(queued.capture_id, engine._semantic_index._prefetch_queue)
            job = engine._semantic_index._on_demand_jobs[queued.capture_id]

            # When the dequeued job fails it is not left as a stale pending
            # entry: the capture is marked failed and no job or queue slot remains.
            release.set()
            self.assertTrue(job.done.wait(timeout=2))
            self.assertIsInstance(job.error, RuntimeError)
            self.assertEqual(queued.semantic_index_state, "failed")
            self.assertNotIn(queued.capture_id, engine._semantic_index._prefetch_queue)
            self.assertNotIn(
                queued.capture_id, engine._semantic_index._prefetch_running
            )
            self.assertNotIn(queued.capture_id, engine._semantic_index._on_demand_jobs)
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["semantic_prefetch_failed"], 1)
            self.assertEqual(stats["semantic_prefetch_pending"], 0)

            # The failed capture retries through the normal lazy path.
            self.assertEqual(engine.wait_for_semantic_index(queued, timeout=2), "ready")
            self.assertEqual(attempts, ["queued payload", "queued payload"])
            self.assertEqual(queued.semantic_index_state, "ready")
            complete = engine.search(
                "payload", mode="hybrid", capture_id=queued.capture_id
            )
            self.assertEqual(complete["semantic_coverage"], "complete")
        finally:
            release.set()
            engine.shutdown()

    def test_async_prefetch_lifecycle_error_and_shutdown_paths(self):
        with self.assertRaisesRegex(ValueError, "semantic_prefetch_workers"):
            self._new_engine(semantic_prefetch=True, semantic_prefetch_workers=0)

        submit_failure = self._new_engine(
            max_captures=2, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        try:
            with patch.object(
                submit_failure._semantic_index._prefetch_executor,
                "submit",
                side_effect=RuntimeError("executor closed"),
            ):
                capture = submit_failure._ingest_state(
                    "submit failure", label="submit-failure"
                )
                self.assertEqual(capture.semantic_index_state, "failed")
                self.assertEqual(submit_failure._semantic_index._prefetch_queue, {})
                # With a worker already active, a submit failure leaves the capture queued.
                submit_failure._semantic_index._prefetch_workers_active = 1
                queued = submit_failure._ingest_state(
                    "still queued", label="still-queued"
                )
                self.assertEqual(queued.semantic_index_state, "pending")
                self.assertIn(
                    queued.capture_id, submit_failure._semantic_index._prefetch_queue
                )
                submit_failure._semantic_index._prefetch_workers_active = 0
            submit_failure._captures.clear()
            submit_failure._semantic_index.schedule_semantic_prefetch(capture)
            self.assertNotIn(
                capture.capture_id, submit_failure._semantic_index._prefetch_queue
            )
        finally:
            submit_failure.shutdown()
            submit_failure.shutdown()
            self.assertEqual(queued.semantic_index_state, "not-requested")

        evicted_engine = self._new_engine(
            max_captures=1, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        try:
            capture = SimpleNamespace(
                capture_id="cap-evicted",
                embeddings=None,
                semantic_index_state="pending",
                semantic_chunks=[Chunk(0, 1, 1, "x")],
                active_readers=0,
            )
            # A worker that finds its capture already evicted leaves it lazily indexable.
            evicted_engine._semantic_index._prefetch_queue[capture.capture_id] = capture
            evicted_engine._semantic_index._prefetch_workers_active = 1
            evicted_engine._semantic_index._prefetch_worker()
            self.assertEqual(capture.semantic_index_state, "not-requested")
            self.assertEqual(evicted_engine._semantic_index._prefetch_running, {})
            self.assertEqual(evicted_engine._semantic_index._prefetch_workers_active, 0)
        finally:
            evicted_engine.shutdown()

    def test_shutdown_reports_running_prefetch_and_drops_queued_work(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait(timeout=2)
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(
            max_captures=2, semantic_prefetch=True, semantic_prefetch_workers=1
        )
        engine._semantic_index.embedding_model = BlockingEmbedding()
        try:
            first = engine._ingest_state(
                "first shutdown payload", label="shutdown-first"
            )
            self.assertTrue(started.wait(timeout=2))
            second = engine._ingest_state(
                "queued shutdown payload", label="shutdown-second"
            )
            self.assertIn(second.capture_id, engine._semantic_index._prefetch_queue)

            shutdown_report = engine.shutdown(timeout_seconds=0)
            self.assertIn("semantic_prefetch:1", shutdown_report["unfinished_work"])
            self.assertIn(first.capture_id, engine._semantic_index._prefetch_running)
            deadline = time.time() + 2
            while (
                second.capture_id in engine._semantic_index._prefetch_queue
                and time.time() < deadline
            ):
                time.sleep(0.01)
            self.assertNotIn(second.capture_id, engine._semantic_index._prefetch_queue)
            self.assertEqual(second.semantic_index_state, "not-requested")

            release.set()
            deadline = time.monotonic() + 2
            while (
                engine._semantic_index._prefetch_running and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            self.assertTrue(engine._semantic_index._shutdown)
            self.assertEqual(engine._semantic_index._prefetch_queue, {})
            self.assertEqual(engine._semantic_index._prefetch_running, {})
            self.assertEqual(first.semantic_index_state, "ready")
        finally:
            release.set()
            engine.shutdown()

    def test_shutdown_waits_for_embedding_warmup(self):
        started = threading.Event()
        release = threading.Event()
        warmup_join_entered = threading.Event()
        shutdown_done = threading.Event()

        class BlockingEmbedding:
            def embed(self, texts):
                started.set()
                release.wait()
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(max_captures=1, embedding_warmup=True)
        engine._semantic_index.embedding_model = BlockingEmbedding()
        shutdown_thread = None
        try:
            self.assertTrue(engine.start_embedding_warmup())
            self.assertTrue(started.wait(timeout=30))
            warmup_thread = engine._semantic_index._embedding_warmup_thread
            self.assertIsNotNone(warmup_thread)
            original_join = warmup_thread.join

            def observe_warmup_join(timeout=None):
                warmup_join_entered.set()
                return original_join(timeout)

            def shutdown():
                engine.shutdown()
                shutdown_done.set()

            with patch.object(warmup_thread, "join", new=observe_warmup_join):
                shutdown_thread = threading.Thread(target=shutdown)
                shutdown_thread.start()
                self.assertTrue(warmup_join_entered.wait(timeout=30))
                self.assertFalse(shutdown_done.is_set())

                release.set()
                shutdown_thread.join(timeout=30)
            self.assertFalse(shutdown_thread.is_alive())
            self.assertTrue(shutdown_done.is_set())
            self.assertEqual(engine._semantic_index.embedding_warmup_state, "ready")
        finally:
            release.set()
            if shutdown_thread is not None:
                shutdown_thread.join(timeout=30)
            engine.shutdown()

    def test_shutdown_reports_warmup_that_outlives_grace_period(self):
        class StillRunning:
            def __init__(self):
                self.join_timeouts = []

            def join(self, timeout=None):
                self.join_timeouts.append(timeout)

            def is_alive(self):
                return True

        engine = self._new_engine(embedding_warmup=False, semantic_prefetch=False)
        warmup = StillRunning()
        engine._semantic_index._embedding_warmup_thread = warmup

        report = engine.shutdown(timeout_seconds=0)

        self.assertEqual(warmup.join_timeouts, [0.0])
        self.assertIn("embedding_warmup", report["unfinished_work"])

    def test_bm25_invalid_query_and_sqlite_failure_return_no_matches(self):
        engine = self._new_engine(max_captures=1)
        capture = engine._ingest_state("searchable payload", label="search-errors")

        self.assertEqual(engine.search_bm25(capture, "!!!"), [])

        class BrokenCursor:
            def execute(self, *_args):
                raise sqlite3.OperationalError("fts unavailable")

        class BrokenConnection:
            def cursor(self):
                return BrokenCursor()

        capture.fts_conn = BrokenConnection()
        with patch.object(engine_module.lexical, "log_event") as log_event:
            results = engine.search_bm25(capture, "searchable")

        self.assertEqual(results[0][0], 0)
        warning_calls = [
            call
            for call in log_event.call_args_list
            if call.args[2] == "bm25_search_sqlite_failed"
        ]
        self.assertEqual(len(warning_calls), 1)
        self.assertEqual(warning_calls[0].kwargs["capture_id"], capture.capture_id)
        self.assertEqual(warning_calls[0].kwargs["error_type"], "OperationalError")

    def test_python_lexical_fallback_preserves_token_matches(self):
        with patch(
            "ephemeral_buffer_mcp.engine.captures.sqlite_fts5_available",
            return_value=False,
        ):
            engine = self._new_engine(max_captures=1)
            capture = engine._ingest_state(
                "noise line\nECONNREFUSED on port 5432\n", label="fallback"
            )

        self.assertEqual(engine.lexical_backend, "python-fallback")
        self.assertIsNone(capture.fts_conn)
        results = engine.search_bm25(capture, "ECONNREFUSED")
        self.assertEqual(results[0][0], 0)
        self.assertGreater(results[0][1], 0)
        self.assertEqual(engine.search_bm25(capture, "missing-token"), [])
        self.assertEqual(
            engine.get_buffer_stats()["lexical_backend"], "python-fallback"
        )

    def test_python_lexical_fallback_ignores_diacritics(self):
        with patch(
            "ephemeral_buffer_mcp.engine.captures.sqlite_fts5_available",
            return_value=False,
        ):
            engine = self._new_engine(max_captures=1)
            capture = engine._ingest_state("café connection failed", label="diacritics")

        self.assertEqual(engine.search_bm25(capture, "cafe")[0][0], 0)

    def test_lexical_backends_share_fts5_token_boundaries(self):
        backend_modes = [False]
        if sqlite_fts5_available():
            backend_modes.append(True)

        for fts5_available in backend_modes:
            with self.subTest(fts5_available=fts5_available):
                with patch(
                    "ephemeral_buffer_mcp.engine.captures.sqlite_fts5_available",
                    return_value=fts5_available,
                ):
                    engine = self._new_engine(max_captures=1)
                    capture = engine._ingest_state(
                        "database_connection café naïve v2.4 error-code",
                        label="token-boundaries",
                    )

                for query in ("connection", "cafe", "naive", "v2", "code"):
                    self.assertTrue(
                        engine.search_bm25(capture, query),
                        f"{query!r} should match with fts5_available={fts5_available}",
                    )

    def test_unicode_bm25_normalization_matches_in_both_backends_and_preserves_text(
        self,
    ):
        backend_modes = [False]
        if sqlite_fts5_available():
            backend_modes.append(True)

        for fts5_available in backend_modes:
            with self.subTest(fts5_available=fts5_available):
                with patch(
                    "ephemeral_buffer_mcp.engine.captures.sqlite_fts5_available",
                    return_value=fts5_available,
                ):
                    engine = self._new_engine(max_captures=1)
                    original = "Straße ﬁle Άλφα café"
                    capture = engine._ingest_state(original, label="unicode")

                for query in ("STRASSE", "file", "αλφα", "cafe"):
                    result = engine.search(
                        query,
                        mode="bm25",
                        capture_id=capture.capture_id,
                        context_lines=0,
                    )
                    self.assertEqual(result["match_count"], 1, query)
                    self.assertIn(original, result["matches"][0]["snippet"])

    def test_capture_list_pages_are_stable_and_validate_bounds(self):
        engine = self._new_engine(max_captures=100)
        captures = [
            engine._ingest_state(f"capture {index}", label=f"label-{index}")
            for index in range(80)
        ]
        first = engine.list_captures_page(limit=25)
        self.assertEqual(first["page_count"], 25)
        self.assertEqual(first["capture_count"], 80)
        self.assertTrue(first["truncated"])
        self.assertIsNotNone(first["next_cursor"])

        # New captures and access-order changes do not shift the snapshot.
        engine._ingest_state("later capture", label="later")
        engine.get_summary(captures[0].capture_id)
        seen = [item["capture_id"] for item in first["captures"]]
        cursor = first["next_cursor"]
        while cursor is not None:
            page = engine.list_captures_page(limit=25, cursor=cursor)
            self.assertEqual(page["status"], "ok")
            self.assertLessEqual(page["page_count"], 25)
            seen.extend(item["capture_id"] for item in page["captures"])
            cursor = page["next_cursor"]

        self.assertEqual(seen, [capture.capture_id for capture in reversed(captures)])
        self.assertEqual(len(seen), len(set(seen)))
        self.assertEqual(
            engine.list_captures_page(limit=0)["error_code"], "invalid_limit"
        )
        self.assertEqual(
            engine.list_captures_page(cursor="invalid")["error_code"], "invalid_cursor"
        )

    def test_capture_list_cursor_rejects_malformed_and_invalid_signed_payloads(self):
        engine = self._new_engine(max_captures=2)

        def signed(payload):
            payload_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            signature = hmac.new(
                engine._slice_cursor_secret,
                payload_bytes,
                hashlib.sha256,
            ).digest()[:16]
            return (
                base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
                + "."
                + base64.urlsafe_b64encode(signature).decode("ascii").rstrip("=")
            )

        self.assertIsNone(engine._decode_capture_list_cursor(123))
        self.assertIsNone(engine._decode_capture_list_cursor("x" * 513))
        self.assertIsNone(engine._decode_capture_list_cursor("invalid"))
        payload_part, _signature_part = signed(
            {"v": 1, "snapshot": 2, "before": 1}
        ).split(".", 1)
        self.assertIsNone(
            engine._decode_capture_list_cursor(payload_part + "." + "A" * 22)
        )
        self.assertIsNone(engine._decode_capture_list_cursor(signed([])))
        self.assertIsNone(
            engine._decode_capture_list_cursor(
                signed({"v": 1, "snapshot": 2, "before": "bad"})
            )
        )
        self.assertIsNone(
            engine._decode_capture_list_cursor(
                signed({"v": 1, "snapshot": 2, "before": 3})
            )
        )

    def test_fallback_query_syntax_remains_tokenized_as_text(self):
        with patch(
            "ephemeral_buffer_mcp.engine.captures.sqlite_fts5_available",
            return_value=False,
        ):
            engine = self._new_engine(max_captures=1)
            capture = engine._ingest_state("database_connection", label="query-syntax")

        self.assertTrue(engine.search_bm25(capture, '"connection" OR missing'))

    def test_clear_single_and_missing_capture_paths(self):
        engine = self._new_engine(max_captures=2)
        capture = engine._ingest_state("cleanup payload", label="cleanup")

        self.assertEqual(
            engine.clear(capture.capture_id),
            f"Cleared capture '{capture.capture_id}'.",
        )
        self.assertEqual(
            engine.clear_result(capture.capture_id),
            {
                "status": "error",
                "error_code": "capture_not_found",
                "message": f"Capture '{capture.capture_id}' not found.",
            },
        )
        self.assertEqual(
            engine.clear(capture.capture_id),
            f"Capture '{capture.capture_id}' not found.",
        )
        self.assertEqual(
            engine.get_buffer_stats()["capture_removals_by_reason"]["clear"],
            1,
        )
        engine._ingest_state("first clear-all payload")
        engine._ingest_state("second clear-all payload")
        self.assertEqual(
            engine.clear_result("all"),
            {"status": "ok", "message": "Cleared all captures from ephemeral buffer."},
        )
        engine._ingest_state("clear-all compatibility payload")
        self.assertEqual(
            engine.clear("all"), "Cleared all captures from ephemeral buffer."
        )
        self.assertEqual(
            engine.get_buffer_stats()["capture_removals_by_reason"]["clear"],
            4,
        )

    def test_search_missing_capture_message_distinguishes_empty_buffer(self):
        engine = self._new_engine(max_captures=2, embedding_warmup=False)
        empty = engine.search("query", capture_id="missing")
        self.assertIn("Buffer is currently empty.", empty["message"])

        engine._ingest_state("active capture")
        nonempty = engine.search("query", capture_id="missing")
        self.assertIn("Other captures remain in the buffer.", nonempty["message"])
        self.assertNotIn("Buffer is currently empty.", nonempty["message"])

    def test_empty_capture_reader_returns_none(self):
        engine = self._new_engine(max_captures=1, embedding_model_name="test")
        try:
            self.assertIsNone(engine._acquire_capture_reader("latest"))
            self.assertIsNone(engine.get_capture())
        finally:
            engine.shutdown()

    def test_embedding_load_success_and_failure_diagnostics(self):
        class FakeEmbedding:
            pass

        with (
            patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False),
            patch(
                "ephemeral_buffer_mcp.semantic_index.TextEmbedding",
                return_value=FakeEmbedding(),
            ) as embedding,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            engine = self._new_engine(
                max_captures=1,
                embedding_cache_path="/cache",
                embedding_cpu_mem_arena_enabled=False,
            )
            loaded = engine._semantic_index._get_embedding_model()

        self.assertIsInstance(loaded, FakeEmbedding)
        embedding.assert_called_once_with(
            model_name=engine._semantic_index.config.embedding_model_name,
            cache_dir="/cache",
            enable_cpu_mem_arena=False,
        )
        self.assertIn("Loading embedding model", stderr.getvalue())
        self.assertIn("Embedding model ready", stderr.getvalue())

        with (
            patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False),
            patch(
                "ephemeral_buffer_mcp.semantic_index.TextEmbedding",
                side_effect=RuntimeError("load failed"),
            ) as embedding,
        ):
            failing = self._new_engine(max_captures=1)
            with self.assertRaisesRegex(RuntimeError, "load failed"):
                failing._semantic_index._get_embedding_model()
            with self.assertRaisesRegex(RuntimeError, "retry backoff"):
                failing._semantic_index._get_embedding_model()
            embedding.assert_called_once()
            stats = failing.get_buffer_stats()
            self.assertEqual(stats["embedding_model_load_failure"], "RuntimeError")
            self.assertGreater(stats["embedding_model_retry_after_seconds"], 0)
        self.assertIsNone(failing._semantic_index.embedding_model)

    def test_embedding_model_load_retries_after_backoff_and_clears_failure(self):
        class FakeEmbedding:
            pass

        engine = self._new_engine(max_captures=1, embedding_warmup=False)
        try:
            with (
                patch.dict(
                    "os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False
                ),
                patch(
                    "ephemeral_buffer_mcp.semantic_index.TextEmbedding",
                    side_effect=[RuntimeError("load failed"), FakeEmbedding()],
                ) as embedding,
                patch.object(
                    engine_module.time,
                    "monotonic",
                    side_effect=[100.0, 159.9, 160.0, 160.0],
                ),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                with self.assertRaisesRegex(RuntimeError, "load failed"):
                    engine._semantic_index._get_embedding_model()
                with self.assertRaisesRegex(RuntimeError, "retry backoff"):
                    engine._semantic_index._get_embedding_model()
                expired_stats = engine.get_buffer_stats()
                self.assertEqual(
                    expired_stats["embedding_model_load_failure"], "RuntimeError"
                )
                self.assertEqual(
                    expired_stats["embedding_model_retry_after_seconds"], 0.0
                )
                loaded = engine._semantic_index._get_embedding_model()

            self.assertIsInstance(loaded, FakeEmbedding)
            self.assertEqual(embedding.call_count, 2)
            stats = engine.get_buffer_stats()
            self.assertIsNone(stats["embedding_model_load_failure"])
            self.assertEqual(stats["embedding_model_retry_after_seconds"], 0.0)
        finally:
            engine.shutdown()

    def test_embedding_backoff_handles_non_reconstructible_load_exception(self):
        class MultiArgumentLoadError(Exception):
            def __init__(self, code, reason):
                super().__init__(code, reason)

        engine = self._new_engine(max_captures=1, embedding_warmup=False)
        try:
            with (
                patch.dict(
                    "os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False
                ),
                patch(
                    "ephemeral_buffer_mcp.semantic_index.TextEmbedding",
                    side_effect=MultiArgumentLoadError("model", "unavailable"),
                ),
            ):
                with self.assertRaises(MultiArgumentLoadError):
                    engine._semantic_index._get_embedding_model()
                with self.assertRaisesRegex(
                    RuntimeError, "after MultiArgumentLoadError"
                ):
                    engine._semantic_index._get_embedding_model()
        finally:
            engine.shutdown()

    def test_concurrent_embedding_model_load_failure_is_attempted_once(self):
        engine = self._new_engine(max_captures=1, embedding_warmup=False)
        load_started = threading.Event()
        allow_failure = threading.Event()

        def fail_load(**_kwargs):
            load_started.set()
            if not allow_failure.wait(timeout=2):
                raise AssertionError("test did not release the model load")
            raise RuntimeError("load failed")

        def load_model():
            with self.assertRaises(RuntimeError):
                engine._semantic_index._get_embedding_model()

        try:
            with (
                patch.dict(
                    "os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False
                ),
                patch(
                    "ephemeral_buffer_mcp.semantic_index.TextEmbedding",
                    side_effect=fail_load,
                ) as embedding,
            ):
                with ThreadPoolExecutor(max_workers=4) as executor:
                    first = executor.submit(load_model)
                    self.assertTrue(load_started.wait(timeout=2))
                    remaining = [executor.submit(load_model) for _ in range(3)]
                    allow_failure.set()
                    first.result(timeout=2)
                    for future in remaining:
                        future.result(timeout=2)
                embedding.assert_called_once()
        finally:
            engine.shutdown()

    def test_failed_model_load_is_cached_and_hybrid_search_stays_available(self):
        engine = self._new_engine(
            max_captures=1,
            embedding_warmup=False,
            semantic_prefetch=False,
            semantic_wait_seconds=1,
        )
        try:
            capture = engine._ingest_state("lexical fallback marker", label="fallback")
            with (
                patch.dict(
                    "os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False
                ),
                patch(
                    "ephemeral_buffer_mcp.semantic_index.TextEmbedding",
                    side_effect=RuntimeError("model unavailable"),
                ) as embedding,
            ):
                first = engine.search(
                    "marker", mode="hybrid", capture_id=capture.capture_id
                )
                second = engine.search(
                    "marker", mode="hybrid", capture_id=capture.capture_id
                )

            embedding.assert_called_once()
            for result in (first, second):
                self.assertEqual(result["status"], "ok")
                self.assertEqual(result["semantic_coverage"], "unavailable")
                self.assertEqual(result["semantic_fallback"], "RuntimeError")
                self.assertEqual(result["match_count"], 1)
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["embedding_model_load_failure"], "RuntimeError")
            self.assertGreater(stats["embedding_model_retry_after_seconds"], 0)
        finally:
            engine.shutdown()

    def test_embedding_warmup_succeeds_once_and_reports_readiness(self):
        class WarmEmbedding:
            def __init__(self):
                self.calls = []

            def embed(self, texts):
                self.calls.append(list(texts))
                return [[1.0] + [0.0] * 383 for _ in texts]

        engine = self._new_engine(max_captures=1, embedding_warmup=True)
        embedding = WarmEmbedding()
        engine._semantic_index.embedding_model = embedding
        try:
            self.assertTrue(engine.start_embedding_warmup())
            self.assertEqual(engine.wait_for_embedding_warmup(timeout=2), "ready")
            self.assertFalse(engine.start_embedding_warmup())
            self.assertEqual(len(embedding.calls), 1)
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["embedding_warmup_state"], "ready")
            self.assertIsNone(stats["embedding_warmup_failure"])
        finally:
            engine.shutdown()

    def test_embedding_warmup_failure_is_degraded_and_hybrid_falls_back(self):
        class FailingEmbedding:
            def embed(self, _texts):
                raise RuntimeError("model unavailable")

        engine = self._new_engine(max_captures=1, embedding_warmup=True)
        engine._semantic_index.embedding_model = FailingEmbedding()
        try:
            self.assertTrue(engine.start_embedding_warmup())
            self.assertEqual(engine.wait_for_embedding_warmup(timeout=2), "failed")
            stats = engine.get_buffer_stats()
            self.assertEqual(stats["embedding_warmup_failure"], "RuntimeError")
            self.assertIsNone(stats["embedding_model_load_failure"])
            self.assertEqual(stats["embedding_model_retry_after_seconds"], 0.0)

            capture = engine._ingest_state("lexical fallback marker", label="fallback")
            result = engine.search(
                "marker", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["semantic_fallback"], "RuntimeError")
            self.assertEqual(result["match_count"], 1)
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                engine.search("marker", mode="semantic", capture_id=capture.capture_id)
        finally:
            engine.shutdown()

    def test_embedding_warmup_can_be_disabled(self):
        engine = self._new_engine(max_captures=1, embedding_warmup=False)
        try:
            self.assertFalse(engine.start_embedding_warmup())
            self.assertEqual(engine.wait_for_embedding_warmup(timeout=0), "disabled")
        finally:
            engine.shutdown()

    def test_process_rss_uses_proc_and_can_be_unavailable(self):
        with patch("builtins.open", side_effect=OSError("statm unavailable")):
            self.assertIsNone(process_rss_bytes())

    def test_process_peak_rss_uses_resource_and_can_be_unavailable(self):
        resource_module = SimpleNamespace(
            RUSAGE_SELF=object(),
            getrusage=lambda _kind: SimpleNamespace(ru_maxrss=4),
        )
        with patch.dict(sys.modules, {"resource": resource_module}):
            self.assertEqual(process_peak_rss_bytes(), 4096)

        with patch.dict(sys.modules, {"resource": None}):
            self.assertIsNone(process_peak_rss_bytes())


class TestEmbeddingStartup(unittest.TestCase):
    def _new_engine(self, *args, **kwargs):
        engine = EphemeralEngine(*args, **kwargs)
        self.addCleanup(engine.shutdown)
        return engine

    def test_embedding_model_loads_lazily(self):
        with patch("ephemeral_buffer_mcp.semantic_index.TextEmbedding") as embedding:
            engine = self._new_engine(max_captures=1)

        embedding.assert_not_called()
        self.assertIsNone(engine._semantic_index.embedding_model)

    def test_embedding_warmup_thread_start_failure_is_degraded(self):
        engine = self._new_engine(max_captures=1, embedding_warmup=True)
        try:
            with patch.object(
                threading.Thread, "start", side_effect=RuntimeError("thread limit")
            ):
                self.assertFalse(engine.start_embedding_warmup())
            self.assertEqual(engine._semantic_index.embedding_warmup_state, "failed")
            self.assertEqual(
                engine._semantic_index.embedding_warmup_failure, "RuntimeError"
            )
        finally:
            engine.shutdown()

    def test_semantic_chunks_pack_lines_by_line_and_byte_caps(self):
        engine = self._new_engine(
            max_captures=1, semantic_chunk_lines=3, semantic_chunk_bytes=20
        )
        self.assertEqual(engine._semantic_index.semantic_chunk_lines([]), [])

        lines = ["aaaa", "bbbb", "cccc", "dddd", "eeee", "ffff", "gggg"]
        chunks = engine._semantic_index.semantic_chunk_lines(lines)
        self.assertEqual(
            [(c.chunk_id, c.start_line, c.end_line) for c in chunks],
            [(0, 1, 3), (1, 4, 6), (2, 7, 7)],
        )
        self.assertEqual(chunks[0].text, "aaaa\nbbbb\ncccc")

        # The byte cap closes a window early, and an oversized line still gets its own chunk.
        wide = ["x" * 15, "y" * 10, "z" * 40, "w"]
        chunks = engine._semantic_index.semantic_chunk_lines(wide)
        self.assertEqual(
            [(c.start_line, c.end_line) for c in chunks],
            [(1, 1), (2, 2), (3, 3), (4, 4)],
        )
        self.assertEqual(chunks[2].text, wide[2])
        self.assertGreater(
            len(chunks[2].text.encode("utf-8")),
            engine._semantic_index.config.semantic_chunk_bytes,
        )

        overlapping = self._new_engine(
            max_captures=1, semantic_chunk_lines=4, semantic_chunk_overlap=2
        )
        chunks = overlapping._semantic_index.semantic_chunk_lines(lines)
        self.assertEqual(
            [(c.start_line, c.end_line) for c in chunks], [(1, 4), (3, 6), (5, 7)]
        )

        capture = engine._ingest_state("\n".join(lines), label="semantic-chunks")
        self.assertEqual(len(capture.chunks), 3)
        self.assertEqual(len(capture.semantic_chunks), 3)
        stats = engine.get_buffer_stats()
        self.assertEqual(stats["total_semantic_chunks"], 3)
        self.assertEqual(stats["semantic_chunk_lines"], 3)
        self.assertEqual(stats["semantic_chunk_bytes"], 20)
        self.assertEqual(stats["semantic_chunk_overlap"], 0)

    def test_semantic_chunk_settings_come_from_environment_and_are_validated(self):
        with patch.dict(
            "os.environ",
            {
                "EPHEMERAL_SEMANTIC_CHUNK_LINES": "6",
                "EPHEMERAL_SEMANTIC_CHUNK_BYTES": "512",
                "EPHEMERAL_SEMANTIC_CHUNK_OVERLAP": "1",
            },
            clear=False,
        ):
            engine = self._new_engine(max_captures=1)
        self.assertEqual(
            (
                engine._semantic_index.config.semantic_chunk_lines,
                engine._semantic_index.config.semantic_chunk_bytes,
                engine._semantic_index.config.semantic_chunk_overlap,
            ),
            (6, 512, 1),
        )
        with self.assertRaisesRegex(ValueError, "semantic_chunk_lines"):
            self._new_engine(max_captures=1, semantic_chunk_lines=0)
        with self.assertRaisesRegex(ValueError, "semantic_chunk_bytes"):
            self._new_engine(max_captures=1, semantic_chunk_bytes=0)
        with self.assertRaisesRegex(ValueError, "semantic_chunk_overlap"):
            self._new_engine(
                max_captures=1, semantic_chunk_lines=4, semantic_chunk_overlap=4
            )
        with self.assertRaisesRegex(ValueError, "semantic_chunk_overlap"):
            self._new_engine(max_captures=1, semantic_chunk_overlap=-1)

    def test_hybrid_fuses_semantic_windows_with_lexical_ranges(self):
        engine = self._new_engine(max_captures=1, semantic_chunk_lines=4)
        capture = engine._ingest_state(
            "\n".join(f"line {i}" for i in range(1, 13)), label="fusion"
        )
        # Lexical windows: 0=L1-4, 1=L3-6, 2=L5-8, 3=L7-10, 4=L9-12.
        # Semantic windows: 0=L1-4, 1=L5-8, 2=L9-12.
        with (
            patch.object(engine, "search_bm25", return_value=[(4, 0.5), (0, 0.4)]),
            patch.object(engine, "search_semantic", return_value=[(0, 0.9), (1, 0.8)]),
        ):
            result = engine.search(
                "line",
                mode="hybrid",
                capture_id=capture.capture_id,
                top_k=3,
                context_lines=0,
            )

        matches = result["matches"]
        # Semantic window 0 overlaps lexical window 0 and lifts it above the higher-ranked lexical hit.
        self.assertEqual(
            [(m["chunk_index"], m["chunk_id"]) for m in matches],
            [
                ("lexical", 0),
                ("lexical", 4),
                ("semantic", 1),
            ],
        )
        self.assertEqual(matches[0]["matched_range"], "L1-L4")
        self.assertEqual(matches[2]["matched_range"], "L5-L8")

        # A backend that reports the same chunk twice accumulates its score.
        with patch.object(engine, "search_bm25", return_value=[(2, 0.5), (2, 0.25)]):
            duplicated = engine.search(
                "line", mode="bm25", capture_id=capture.capture_id, top_k=1
            )
        self.assertEqual(duplicated["matches"][0]["score"], 0.75)

        # A lexical window that merely straddles a semantic window is not a member of it.
        with (
            patch.object(engine, "search_bm25", return_value=[(1, 0.5)]),
            patch.object(engine, "search_semantic", return_value=[(1, 0.9)]),
        ):
            straddle = engine.search(
                "line",
                mode="hybrid",
                capture_id=capture.capture_id,
                top_k=3,
                context_lines=0,
            )
        # It gets no boost, and the semantic window is then redundant with the lexical match's lines.
        self.assertEqual(
            [
                (m["chunk_index"], m["chunk_id"], m["matched_range"], m["score"])
                for m in straddle["matches"]
            ],
            [("lexical", 1, "L3-L6", round(HYBRID_LEXICAL_WEIGHT / 61, 4))],
        )

        with patch.object(engine, "search_semantic", return_value=[(2, 0.9)]):
            semantic_only = engine.search(
                "line", mode="semantic", capture_id=capture.capture_id, top_k=1
            )
        self.assertEqual(semantic_only["matches"][0]["chunk_index"], "semantic")
        self.assertEqual(semantic_only["matches"][0]["chunk_id"], 2)
        self.assertEqual(semantic_only["matches"][0]["matched_range"], "L9-L12")
        self.assertEqual(semantic_only["matches"][0]["matched_line_numbers"], [])

    def test_embedding_threads_configuration_and_validation(self):
        with patch.dict(
            "os.environ", {"EPHEMERAL_EMBEDDING_THREADS": "3"}, clear=False
        ):
            configured = self._new_engine(max_captures=1)
        self.assertEqual(configured._semantic_index.config.embedding_threads, 3)
        self.assertEqual(configured.get_buffer_stats()["embedding_threads"], 3)

        explicit = self._new_engine(
            max_captures=1,
            embedding_threads=2,
            embedding_model_name=CATALOGUE_EMBEDDING_MODEL,
        )
        self.assertEqual(explicit._semantic_index.config.embedding_threads, 2)
        with self.assertRaisesRegex(ValueError, "embedding_threads"):
            self._new_engine(max_captures=1, embedding_threads=0)

        with (
            patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False),
            patch("ephemeral_buffer_mcp.semantic_index.TextEmbedding") as embedding,
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            explicit._semantic_index._get_embedding_model()
        # CI may set the embedding cache directory, so only assert settings under test.
        self.assertEqual(embedding.call_count, 1)
        self.assertEqual(
            embedding.call_args.kwargs["model_name"],
            explicit._semantic_index.config.embedding_model_name,
        )
        self.assertEqual(embedding.call_args.kwargs["threads"], 2)
        self.assertFalse(embedding.call_args.kwargs["enable_cpu_mem_arena"])
        self.assertNotIn("fastembed", embedding.call_args.kwargs)

    def test_semantic_embeddings_use_length_bounded_batches_and_restore_order(self):
        token_lengths = {"a": 60, "b": 10, "c": 12, "d": 60}

        class Tokenizer:
            def encode(self, text):
                return SimpleNamespace(ids=[0] * token_lengths[text])

        class FakeEmbedding:
            def __init__(self):
                self.model = SimpleNamespace(tokenizer=Tokenizer())
                self.calls = []

            def embed(self, texts):
                texts = list(texts)
                self.calls.append(texts)
                return [
                    np.eye(384, dtype=np.float32)[ord(text) - ord("a")]
                    for text in texts
                ]

        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            embedding_batch_size=4,
            embedding_max_batch_tokens=64,
        )
        embedding = FakeEmbedding()
        engine._semantic_index.embedding_model = embedding
        try:
            capture = engine._ingest_state("a\nb\nc\nd", label="bounded-batches")
            capture.semantic_chunks = [
                Chunk(index, index + 1, index + 1, text)
                for index, text in enumerate(("a", "b", "c", "d"))
            ]

            engine._semantic_index.ensure_embeddings(capture)

            self.assertEqual(embedding.calls, [["b", "c"], ["a"], ["d"]])
            for index, text in enumerate(("a", "b", "c", "d")):
                self.assertEqual(capture.embeddings[index, ord(text) - ord("a")], 1.0)
        finally:
            engine.shutdown()

    def test_semantic_embedding_budget_and_backend_result_guards(self):
        class StaticEmbedding:
            def __init__(self, result):
                self.result = result

            def embed(self, texts):
                return self.result(texts) if callable(self.result) else self.result

        def make_capture(engine, texts=("alpha", "beta")):
            capture = engine._ingest_state("\n".join(texts), label="embedding-guards")
            capture.semantic_chunks = [
                Chunk(index, index + 1, index + 1, text)
                for index, text in enumerate(texts)
            ]
            return capture

        invalid_options = (
            ({"embedding_batch_size": 0}, "embedding_batch_size"),
            ({"embedding_max_batch_tokens": 0}, "embedding_max_batch_tokens"),
            ({"semantic_max_index_input_bytes": 0}, "semantic_max_index_input_bytes"),
        )
        for options, message in invalid_options:
            with (
                self.subTest(option=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._new_engine(max_captures=1, **options)

        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            semantic_max_index_input_bytes=1,
        )
        try:
            capture = make_capture(engine, ("too large",))
            # Ingest marks over-budget captures immediately; reset the state to
            # exercise the defensive byte-count check in the lazy path too.
            capture.semantic_index_state = "not-requested"
            with self.assertRaises(SemanticIndexBudgetExceededError):
                engine._semantic_index.ensure_embeddings(capture)
            self.assertEqual(capture.semantic_index_state, "budget-exceeded")
            with self.assertRaises(SemanticIndexBudgetExceededError):
                engine._semantic_index.ensure_embeddings(capture)

            capture.semantic_index_state = "not-requested"

            class MarkBudgetLock:
                def __enter__(self):
                    capture.semantic_index_state = "budget-exceeded"

                def __exit__(self, *_args):
                    return False

            engine._semantic_index._embedding_lock = MarkBudgetLock()
            with self.assertRaises(SemanticIndexBudgetExceededError):
                engine._semantic_index.ensure_embeddings(capture)
        finally:
            engine.shutdown()

        invalid_results = (
            (lambda _texts: [], "unexpected batch size"),
            (
                lambda texts: [np.zeros((1, 384), dtype=np.float32) for _ in texts],
                "invalid vector shape",
            ),
            (
                lambda texts: [
                    np.zeros(384 if index == 0 else 383, dtype=np.float32)
                    for index, _text in enumerate(texts)
                ],
                "inconsistent vector dimensions",
            ),
        )
        for result, message in invalid_results:
            with self.subTest(result=message):
                engine = self._new_engine(max_captures=1, semantic_prefetch=False)
                engine._semantic_index.embedding_model = StaticEmbedding(result)
                try:
                    capture = make_capture(engine)
                    with self.assertRaisesRegex(RuntimeError, message):
                        engine._semantic_index.ensure_embeddings(capture)
                finally:
                    engine.shutdown()

        engine = self._new_engine(max_captures=1, semantic_prefetch=False)
        engine._semantic_index.embedding_model = StaticEmbedding(
            lambda _texts: self.fail("empty semantic chunks must not call embed")
        )
        try:
            capture = make_capture(engine, ("only chunk",))
            capture.semantic_chunks = []
            engine._semantic_index.ensure_embeddings(capture)
            self.assertIsNone(capture.embeddings)
        finally:
            engine.shutdown()

    def test_semantic_input_budget_falls_back_to_bm25_and_is_cached(self):
        class UnexpectedEmbedding:
            def __init__(self):
                self.calls = 0

            def embed(self, _texts):
                self.calls += 1
                raise AssertionError(
                    "over-budget content must not reach embedding inference"
                )

        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=True,
            semantic_max_index_input_bytes=8,
        )
        embedding = UnexpectedEmbedding()
        engine._semantic_index.embedding_model = embedding
        try:
            capture = engine._ingest_state("alpha\nbeta", label="semantic-budget")
            hybrid = engine.search(
                "alpha", mode="hybrid", capture_id=capture.capture_id
            )
            self.assertEqual(hybrid["semantic_coverage"], "unavailable")
            self.assertEqual(
                hybrid["semantic_fallback"], "SemanticIndexBudgetExceededError"
            )
            self.assertEqual(hybrid["matches"][0]["chunk_index"], "lexical")
            self.assertEqual(capture.semantic_index_state, "budget-exceeded")
            self.assertNotIn(capture.capture_id, engine._semantic_index._prefetch_queue)

            semantic = engine.search(
                "alpha", mode="semantic", capture_id=capture.capture_id
            )
            self.assertEqual(
                semantic["semantic_fallback"], "SemanticIndexBudgetExceededError"
            )
            self.assertEqual(semantic["matches"][0]["chunk_index"], "lexical")
            self.assertEqual(embedding.calls, 0)
            self.assertEqual(
                engine.get_buffer_stats()["semantic_index_budget_exceeded"], 1
            )
        finally:
            engine.shutdown()

    def test_on_demand_token_budget_failure_is_recorded_and_falls_back(self):
        class Tokenizer:
            def encode(self, _text):
                return SimpleNamespace(ids=[0] * 5)

        class UnexpectedEmbedding:
            model = SimpleNamespace(tokenizer=Tokenizer())

            def embed(self, _texts):
                raise AssertionError(
                    "over-budget tokens must not reach embedding inference"
                )

        engine = self._new_engine(
            max_captures=1,
            semantic_prefetch=False,
            semantic_wait_seconds=1,
            embedding_max_batch_tokens=4,
        )
        engine._semantic_index.embedding_model = UnexpectedEmbedding()
        try:
            capture = engine._ingest_state("alpha beta", label="on-demand-token-budget")
            result = engine.search(
                "alpha", mode="semantic", capture_id=capture.capture_id
            )

            self.assertEqual(result["semantic_coverage"], "unavailable")
            self.assertEqual(
                result["semantic_fallback"], "SemanticIndexBudgetExceededError"
            )
            self.assertEqual(result["matches"][0]["chunk_index"], "lexical")
            self.assertEqual(capture.semantic_index_state, "budget-exceeded")
        finally:
            engine.shutdown()

    def test_model_alias_is_passed_to_the_onnx_backend(self):
        with (
            patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "0"}, clear=False),
            patch("ephemeral_buffer_mcp.semantic_index.TextEmbedding") as embedding,
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            engine = self._new_engine(
                max_captures=1, embedding_model_name=FP32_EMBEDDING_MODEL
            )
            engine._semantic_index._get_embedding_model()

        self.assertEqual(embedding.call_count, 1)
        self.assertEqual(embedding.call_args.kwargs["model_name"], FP32_EMBEDDING_MODEL)


if __name__ == "__main__":
    unittest.main()
