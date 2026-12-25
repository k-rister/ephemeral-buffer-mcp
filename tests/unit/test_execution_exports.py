"""Legacy import compatibility for the durable execution package."""

from __future__ import annotations

import unittest

from ephemeral_buffer_mcp import config, execution, process_control

LEGACY_EXECUTION_EXPORTS = frozenset(
    {
        "ARCHIVE_DIGEST_PATTERN",
        "Any",
        "BLOCKED_REASON_REMEDIES",
        "Callable",
        "CommandRunner",
        "DEFAULT_EXECUTION_LIST_LIMIT",
        "DEFAULT_MAX_OUTPUT_BYTES",
        "Dict",
        "EXECUTION_METADATA_RESERVE_BYTES",
        "EXECUTION_SCHEMA_VERSION",
        "ExecutionBusyError",
        "ExecutionDiskSpaceError",
        "ExecutionListDiagnostic",
        "ExecutionPhaseNotFoundError",
        "ExecutionQuotaError",
        "ExecutionRecordError",
        "ExecutionStore",
        "ExitStack",
        "JSON_OUTPUT_EXPANSION_BOUND",
        "LEGACY_EXECUTION_SCHEMA_VERSION",
        "List",
        "MAX_ARCHIVE_PATH_BYTES",
        "MAX_BACKGROUND_EXECUTIONS",
        "MAX_ERROR_BYTES",
        "MAX_EXECUTION_ID_BYTES",
        "MAX_EXECUTION_LIST_LIMIT",
        "MAX_EXECUTION_OUTPUT_CHUNK_BYTES",
        "MAX_EXECUTION_PHASES",
        "MAX_EXECUTION_RECORDS",
        "MAX_EXECUTION_RECORD_PREVIEW_BYTES",
        "MAX_EXECUTION_RETIRE_BATCH",
        "MAX_EXECUTION_STATE_BYTES",
        "MAX_PHASE_ATTEMPTS",
        "MAX_PHASE_NAME_BYTES",
        "MAX_PROCESS_ID",
        "MAX_STRUCTURED_METRICS_BYTES",
        "Optional",
        "OutputHandler",
        "PHASE_STATUSES",
        "Path",
        "PhaseExecutionManager",
        "ProcessCleanup",
        "RESUME_POLICIES",
        "ThreadPoolExecutor",
        "Tuple",
        "WORKER_OWNER_PATTERN",
        "annotations",
        "contextmanager",
        "errno",
        "execution_checkpoint_reserve_bytes",
        "execution_state_quota_bytes",
        "fcntl",
        "hashlib",
        "io",
        "json",
        "math",
        "os",
        "process_control",
        "re",
        "resolve_execution_state_directory",
        "run_command_bounded",
        "shutil",
        "stat",
        "suppress",
        "sys",
        "tarfile",
        "tempfile",
        "threading",
        "time",
        "uuid",
        "wait_futures",
    }
)


class TestExecutionPackageExports(unittest.TestCase):
    def test_all_matches_legacy_public_surface(self):
        self.assertEqual(len(execution.__all__), len(set(execution.__all__)))
        self.assertEqual(set(execution.__all__), LEGACY_EXECUTION_EXPORTS)

    def test_wildcard_import_matches_legacy_surface(self):
        namespace = {}
        exec(
            "from ephemeral_buffer_mcp.execution import *",
            namespace,
        )
        self.assertEqual(set(namespace) - {"__builtins__"}, LEGACY_EXECUTION_EXPORTS)

    def test_every_export_resolves(self):
        for name in LEGACY_EXECUTION_EXPORTS:
            with self.subTest(name=name):
                self.assertTrue(hasattr(execution, name))

    def test_reexports_preserve_source_identity(self):
        self.assertIs(
            execution.ARCHIVE_DIGEST_PATTERN,
            execution.records.ARCHIVE_DIGEST_PATTERN,
        )
        self.assertIs(
            execution.BLOCKED_REASON_REMEDIES,
            execution.records.BLOCKED_REASON_REMEDIES,
        )
        self.assertIs(
            execution.EXECUTION_METADATA_RESERVE_BYTES,
            execution.records.EXECUTION_METADATA_RESERVE_BYTES,
        )
        self.assertIs(
            execution.DEFAULT_MAX_OUTPUT_BYTES,
            config.DEFAULT_MAX_OUTPUT_BYTES,
        )
        self.assertIs(
            execution.execution_checkpoint_reserve_bytes,
            config.execution_checkpoint_reserve_bytes,
        )
        self.assertIs(
            execution.execution_state_quota_bytes,
            config.execution_state_quota_bytes,
        )
        self.assertIs(
            execution.resolve_execution_state_directory,
            config.resolve_execution_state_directory,
        )
        self.assertIs(execution.process_control, process_control)
        self.assertIs(
            execution.MAX_EXECUTION_STATE_BYTES,
            config.MAX_EXECUTION_STATE_BYTES,
        )
