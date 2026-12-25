"""Durable, phase-level command execution with explicit resume boundaries.

Execution records are deliberately separate from the in-memory capture ring.
The ring is optimized for search during one server session; this package keeps
the bounded output and phase metadata needed to recover a long-running task
after a process restart.
"""

try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None
import os
import shutil
import stat
import sys
import uuid
from pathlib import Path

from ..capture_utils import run_command_bounded
from ..config import MAX_EXECUTION_STATE_BYTES
from .records import (
    DEFAULT_EXECUTION_LIST_LIMIT,
    EXECUTION_SCHEMA_VERSION,
    JSON_OUTPUT_EXPANSION_BOUND,
    LEGACY_EXECUTION_SCHEMA_VERSION,
    MAX_ARCHIVE_PATH_BYTES,
    MAX_BACKGROUND_EXECUTIONS,
    MAX_ERROR_BYTES,
    MAX_EXECUTION_ID_BYTES,
    MAX_EXECUTION_LIST_LIMIT,
    MAX_EXECUTION_OUTPUT_CHUNK_BYTES,
    MAX_EXECUTION_PHASES,
    MAX_EXECUTION_RECORD_PREVIEW_BYTES,
    MAX_EXECUTION_RECORDS,
    MAX_EXECUTION_RETIRE_BATCH,
    MAX_PHASE_ATTEMPTS,
    MAX_PHASE_NAME_BYTES,
    MAX_PROCESS_ID,
    MAX_STRUCTURED_METRICS_BYTES,
    PHASE_STATUSES,
    RESUME_POLICIES,
    WORKER_OWNER_PATTERN,
    CommandRunner,
    ExecutionBusyError,
    ExecutionDiskSpaceError,
    ExecutionListDiagnostic,
    ExecutionPhaseNotFoundError,
    ExecutionQuotaError,
    ExecutionRecordError,
    OutputHandler,
    ProcessCleanup,
)
from .records import _bounded_error
from .scheduling import _BackgroundCancellation
from .storage import ExecutionStore
from .manager import PhaseExecutionManager

__all__ = [
    "fcntl",
    "os",
    "shutil",
    "stat",
    "sys",
    "uuid",
    "Path",
    "run_command_bounded",
    "MAX_EXECUTION_STATE_BYTES",
    "DEFAULT_EXECUTION_LIST_LIMIT",
    "EXECUTION_SCHEMA_VERSION",
    "JSON_OUTPUT_EXPANSION_BOUND",
    "LEGACY_EXECUTION_SCHEMA_VERSION",
    "MAX_ARCHIVE_PATH_BYTES",
    "MAX_BACKGROUND_EXECUTIONS",
    "MAX_ERROR_BYTES",
    "MAX_EXECUTION_ID_BYTES",
    "MAX_EXECUTION_LIST_LIMIT",
    "MAX_EXECUTION_OUTPUT_CHUNK_BYTES",
    "MAX_EXECUTION_PHASES",
    "MAX_EXECUTION_RECORD_PREVIEW_BYTES",
    "MAX_EXECUTION_RECORDS",
    "MAX_EXECUTION_RETIRE_BATCH",
    "MAX_PHASE_ATTEMPTS",
    "MAX_PHASE_NAME_BYTES",
    "MAX_PROCESS_ID",
    "MAX_STRUCTURED_METRICS_BYTES",
    "PHASE_STATUSES",
    "RESUME_POLICIES",
    "WORKER_OWNER_PATTERN",
    "CommandRunner",
    "ExecutionBusyError",
    "ExecutionDiskSpaceError",
    "ExecutionListDiagnostic",
    "ExecutionPhaseNotFoundError",
    "ExecutionQuotaError",
    "ExecutionRecordError",
    "_bounded_error",
    "_BackgroundCancellation",
    "OutputHandler",
    "ProcessCleanup",
    "ExecutionStore",
    "PhaseExecutionManager",
]
