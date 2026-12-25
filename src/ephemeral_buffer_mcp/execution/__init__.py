"""Durable, phase-level command execution with explicit resume boundaries.

Execution records are deliberately separate from the in-memory capture ring.
The ring is optimized for search during one server session; this package keeps
the bounded output and phase metadata needed to recover a long-running task
after a process restart.
"""

from __future__ import annotations

try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None
import errno
import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import process_control
from ..capture_utils import run_command_bounded
from ..config import (
    DEFAULT_MAX_OUTPUT_BYTES,
    MAX_EXECUTION_STATE_BYTES,
    execution_checkpoint_reserve_bytes,
    execution_state_quota_bytes,
    resolve_execution_state_directory,
)
from .manager import PhaseExecutionManager
from .records import (
    ARCHIVE_DIGEST_PATTERN,
    BLOCKED_REASON_REMEDIES,
    DEFAULT_EXECUTION_LIST_LIMIT,
    EXECUTION_METADATA_RESERVE_BYTES,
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
from .records import _bounded_error as _bounded_error
from .scheduling import _BackgroundCancellation as _BackgroundCancellation
from .storage import ExecutionStore

__all__ = [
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
    "MAX_EXECUTION_RECORD_PREVIEW_BYTES",
    "MAX_EXECUTION_RECORDS",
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
]
