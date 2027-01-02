"""Execution record schema migration, validation, and bounded codecs."""

from __future__ import annotations

import errno
import hashlib
import json
import re
import time
import uuid
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

from ..config import (
    MAX_EXECUTION_STATE_BYTES,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None


EXECUTION_SCHEMA_VERSION = 4
LEGACY_EXECUTION_SCHEMA_VERSION = 1
PHASE_STATUSES = (
    "pending",
    "started",
    "completed",
    "failed",
    "interrupted",
    "timed_out",
)
RESUME_POLICIES = ("safe", "allow-unsafe")
MAX_EXECUTION_ID_BYTES = 256
MAX_PHASE_NAME_BYTES = 256
MAX_ERROR_BYTES = 4096
MAX_BACKGROUND_ERROR_CODE_BYTES = 64
MAX_STRUCTURED_METRICS_BYTES = 16 * 1024
MAX_EXECUTION_PHASES = 64
MAX_PHASE_ATTEMPTS = 32
# Durable execution recovery is supported on Linux, where pid_t is signed 32-bit.
MAX_PROCESS_ID = (1 << 31) - 1
EXECUTION_METADATA_RESERVE_BYTES = 4 * 1024 * 1024
MAX_EXECUTION_RECORDS = 1000
MAX_BACKGROUND_EXECUTIONS = 8
DEFAULT_EXECUTION_LIST_LIMIT = 20
MAX_EXECUTION_LIST_LIMIT = 100
MAX_EXECUTION_OUTPUT_CHUNK_BYTES = 8 * 1024
MAX_EXECUTION_RECORD_PREVIEW_BYTES = 8 * 1024
MAX_EXECUTION_RETIRE_BATCH = 20
MAX_ARCHIVE_PATH_BYTES = 4096
ARCHIVE_DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
JSON_OUTPUT_EXPANSION_BOUND = 6
WORKER_OWNER_PATTERN = re.compile(r"^[0-9a-f]{32}$")
OUTPUT_EPOCH_PATTERN = re.compile(r"^[0-9a-f]{32}$")
CREATION_ID_PATTERN = re.compile(r"^[0-9a-f]{32}$")
OUTPUT_GENERATION_PATTERN = re.compile(r"^[0-9a-f]{32}:[0-9a-f]{32}:(?:0|[1-9][0-9]*)$")
MAX_OUTPUT_GENERATION_BYTES = 96
CommandRunner = Callable[
    [str, Optional[str], int, Optional[float]], Tuple[str, int, bool, int, bool]
]
ProcessCleanup = Callable[[], None]
OutputHandler = Callable[[Dict[str, Any], str, Dict[str, Any]], Optional[str]]


class BackgroundFailure(NamedTuple):
    message: str
    code: str
    owner_token: str
    output_epoch: Optional[str]
    worker_generation: str


class ExecutionBusyError(RuntimeError):
    """Raised when another process currently owns an execution lease."""


class ExecutionPhaseNotFoundError(KeyError):
    """Raised when an execution exists but does not contain the requested phase."""


class ExecutionQuotaError(ValueError):
    """Raised when durable execution state exceeds its configured quota."""


class ExecutionDiskSpaceError(ValueError):
    """Raised when there is not enough free disk space for a checkpoint."""


class ExecutionRecordError(ValueError):
    """A durable record cannot safely enter normal execution or recovery."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "MALFORMED_RECORD",
        schema_version: Any = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.schema_version = schema_version


class ExecutionOutputGenerationError(ValueError):
    """An output continuation token is invalid or no longer current."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "invalid_output_generation",
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.details = details or {}


def execution_error_code(exc: BaseException) -> str:
    """Return the stable public code for an execution exception."""
    if isinstance(exc, ExecutionBusyError):
        return "execution_busy"
    if isinstance(exc, ExecutionRecordError):
        if exc.reason_code == "UNSUPPORTED_SCHEMA_VERSION":
            return "unsupported_schema_version"
        return "malformed_record"
    if isinstance(exc, ExecutionQuotaError):
        return "quota_exceeded"
    if isinstance(exc, ExecutionDiskSpaceError):
        return "disk_full"
    if isinstance(exc, ExecutionPhaseNotFoundError):
        return "phase_not_found"
    if isinstance(exc, ExecutionOutputGenerationError):
        return exc.code
    if isinstance(exc, KeyError):
        return "execution_not_found"
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return "disk_full"
    if isinstance(exc, OSError):
        return "execution_storage_error"
    return "execution_failed"


def background_execution_error_code(exc: BaseException) -> str:
    """Classify failures after a background worker has verified its execution."""
    code = execution_error_code(exc)
    if code == "execution_not_found":
        return "execution_failed"
    return code


def _background_failure_worker_generation(record: Dict[str, Any]) -> str:
    """Return a deterministic worker identity that survives phase recovery."""
    projection = {
        "execution_id": record.get("execution_id"),
        "creation_id": record.get("creation_id"),
        "created_at": record.get("created_at"),
        "output_epoch": record.get("output_epoch"),
        "worker_owner": record.get("worker_owner"),
        "worker_scheduled": record.get("worker_scheduled"),
        "background_error": record.get("background_error"),
        "background_error_code": record.get("background_error_code"),
        "background_error_code_binding": record.get("background_error_code_binding"),
        "phases": [
            {
                "name": phase.get("name"),
                "attempts": phase.get("attempts"),
                "output_generation": phase.get("output_generation"),
            }
            for phase in record.get("phases", [])
        ],
    }
    canonical = json.dumps(
        projection,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _background_error_code_binding(message: str, code: str) -> str:
    """Bind a stable background failure code to its originating message."""
    payload = (
        b"ephemeral-buffer-background-error\0"
        + code.encode("utf-8")
        + b"\0"
        + message.encode("utf-8")
    )
    return hashlib.sha256(payload).hexdigest()


class ExecutionListDiagnostic(dict):
    """A diagnostic mapping that remains compatible with dict consumers."""

    def __init__(self, response: Dict[str, Any]) -> None:
        super().__init__(response)

    @property
    def response(self) -> Dict[str, Any]:
        """Return this diagnostic mapping as a plain dictionary response."""
        return self


BLOCKED_REASON_REMEDIES = {
    "PROCESS_IDENTITY_INCOMPLETE": (
        "Inspect the saved process identity and host state; keep the execution fenced "
        "until the process group is proven stopped."
    ),
    "PROCESS_STATE_UNVERIFIABLE": (
        "Restore process visibility or inspect the host process state, then request "
        "recovery again."
    ),
    "PROCESS_NOT_CONFIRMED_GONE": (
        "Confirm that no process from this execution remains, then request recovery "
        "again."
    ),
    "PROCESS_CLEANUP_UNCONFIRMED": (
        "Check process recovery permissions and the execution process group before "
        "requesting recovery again."
    ),
    "CLEANUP_HOOK_UNAVAILABLE": (
        "Configure the runner cleanup hook and confirm that it stops all child "
        "processes before resuming."
    ),
    "CLEANUP_HOOK_FAILED": (
        "Repair the runner cleanup hook and confirm that it stops all child processes "
        "before resuming."
    ),
}


def _blocked_reason(code: Optional[str]) -> Optional[Dict[str, str]]:
    if code is None:
        return None
    return {
        "code": code,
        "remedy": BLOCKED_REASON_REMEDIES.get(
            code,
            "Inspect the execution record and host process state before requesting recovery again.",
        ),
    }


def _record_error(
    execution_id: str,
    detail: str,
    *,
    reason_code: str = "MALFORMED_RECORD",
    schema_version: Any = None,
) -> ExecutionRecordError:
    return ExecutionRecordError(
        f"Execution '{execution_id}' has invalid state: {detail}",
        reason_code=reason_code,
        schema_version=schema_version,
    )


def _max_phase_output_bytes(phase_count: int) -> int:
    state_output_budget = max(
        512,
        (MAX_EXECUTION_STATE_BYTES - EXECUTION_METADATA_RESERVE_BYTES)
        // JSON_OUTPUT_EXPANSION_BOUND,
    )
    return state_output_budget // phase_count


def _normalize_output_generation_fields(record: Dict[str, Any]) -> None:
    """Mark legacy records as lacking durable output continuity metadata."""
    record.setdefault("output_epoch", None)
    phases = record.get("phases")
    if not isinstance(phases, list):
        return
    for phase in phases:
        if isinstance(phase, dict):
            phase.setdefault("output_generation", None)


def _normalize_v1_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize the known v1 layout into the current in-memory shape."""
    normalized = dict(record)
    phases = normalized.get("phases")
    if isinstance(phases, list):
        normalized_phases = []
        for phase in phases:
            if not isinstance(phase, dict):
                normalized_phases.append(phase)
                continue
            item = dict(phase)
            unsafe_side_effects = item.get("unsafe_side_effects", False)
            item.setdefault(
                "side_effects",
                "unsafe" if unsafe_side_effects is True else "none",
            )
            item.setdefault(
                "unsafe_side_effects",
                item.get("side_effects") == "unsafe",
            )
            item.setdefault("timeout_seconds", None)
            for key in (
                "structured_metrics",
                "events",
                "attempt_results",
                "output",
                "result",
                "error",
                "process_id",
                "process_group_id",
                "process_start_time",
                "process_boot_id",
                "process_launch_token",
                "process_containment",
            ):
                default = (
                    {}
                    if key == "structured_metrics"
                    else []
                    if key in {"events", "attempt_results"}
                    else ""
                    if key == "output"
                    else None
                )
                item.setdefault(key, default)
            item.setdefault(
                "process_fence_pending",
                item.get("status") == "started",
            )
            item.setdefault("blocked_reason_code", None)
            normalized_phases.append(item)
        normalized["phases"] = normalized_phases
    _normalize_output_generation_fields(normalized)
    normalized["schema_version"] = EXECUTION_SCHEMA_VERSION
    return normalized


def _normalize_v2_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a v2 record while preserving its recoverable legacy states."""
    normalized = dict(record)
    phases = normalized.get("phases")
    if (
        normalized.get("background_error") is None
        and normalized.get("execution_status") == "partial"
        and normalized.get("partial") is True
        and isinstance(phases, list)
        and phases
        and all(
            isinstance(phase, dict) and phase.get("status") in PHASE_STATUSES
            for phase in phases
        )
    ):
        phase_status = _execution_status_from_phases(phases)
        if phase_status in {"pending", "running"}:
            normalized["execution_status"] = phase_status
    _normalize_output_generation_fields(normalized)
    normalized["schema_version"] = EXECUTION_SCHEMA_VERSION
    return normalized


def _normalize_v3_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize a v3 record while deferring continuity metadata backfill."""
    normalized = dict(record)
    _normalize_output_generation_fields(normalized)
    normalized["schema_version"] = EXECUTION_SCHEMA_VERSION
    return normalized


def _execution_status_from_phases(phases: List[Dict[str, Any]]) -> str:
    """Return the execution status implied by the phase statuses."""
    statuses = [phase["status"] for phase in phases]
    if statuses and all(status == "completed" for status in statuses):
        return "completed"
    if any(status == "started" for status in statuses):
        return "running"
    if any(status == "interrupted" for status in statuses):
        return "interrupted"
    if any(status in {"failed", "timed_out"} for status in statuses):
        return "partial"
    return "pending"


def _validate_execution_record(
    record: Any,
    execution_id: str,
) -> Dict[str, Any]:
    """Validate and normalize a record before public interpretation or recovery."""
    if not isinstance(record, dict):
        raise _record_error(execution_id, "record must be an object")
    version = record.get("schema_version")
    if type(version) is not int:
        raise _record_error(
            execution_id,
            "schema_version must be an integer",
            schema_version=version,
        )
    if version == LEGACY_EXECUTION_SCHEMA_VERSION:
        record = _normalize_v1_record(record)
    elif version == 2:
        record = _normalize_v2_record(record)
    elif version == 3:
        record = _normalize_v3_record(record)
    elif version != EXECUTION_SCHEMA_VERSION:
        raise _record_error(
            execution_id,
            f"unsupported schema version {version}",
            reason_code="UNSUPPORTED_SCHEMA_VERSION",
            schema_version=version,
        )

    def require_text(value: Any, field: str, max_bytes: int) -> None:
        if not isinstance(value, str) or not value:
            raise _record_error(
                execution_id, f"{field} must be a bounded non-empty string"
            )
        try:
            too_long = len(value.encode("utf-8")) > max_bytes
        except UnicodeEncodeError:
            too_long = True
        if too_long:
            raise _record_error(
                execution_id, f"{field} must be a bounded non-empty string"
            )

    if record.get("execution_id") != execution_id:
        raise _record_error(execution_id, "execution_id does not match its record path")
    require_text(record.get("execution_id"), "execution_id", MAX_EXECUTION_ID_BYTES)
    if record.get("background_error") is None:
        record.pop("background_error_code", None)
        record.pop("background_error_code_binding", None)
    else:
        require_text(record["background_error"], "background_error", MAX_ERROR_BYTES)
        if record.get("background_error_code") is None:
            record.pop("background_error_code_binding", None)
        else:
            require_text(
                record["background_error_code"],
                "background_error_code",
                MAX_BACKGROUND_ERROR_CODE_BYTES,
            )
            expected_binding = _background_error_code_binding(
                record["background_error"], record["background_error_code"]
            )
            if record.get("background_error_code_binding") != expected_binding:
                record.pop("background_error_code", None)
                record.pop("background_error_code_binding", None)
    require_text(record.get("label"), "label", 1024)
    require_text(record.get("created_at"), "created_at", 64)
    require_text(record.get("updated_at"), "updated_at", 64)
    if record.get("execution_status") not in (
        "pending",
        "running",
        "completed",
        "partial",
        "interrupted",
    ):
        raise _record_error(execution_id, "execution_status is invalid")
    if not isinstance(record.get("partial"), bool):
        raise _record_error(execution_id, "partial must be a boolean")
    if "worker_scheduled" in record and not isinstance(
        record["worker_scheduled"], bool
    ):
        raise _record_error(execution_id, "worker_scheduled must be a boolean")
    if record.get("worker_scheduled") is True or "worker_owner" in record:
        worker_owner = record.get("worker_owner")
        if (
            not isinstance(worker_owner, str)
            or WORKER_OWNER_PATTERN.fullmatch(worker_owner) is None
        ):
            raise _record_error(
                execution_id,
                "worker_owner must be a 32-character lowercase hexadecimal token",
            )
    if "output_epoch" not in record:
        raise _record_error(execution_id, "output_epoch is missing")
    output_epoch = record.get("output_epoch")
    if output_epoch is not None and (
        not isinstance(output_epoch, str)
        or OUTPUT_EPOCH_PATTERN.fullmatch(output_epoch) is None
    ):
        raise _record_error(
            execution_id,
            "output_epoch must be null or a 32-character hexadecimal token",
        )
    creation_id = record.get("creation_id")
    if creation_id is not None and (
        not isinstance(creation_id, str)
        or CREATION_ID_PATTERN.fullmatch(creation_id) is None
    ):
        raise _record_error(
            execution_id,
            "creation_id must be null or a 32-character lowercase hexadecimal token",
        )
    if record.get("resume_policy") not in RESUME_POLICIES:
        raise _record_error(execution_id, "resume_policy is invalid")
    phases = record.get("phases")
    if not isinstance(phases, list) or not phases or len(phases) > MAX_EXECUTION_PHASES:
        raise _record_error(execution_id, "phases must be a non-empty bounded list")
    max_phase_output_bytes = _max_phase_output_bytes(len(phases))

    phase_names = set()
    for index, phase in enumerate(phases):
        prefix = f"phases[{index}]"
        if not isinstance(phase, dict):
            raise _record_error(execution_id, f"{prefix} must be an object")
        require_text(phase.get("name"), f"{prefix}.name", MAX_PHASE_NAME_BYTES)
        require_text(phase.get("command"), f"{prefix}.command", 16 * 1024)
        require_text(phase.get("cwd"), f"{prefix}.cwd", 4096)
        if phase["name"] in phase_names:
            raise _record_error(execution_id, "phase names must be unique")
        phase_names.add(phase["name"])
        if phase.get("status") not in PHASE_STATUSES:
            raise _record_error(execution_id, f"{prefix}.status is invalid")
        attempts = phase.get("attempts")
        if (
            isinstance(attempts, bool)
            or not isinstance(attempts, int)
            or attempts < 0
            or attempts > MAX_PHASE_ATTEMPTS
        ):
            raise _record_error(execution_id, f"{prefix}.attempts is invalid")
        if "output_generation" not in phase:
            raise _record_error(execution_id, f"{prefix}.output_generation is missing")
        output_generation = phase.get("output_generation")
        if output_generation is not None and (
            isinstance(output_generation, bool)
            or not isinstance(output_generation, int)
            or output_generation < 0
            or output_generation > MAX_PHASE_ATTEMPTS
        ):
            raise _record_error(
                execution_id,
                f"{prefix}.output_generation is invalid",
            )
        if (output_epoch is None) != (output_generation is None):
            raise _record_error(
                execution_id,
                f"{prefix}.output_generation disagrees with output_epoch",
            )
        if output_generation is not None and output_generation != attempts:
            raise _record_error(
                execution_id,
                f"{prefix}.output_generation disagrees with attempts",
            )
        if not isinstance(phase.get("process_fence_pending"), bool):
            raise _record_error(
                execution_id, f"{prefix}.process_fence_pending must be a boolean"
            )
        if phase.get("side_effects") not in ("none", "unsafe"):
            raise _record_error(execution_id, f"{prefix}.side_effects is invalid")
        if not isinstance(phase.get("unsafe_side_effects"), bool):
            raise _record_error(
                execution_id, f"{prefix}.unsafe_side_effects must be a boolean"
            )
        if phase["unsafe_side_effects"] != (phase["side_effects"] == "unsafe"):
            raise _record_error(execution_id, f"{prefix} side-effect fields disagree")
        if not isinstance(phase.get("events"), list) or not all(
            isinstance(event, dict) for event in phase["events"]
        ):
            raise _record_error(
                execution_id, f"{prefix}.events must be a list of objects"
            )
        if not isinstance(phase.get("attempt_results"), list) or not all(
            isinstance(result, dict) for result in phase["attempt_results"]
        ):
            raise _record_error(
                execution_id,
                f"{prefix}.attempt_results must be a list of objects",
            )
        if phase.get("result") is not None and not isinstance(
            phase.get("result"), dict
        ):
            raise _record_error(
                execution_id, f"{prefix}.result must be an object or null"
            )
        if phase.get("output") is not None and not isinstance(phase.get("output"), str):
            raise _record_error(
                execution_id, f"{prefix}.output must be a string or null"
            )
        if phase.get("error") is not None and not isinstance(phase.get("error"), str):
            raise _record_error(
                execution_id, f"{prefix}.error must be a string or null"
            )
        if not isinstance(phase.get("structured_metrics"), dict):
            raise _record_error(
                execution_id, f"{prefix}.structured_metrics must be an object"
            )
        try:
            _json_copy(phase["structured_metrics"], f"{prefix}.structured_metrics")
        except ValueError as exc:
            raise _record_error(
                execution_id,
                f"{prefix}.structured_metrics is invalid",
            ) from exc
        try:
            if "timeout_seconds" not in phase:
                raise ValueError("timeout_seconds is missing")
            _validate_positive_number(
                phase["timeout_seconds"], f"{prefix}.timeout_seconds"
            )
        except ValueError as exc:
            raise _record_error(
                execution_id, f"{prefix}.timeout_seconds is invalid"
            ) from exc
        max_output_bytes = phase.get("max_output_bytes")
        if (
            isinstance(max_output_bytes, bool)
            or not isinstance(max_output_bytes, int)
            or max_output_bytes < 512
            or max_output_bytes > max_phase_output_bytes
        ):
            raise _record_error(execution_id, f"{prefix}.max_output_bytes is invalid")
        idempotency_key = phase.get("idempotency_key")
        if idempotency_key is not None:
            require_text(
                idempotency_key, f"{prefix}.idempotency_key", MAX_PHASE_NAME_BYTES
            )
        for key in ("process_id", "process_group_id"):
            value = phase.get(key)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
                or value > MAX_PROCESS_ID
            ):
                raise _record_error(execution_id, f"{prefix}.{key} is invalid")
        for key in ("process_start_time", "process_boot_id", "process_launch_token"):
            value = phase.get(key)
            if value is not None:
                require_text(value, f"{prefix}.{key}", 256)
                if key == "process_launch_token":
                    try:
                        value.encode("ascii")
                    except UnicodeEncodeError as exc:
                        raise _record_error(
                            execution_id,
                            f"{prefix}.process_launch_token must contain only ASCII characters",
                        ) from exc
        containment = phase.get("process_containment")
        if containment is not None:
            require_text(containment, f"{prefix}.process_containment", 128)
        blocked_code = phase.get("blocked_reason_code")
        if blocked_code is not None:
            require_text(blocked_code, f"{prefix}.blocked_reason_code", 64)

    expected_status = _execution_status_from_phases(record["phases"])
    if record.get("background_error") is not None and expected_status in {
        "pending",
        "running",
    }:
        expected_status = "partial"
    expected_partial = expected_status != "completed"
    if record["execution_status"] != expected_status:
        raise _record_error(
            execution_id,
            "execution_status disagrees with the phase statuses",
        )
    if record["partial"] != expected_partial:
        raise _record_error(execution_id, "partial disagrees with the phase statuses")

    try:
        encoded = json.dumps(
            record,
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeError) as exc:
        raise _record_error(
            execution_id, "record contains invalid JSON values"
        ) from exc
    if len(encoded) > MAX_EXECUTION_STATE_BYTES:
        raise _record_error(execution_id, "record exceeds the size limit")
    return record


def _phase_output_generation(
    record: Dict[str, Any],
    phase: Dict[str, Any],
) -> Optional[str]:
    """Return a phase continuation token, or null for legacy records."""
    output_epoch = record.get("output_epoch")
    output_generation = phase.get("output_generation")
    phase_name = phase.get("name")
    if output_epoch is None or output_generation is None:
        return None
    phase_identity = _phase_output_identity(output_epoch, phase_name)
    return f"{output_epoch}:{phase_identity}:{output_generation}"


def _phase_output_identity(output_epoch: str, phase_name: str) -> str:
    """Derive a bounded, opaque identity for one phase within an epoch."""
    identity_source = json.dumps(
        [output_epoch, phase_name],
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(identity_source).hexdigest()[:32]


def _ensure_output_generation_metadata(record: Dict[str, Any]) -> None:
    """Backfill continuity metadata before a legacy record is persisted."""
    if record.get("output_epoch") is None:
        record["output_epoch"] = uuid.uuid4().hex
    phases = record.get("phases")
    if not isinstance(phases, list):
        return
    for phase in phases:
        if not isinstance(phase, dict) or phase.get("output_generation") is not None:
            continue
        attempts = phase.get("attempts", 0)
        phase["output_generation"] = (
            attempts
            if isinstance(attempts, int) and not isinstance(attempts, bool)
            else 0
        )


def _prepare_execution_record_for_save(record: Dict[str, Any]) -> Dict[str, Any]:
    """Backfill continuity metadata and return a detached persistence copy."""
    _ensure_output_generation_metadata(record)
    prepared = dict(record)
    phases = prepared.get("phases")
    if isinstance(phases, list):
        prepared["phases"] = [dict(phase) for phase in phases]
    return prepared


def _now() -> str:
    """Return a stable UTC timestamp for persisted metadata."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _bounded_error(value: Any) -> str:
    """Keep persisted exception text useful without allowing unbounded state."""
    text = str(value)
    encoded = text.encode("utf-8", errors="backslashreplace")
    if len(encoded) <= MAX_ERROR_BYTES:
        return encoded.decode("utf-8")
    return encoded[:MAX_ERROR_BYTES].decode("utf-8", errors="ignore")


def _json_copy(value: Any, field_name: str) -> Any:
    """Validate and detach JSON-compatible caller metadata."""
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain JSON-compatible values") from exc
    if len(encoded) > MAX_STRUCTURED_METRICS_BYTES:
        raise ValueError(
            f"{field_name} exceeds the {MAX_STRUCTURED_METRICS_BYTES:,}-byte limit"
        )
    return json.loads(encoded.decode("utf-8"))


def _validate_positive_number(value: Any, field_name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a positive number or null")
    try:
        parsed = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a positive number or null") from exc
    if parsed <= 0 or parsed != parsed or parsed in {float("inf"), float("-inf")}:
        raise ValueError(f"{field_name} must be a positive number or null")
    return parsed


def _validate_max_output(value: Any, field_name: str, limit: int) -> int:
    if value is None:
        return limit
    if isinstance(value, bool) or not isinstance(value, int) or value < 512:
        raise ValueError(f"{field_name} must be an integer of at least 512 bytes")
    if value > limit:
        raise ValueError(
            f"{field_name} cannot exceed the configured {limit:,}-byte limit"
        )
    return value


def _validate_archive_path_text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("archive_path must be a non-empty path")
    try:
        encoded = value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("archive_path must be valid UTF-8") from exc
    if len(encoded) > MAX_ARCHIVE_PATH_BYTES:
        raise ValueError("archive_path is too long")
    return value


def _validate_text(
    value: Any, field_name: str, max_bytes: int, allow_empty: bool = False
) -> str:
    if not isinstance(value, str) or (not allow_empty and not value):
        expected = "a non-empty string" if not allow_empty else "a string"
        raise ValueError(f"{field_name} must be {expected}")
    if len(value.encode("utf-8")) > max_bytes:
        raise ValueError(f"{field_name} exceeds the {max_bytes:,}-byte limit")
    return value


def _phase_event(phase: Dict[str, Any], status: str, **details: Any) -> None:
    event = {"status": status, "timestamp": _now(), "attempt": phase["attempts"]}
    event.update(details)
    phase["events"].append(event)


def refresh_overall_status(record: Dict[str, Any]) -> None:
    status = _execution_status_from_phases(record["phases"])
    record["execution_status"] = status
    record["partial"] = status != "completed"
