"""Compose the execution seams behind ``PhaseExecutionManager``."""

from __future__ import annotations

import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .. import process_control
from ..capture_utils import run_command_bounded
from ..config import (
    DEFAULT_MAX_OUTPUT_BYTES,
    MAX_EXECUTION_STATE_BYTES,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None

from .recovery import ExecutionRecoveryMixin
from .scheduling import ExecutionSchedulingMixin
from .storage import ExecutionStore
from .records import (
    BackgroundFailure,
    CommandRunner,
    DEFAULT_EXECUTION_LIST_LIMIT,
    EXECUTION_METADATA_RESERVE_BYTES,
    EXECUTION_SCHEMA_VERSION,
    MAX_OUTPUT_GENERATION_BYTES,
    OUTPUT_GENERATION_PATTERN,
    ExecutionBusyError,
    ExecutionListDiagnostic,
    ExecutionOutputGenerationError,
    ExecutionPhaseNotFoundError,
    ExecutionRecordError,
    JSON_OUTPUT_EXPANSION_BOUND,
    MAX_BACKGROUND_EXECUTIONS,
    MAX_EXECUTION_ID_BYTES,
    MAX_EXECUTION_LIST_LIMIT,
    MAX_EXECUTION_OUTPUT_CHUNK_BYTES,
    MAX_EXECUTION_PHASES,
    MAX_PHASE_ATTEMPTS,
    MAX_PHASE_NAME_BYTES,
    OutputHandler,
    ProcessCleanup,
    RESUME_POLICIES,
    _background_failure_worker_generation,
    _blocked_reason,
    _json_copy,
    _max_phase_output_bytes,
    _now,
    _phase_output_generation,
    _validate_max_output,
    _validate_positive_number,
    _validate_text,
    refresh_overall_status,
)


class PhaseExecutionManager(ExecutionRecoveryMixin, ExecutionSchedulingMixin):
    def __init__(
        self,
        state_dir: str | os.PathLike[str],
        *,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        quota_bytes: Optional[int] = None,
        checkpoint_reserve_bytes: Optional[int] = None,
        command_runner: Optional[CommandRunner] = None,
        process_cleanup: Optional[ProcessCleanup] = None,
    ):
        if max_output_bytes < 512:
            raise ValueError("max_output_bytes must be at least 512")
        self.store = ExecutionStore(
            state_dir,
            quota_bytes=quota_bytes,
            checkpoint_reserve_bytes=checkpoint_reserve_bytes,
        )
        self.max_output_bytes = max_output_bytes
        self.command_runner = command_runner or run_command_bounded
        self.process_cleanup = process_cleanup
        self._lock = threading.RLock()
        self._active_lock = threading.RLock()
        self._retirement_lock = threading.RLock()
        self._active_cancellations: Dict[str, threading.Event] = {}
        self._background_futures = {}
        self._background_failures: Dict[str, BackgroundFailure] = {}
        self._background_executor = ThreadPoolExecutor(
            max_workers=4,
            thread_name_prefix="durable-execution",
        )
        self._closing = False

    @staticmethod
    def _refresh_overall_status(record: Dict[str, Any]) -> None:
        refresh_overall_status(record)

    def _clear_background_error(self, record: Dict[str, Any]) -> None:
        with self._active_lock:
            self._background_failures.pop(record["execution_id"], None)
        background_error = record.pop("background_error", None)
        background_error_code = record.pop("background_error_code", None)
        background_error_code_binding = record.pop(
            "background_error_code_binding", None
        )
        if (
            background_error is None
            and background_error_code is None
            and background_error_code_binding is None
        ):
            return
        self._refresh_overall_status(record)
        record["updated_at"] = _now()
        self.store.save(record)

    def _background_failure_for_record(
        self, record: Dict[str, Any]
    ) -> Optional[BackgroundFailure]:
        execution_id = record["execution_id"]
        with self._active_lock:
            failure = self._background_failures.get(execution_id)
            if failure is None:
                return None
            if (
                not self._worker_owner_matches(record, failure.owner_token)
                or failure.output_epoch != record.get("output_epoch")
                or failure.worker_generation
                != _background_failure_worker_generation(record)
            ):
                self._background_failures.pop(execution_id, None)
                return None
            return failure

    @staticmethod
    def _record_needs_recovery(record: Dict[str, Any]) -> bool:
        return any(
            phase.get("status") == "started"
            or phase.get("process_fence_pending") is True
            for phase in record.get("phases", [])
        )

    @staticmethod
    def _background_failure_recovery_rebind_allowed(
        before_record: Dict[str, Any], after_record: Dict[str, Any]
    ) -> bool:
        if before_record.get("execution_id") != after_record.get("execution_id"):
            return False
        before_epoch = before_record.get("output_epoch")
        after_epoch = after_record.get("output_epoch")
        if before_epoch != after_epoch and (
            before_epoch is not None or after_epoch is None
        ):
            return False
        before_phases = before_record.get("phases")
        after_phases = after_record.get("phases")
        if (
            not isinstance(before_phases, list)
            or not isinstance(after_phases, list)
            or len(before_phases) != len(after_phases)
        ):
            return False
        normalized_phases = []
        for before_phase, after_phase in zip(before_phases, after_phases):
            if not isinstance(before_phase, dict) or not isinstance(after_phase, dict):
                return False
            if before_phase.get("name") != after_phase.get("name") or before_phase.get(
                "attempts"
            ) != after_phase.get("attempts"):
                return False
            before_generation = before_phase.get("output_generation")
            after_generation = after_phase.get("output_generation")
            attempts = before_phase.get("attempts")
            expected_generation = (
                attempts
                if isinstance(attempts, int) and not isinstance(attempts, bool)
                else 0
            )
            if before_generation != after_generation and (
                before_generation is not None or after_generation != expected_generation
            ):
                return False
            normalized_phase = dict(before_phase)
            normalized_phase["output_generation"] = after_generation
            normalized_phases.append(normalized_phase)
        normalized_record = dict(before_record)
        normalized_record["output_epoch"] = after_epoch
        normalized_record["phases"] = normalized_phases
        return _background_failure_worker_generation(
            normalized_record
        ) == _background_failure_worker_generation(after_record)

    def _rebind_background_failure_after_recovery(
        self,
        execution_id: str,
        failure: BackgroundFailure,
        before_record: Dict[str, Any],
        after_record: Dict[str, Any],
    ) -> None:
        with self._active_lock:
            if self._background_failures.get(execution_id) != failure:
                return
            if not self._worker_owner_matches(
                after_record, failure.owner_token
            ) or not self._background_failure_recovery_rebind_allowed(
                before_record, after_record
            ):
                self._background_failures.pop(execution_id, None)
                return
            self._background_failures[execution_id] = BackgroundFailure(
                failure.message,
                failure.code,
                failure.owner_token,
                after_record.get("output_epoch"),
                _background_failure_worker_generation(after_record),
            )

    @staticmethod
    def _legacy_pre_backfill_record_view(record: Dict[str, Any]) -> Dict[str, Any]:
        """Project a backfilled record back onto its legacy pre-backfill shape."""
        projected = dict(record)
        projected["output_epoch"] = None
        projected["phases"] = [
            {**phase, "output_generation": None} for phase in record["phases"]
        ]
        return projected

    def _rebind_legacy_background_failure_after_backfill(
        self, record: Dict[str, Any]
    ) -> None:
        """Rebind a legacy fallback to identity backfilled by another manager."""
        execution_id = record["execution_id"]
        with self._active_lock:
            failure = self._background_failures.get(execution_id)
            if failure is None:
                return
            if not failure.owner_token and record.get("creation_id") is None:
                self._background_failures.pop(execution_id, None)
                return
            if failure.output_epoch is not None or record.get("output_epoch") is None:
                return
            pre_backfill_record = self._legacy_pre_backfill_record_view(record)
            rebind_allowed = (
                self._worker_owner_matches(record, failure.owner_token)
                and failure.worker_generation
                == _background_failure_worker_generation(pre_backfill_record)
                and self._background_failure_recovery_rebind_allowed(
                    pre_backfill_record, record
                )
            )
            if not rebind_allowed:
                self._background_failures.pop(execution_id, None)
                return
            self._background_failures[execution_id] = BackgroundFailure(
                failure.message,
                failure.code,
                failure.owner_token,
                record.get("output_epoch"),
                _background_failure_worker_generation(record),
            )

    def _recover_record_with_background_failure(
        self, record: Dict[str, Any]
    ) -> Dict[str, Any]:
        self._rebind_legacy_background_failure_after_backfill(record)
        matched_failure = self._background_failure_for_record(record)
        if not self._record_needs_recovery(record):
            return record
        recovered_record = record
        if self.store._recover_started(recovered_record):
            recovered_record["updated_at"] = _now()
            self.store.save(recovered_record)
        if matched_failure is not None:
            self._rebind_background_failure_after_recovery(
                record["execution_id"],
                matched_failure,
                record,
                recovered_record,
            )
        return recovered_record

    def _validate_phase(
        self,
        raw_phase: Any,
        index: int,
        default_cwd: str,
        default_timeout: Optional[float],
        phase_output_limit: int,
    ) -> Dict[str, Any]:
        if not isinstance(raw_phase, dict):
            raise ValueError(f"phases[{index}] must be an object")
        name = _validate_text(
            raw_phase.get("name"), f"phases[{index}].name", MAX_PHASE_NAME_BYTES
        )
        command = _validate_text(
            raw_phase.get("command"), f"phases[{index}].command", 16 * 1024
        )
        cwd = raw_phase.get("cwd") or default_cwd
        cwd = _validate_text(cwd, f"phases[{index}].cwd", 4096)
        cwd = str(Path(cwd).expanduser().resolve(strict=False))
        cwd = _validate_text(cwd, f"phases[{index}].cwd", 4096)
        timeout = raw_phase.get("timeout_seconds", default_timeout)
        timeout = _validate_positive_number(timeout, f"phases[{index}].timeout_seconds")
        max_output = _validate_max_output(
            raw_phase.get("max_output_bytes", phase_output_limit),
            f"phases[{index}].max_output_bytes",
            phase_output_limit,
        )
        side_effects = raw_phase.get("side_effects", "none")
        if "unsafe_side_effects" in raw_phase:
            unsafe_side_effects = raw_phase["unsafe_side_effects"]
            if not isinstance(unsafe_side_effects, bool):
                raise ValueError(
                    f"phases[{index}].unsafe_side_effects must be a boolean"
                )
            alias_side_effects = "unsafe" if unsafe_side_effects else "none"
            if "side_effects" in raw_phase and side_effects != alias_side_effects:
                raise ValueError(
                    f"phases[{index}] has contradictory side_effects and unsafe_side_effects"
                )
            side_effects = alias_side_effects
        if side_effects not in {"none", "unsafe"}:
            raise ValueError(f"phases[{index}].side_effects must be 'none' or 'unsafe'")
        idempotency_key = raw_phase.get("idempotency_key")
        if idempotency_key is not None:
            idempotency_key = _validate_text(
                idempotency_key,
                f"phases[{index}].idempotency_key",
                MAX_PHASE_NAME_BYTES,
            )
        metrics = _json_copy(
            raw_phase.get("structured_metrics", {}),
            f"phases[{index}].structured_metrics",
        )
        if not isinstance(metrics, dict):
            raise ValueError(f"phases[{index}].structured_metrics must be an object")
        return {
            "name": name,
            "command": command,
            "cwd": cwd,
            "timeout_seconds": timeout,
            "max_output_bytes": max_output,
            "side_effects": side_effects,
            "unsafe_side_effects": side_effects == "unsafe",
            "idempotency_key": idempotency_key,
            "structured_metrics": metrics,
            "status": "pending",
            "attempts": 0,
            "output_generation": 0,
            "events": [],
            "attempt_results": [],
            "output": "",
            "result": None,
            "error": None,
            "process_id": None,
            "process_group_id": None,
            "process_start_time": None,
            "process_boot_id": None,
            "process_launch_token": None,
            "process_containment": None,
            "process_fence_pending": False,
            "blocked_reason_code": None,
        }

    def _new_record(
        self,
        phases: List[Dict[str, Any]],
        execution_id: Optional[str],
        label: str,
        resume_policy: str,
        cwd: Optional[str],
        timeout_seconds: Optional[float],
        max_output_bytes: Optional[int],
    ) -> Dict[str, Any]:
        if execution_id is None:
            execution_id = f"exec_{uuid.uuid4().hex}"
        execution_id = _validate_text(
            execution_id, "execution_id", MAX_EXECUTION_ID_BYTES
        )
        if resume_policy not in RESUME_POLICIES:
            raise ValueError("resume_policy must be 'safe' or 'allow-unsafe'")
        label = _validate_text(label or execution_id, "label", 1024)
        default_cwd = _validate_text(cwd or os.getcwd(), "cwd", 4096)
        default_timeout = _validate_positive_number(timeout_seconds, "timeout_seconds")
        default_output = _validate_max_output(
            max_output_bytes, "max_output_bytes", self.max_output_bytes
        )
        if not isinstance(phases, list) or not phases:
            raise ValueError("phases must be a non-empty list")
        if len(phases) > MAX_EXECUTION_PHASES:
            raise ValueError(
                f"phases must contain at most {MAX_EXECUTION_PHASES} items"
            )
        phase_output_limit = min(
            default_output,
            _max_phase_output_bytes(len(phases)),
        )
        normalized = [
            self._validate_phase(
                item, index, default_cwd, default_timeout, phase_output_limit
            )
            for index, item in enumerate(phases)
        ]
        names = [phase["name"] for phase in normalized]
        if len(names) != len(set(names)):
            raise ValueError("phase names must be unique within an execution")
        return {
            "schema_version": EXECUTION_SCHEMA_VERSION,
            "execution_id": execution_id,
            "creation_id": uuid.uuid4().hex,
            "output_epoch": uuid.uuid4().hex,
            "label": label,
            "created_at": _now(),
            "updated_at": _now(),
            "execution_status": "pending",
            "partial": True,
            "resume_policy": resume_policy,
            "phases": normalized,
        }

    def _load(self, execution_id: str) -> Dict[str, Any]:
        return self.store.load(
            _validate_text(execution_id, "execution_id", MAX_EXECUTION_ID_BYTES)
        )

    def _public(
        self,
        record: Dict[str, Any],
        include_output: bool = False,
        compact: bool = False,
        execution_in_progress: Optional[bool] = None,
    ) -> Dict[str, Any]:
        phases = []
        for phase in record["phases"]:
            keys = (
                (
                    "name",
                    "status",
                    "side_effects",
                    "unsafe_side_effects",
                    "attempts",
                    "error",
                    "blocked_reason_code",
                )
                if compact
                else (
                    "name",
                    "status",
                    "cwd",
                    "timeout_seconds",
                    "max_output_bytes",
                    "side_effects",
                    "unsafe_side_effects",
                    "idempotency_key",
                    "structured_metrics",
                    "attempts",
                    "events",
                    "attempt_results",
                    "result",
                    "error",
                    "blocked_reason_code",
                )
            )
            item = {key: phase.get(key) for key in keys}
            blocked_code = (
                phase.get("blocked_reason_code")
                if phase.get("process_fence_pending") is True
                else None
            )
            item["blocked_reason_code"] = blocked_code
            item["blocked_reason"] = _blocked_reason(blocked_code)
            if include_output and not compact:
                item["output"] = phase.get("output", "")
            elif not compact:
                output = phase.get("output")
                if output is not None:
                    item["output_bytes"] = len(output.encode("utf-8"))
                else:
                    item["output_bytes"] = (phase.get("result") or {}).get(
                        "output_byte_size", 0
                    )
            phases.append(item)
        completed = sum(phase["status"] == "completed" for phase in record["phases"])
        next_phase = next(
            (
                phase["name"]
                for phase in record["phases"]
                if phase["status"] != "completed"
            ),
            None,
        )
        next_record = next(
            (phase for phase in record["phases"] if phase["status"] != "completed"),
            None,
        )
        if execution_in_progress is None:
            execution_in_progress = any(
                phase["status"] == "started" for phase in record["phases"]
            )
        attempt_limit_reached = bool(
            next_record and next_record.get("attempts", 0) >= MAX_PHASE_ATTEMPTS
        )
        retry_required = bool(
            next_record
            and next_record["status"] in {"failed", "timed_out"}
            and not attempt_limit_reached
        )
        confirmation_required = bool(
            next_record
            and next_record["unsafe_side_effects"]
            and next_record["status"] in {"failed", "timed_out", "interrupted"}
            and not attempt_limit_reached
            and record["resume_policy"] != "allow-unsafe"
        )
        execution_status = record["execution_status"]
        summary = (
            f"Execution '{record['execution_id']}' is {execution_status}; "
            f"{completed}/{len(record['phases'])} phases completed"
        )
        if next_phase:
            summary += f"; next phase: {next_phase}"
        payload = {
            "status": "ok",
            "schema_version": record["schema_version"],
            "execution_id": record["execution_id"],
            "label": record["label"],
            "execution_status": execution_status,
            "execution_in_progress": execution_in_progress,
            "partial": record["partial"],
            "summary": summary,
            "created_at": record["created_at"],
            "updated_at": record["updated_at"],
            **(
                {"background_error": record["background_error"]}
                if record.get("background_error") is not None
                else {}
            ),
            "resume": {
                "available": (
                    next_phase is not None
                    and not attempt_limit_reached
                    and not execution_in_progress
                    and not bool(
                        next_record and next_record.get("process_fence_pending")
                    )
                ),
                "retry_required": retry_required,
                "unsafe_confirmation_required": confirmation_required,
                "attempt_limit_reached": attempt_limit_reached,
                "next_phase": next_phase,
                "policy": record["resume_policy"],
                "blocked_reason": (
                    _blocked_reason(next_record.get("blocked_reason_code"))
                    if next_record and next_record.get("process_fence_pending") is True
                    else None
                ),
            },
            "completed_phase_count": completed,
            "phase_count": len(record["phases"]),
            "phases": phases,
        }
        if record.get("background_error_code") is not None:
            payload["background_error_code"] = record["background_error_code"]
        return payload

    def create(
        self,
        phases: List[Dict[str, Any]],
        *,
        execution_id: Optional[str] = None,
        label: str = "",
        resume_policy: str = "safe",
        cwd: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_output_bytes: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Validate and persist a new execution without running its phases."""
        with self._lock:
            with self._create_and_lease(
                phases,
                execution_id,
                label,
                resume_policy,
                cwd,
                timeout_seconds,
                max_output_bytes,
            ) as record:
                return record

    @contextmanager
    def _create_and_lease(
        self,
        phases: List[Dict[str, Any]],
        execution_id: Optional[str],
        label: str,
        resume_policy: str,
        cwd: Optional[str],
        timeout_seconds: Optional[float],
        max_output_bytes: Optional[int],
        *,
        reserve_first_phase: bool = False,
        worker_scheduled: bool = False,
    ):
        """Create a record and retain its lease through the caller's work."""
        self._ensure_runner_capabilities()
        record = self._new_record(
            phases,
            execution_id,
            label,
            resume_policy,
            cwd,
            timeout_seconds,
            max_output_bytes,
        )
        if worker_scheduled:
            record["worker_scheduled"] = True
            record["worker_owner"] = uuid.uuid4().hex
        with ExitStack() as lease_stack:
            lease_stack.enter_context(self.store.lease(record["execution_id"]))
            if self.store._read_retirement_journal(record["execution_id"]) is not None:
                raise ValueError(
                    f"Execution '{record['execution_id']}' has a pending retirement "
                    "and cannot be recreated"
                )
            try:
                self.store.load(record["execution_id"], recover=False)
            except KeyError:
                with self._active_lock:
                    self._background_failures.pop(record["execution_id"], None)
                if reserve_first_phase:
                    self.store.reserve_checkpoint(
                        record["execution_id"],
                        self._checkpoint_reservation_size(record["phases"][0]),
                    )
                try:
                    self.store.save(record)
                except Exception:
                    if reserve_first_phase:
                        self.store.release_checkpoint(record["execution_id"])
                    raise
                if worker_scheduled:
                    lease_stack.close()
                try:
                    yield record
                except BaseException:
                    if reserve_first_phase:
                        with suppress(Exception):
                            self.store.release_checkpoint(record["execution_id"])
                    raise
                return
            raise ValueError(f"Execution '{record['execution_id']}' already exists")

    def _ensure_runner_capabilities(self) -> None:
        if (
            self.command_runner is run_command_bounded
            and not process_control._process_recovery_supported()
        ):
            raise RuntimeError(
                "built-in durable execution requires Linux /proc, pidfd, and selector support"
            )

    @staticmethod
    def _first_incomplete(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return next(
            (phase for phase in record["phases"] if phase["status"] != "completed"),
            None,
        )

    @staticmethod
    def _checkpoint_reservation_size(phase: Dict[str, Any]) -> int:
        return min(
            MAX_EXECUTION_STATE_BYTES,
            phase["max_output_bytes"] * JSON_OUTPUT_EXPANSION_BOUND
            + EXECUTION_METADATA_RESERVE_BYTES,
        )

    @staticmethod
    def _attempt_snapshot(result: Dict[str, Any]) -> Dict[str, Any]:
        """Keep retry history bounded without repeating phase-level metrics."""
        snapshot = dict(result)
        snapshot.pop("structured_metrics", None)
        return snapshot

    def start(
        self,
        phases: List[Dict[str, Any]],
        *,
        execution_id: Optional[str] = None,
        label: str = "",
        resume_policy: str = "safe",
        cwd: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
        max_output_bytes: Optional[int] = None,
        output_handler: Optional[OutputHandler] = None,
    ) -> Dict[str, Any]:
        """Create an execution and run phases until they complete or block."""
        with self._create_and_lease(
            phases,
            execution_id,
            label,
            resume_policy,
            cwd,
            timeout_seconds,
            max_output_bytes,
            reserve_first_phase=True,
        ) as record:
            record = self.store.load(record["execution_id"], recover=False)
            completed = self._run(
                record,
                retry_failed=False,
                confirm_unsafe=False,
                output_handler=output_handler,
            )
            return self._public(completed)

    def _reject_pending_retirement(self, execution_id: str) -> None:
        if self.store._read_retirement_journal(execution_id) is not None:
            raise ValueError(
                f"Execution '{execution_id}' has a pending retirement and cannot be resumed"
            )

    def _reject_active_background(self, execution_id: str) -> None:
        with self._active_lock:
            background_active = (
                execution_id in self._active_cancellations
                or execution_id in self._background_futures
            )
        if background_active:
            raise ExecutionBusyError(
                f"Execution '{execution_id}' has background work active or queued"
            )

    def resume(
        self,
        execution_id: str,
        *,
        retry_failed: bool = False,
        confirm_unsafe: bool = False,
        output_handler: Optional[OutputHandler] = None,
    ) -> Dict[str, Any]:
        """Continue an execution while honoring retry and unsafe-side-effect gates."""
        execution_id = _validate_text(
            execution_id, "execution_id", MAX_EXECUTION_ID_BYTES
        )
        # Avoid creating a durable lease file for a request that cannot resolve
        # to an execution record. The second read under the lease closes the
        # normal create/resume race without leaking files for typos.
        self._reject_pending_retirement(execution_id)
        self.store.load(execution_id, recover=False)
        self._reject_active_background(execution_id)
        with self.store.lease(execution_id):
            self._reject_pending_retirement(execution_id)
            self._reject_active_background(execution_id)
            record = self.store.load(execution_id, recover=False)
            worker_marker_removed = record.pop("worker_scheduled", None) is not None
            record.pop("worker_owner", None)
            self._clear_background_error(record)
            recover_started = self.store._recover_started(record)
            if recover_started:
                record["updated_at"] = _now()
            if worker_marker_removed or recover_started:
                self.store.save(record)
            completed = self._run(
                record,
                retry_failed=retry_failed,
                confirm_unsafe=confirm_unsafe,
                output_handler=output_handler,
            )
            return self._public(completed)

    def get(self, execution_id: str) -> Dict[str, Any]:
        """Return the internal validated execution record."""
        with self._lock:
            return self._load(execution_id)

    def _finalize_public_payload(
        self,
        payload: Dict[str, Any],
        record: Dict[str, Any],
        execution_id: str,
        *,
        inspect_fallback: bool = True,
        own_lease: bool = False,
        force_active: bool = False,
    ) -> None:
        """Refresh activity and fallback overlays immediately before publication."""
        with self._active_lock:
            cancellation_event = self._active_cancellations.get(execution_id)
            tracked_active = cancellation_event is not None
            cancellation_requested = tracked_active and cancellation_event.is_set()
            background_failure = (
                self._background_failure_for_record(record)
                if inspect_fallback
                else None
            )
            execution_in_progress = (
                force_active
                or tracked_active
                or (not own_lease and self.store.is_locked(execution_id))
                or (
                    record.get("worker_scheduled") is True
                    and background_failure is None
                )
            )
            payload["execution_in_progress"] = execution_in_progress
            if execution_in_progress:
                payload["resume"]["available"] = False
                payload.pop("background_error", None)
                payload.pop("background_error_code", None)
            elif background_failure is not None:
                payload["background_error"] = background_failure.message
                payload["background_error_code"] = background_failure.code
            payload["cancellation_requested"] = cancellation_requested

    @staticmethod
    def _compact_record_identity(record: Dict[str, Any]) -> str:
        return json.dumps(
            record,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )

    def _public_with_refreshed_record(
        self,
        record: Dict[str, Any],
        *,
        include_output: bool = False,
        compact: bool = False,
    ) -> Dict[str, Any]:
        execution_id = record["execution_id"]
        snapshot_payload = self._public(
            record,
            include_output=include_output,
            compact=compact,
            execution_in_progress=False,
        )
        snapshot_compact = self.store._compact_listing_record(record)
        snapshot_identity = self._compact_record_identity(snapshot_compact)
        with self._active_lock:
            locally_active = (
                execution_id in self._active_cancellations
                or execution_id in self._background_futures
            )
        if locally_active:
            self._finalize_public_payload(
                snapshot_payload,
                record,
                execution_id,
                inspect_fallback=False,
                force_active=True,
            )
            return snapshot_payload

        current_compact = self.store.compact_record(execution_id)
        if current_compact is None:
            current_compact = snapshot_compact
        current_identity = self._compact_record_identity(current_compact)
        record_changed = current_identity != snapshot_identity
        worker_marker_present = current_compact.get("worker_scheduled") is True
        needs_recovery = self._record_needs_recovery(current_compact)

        if worker_marker_present or needs_recovery:
            if self.store.is_locked(execution_id):
                self._finalize_public_payload(
                    snapshot_payload,
                    record,
                    execution_id,
                    inspect_fallback=False,
                    force_active=True,
                )
                return snapshot_payload

        if worker_marker_present and not needs_recovery:
            self._rebind_legacy_background_failure_after_backfill(current_compact)
            if self._background_failure_for_record(current_compact) is None:
                current_record = (
                    record
                    if not record_changed
                    else current_compact
                    if compact
                    else self.store.load(execution_id, recover=False)
                )
                payload = (
                    snapshot_payload
                    if not record_changed
                    else self._public(
                        current_record,
                        include_output=include_output,
                        compact=compact,
                        execution_in_progress=False,
                    )
                )
                self._finalize_public_payload(
                    payload,
                    current_record,
                    execution_id,
                    inspect_fallback=False,
                    force_active=True,
                )
                return payload

        if record_changed and not needs_recovery:
            current_record = self.store.load(execution_id, recover=False)
            current_record = self._recover_record_with_background_failure(
                current_record,
            )
            payload = self._public(
                current_record,
                include_output=include_output,
                compact=compact,
                execution_in_progress=False,
            )
            self._finalize_public_payload(
                payload,
                current_record,
                execution_id,
            )
            return payload

        if not record_changed and not needs_recovery:
            self._recover_record_with_background_failure(record)
            self._finalize_public_payload(
                snapshot_payload,
                record,
                execution_id,
            )
            return snapshot_payload

        lease_stack = ExitStack()
        try:
            lease_stack.enter_context(self.store.lease(execution_id))
        except ExecutionBusyError:
            lease_stack.close()
            self._finalize_public_payload(
                snapshot_payload,
                record,
                execution_id,
                inspect_fallback=False,
                force_active=True,
            )
            return snapshot_payload

        with lease_stack:
            current_record = self.store.load(execution_id, recover=False)
            current_record = self._recover_record_with_background_failure(
                current_record,
            )
            payload = self._public(
                current_record,
                include_output=include_output,
                compact=compact,
                execution_in_progress=False,
            )
            self._finalize_public_payload(
                payload,
                current_record,
                execution_id,
                own_lease=True,
            )
            return payload

    def public(
        self, execution_id: str, *, include_output: bool = False
    ) -> Dict[str, Any]:
        """Return a sanitized public view with current activity diagnostics."""
        with self._lock:
            execution_id = _validate_text(
                execution_id,
                "execution_id",
                MAX_EXECUTION_ID_BYTES,
            )
            try:
                record = self.store.load(execution_id, recover=False)
                payload = self._public_with_refreshed_record(
                    record,
                    include_output=include_output,
                )
            except ExecutionRecordError as exc:
                return self.store.inspect_record(execution_id, exc)
            return payload

    def output(
        self,
        execution_id: str,
        phase_name: Optional[str] = None,
        *,
        offset: int = 0,
        max_bytes: int = MAX_EXECUTION_OUTPUT_CHUNK_BYTES,
        output_generation: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return bounded output; page through one phase by specifying phase_name."""
        page = self.output_page_factory(
            execution_id,
            phase_name,
            offset=offset,
            max_bytes=max_bytes,
            output_generation=output_generation,
        )
        return page(max_bytes)

    def output_page_factory(
        self,
        execution_id: str,
        phase_name: Optional[str] = None,
        *,
        offset: int = 0,
        max_bytes: int = MAX_EXECUTION_OUTPUT_CHUNK_BYTES,
        output_generation: Optional[str] = None,
    ) -> Callable[[int], Dict[str, Any]]:
        """Load one output snapshot and return a stable page renderer."""
        with self._lock:
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ValueError("offset must be a non-negative integer")
            if isinstance(max_bytes, bool) or not isinstance(max_bytes, int):
                raise ValueError("max_bytes must be an integer")
            if max_bytes < 512 or max_bytes > MAX_EXECUTION_OUTPUT_CHUNK_BYTES:
                raise ValueError(
                    f"max_bytes must be between 512 and {MAX_EXECUTION_OUTPUT_CHUNK_BYTES}"
                )
            if phase_name is None and offset:
                raise ValueError("offset requires phase_name")
            if phase_name is None and output_generation is not None:
                raise ExecutionOutputGenerationError(
                    "output_generation requires phase_name",
                    details={"restart_offset": 0},
                )
            if output_generation is not None:
                if (
                    not isinstance(output_generation, str)
                    or OUTPUT_GENERATION_PATTERN.fullmatch(output_generation) is None
                ):
                    raise ExecutionOutputGenerationError(
                        "output_generation must be a phase output generation token",
                        details={"restart_offset": 0},
                    )
                if len(output_generation.encode("utf-8")) > MAX_OUTPUT_GENERATION_BYTES:
                    raise ExecutionOutputGenerationError(
                        "output_generation must be a phase output generation token",
                        details={"restart_offset": 0},
                    )
            record = self._load(execution_id)
            phases = record["phases"]
            if phase_name is not None:
                phase_name = _validate_text(
                    phase_name, "phase_name", MAX_PHASE_NAME_BYTES
                )
                matches = [phase for phase in phases if phase["name"] == phase_name]
                if not matches:
                    raise ExecutionPhaseNotFoundError(
                        f"Phase '{phase_name}' was not found in execution '{execution_id}'"
                    )
                phases = matches
            generations = {
                phase["name"]: _phase_output_generation(record, phase)
                for phase in phases
            }
            if output_generation is not None:
                current_generation = generations[phase_name]
                if current_generation != output_generation:
                    details = {
                        "execution_id": record["execution_id"],
                        "phase_name": phase_name,
                        "output_generation": current_generation,
                        "restart_offset": 0,
                    }
                    raise ExecutionOutputGenerationError(
                        "Execution output generation has changed; restart paging from offset 0.",
                        code=(
                            "stale_output_generation"
                            if current_generation is not None
                            else "invalid_output_generation"
                        ),
                        details=details,
                    )

            def render_page(page_bytes: int) -> Dict[str, Any]:
                return self._render_output_page(
                    record,
                    phases,
                    generations,
                    offset,
                    phase_name is not None,
                    page_bytes,
                )

            return render_page

    @staticmethod
    def _render_output_page(
        record: Dict[str, Any],
        phases: List[Dict[str, Any]],
        generations: Dict[str, Optional[str]],
        offset: int,
        apply_offset: bool,
        max_bytes: int,
    ) -> Dict[str, Any]:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes < 512
            or max_bytes > MAX_EXECUTION_OUTPUT_CHUNK_BYTES
        ):
            raise ValueError(
                f"max_bytes must be between 512 and {MAX_EXECUTION_OUTPUT_CHUNK_BYTES}"
            )
        output_phases = []
        remaining = max_bytes
        for phase in phases:
            full_output = phase.get("output") or ""
            full_output_bytes = full_output.encode("utf-8")
            phase_offset = min(offset if apply_offset else 0, len(full_output_bytes))
            while (
                phase_offset < len(full_output_bytes)
                and (full_output_bytes[phase_offset] & 0xC0) == 0x80
            ):
                phase_offset += 1
            retained = full_output_bytes[phase_offset : phase_offset + remaining]
            output = retained.decode("utf-8", errors="ignore")
            output_byte_size = len(full_output_bytes)
            output_bytes = len(output.encode("utf-8"))
            next_offset = phase_offset + output_bytes
            result = dict(phase.get("result") or {})
            result.pop("structured_metrics", None)
            output_phases.append(
                {
                    "name": phase["name"],
                    "status": phase["status"],
                    "output": output,
                    "output_byte_size": output_byte_size,
                    "offset": phase_offset,
                    "next_offset": next_offset,
                    "truncated": next_offset < output_byte_size,
                    "output_generation": generations[phase["name"]],
                    "result": result,
                }
            )
            remaining -= output_bytes
            if remaining <= 0:
                remaining = 0
        return {
            "status": "ok",
            "execution_id": record["execution_id"],
            "execution_status": record["execution_status"],
            "partial": record["partial"],
            "max_bytes": max_bytes,
            "phases": output_phases,
        }

    def list_public(
        self,
        *,
        limit: int = DEFAULT_EXECUTION_LIST_LIMIT,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """Return a paginated public view of durable execution records."""
        with self._lock:
            if isinstance(limit, bool) or not isinstance(limit, int):
                raise ValueError("limit must be an integer")
            if limit < 1 or limit > MAX_EXECUTION_LIST_LIMIT:
                raise ValueError(
                    f"limit must be between 1 and {MAX_EXECUTION_LIST_LIMIT}"
                )
            if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
                raise ValueError("offset must be a non-negative integer")
            records = self.store.list(
                limit=limit,
                offset=offset,
                recover=False,
            )
            public_records = []
            for record in records:
                if isinstance(record, ExecutionListDiagnostic):
                    public_records.append(record.response)
                    continue
                execution_id = record["execution_id"]
                try:
                    public_record = self._public_with_refreshed_record(
                        record,
                        compact=True,
                    )
                except ExecutionRecordError as exc:
                    try:
                        public_records.append(
                            ExecutionListDiagnostic(
                                self.store.inspect_record(execution_id, exc)
                            ).response
                        )
                    except (KeyError, ValueError, OSError):
                        continue
                    continue
                except (KeyError, ValueError, OSError):
                    continue
                public_records.append(public_record)
            return public_records

    def capacity(self) -> Dict[str, Any]:
        """Return storage diagnostics and bounded in-process execution admission."""
        capacity = self.store.capacity()
        with self._active_lock:
            futures = list(self._background_futures.values())
        capacity.update(
            {
                "background_execution_limit": MAX_BACKGROUND_EXECUTIONS,
                "background_execution_active": sum(
                    future.running() for future in futures
                ),
                "background_execution_queued": sum(
                    not future.running() and not future.done() for future in futures
                ),
            }
        )
        return capacity

    def retire(
        self,
        execution_ids: List[str],
        *,
        archive_path: Optional[str] = None,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """Preview or archive and retire explicit durable execution records."""
        with self._retirement_lock:
            return self.store.retire(
                execution_ids,
                archive_path=archive_path,
                dry_run=dry_run,
            )
