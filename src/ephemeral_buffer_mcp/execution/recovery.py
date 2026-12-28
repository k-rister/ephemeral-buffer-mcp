"""Process fencing and phase retry behavior for durable executions."""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any, Dict, Optional

from .. import process_control
from ..capture_utils import run_command_bounded

try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None

from .records import (
    MAX_PHASE_ATTEMPTS,
    OutputHandler,
    _bounded_error,
    _ensure_output_generation_metadata,
    _now,
    _phase_event,
)


class ExecutionRecoveryMixin:
    def _record_process_identity(
        self,
        record: Dict[str, Any],
        phase: Dict[str, Any],
        process_id: int,
        process_group_id: Optional[int],
    ) -> None:
        """Persist the child process identity before command output is consumed."""
        phase["process_id"] = process_id
        phase["process_group_id"] = process_group_id
        phase["process_fence_pending"] = True
        record["updated_at"] = _now()
        self.store.save(record)
        phase["process_start_time"], phase["process_boot_id"] = (
            process_control._proc_identity(process_id)
        )
        phase["process_fence_pending"] = False
        record["updated_at"] = _now()
        self.store.save(record)

    @staticmethod
    def _clear_process_identity(phase: Dict[str, Any]) -> None:
        phase["process_id"] = None
        phase["process_group_id"] = None
        phase["process_start_time"] = None
        phase["process_boot_id"] = None
        phase["process_launch_token"] = None
        phase["process_containment"] = None
        phase["process_fence_pending"] = False
        phase["blocked_reason_code"] = None

    def _cleanup_injected_runner(self) -> process_control.CleanupOutcome:
        """Fence an injected runner, whose child processes are opaque here."""
        if self.process_cleanup is None:
            # An injected runner may have spawned descendants that the manager
            # cannot discover.  Block resume rather than repeating side
            # effects until the runner supplies a successful cleanup hook.
            return process_control.CleanupOutcome(False, "CLEANUP_HOOK_UNAVAILABLE")
        try:
            self.process_cleanup()
        except BaseException:
            return process_control.CleanupOutcome(False, "CLEANUP_HOOK_FAILED")
        return process_control.CleanupOutcome(True)

    def _fence_interrupted_runner(
        self,
        cleanup_confirmed: Optional[bool] = None,
    ) -> process_control.CleanupOutcome:
        """Fence an interrupted runner before allowing a retry."""
        if self.command_runner is run_command_bounded:
            # The built-in runner owns its process group and cleans it up
            # before propagating an interruption.
            return (
                process_control.CleanupOutcome(True)
                if cleanup_confirmed is True
                else process_control.CleanupOutcome(
                    False, "PROCESS_CLEANUP_UNCONFIRMED"
                )
            )
        return self._cleanup_injected_runner()

    def _run(
        self,
        record: Dict[str, Any],
        *,
        retry_failed: bool,
        confirm_unsafe: bool,
        output_handler: Optional[OutputHandler],
        cancellation_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        while True:
            phase = self._first_incomplete(record)
            if phase is None:
                self._refresh_overall_status(record)
                record["updated_at"] = _now()
                self.store.save(record)
                return record
            self._ensure_runner_capabilities()
            if phase.get("process_fence_pending"):
                if self.command_runner is not run_command_bounded:
                    cleanup_outcome = self._cleanup_injected_runner()
                else:
                    cleanup_outcome = process_control.CleanupOutcome(
                        False,
                        phase.get("blocked_reason_code")
                        or "PROCESS_STATE_UNVERIFIABLE",
                    )
                if cleanup_outcome.confirmed:
                    self._clear_process_identity(phase)
                    record["updated_at"] = _now()
                else:
                    previous_reason_code = phase.get("blocked_reason_code")
                    phase["blocked_reason_code"] = (
                        cleanup_outcome.blocked_reason_code
                        or "PROCESS_STATE_UNVERIFIABLE"
                    )
                    phase["error"] = (
                        "process termination is pending before the phase can resume"
                    )
                    if previous_reason_code != phase["blocked_reason_code"]:
                        _phase_event(
                            phase,
                            "blocked",
                            reason="runner cleanup",
                            blocked_reason_code=phase["blocked_reason_code"],
                        )
                    self._refresh_overall_status(record)
                    record["updated_at"] = _now()
                    self.store.save(record)
                    return record
            if phase["status"] in {"failed", "timed_out"}:
                if not retry_failed:
                    self._refresh_overall_status(record)
                    record["updated_at"] = _now()
                    self.store.save(record)
                    return record
            if phase["status"] in {"failed", "timed_out", "interrupted"}:
                if (
                    phase["unsafe_side_effects"]
                    and not confirm_unsafe
                    and record["resume_policy"] != "allow-unsafe"
                ):
                    self._refresh_overall_status(record)
                    record["updated_at"] = _now()
                    self.store.save(record)
                    return record

            if phase["attempts"] >= MAX_PHASE_ATTEMPTS:
                if (phase.get("result") or {}).get("error_type") == "attempt_limit":
                    return record
                phase["error"] = (
                    f"phase exceeded the {MAX_PHASE_ATTEMPTS}-attempt limit"
                )
                phase["result"] = {"error_type": "attempt_limit"}
                _phase_event(phase, "failed", error_type="attempt_limit")
                self._refresh_overall_status(record)
                record["updated_at"] = _now()
                self.store.save(record)
                return record

            if cancellation_event is not None and cancellation_event.is_set():
                if phase["status"] not in {"failed", "timed_out"}:
                    phase["status"] = "interrupted"
                    phase["error"] = "execution cancelled before the phase started"
                _phase_event(phase, "interrupted", reason="requested cancellation")
                self._refresh_overall_status(record)
                record["updated_at"] = _now()
                try:
                    self.store.save(record)
                finally:
                    self.store.release_checkpoint(record["execution_id"])
                return record

            checkpoint_reservation = self._checkpoint_reservation_size(phase)
            self.store.reserve_checkpoint(
                record["execution_id"], checkpoint_reservation
            )
            _ensure_output_generation_metadata(record)
            phase["attempts"] += 1
            phase["output_generation"] += 1
            phase["status"] = "started"
            phase["error"] = None
            phase["blocked_reason_code"] = None
            phase["output"] = ""
            phase["result"] = None
            phase["process_id"] = None
            phase["process_group_id"] = None
            phase["process_start_time"] = None
            phase["process_boot_id"] = None
            phase["process_launch_token"] = (
                uuid.uuid4().hex if self.command_runner is run_command_bounded else None
            )
            phase["process_containment"] = (
                process_control.PROCESS_CONTAINMENT_SUBREAPER
                if self.command_runner is run_command_bounded
                else None
            )
            phase["process_fence_pending"] = True
            _phase_event(phase, "started")
            self._refresh_overall_status(record)
            record["updated_at"] = _now()
            try:
                self.store.save(record)
            except Exception:
                self.store.release_checkpoint(record["execution_id"])
                raise
            started = time.perf_counter()
            cleanup_outcome = process_control.CleanupOutcome(True)
            try:
                if self.command_runner is run_command_bounded:
                    cancellation_options = (
                        {"cancellation_event": cancellation_event}
                        if cancellation_event is not None
                        else {}
                    )
                    command_result = run_command_bounded(
                        phase["command"],
                        phase["cwd"],
                        phase["max_output_bytes"],
                        phase["timeout_seconds"],
                        process_started=lambda process_id, process_group_id: (
                            self._record_process_identity(
                                record, phase, process_id, process_group_id
                            )
                        ),
                        process_marker=phase["process_launch_token"],
                        **cancellation_options,
                    )
                else:
                    command_result = self.command_runner(
                        phase["command"],
                        phase["cwd"],
                        phase["max_output_bytes"],
                        phase["timeout_seconds"],
                    )
                output, exit_code, truncated, original_byte_size, timed_out = (
                    command_result
                )
                command_cancelled = bool(getattr(command_result, "cancelled", False))
                runner_cleanup_confirmed = getattr(
                    command_result, "cleanup_confirmed", True
                )
                if timed_out and self.command_runner is not run_command_bounded:
                    cleanup_outcome = self._cleanup_injected_runner()
                else:
                    cleanup_outcome = (
                        process_control.CleanupOutcome(True)
                        if runner_cleanup_confirmed is True
                        else process_control.CleanupOutcome(
                            False, "PROCESS_CLEANUP_UNCONFIRMED"
                        )
                    )
            except (KeyboardInterrupt, SystemExit) as exc:
                runner_cleanup_confirmed = getattr(exc, "cleanup_confirmed", None)
                cleanup_outcome = self._fence_interrupted_runner(
                    runner_cleanup_confirmed
                )
                if cleanup_outcome.confirmed:
                    self._clear_process_identity(phase)
                else:
                    phase["process_fence_pending"] = True
                    phase["blocked_reason_code"] = cleanup_outcome.blocked_reason_code
                phase["status"] = "interrupted"
                phase["error"] = "phase interrupted before a result was available"
                _phase_event(
                    phase,
                    "interrupted",
                    reason="runner interruption",
                    blocked_reason_code=phase.get("blocked_reason_code"),
                )
                self._refresh_overall_status(record)
                record["updated_at"] = _now()
                try:
                    self.store.save(record, consume_checkpoint_reservation=True)
                finally:
                    self.store.release_checkpoint(record["execution_id"])
                raise
            except Exception as exc:
                if self.command_runner is run_command_bounded:
                    runner_cleanup_confirmed = getattr(exc, "cleanup_confirmed", True)
                    cleanup_outcome = (
                        process_control.CleanupOutcome(True)
                        if runner_cleanup_confirmed is True
                        else process_control.CleanupOutcome(
                            False, "PROCESS_CLEANUP_UNCONFIRMED"
                        )
                    )
                else:
                    cleanup_outcome = self._cleanup_injected_runner()
                if cleanup_outcome.confirmed:
                    self._clear_process_identity(phase)
                else:
                    phase["process_fence_pending"] = True
                    phase["blocked_reason_code"] = cleanup_outcome.blocked_reason_code
                phase["status"] = "failed"
                phase["error"] = _bounded_error(exc)
                phase["result"] = {
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                    "error_type": type(exc).__name__,
                }
                phase["attempt_results"].append(self._attempt_snapshot(phase["result"]))
                _phase_event(
                    phase,
                    "failed",
                    error_type=type(exc).__name__,
                    blocked_reason_code=phase.get("blocked_reason_code"),
                )
                self._refresh_overall_status(record)
                record["updated_at"] = _now()
                try:
                    self.store.save(record, consume_checkpoint_reservation=True)
                finally:
                    self.store.release_checkpoint(record["execution_id"])
                return record

            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            if cleanup_outcome.confirmed:
                self._clear_process_identity(phase)
            else:
                phase["process_fence_pending"] = True
                phase["blocked_reason_code"] = cleanup_outcome.blocked_reason_code
            phase["output"] = output
            phase["result"] = {
                "duration_ms": duration_ms,
                "exit_code": exit_code,
                "timed_out": bool(timed_out),
                "cancelled": command_cancelled,
                "truncated": bool(truncated),
                "output_byte_size": len(output.encode("utf-8")),
                "original_byte_size": original_byte_size,
                "structured_metrics": phase["structured_metrics"],
            }
            if command_cancelled:
                phase["status"] = "interrupted"
                phase["error"] = "phase cancelled by request"
                event_status = "interrupted"
            elif timed_out:
                phase["status"] = "timed_out"
                event_status = "timed_out"
            elif exit_code == 0:
                phase["status"] = "completed"
                event_status = "completed"
            else:
                phase["status"] = "failed"
                event_status = "failed"
            phase["result"]["execution_id"] = record["execution_id"]
            if output_handler is not None:
                try:
                    capture_id = output_handler(phase, output, phase["result"])
                    if capture_id is not None:
                        phase["result"]["capture_id"] = capture_id
                except Exception as exc:
                    phase["result"]["capture_error"] = _bounded_error(exc)
            phase["attempt_results"].append(self._attempt_snapshot(phase["result"]))
            _phase_event(
                phase,
                event_status,
                exit_code=exit_code,
                **({"reason": "requested cancellation"} if command_cancelled else {}),
                blocked_reason_code=phase.get("blocked_reason_code"),
            )
            self._refresh_overall_status(record)
            record["updated_at"] = _now()
            try:
                self.store.save(record, consume_checkpoint_reservation=True)
            finally:
                self.store.release_checkpoint(record["execution_id"])
            if phase["status"] != "completed":
                return record
