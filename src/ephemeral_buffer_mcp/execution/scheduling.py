"""Background worker lifecycle and cancellation for execution phases."""

from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import wait as wait_futures
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from enum import Enum
from typing import Any, Dict, List, Optional


try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None

from .records import (
    BackgroundFailure,
    ExecutionBusyError,
    MAX_BACKGROUND_EXECUTIONS,
    MAX_EXECUTION_ID_BYTES,
    OutputHandler,
    _bounded_error,
    _background_error_code_binding,
    _background_failure_worker_generation,
    _now,
    _phase_event,
    _validate_text,
    background_execution_error_code,
)


class _BackgroundCancellation(threading.Event):
    """Cancellation event carrying the durable owner of one worker submission."""

    def __init__(self, owner_token: str) -> None:
        super().__init__()
        self.owner_token = owner_token
        self.cleanup_pending = False
        self.reservation_release_pending = False
        self.reservation_release_retry_scheduled = False
        self.shutdown_deadline: Optional[float] = None


class _BackgroundLeaseCancelled(ExecutionBusyError):
    """Cancellation observed while the worker lease was being acquired."""


_BACKGROUND_LEASE_WAIT_SECONDS = 30.0
_RESERVATION_RELEASE_RETRY_DELAY_SECONDS = 0.01


class _BackgroundLeaseTimeout(ExecutionBusyError):
    """The worker lease could not be acquired before the shared deadline."""


class _CancelledCleanupResult(Enum):
    COMPLETED = "completed"
    OWNER_MISMATCH = "owner-mismatch"
    FALLBACK_RECORDED = "fallback-recorded"
    RETRY_REQUIRED = "retry-required"
    TIMEOUT = "timeout"
    RELEASE_PENDING = "release-pending"


class ExecutionSchedulingMixin:
    @staticmethod
    def _cancellation_cleanup_deadline(
        cancellation_event: threading.Event,
        lease_deadline: Optional[float],
    ) -> Optional[float]:
        shutdown_deadline = getattr(cancellation_event, "shutdown_deadline", None)
        if shutdown_deadline is None:
            return lease_deadline
        if lease_deadline is None:
            return shutdown_deadline
        return min(lease_deadline, shutdown_deadline)

    @staticmethod
    def _worker_owner_matches(record: Dict[str, Any], owner_token: str) -> bool:
        record_owner = record.get("worker_owner")
        if owner_token:
            return record_owner == owner_token
        return record_owner is None

    @staticmethod
    def _mark_cancellation_cleanup(
        cancellation_event: threading.Event,
        cleanup_result: _CancelledCleanupResult,
    ) -> bool:
        """Record cleanup progress and report whether local state is retained."""
        if cleanup_result is _CancelledCleanupResult.RELEASE_PENDING:
            cancellation_event.cleanup_pending = True
            cancellation_event.reservation_release_pending = True
            return True
        if cleanup_result in {
            _CancelledCleanupResult.RETRY_REQUIRED,
            _CancelledCleanupResult.TIMEOUT,
        }:
            cancellation_event.cleanup_pending = True
            return True
        cancellation_event.cleanup_pending = False
        return False

    @contextmanager
    def _background_worker_lease(
        self,
        execution_id: str,
        cancellation_event: Optional[threading.Event] = None,
        *,
        deadline: Optional[float] = None,
    ):
        """Acquire the worker lease, tolerating a brief inspection handoff."""
        if deadline is None:
            deadline = time.monotonic() + _BACKGROUND_LEASE_WAIT_SECONDS
        while True:
            if cancellation_event is not None and cancellation_event.is_set():
                raise _BackgroundLeaseCancelled("execution lease handoff was cancelled")
            lease_stack = ExitStack()
            try:
                lease_stack.enter_context(self.store.lease(execution_id))
            except ExecutionBusyError as exc:
                lease_stack.close()
                if cancellation_event is not None and cancellation_event.is_set():
                    raise _BackgroundLeaseCancelled(
                        "execution lease handoff was cancelled"
                    ) from exc
                if time.monotonic() >= deadline:
                    raise _BackgroundLeaseTimeout(str(exc)) from exc
                time.sleep(0.01)
                continue
            try:
                yield
            finally:
                lease_stack.close()
            return

    def _clear_worker_scheduled(self, execution_id: str) -> None:
        with self.store.lease(execution_id):
            record = self.store.load(execution_id, recover=False)
            if record.get("worker_scheduled") is not True:
                return
            record.pop("worker_scheduled", None)
            record.pop("worker_owner", None)
            self.store.save(record)

    def _clear_worker_scheduled_if_unclaimed(
        self,
        execution_id: str,
        owner_token: str,
    ) -> None:
        with self.store.lease(execution_id):
            with self._active_lock:
                if self._active_cancellations.get(execution_id) is not None:
                    return
                record = self.store.load(execution_id, recover=False)
                if not self._worker_owner_matches(record, owner_token):
                    return
                if record.pop("worker_scheduled", None) is not None:
                    record.pop("worker_owner", None)
                    self.store.save(record)

    def _remove_unsubmitted_background_slot(
        self,
        execution_id: str,
        cancellation_event: threading.Event,
    ) -> None:
        with self._active_lock:
            if self._active_cancellations.get(execution_id) is cancellation_event:
                self._active_cancellations.pop(execution_id, None)

    def _release_unsubmitted_background(
        self,
        execution_id: str,
        cancellation_event: threading.Event,
        *,
        clear_marker: bool,
        owner_token: str,
    ) -> None:
        with self._active_lock:
            if self._active_cancellations.get(execution_id) is not cancellation_event:
                return
            if not clear_marker:
                self._active_cancellations.pop(execution_id, None)
                return

        with self.store.lease(execution_id):
            with self._active_lock:
                if (
                    self._active_cancellations.get(execution_id)
                    is not cancellation_event
                ):
                    return
                record = self.store.load(execution_id, recover=False)
                if not self._worker_owner_matches(record, owner_token):
                    self._active_cancellations.pop(execution_id, None)
                    return
                marker_removed = (
                    clear_marker and record.pop("worker_scheduled", None) is not None
                )
                if marker_removed:
                    record.pop("worker_owner", None)
                    self.store.save(record)
                self._active_cancellations.pop(execution_id, None)

    def _reserve_background_resume(
        self,
        execution_id: str,
        cancellation_event: threading.Event,
        owner_token: str,
    ) -> None:
        with self.store.lease(execution_id):
            self._reject_pending_retirement(execution_id)
            record = self.store.load(execution_id, recover=False)
            record["worker_scheduled"] = True
            record["worker_owner"] = owner_token
            self.store.save(record)
            with self._active_lock:
                if self._closing:
                    raise RuntimeError("durable execution manager is shutting down")
                current_cancellation = self._active_cancellations.get(execution_id)
                if current_cancellation is not None:
                    raise ExecutionBusyError(
                        f"Execution '{execution_id}' is already active"
                    )
                if len(self._background_futures) >= MAX_BACKGROUND_EXECUTIONS:
                    raise ExecutionBusyError(
                        f"durable execution capacity is full ({MAX_BACKGROUND_EXECUTIONS} active or queued)"
                    )
                self._background_failures.pop(execution_id, None)
                self._active_cancellations[execution_id] = cancellation_event

    def _submit_background(
        self,
        execution_id: str,
        *,
        resume: bool,
        options: Dict[str, Any],
        owner_token: Optional[str] = None,
    ) -> str:
        """Schedule one durable execution and return its ID promptly."""
        execution_id = _validate_text(
            execution_id, "execution_id", MAX_EXECUTION_ID_BYTES
        )
        with self._retirement_lock:
            with self._active_lock:
                if self._closing:
                    raise RuntimeError("durable execution manager is shutting down")
                if execution_id in self._active_cancellations:
                    raise ExecutionBusyError(
                        f"Execution '{execution_id}' is already active"
                    )
                if len(self._background_futures) >= MAX_BACKGROUND_EXECUTIONS:
                    raise ExecutionBusyError(
                        f"durable execution capacity is full ({MAX_BACKGROUND_EXECUTIONS} active or queued)"
                    )

            marker_cleanup_required = not resume
            worker_submitted = False
            slot_published = False
            failure_recording_handled = False
            owner_token = owner_token if owner_token is not None else uuid.uuid4().hex
            cancellation_event = _BackgroundCancellation(owner_token)
            lease_deadline = time.monotonic() + _BACKGROUND_LEASE_WAIT_SECONDS
            try:
                if resume:
                    marker_cleanup_required = True
                    self._reserve_background_resume(
                        execution_id, cancellation_event, owner_token
                    )
                    slot_published = True
                else:
                    with self._active_lock:
                        if self._closing:
                            raise RuntimeError(
                                "durable execution manager is shutting down"
                            )
                        current_cancellation = self._active_cancellations.get(
                            execution_id
                        )
                        if (
                            current_cancellation is not None
                            and current_cancellation is not cancellation_event
                        ):
                            raise ExecutionBusyError(
                                f"Execution '{execution_id}' is already active"
                            )
                        if len(self._background_futures) >= MAX_BACKGROUND_EXECUTIONS:
                            raise ExecutionBusyError(
                                f"durable execution capacity is full ({MAX_BACKGROUND_EXECUTIONS} active or queued)"
                            )
                        self._background_failures.pop(execution_id, None)
                        self._active_cancellations[execution_id] = cancellation_event
                        slot_published = True

                def run_background():
                    nonlocal failure_recording_handled
                    lease_held = False

                    try:
                        with self._background_worker_lease(
                            execution_id,
                            cancellation_event,
                            deadline=lease_deadline,
                        ):
                            lease_held = True
                            try:
                                self._reject_pending_retirement(execution_id)
                                record = self.store.load(execution_id, recover=False)
                                if record.get("worker_owner") != owner_token:
                                    return self._public(record)
                                record.pop("worker_scheduled", None)
                                self._clear_background_error(record)
                                if resume and self.store._recover_started(record):
                                    record["updated_at"] = _now()
                                self.store.save(record)
                                completed = self._run(
                                    record,
                                    retry_failed=options.get("retry_failed", False),
                                    confirm_unsafe=options.get("confirm_unsafe", False),
                                    output_handler=options.get("output_handler"),
                                    cancellation_event=cancellation_event,
                                )
                                completed.pop("worker_owner", None)
                                completed["updated_at"] = _now()
                                self.store.save(completed)
                                return self._public(completed)
                            except BaseException as exc:
                                with suppress(Exception):
                                    self.store.release_checkpoint(execution_id)
                                failure_recording_handled = (
                                    self._record_background_failure(
                                        execution_id,
                                        exc,
                                        owner_token,
                                        lease_held=lease_held,
                                    )
                                )
                                raise
                    except _BackgroundLeaseCancelled:
                        cleanup_result = self._record_cancelled_before_start(
                            execution_id,
                            owner_token,
                            deadline=self._cancellation_cleanup_deadline(
                                cancellation_event, lease_deadline
                            ),
                        )
                        self._mark_cancellation_cleanup(
                            cancellation_event, cleanup_result
                        )
                        failure_recording_handled = cleanup_result not in {
                            _CancelledCleanupResult.RETRY_REQUIRED,
                            _CancelledCleanupResult.TIMEOUT,
                        }
                        return None

                try:
                    future = self._background_executor.submit(run_background)
                except BaseException:
                    worker_submitted = False
                    raise
                worker_submitted = True
                self._background_futures[execution_id] = future

                def finish_background(done) -> None:
                    self._finish_background(
                        execution_id,
                        future,
                        cancellation_event,
                        failure_recording_handled=failure_recording_handled,
                        lease_deadline=lease_deadline,
                    )

                future.add_done_callback(finish_background)
            except BaseException:
                if worker_submitted:
                    self._remove_unsubmitted_background_slot(
                        execution_id, cancellation_event
                    )
                elif slot_published:
                    try:
                        self._release_unsubmitted_background(
                            execution_id,
                            cancellation_event,
                            clear_marker=marker_cleanup_required,
                            owner_token=owner_token,
                        )
                    except Exception:
                        with suppress(Exception):
                            self._remove_unsubmitted_background_slot(
                                execution_id, cancellation_event
                            )
                elif marker_cleanup_required:
                    with suppress(Exception):
                        self._clear_worker_scheduled_if_unclaimed(
                            execution_id, owner_token
                        )
                raise
            return execution_id

    def _record_background_failure(
        self,
        execution_id: str,
        exc: BaseException,
        owner_token: str,
        *,
        lease_held: bool = False,
    ) -> bool:
        message = _bounded_error(f"{type(exc).__name__}: {exc}")
        code = background_execution_error_code(exc)
        binding = _background_error_code_binding(message, code)
        record: Dict[str, Any] = {}
        pre_save_output_epoch: Optional[str] = None
        pre_save_worker_generation = ""
        expected_post_save_worker_generation = ""
        owner_verified = False
        try:
            lease = nullcontext() if lease_held else self.store.lease(execution_id)
            with lease:
                record = self.store.load(execution_id, recover=False)
                if not self._worker_owner_matches(record, owner_token):
                    return True
                owner_verified = True
                pre_save_output_epoch = record.get("output_epoch")
                pre_save_worker_generation = _background_failure_worker_generation(
                    record
                )
                record.pop("worker_scheduled", None)
                record.pop("worker_owner", None)
                record["background_error"] = message
                record["background_error_code"] = code
                record["background_error_code_binding"] = binding
                if record.get("execution_status") in {"pending", "running"}:
                    record["execution_status"] = "partial"
                    record["partial"] = True
                record["updated_at"] = _now()
                expected_post_save_worker_generation = (
                    _background_failure_worker_generation(record)
                )
                self.store.save(record)
            return True
        except BaseException:
            if owner_verified:
                failure = BackgroundFailure(
                    message,
                    code,
                    owner_token,
                    pre_save_output_epoch,
                    pre_save_worker_generation,
                )
                durable_failure = False
                try:
                    persisted = self.store.load(execution_id, recover=False)
                    durable_failure = (
                        persisted.get("background_error") == message
                        and persisted.get("background_error_code") == code
                        and persisted.get("background_error_code_binding") == binding
                        and _background_failure_worker_generation(persisted)
                        == expected_post_save_worker_generation
                    )
                except BaseException:
                    durable_failure = False
                with self._active_lock:
                    if durable_failure:
                        self._background_failures.pop(execution_id, None)
                    else:
                        self._background_failures[execution_id] = failure
                return True
            return False

    def _finish_background(
        self,
        execution_id: str,
        future,
        cancellation_event: threading.Event,
        *,
        failure_recording_handled: bool = False,
        lease_deadline: Optional[float] = None,
    ) -> None:
        owner_token = getattr(cancellation_event, "owner_token", "")
        if future.cancelled() or getattr(cancellation_event, "cleanup_pending", False):
            if getattr(cancellation_event, "reservation_release_pending", False):
                try:
                    self.store.release_checkpoint(execution_id)
                except BaseException:
                    self._schedule_reservation_release_retry(
                        execution_id,
                        future,
                        cancellation_event,
                        lease_deadline,
                    )
                    return
                with self._active_lock:
                    cancellation_event.reservation_release_retry_scheduled = False
                cancellation_event.reservation_release_pending = False
                cancellation_event.cleanup_pending = False
            else:
                cleanup_deadline = self._cancellation_cleanup_deadline(
                    cancellation_event, lease_deadline
                )
                cleanup_result = self._record_cancelled_before_start(
                    execution_id,
                    owner_token,
                    deadline=cleanup_deadline,
                )
                if self._mark_cancellation_cleanup(cancellation_event, cleanup_result):
                    if getattr(
                        cancellation_event, "reservation_release_pending", False
                    ):
                        self._schedule_reservation_release_retry(
                            execution_id,
                            future,
                            cancellation_event,
                            lease_deadline,
                        )
                    return
        else:
            error = future.exception()
            if error is not None and not failure_recording_handled:
                with self._active_lock:
                    recorded = execution_id in self._background_failures
                if not recorded:
                    self._record_background_failure(execution_id, error, owner_token)
        with self._active_lock:
            if self._background_futures.get(execution_id) is future:
                self._background_futures.pop(execution_id, None)
            if self._active_cancellations.get(execution_id) is cancellation_event:
                self._active_cancellations.pop(execution_id, None)

    def _schedule_reservation_release_retry(
        self,
        execution_id: str,
        future,
        cancellation_event: threading.Event,
        lease_deadline: Optional[float],
    ) -> None:
        with self._active_lock:
            if getattr(
                cancellation_event, "reservation_release_retry_scheduled", False
            ):
                return
            cancellation_event.reservation_release_retry_scheduled = True

        def retry_release():
            with self._active_lock:
                if self._background_futures.get(execution_id) is not future:
                    return
                self._finish_background(
                    execution_id,
                    future,
                    cancellation_event,
                    failure_recording_handled=True,
                    lease_deadline=lease_deadline,
                )

        retry_timer = threading.Timer(
            _RESERVATION_RELEASE_RETRY_DELAY_SECONDS,
            retry_release,
        )
        retry_timer.daemon = True
        retry_timer.start()

    def _record_cancelled_before_start(
        self,
        execution_id: str,
        owner_token: str,
        *,
        deadline: Optional[float] = None,
    ) -> _CancelledCleanupResult:
        """Persist shutdown cancellation for work whose queued future never ran."""
        result = _CancelledCleanupResult.RETRY_REQUIRED
        release_reservation = False
        owner_verified = False
        durable_cleanup_settled = False
        record: Dict[str, Any] = {}
        pre_save_output_epoch: Optional[str] = None
        pre_save_worker_generation = ""
        try:
            with self._background_worker_lease(execution_id, deadline=deadline):
                release_reservation = True
                try:
                    record = self.store.load(execution_id, recover=False)
                    if not self._worker_owner_matches(record, owner_token):
                        release_reservation = False
                        result = _CancelledCleanupResult.OWNER_MISMATCH
                    else:
                        owner_verified = True
                        pre_save_output_epoch = record.get("output_epoch")
                        pre_save_worker_generation = (
                            _background_failure_worker_generation(record)
                        )
                        worker_marker_removed = (
                            record.pop("worker_scheduled", None) is not None
                        )
                        if worker_marker_removed:
                            record.pop("worker_owner", None)
                        phase = self._first_incomplete(record)
                        phase_interrupted = (
                            phase is not None and phase["status"] == "pending"
                        )
                        if phase_interrupted:
                            phase["status"] = "interrupted"
                            phase["error"] = (
                                "execution cancelled before the phase started"
                            )
                            _phase_event(
                                phase,
                                "interrupted",
                                reason="requested cancellation",
                            )
                            self._refresh_overall_status(record)
                        if worker_marker_removed or phase_interrupted:
                            record["updated_at"] = _now()
                            self.store.save(record)
                        result = _CancelledCleanupResult.COMPLETED
                        durable_cleanup_settled = True
                except BaseException as exc:
                    if owner_verified:
                        expected_record = dict(record)
                        expected_phases = record.get("phases")
                        if isinstance(expected_phases, list):
                            expected_record["phases"] = [
                                dict(phase)
                                for phase in expected_phases
                                if isinstance(phase, dict)
                            ]
                        committed_record: Optional[Dict[str, Any]] = None
                        try:
                            persisted = self.store.load(execution_id, recover=False)
                            if persisted == expected_record:
                                committed_record = persisted
                        except BaseException:
                            committed_record = None

                        if committed_record is None:
                            fallback_owner_token = owner_token
                            fallback_output_epoch = pre_save_output_epoch
                            fallback_worker_generation = pre_save_worker_generation
                            result = _CancelledCleanupResult.RETRY_REQUIRED
                        else:
                            durable_cleanup_settled = True
                            fallback_owner_token = (
                                committed_record.get("worker_owner") or ""
                            )
                            fallback_output_epoch = committed_record.get("output_epoch")
                            fallback_worker_generation = (
                                _background_failure_worker_generation(committed_record)
                            )
                            result = _CancelledCleanupResult.FALLBACK_RECORDED
                        with self._active_lock:
                            message = _bounded_error(
                                "CancelledError: execution was cancelled before its worker started; "
                                f"the interrupted state could not be saved: {type(exc).__name__}: {exc}"
                            )
                            self._background_failures[execution_id] = BackgroundFailure(
                                message,
                                background_execution_error_code(exc),
                                fallback_owner_token,
                                fallback_output_epoch,
                                fallback_worker_generation,
                            )
        except _BackgroundLeaseTimeout:
            result = _CancelledCleanupResult.TIMEOUT
        except BaseException:
            result = _CancelledCleanupResult.RETRY_REQUIRED
        finally:
            if release_reservation and result in {
                _CancelledCleanupResult.COMPLETED,
                _CancelledCleanupResult.OWNER_MISMATCH,
                _CancelledCleanupResult.FALLBACK_RECORDED,
            }:
                try:
                    self.store.release_checkpoint(execution_id)
                except BaseException:
                    result = (
                        _CancelledCleanupResult.RELEASE_PENDING
                        if durable_cleanup_settled
                        else _CancelledCleanupResult.RETRY_REQUIRED
                    )
        return result

    def start_background(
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
        """Persist a new execution, schedule it, and return its ID before phases finish."""
        with self._retirement_lock:
            with self._active_lock:
                if self._closing:
                    raise RuntimeError("durable execution manager is shutting down")
                if len(self._background_futures) >= MAX_BACKGROUND_EXECUTIONS:
                    raise ExecutionBusyError(
                        f"durable execution capacity is full ({MAX_BACKGROUND_EXECUTIONS} active or queued)"
                    )
                with self._create_and_lease(
                    phases,
                    execution_id,
                    label,
                    resume_policy,
                    cwd,
                    timeout_seconds,
                    max_output_bytes,
                    reserve_first_phase=True,
                    worker_scheduled=True,
                ) as record:
                    normalized_id = record["execution_id"]
                    try:
                        normalized_id = self._submit_background(
                            normalized_id,
                            resume=False,
                            options={"output_handler": output_handler},
                            owner_token=record["worker_owner"],
                        )
                    except BaseException:
                        with suppress(Exception):
                            with self.store.lease(normalized_id):
                                self.store.release_checkpoint(normalized_id)
                        raise
        return self.public(normalized_id)

    def resume_background(
        self,
        execution_id: str,
        *,
        retry_failed: bool = False,
        confirm_unsafe: bool = False,
        output_handler: Optional[OutputHandler] = None,
    ) -> Dict[str, Any]:
        """Schedule resume work and return its current persisted state promptly."""
        execution_id = _validate_text(
            execution_id, "execution_id", MAX_EXECUTION_ID_BYTES
        )
        with self._retirement_lock:
            self.store.load(execution_id, recover=False)
            execution_id = self._submit_background(
                execution_id,
                resume=True,
                options={
                    "retry_failed": retry_failed,
                    "confirm_unsafe": confirm_unsafe,
                    "output_handler": output_handler,
                },
            )
        return self.public(execution_id)

    def request_cancel(self, execution_id: str) -> Dict[str, Any]:
        """Request cancellation of one active execution without blocking on its lease."""
        execution_id = _validate_text(
            execution_id, "execution_id", MAX_EXECUTION_ID_BYTES
        )
        with self._active_lock:
            cancellation_event = self._active_cancellations.get(execution_id)
            active = cancellation_event is not None
            if cancellation_event is not None:
                cancellation_event.set()
        if active:
            return {
                "status": "ok",
                "execution_id": execution_id,
                "execution_in_progress": True,
                "cancellation_requested": True,
                "message": "Cancellation requested; inspect this execution for its final state.",
            }
        payload = self.public(execution_id)
        payload["cancellation_requested"] = False
        return payload

    def shutdown(self, grace_seconds: float) -> Dict[str, Any]:
        """Cancel active durable phases and wait no longer than the grace period."""
        with self._retirement_lock:
            with self._active_lock:
                self._closing = True
                shutdown_deadline = time.monotonic() + max(0.0, grace_seconds)
                cancellations = list(self._active_cancellations.values())
                background_work = list(self._background_futures.items())
                futures = [future for _execution_id, future in background_work]
                for cancellation_event in cancellations:
                    cancellation_event.shutdown_deadline = shutdown_deadline
                    cancellation_event.set()
        _done, not_done = wait_futures(futures, timeout=max(0.0, grace_seconds))
        self._background_executor.shutdown(wait=not not_done, cancel_futures=True)
        with self._active_lock:
            unfinished_ids = list(self._background_futures)
        return {
            "unfinished_execution_ids": unfinished_ids,
            "unfinished_execution_count": len(unfinished_ids),
        }
