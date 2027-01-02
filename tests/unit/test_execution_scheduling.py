"""Split durable-execution contract tests."""

import tempfile
import threading
import time
import json
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ephemeral_buffer_mcp.execution as execution
import ephemeral_buffer_mcp.process_control as process_control
from ephemeral_buffer_mcp.capture_utils import BoundedCommandResult
from ephemeral_buffer_mcp.execution import (
    MAX_BACKGROUND_EXECUTIONS,
    ExecutionBusyError,
    PhaseExecutionManager,
)
from ephemeral_buffer_mcp.execution.records import (
    BackgroundFailure,
    ExecutionRecordError,
    _background_error_code_binding,
    _background_failure_worker_generation,
)

from tests.unit.execution_test_helpers import ExecutionTestCase, Runner


class TestExecutionScheduling(ExecutionTestCase):
    def prepare_recoverable_background_failure(self, execution_id):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        phase = record["phases"][0]
        phase.update(
            {
                "status": "started",
                "attempts": 1,
                "output_generation": 1,
                "process_id": 123,
                "process_group_id": 456,
                "process_start_time": "start",
                "process_boot_id": "boot",
                "process_fence_pending": True,
                "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
            }
        )
        manager._refresh_overall_status(record)
        manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("failure save unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("worker failed"), "a" * 32
            )

        fallback = manager._background_failures[execution_id]
        self.assertIn("RuntimeError: worker failed", fallback.message)
        self.assertEqual(fallback.code, "execution_failed")
        return manager

    @contextmanager
    def recovery_patches(self):
        with (
            patch.object(
                process_control,
                "_proc_identity",
                return_value=("start", "boot"),
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
        ):
            yield

    def shared_managers(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(
            directory.name,
            command_runner=Runner(),
        )
        manager_b = PhaseExecutionManager(
            directory.name,
            command_runner=Runner(),
        )
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        return manager_a, manager_b

    def cancel_queued_futures(self, manager, execution_id, futures):
        for future in futures:
            future.cancel()
        deadline = time.monotonic() + 30
        while (
            execution_id in manager._background_futures and time.monotonic() < deadline
        ):
            time.sleep(0.01)

    def write_stale_worker_summary(self, manager, execution_id, record):
        stale_summary = dict(record)
        stale_summary["worker_scheduled"] = True
        stale_summary["worker_owner"] = "a" * 32
        manager.store._summary_path(execution_id).write_text(
            json.dumps(stale_summary),
            encoding="utf-8",
        )

    def assert_refresh_handoff(self, execution_id, refresh):
        manager_a, manager_b = self.shared_managers()
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["phases"][0].update(
            {
                "status": "started",
                "attempts": 1,
                "output_generation": 1,
                "process_fence_pending": True,
            }
        )
        manager_a._refresh_overall_status(record)
        manager_a.store.save(record)

        manager_b.process_cleanup = lambda: None
        manager_b._background_executor.shutdown(wait=True)
        manager_b._background_executor = ThreadPoolExecutor(max_workers=1)
        blocker_started = threading.Event()
        blocker_release = threading.Event()

        def blocker():
            blocker_started.set()
            self.assertTrue(blocker_release.wait(30))

        blocker_future = manager_b._background_executor.submit(blocker)
        self.assertTrue(blocker_started.wait(30))

        with patch.object(
            manager_b,
            "public",
            return_value={"execution_id": execution_id},
        ):
            manager_b.resume_background(execution_id)

        original_a_lease = manager_a.store.lease
        original_b_lease = manager_b.store.lease
        refresh_lease_acquired = threading.Event()
        worker_attempted_lease = threading.Event()

        @contextmanager
        def held_refresh_lease(active_id):
            if active_id != execution_id:
                with original_a_lease(active_id):
                    yield
                return
            with original_a_lease(active_id):
                refresh_lease_acquired.set()
                self.assertTrue(worker_attempted_lease.wait(30))
                yield

        @contextmanager
        def worker_lease(active_id):
            if (
                active_id == execution_id
                and refresh_lease_acquired.is_set()
                and not worker_attempted_lease.is_set()
            ):
                worker_attempted_lease.set()
                raise ExecutionBusyError("simulated refresh lease handoff")
            with original_b_lease(active_id):
                yield

        refresh_errors = []

        def call_refresh():
            try:
                refresh(manager_a)
            except BaseException as exc:
                refresh_errors.append(exc)

        refresh_thread = threading.Thread(target=call_refresh)
        with (
            patch.object(manager_a.store, "lease", side_effect=held_refresh_lease),
            patch.object(manager_b.store, "lease", side_effect=worker_lease),
        ):
            refresh_thread.start()
            self.assertTrue(refresh_lease_acquired.wait(30))
            blocker_release.set()
            refresh_thread.join(30)

        self.assertEqual(refresh_errors, [])
        worker_future = manager_b._background_futures[execution_id]
        worker_future.result(timeout=30)
        blocker_future.result(timeout=30)
        completed = manager_a.public(execution_id)
        self.assertEqual(completed["execution_status"], "completed")
        self.assertNotIn("background_error", completed)
        self.assertNotIn("background_error_code", completed)

    def create_record_with_durable_failure(self, manager, execution_id):
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["background_error"] = "RuntimeError: durable failure"
        record["background_error_code"] = "execution_failed"
        record["background_error_code_binding"] = _background_error_code_binding(
            record["background_error"],
            record["background_error_code"],
        )
        record["execution_status"] = "partial"
        record["partial"] = True
        manager.store.save(record)
        return record

    def prepare_ownerless_fallback(self, manager, execution_id):
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        with patch.object(
            manager.store,
            "save",
            side_effect=OSError("failure save unavailable"),
        ):
            manager._record_background_failure(
                execution_id,
                RuntimeError("current worker failed"),
                "",
            )
        self.assertIn(execution_id, manager._background_failures)
        return manager.get(execution_id)

    def persist_legacy_record(self, manager, execution_id):
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["output_epoch"] = None
        for phase in record["phases"]:
            phase["output_generation"] = None
        record["worker_owner"] = "a" * 32
        with patch.object(
            execution.storage,
            "_prepare_execution_record_for_save",
            side_effect=lambda value: dict(value),
        ):
            manager.store.save(record)
        return record

    def prepare_recoverable_legacy_background_failure(self, execution_id):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        record = self.persist_legacy_record(manager, execution_id)
        record["worker_scheduled"] = True
        phase = record["phases"][0]
        phase.update(
            {
                "status": "started",
                "attempts": 1,
                "output_generation": None,
                "process_id": 123,
                "process_group_id": 456,
                "process_start_time": "start",
                "process_boot_id": "boot",
                "process_fence_pending": True,
                "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
            }
        )
        manager._refresh_overall_status(record)
        with patch.object(
            execution.storage,
            "_prepare_execution_record_for_save",
            side_effect=lambda value: dict(value),
        ):
            manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("failure save unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("legacy worker failed"), "a" * 32
            )

        fallback = manager._background_failures[execution_id]
        self.assertIn("RuntimeError: legacy worker failed", fallback.message)
        self.assertEqual(fallback.code, "execution_failed")
        self.assertIsNone(fallback.output_epoch)
        return manager

    def prepare_cross_manager_legacy_fallback(self, execution_id):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        record = self.persist_legacy_record(manager_a, execution_id)
        record["worker_scheduled"] = True
        phase = record["phases"][0]
        phase.update(
            {
                "status": "started",
                "attempts": 1,
                "output_generation": None,
                "process_id": 123,
                "process_group_id": 456,
                "process_start_time": "start",
                "process_boot_id": "boot",
                "process_fence_pending": True,
                "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
            }
        )
        manager_a._refresh_overall_status(record)
        with patch.object(
            execution.storage,
            "_prepare_execution_record_for_save",
            side_effect=lambda value: dict(value),
        ):
            manager_a.store.save(record)

        with patch.object(
            manager_a.store, "save", side_effect=OSError("failure save unavailable")
        ):
            manager_a._record_background_failure(
                execution_id, RuntimeError("legacy worker failed"), "a" * 32
            )

        fallback = manager_a._background_failures[execution_id]
        self.assertIn("RuntimeError: legacy worker failed", fallback.message)
        self.assertEqual(fallback.code, "execution_failed")
        self.assertIsNone(fallback.output_epoch)
        return manager_a, manager_b

    def test_start_releases_checkpoint_reservation_when_save_fails(self):
        manager = self.manager(Runner())
        initial_id = "initial-save-failure"
        initial_reservation = manager.store._reservation_path(initial_id)
        with patch.object(
            manager.store, "save", side_effect=OSError("initial save failed")
        ):
            with self.assertRaisesRegex(OSError, "initial save failed"):
                manager.start(
                    [self.phase("initial", "initial")], execution_id=initial_id
                )
        self.assertFalse(initial_reservation.exists())

        started_id = "started-save-failure"
        started_reservation = manager.store._reservation_path(started_id)
        original_save = manager.store.save
        save_calls = 0

        def fail_started_save(record, **kwargs):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 2:
                raise OSError("started save failed")
            return original_save(record, **kwargs)

        with patch.object(manager.store, "save", side_effect=fail_started_save):
            with self.assertRaisesRegex(OSError, "started save failed"):
                manager.start(
                    [self.phase("started", "started")], execution_id=started_id
                )
        self.assertFalse(started_reservation.exists())

    def test_start_releases_checkpoint_reservation_when_second_reservation_fails(self):
        manager = self.manager(Runner())
        execution_id = "second-reservation-failure"
        reservation = manager.store._reservation_path(execution_id)
        original_reserve = manager.store.reserve_checkpoint
        original_release = manager.store.release_checkpoint
        reserve_calls = []
        release_calls = []

        def fail_second_reservation(execution_id, reserved_bytes):
            reserve_calls.append(execution_id)
            if len(reserve_calls) == 1:
                return original_reserve(execution_id, reserved_bytes)
            raise execution.ExecutionQuotaError("second reservation failed")

        def record_release(execution_id):
            release_calls.append(execution_id)
            return original_release(execution_id)

        with (
            patch.object(
                manager.store,
                "reserve_checkpoint",
                side_effect=fail_second_reservation,
            ),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=record_release,
            ),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionQuotaError, "second reservation failed"
            ):
                manager.start([self.phase("phase", "phase")], execution_id=execution_id)

        self.assertEqual(reserve_calls, [execution_id, execution_id])
        self.assertEqual(release_calls, [execution_id])
        self.assertFalse(reservation.exists())

    def test_cancellation_before_phase_start_releases_checkpoint_reservation(self):
        manager = self.manager()
        execution_id = "cancel-before-phase"
        with manager._create_and_lease(
            [self.phase("first", "first")],
            execution_id,
            "",
            "safe",
            None,
            None,
            None,
            reserve_first_phase=True,
        ):
            pass

        reservation = manager.store._reservation_path(execution_id)
        self.assertTrue(reservation.exists())
        cancellation_event = threading.Event()
        cancellation_event.set()
        with manager.store.lease(execution_id):
            record = manager.store.load(execution_id, recover=False)
            result = manager._run(
                record,
                retry_failed=False,
                confirm_unsafe=False,
                output_handler=None,
                cancellation_event=cancellation_event,
            )

        self.assertEqual(result["execution_status"], "interrupted")
        self.assertEqual(result["phases"][0]["status"], "interrupted")
        self.assertFalse(reservation.exists())

    def test_cancellation_during_failed_retry_preserves_retry_gate(self):
        attempts = {"phase": 0}

        def fail_then_succeed(*_args):
            attempts["phase"] += 1
            if attempts["phase"] == 1:
                return "first attempt failed", 1, False, 19, False
            return "retry succeeded", 0, False, 14, False

        runner = Runner({"phase": fail_then_succeed})
        manager = self.manager(runner)
        initial = manager.start(
            [self.phase("phase", "phase")], execution_id="cancelled-retry"
        )
        original_error = initial["phases"][0]["error"]
        cancellation_event = threading.Event()
        cancellation_event.set()

        with manager.store.lease("cancelled-retry"):
            record = manager.store.load("cancelled-retry", recover=False)
            cancelled = manager._run(
                record,
                retry_failed=True,
                confirm_unsafe=False,
                output_handler=None,
                cancellation_event=cancellation_event,
            )

        self.assertEqual(cancelled["phases"][0]["status"], "failed")
        self.assertEqual(cancelled["phases"][0]["error"], original_error)
        self.assertEqual(cancelled["phases"][0]["events"][-1]["status"], "interrupted")
        self.assertEqual(attempts["phase"], 1)

        ordinary_resume = manager.resume("cancelled-retry")
        self.assertEqual(ordinary_resume["phases"][0]["attempts"], 1)
        self.assertEqual(attempts["phase"], 1)
        retried = manager.resume("cancelled-retry", retry_failed=True)
        self.assertEqual(retried["execution_status"], "completed")
        self.assertEqual(attempts["phase"], 2)

    def test_cancelled_command_is_checkpointed_as_interrupted(self):
        runner = Runner(
            {
                "cancelled": BoundedCommandResult(
                    "partial output", 130, False, 14, False, cancelled=True
                )
            }
        )
        manager = self.manager(runner)

        result = manager.start(
            [self.phase("cancelled", "cancelled")],
            execution_id="cancelled-command",
        )

        self.assertEqual(result["phases"][0]["status"], "interrupted")
        self.assertTrue(result["phases"][0]["result"]["cancelled"])
        self.assertEqual(result["phases"][0]["error"], "phase cancelled by request")

    def test_background_failure_is_persisted_and_exposed_in_public_lists(self):
        manager = self.manager(Runner({"explode": RuntimeError("runner exploded")}))
        self.addCleanup(manager.shutdown, 1)
        execution_id = "failed-background"
        manager.create([self.phase("explode", "explode")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        manager._record_background_failure(
            "failed-background", RuntimeError("runner exploded"), "a" * 32
        )

        public = manager.public("failed-background")
        listed = manager.list_public()[0]
        self.assertNotIn("failed-background", manager._background_failures)
        self.assertIn("RuntimeError: runner exploded", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertEqual(public["execution_status"], "partial")
        persisted = manager.store.load("failed-background", recover=False)
        self.assertEqual(
            persisted["background_error_code_binding"],
            _background_error_code_binding(
                persisted["background_error"], persisted["background_error_code"]
            ),
        )
        self.assertIn("RuntimeError: runner exploded", listed["background_error"])
        self.assertEqual(listed["background_error_code"], "execution_failed")
        self.assertEqual(
            manager.store._compact_listing_record(
                manager.store.load("failed-background", recover=False)
            )["background_error"],
            public["background_error"],
        )
        self.assertEqual(
            manager.store._compact_listing_record(
                manager.store.load("failed-background", recover=False)
            )["background_error_code"],
            public["background_error_code"],
        )

    def test_background_failure_does_not_overlay_recreated_execution(self):
        manager = self.manager()
        execution_id = "recreated-background-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        manager._record_background_failure(
            execution_id, RuntimeError("worker failed"), "a" * 32
        )
        self.assertNotIn(execution_id, manager._background_failures)

        with tempfile.TemporaryDirectory() as archive_directory:
            retired = manager.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "reused-execution.tar"),
                dry_run=False,
            )
            self.assertEqual(retired["status"], "ok")

        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        recreated = manager.public(execution_id)
        self.assertEqual(recreated["execution_status"], "pending")
        self.assertNotIn("background_error", recreated)
        self.assertNotIn("background_error_code", recreated)
        self.assertNotIn(execution_id, manager._background_failures)

    def test_post_replacement_background_failure_does_not_overlay_reuse(self):
        manager = self.manager()
        execution_id = "post-replacement-background-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        original_save = manager.store.save

        def save_then_raise(saved_record, **kwargs):
            original_save(saved_record, **kwargs)
            raise OSError("directory sync failed")

        with patch.object(manager.store, "save", side_effect=save_then_raise):
            manager._record_background_failure(
                execution_id, RuntimeError("worker failed"), "a" * 32
            )

        persisted = manager.store.load(execution_id, recover=False)
        self.assertIn("RuntimeError: worker failed", persisted["background_error"])
        self.assertEqual(persisted["background_error_code"], "execution_failed")
        self.assertEqual(
            persisted["background_error_code_binding"],
            _background_error_code_binding(
                persisted["background_error"], persisted["background_error_code"]
            ),
        )
        self.assertNotIn(execution_id, manager._background_failures)

        with tempfile.TemporaryDirectory() as archive_directory:
            retired = manager.retire(
                [execution_id],
                archive_path=str(
                    Path(archive_directory) / "post-replacement-reuse.tar"
                ),
                dry_run=False,
            )
            self.assertEqual(retired["status"], "ok")

        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        recreated = manager.public(execution_id)
        self.assertEqual(recreated["execution_status"], "pending")
        self.assertNotIn("background_error", recreated)
        self.assertNotIn("background_error_code", recreated)
        self.assertNotIn(execution_id, manager._background_failures)

    def test_fresh_record_creation_clears_stale_background_overlay(self):
        manager = self.manager()
        execution_id = "fresh-record-clears-overlay"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        manager._background_failures[execution_id] = (
            execution.records.BackgroundFailure(
                "old worker failure",
                "execution_failed",
                "a" * 32,
                record["output_epoch"],
                _background_failure_worker_generation(record),
            )
        )

        with tempfile.TemporaryDirectory() as archive_directory:
            retired = manager.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "fresh-record.tar"),
                dry_run=False,
            )
            self.assertEqual(retired["status"], "ok")
        self.assertIn(execution_id, manager._background_failures)

        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        self.assertNotIn(execution_id, manager._background_failures)
        recreated = manager.public(execution_id)
        self.assertNotIn("background_error", recreated)
        self.assertNotIn("background_error_code", recreated)

    def test_stale_background_overlay_is_cleared_after_cross_manager_reuse(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "cross-manager-reuse"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        original_load = manager_a.store.load
        original_save = manager_a.store.save
        load_calls = 0

        def fail_verification_load(active_id, **kwargs):
            nonlocal load_calls
            load_calls += 1
            if load_calls == 1:
                return original_load(active_id, **kwargs)
            raise OSError("record unavailable")

        def save_then_raise(saved_record, **kwargs):
            original_save(saved_record, **kwargs)
            raise OSError("directory sync failed")

        with (
            patch.object(manager_a.store, "load", side_effect=fail_verification_load),
            patch.object(manager_a.store, "save", side_effect=save_then_raise),
        ):
            manager_a._record_background_failure(
                execution_id, RuntimeError("first failure"), "a" * 32
            )

        stale_failure = manager_a._background_failures[execution_id]
        self.assertEqual(stale_failure.output_epoch, record["output_epoch"])
        with tempfile.TemporaryDirectory() as archive_directory:
            retired = manager_b.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "cross-manager-reuse.tar"),
                dry_run=False,
            )
            self.assertEqual(retired["status"], "ok")
        manager_b.create([self.phase("phase", "phase")], execution_id=execution_id)
        self.assertNotEqual(
            manager_b.get(execution_id)["output_epoch"],
            stale_failure.output_epoch,
        )

        listed = manager_a.list_public()[0]
        self.assertEqual(listed["execution_id"], execution_id)
        self.assertEqual(listed["execution_status"], "pending")
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertNotIn(execution_id, manager_a._background_failures)

        manager_a._background_failures[execution_id] = stale_failure
        public = manager_a.public(execution_id)
        self.assertEqual(public["execution_status"], "pending")
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_stale_background_overlay_is_cleared_after_cross_manager_resume(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "cross-manager-resume"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)

        with patch.object(
            manager_a.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager_a._record_background_failure(
                execution_id, RuntimeError("first failure"), "a" * 32
            )

        stale_failure = manager_a._background_failures[execution_id]
        self.assertEqual(stale_failure.owner_token, "a" * 32)
        self.assertEqual(stale_failure.output_epoch, record["output_epoch"])
        self.assertIn(
            "first failure",
            manager_a.public(execution_id)["background_error"],
        )

        completed = manager_b.resume(execution_id)
        self.assertEqual(completed["execution_status"], "completed")
        self.assertNotIn("background_error", completed)
        persisted = manager_b.get(execution_id)
        self.assertNotIn("worker_owner", persisted)
        self.assertNotIn("background_error", persisted)

        listed = manager_a.list_public()[0]
        self.assertEqual(listed["execution_id"], execution_id)
        self.assertEqual(listed["execution_status"], "completed")
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertNotIn(execution_id, manager_a._background_failures)

        manager_a._background_failures[execution_id] = stale_failure
        public = manager_a.public(execution_id)
        self.assertEqual(public["execution_status"], "completed")
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_unexpected_background_worker_exception_is_persisted(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)

        worker_started = threading.Event()
        release_worker = threading.Event()

        def unexpected_worker_failure(*args, **kwargs):
            worker_started.set()
            release_worker.wait(timeout=30)
            raise RuntimeError("unexpected worker failure")

        with patch.object(manager, "_run", side_effect=unexpected_worker_failure):
            started = manager.start_background(
                [self.phase("phase", "phase")],
                execution_id="unexpected-worker-failure",
            )
            self.assertTrue(worker_started.wait(timeout=30))
            future = manager._background_futures[started["execution_id"]]
            release_worker.set()
            with self.assertRaisesRegex(RuntimeError, "unexpected worker failure"):
                future.result(timeout=30)

        deadline = time.monotonic() + 30
        while (
            started["execution_id"] in manager._background_futures
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        self.assertNotIn(started["execution_id"], manager._background_futures)
        result = manager.public(started["execution_id"])
        self.assertEqual(result["execution_status"], "partial")
        self.assertIn(
            "RuntimeError: unexpected worker failure", result["background_error"]
        )

    def test_background_key_error_is_not_classified_as_missing_execution(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        manager.create(
            [self.phase("phase", "phase")],
            execution_id="background-key-error",
        )

        manager._record_background_failure(
            "background-key-error", KeyError("unexpected key"), ""
        )

        persisted = manager.get("background-key-error")
        self.assertIn("KeyError: 'unexpected key'", persisted["background_error"])
        self.assertEqual(persisted["background_error_code"], "execution_failed")

    def test_background_phase_not_found_retains_typed_error_code(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        manager.create(
            [self.phase("phase", "phase")],
            execution_id="background-phase-not-found",
        )

        manager._record_background_failure(
            "background-phase-not-found",
            execution.ExecutionPhaseNotFoundError("phase"),
            "",
        )

        persisted = manager.get("background-phase-not-found")
        self.assertEqual(persisted["background_error_code"], "phase_not_found")

    def test_start_background_releases_reservation_when_worker_reservation_fails(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        state_dir = Path(directory.name)
        runner = Runner()
        manager = PhaseExecutionManager(state_dir, command_runner=runner)
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-second-reservation-failure"
        reservation = manager.store._reservation_path(execution_id)
        original_reserve = manager.store.reserve_checkpoint
        original_release = manager.store.release_checkpoint
        original_record_failure = manager._record_background_failure
        reserve_calls = []
        release_calls = []
        failure_owner_tokens = []

        def fail_second_reservation(active_id, reserved_bytes):
            reserve_calls.append(active_id)
            if len(reserve_calls) == 1:
                return original_reserve(active_id, reserved_bytes)
            raise execution.ExecutionQuotaError("second reservation failed")

        def record_release(active_id):
            release_calls.append(active_id)
            return original_release(active_id)

        def capture_failure_owner(active_id, exc, owner_token, **kwargs):
            failure_owner_tokens.append(owner_token)
            return original_record_failure(active_id, exc, owner_token, **kwargs)

        with (
            patch.object(
                manager.store,
                "reserve_checkpoint",
                side_effect=fail_second_reservation,
            ),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=record_release,
            ),
            patch.object(
                manager,
                "_record_background_failure",
                side_effect=capture_failure_owner,
            ),
        ):
            started = manager.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )
            future = manager._background_futures[started["execution_id"]]
            with self.assertRaisesRegex(
                execution.ExecutionQuotaError, "second reservation failed"
            ):
                future.result(timeout=30)

        deadline = time.monotonic() + 30
        while (
            execution_id in manager._background_futures and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        self.assertEqual(reserve_calls, [execution_id, execution_id])
        self.assertEqual(release_calls, [execution_id])
        self.assertFalse(reservation.exists())
        self.assertEqual(runner.calls, [])
        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        result = manager.public(execution_id)
        self.assertIn(
            "ExecutionQuotaError: second reservation failed", result["background_error"]
        )
        self.assertEqual(result["background_error_code"], "quota_exceeded")
        self.assertFalse(result["execution_in_progress"])
        self.assertFalse(persisted["phases"][0]["process_fence_pending"])
        retirement = manager.retire([execution_id])
        self.assertTrue(retirement["items"][0]["eligible"])

        restarted = PhaseExecutionManager(state_dir, command_runner=Runner())
        self.addCleanup(restarted.shutdown, 1)
        restarted_result = restarted.public(execution_id)
        self.assertIn(
            "ExecutionQuotaError: second reservation failed",
            restarted_result["background_error"],
        )
        self.assertEqual(restarted_result["background_error_code"], "quota_exceeded")
        self.assertFalse(restarted_result["execution_in_progress"])
        self.assertTrue(restarted.retire([execution_id])["items"][0]["eligible"])

        replacement_owner = "b" * 32
        persisted = restarted.store._read_record(execution_id)
        persisted["worker_owner"] = replacement_owner
        restarted.store.save(persisted)
        self.assertNotIn("worker_scheduled", persisted)

        restarted._record_background_failure(
            execution_id, RuntimeError("stale owner"), failure_owner_tokens[0]
        )
        protected = restarted.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", protected)
        self.assertEqual(protected["worker_owner"], replacement_owner)
        self.assertIn(
            "ExecutionQuotaError: second reservation failed",
            protected["background_error"],
        )
        retirement = restarted.retire([execution_id])
        self.assertFalse(retirement["items"][0]["eligible"])
        self.assertEqual(
            retirement["items"][0]["reason"], "execution is started or fence-pending"
        )

    def test_start_background_worker_may_start_before_submit_returns(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-worker-starts-before-submit-returns"
        reservation = manager.store._reservation_path(execution_id)
        scheduled_on_submit = []

        def submit_immediate(work, *args, **kwargs):
            scheduled_on_submit.append(
                manager.store._read_record(execution_id).get("worker_scheduled")
            )
            future = Future()
            try:
                future.set_result(work())
            except BaseException as exc:
                future.set_exception(exc)
            return future

        with patch.object(
            manager._background_executor, "submit", side_effect=submit_immediate
        ):
            result = manager.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )

        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(result["phases"][0]["status"], "completed")
        self.assertEqual(scheduled_on_submit, [True])
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))
        self.assertFalse(reservation.exists())
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))
        self.assertNotIn(execution_id, manager._active_cancellations)

    def test_background_worker_persists_marker_removal_before_running(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-marker-before-run"

        def fail_after_marker_removal(record, **kwargs):
            self.assertNotIn(
                "worker_scheduled", manager.store._read_record(execution_id)
            )
            raise RuntimeError("worker failed before phase execution")

        with patch.object(manager, "_run", side_effect=fail_after_marker_removal):
            started = manager.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )
            future = manager._background_futures[started["execution_id"]]
            with self.assertRaisesRegex(
                RuntimeError, "worker failed before phase execution"
            ):
                future.result(timeout=30)

        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_resume_persists_marker_before_submission(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-resume-marker-before-submit"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        scheduled_on_submit = []
        retirement_previews = []

        def submit_immediate(work, *args, **kwargs):
            scheduled_on_submit.append(
                manager.store._read_record(execution_id).get("worker_scheduled")
            )
            retirement_previews.append(
                manager.retire(
                    [execution_id], archive_path=str(archive_path), dry_run=False
                )
            )
            future = Future()
            try:
                future.set_result(work())
            except BaseException as exc:
                future.set_exception(exc)
            return future

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "resume-marker.tar"
            with patch.object(
                manager._background_executor, "submit", side_effect=submit_immediate
            ):
                result = manager.resume_background(execution_id)

        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(scheduled_on_submit, [True])
        self.assertEqual(retirement_previews[0]["status"], "refused")
        self.assertIn(
            "started or fence-pending", retirement_previews[0]["items"][0]["reason"]
        )
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_resume_rechecks_retirement_after_scheduling_slot(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        store = manager.store
        execution_id = "background-resume-retirement-race"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        original_lease = store.lease
        journal_created = False

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "retirement-race.tar"

            @contextmanager
            def lease_with_retirement_race(active_id):
                nonlocal journal_created
                if active_id == execution_id and not journal_created:
                    journal_created = True
                    archive_path.touch()
                    store._write_retirement_journal(execution_id, archive_path)
                with original_lease(active_id):
                    yield

            with (
                patch.object(store, "lease", new=lease_with_retirement_race),
                patch.object(
                    manager._background_executor,
                    "submit",
                    side_effect=AssertionError("worker must not be submitted"),
                ) as submit,
            ):
                with self.assertRaisesRegex(ValueError, "pending retirement"):
                    manager.resume_background(execution_id)

        submit.assert_not_called()
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_resume_rechecks_shutdown_after_marker_reservation(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-resume-shutdown-race"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        original_save = manager.store.save

        def save_then_close(record):
            original_save(record)
            if record.get("worker_scheduled") is True:
                manager._closing = True

        with patch.object(manager.store, "save", side_effect=save_then_close):
            with self.assertRaisesRegex(RuntimeError, "shutting down"):
                manager.resume_background(execution_id)

        manager._closing = False
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_synchronous_resume_is_rejected_during_background_handoff(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-resume-synchronous-race"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        run_calls = []

        def fail_run(*args, **kwargs):
            run_calls.append((args, kwargs))
            raise AssertionError("synchronous resume executed during handoff")

        def submit_then_resume(worker):
            self.assertTrue(callable(worker))
            with self.assertRaises(ExecutionBusyError):
                manager.resume(execution_id)
            raise RuntimeError("stop background submission")

        with patch.object(manager, "_run", side_effect=fail_run):
            with patch.object(
                manager._background_executor, "submit", side_effect=submit_then_resume
            ):
                with self.assertRaisesRegex(RuntimeError, "stop background submission"):
                    manager.resume_background(execution_id)

        self.assertEqual(run_calls, [])
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_resume_rechecks_active_slot_after_marker_reservation(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-resume-active-race"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        original_save = manager.store.save
        replacement_event = threading.Event()

        def save_then_replace(record):
            original_save(record)
            if record.get("worker_scheduled") is True:
                with manager._active_lock:
                    manager._active_cancellations[execution_id] = replacement_event

        with patch.object(manager.store, "save", side_effect=save_then_replace):
            with self.assertRaises(ExecutionBusyError):
                manager.resume_background(execution_id)

        self.assertIs(manager._active_cancellations[execution_id], replacement_event)
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )
        self.assertFalse(manager.retire([execution_id])["items"][0]["eligible"])
        owner_token = manager.store._read_record(execution_id)["worker_owner"]
        manager._release_unsubmitted_background(
            execution_id,
            replacement_event,
            clear_marker=True,
            owner_token=owner_token,
        )
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_resume_rechecks_capacity_after_marker_reservation(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-resume-capacity-race"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        original_save = manager.store.save

        def save_then_fill(record):
            original_save(record)
            if record.get("worker_scheduled") is True:
                manager._background_futures = {
                    f"queued-{index}": object()
                    for index in range(execution.MAX_BACKGROUND_EXECUTIONS)
                }

        with patch.object(manager.store, "save", side_effect=save_then_fill):
            with self.assertRaisesRegex(ExecutionBusyError, "capacity is full"):
                manager.resume_background(execution_id)

        manager._background_futures.clear()
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_start_background_rechecks_slot_state_during_handoff(self):
        cases = {
            "closing": (
                lambda manager, execution_id: setattr(manager, "_closing", True),
                RuntimeError,
                "shutting down",
            ),
            "active": (
                lambda manager, execution_id: manager._active_cancellations.update(
                    {execution_id: execution._BackgroundCancellation("a" * 32)}
                ),
                ExecutionBusyError,
                "already active",
            ),
            "capacity": (
                lambda manager, execution_id: manager._background_futures.update(
                    {
                        f"queued-{index}": Future()
                        for index in range(execution.MAX_BACKGROUND_EXECUTIONS)
                    }
                ),
                ExecutionBusyError,
                "capacity is full",
            ),
        }

        for label, (mutate, expected_error, expected_message) in cases.items():
            with self.subTest(label=label):
                manager = self.manager()
                execution_id = f"start-background-{label}-race"
                manager.create(
                    [self.phase("phase", "phase")], execution_id=execution_id
                )

                def generate_owner(mutate=mutate):
                    mutate(manager, execution_id)
                    return SimpleNamespace(hex="a" * 32)

                with patch.object(execution.uuid, "uuid4", side_effect=generate_owner):
                    with self.assertRaisesRegex(expected_error, expected_message):
                        manager._submit_background(
                            execution_id,
                            resume=False,
                            options={},
                        )

                manager._closing = False
                manager._active_cancellations.pop(execution_id, None)
                manager._background_futures.clear()

    def test_clear_worker_scheduled_is_a_noop_without_a_marker(self):
        manager = self.manager()
        execution_id = "clear-worker-scheduled-without-marker"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        manager._clear_worker_scheduled(execution_id)

        record = manager.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", record)
        self.assertNotIn("worker_owner", record)

    def test_retirement_waits_for_background_resume_admission(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "retirement-background-resume-admission"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        original_reserve = manager._reserve_background_resume
        reserve_entered = threading.Event()
        reserve_release = threading.Event()
        queued_future = Future()
        resume_errors = []
        retirement_errors = []
        retirement_results = []

        def reserve_then_block(active_id, cancellation_event, owner_token):
            original_reserve(active_id, cancellation_event, owner_token)
            reserve_entered.set()
            self.assertTrue(reserve_release.wait(timeout=2))

        def run_resume():
            try:
                manager.resume_background(execution_id)
            except BaseException as exc:
                resume_errors.append(exc)

        def run_retirement():
            try:
                retirement_results.append(manager.retire([execution_id]))
            except BaseException as exc:
                retirement_errors.append(exc)

        def queue_worker(worker):
            self.assertTrue(callable(worker))
            return queued_future

        with (
            patch.object(
                manager,
                "_reserve_background_resume",
                side_effect=reserve_then_block,
            ),
            patch.object(
                manager._background_executor, "submit", side_effect=queue_worker
            ),
        ):
            resume_thread = threading.Thread(target=run_resume)
            resume_thread.start()
            self.assertTrue(reserve_entered.wait(timeout=2))

            retirement_thread = threading.Thread(target=run_retirement)
            retirement_thread.start()
            retirement_thread.join(timeout=0.1)
            self.assertTrue(retirement_thread.is_alive())

            reserve_release.set()
            resume_thread.join(timeout=2)
            self.assertFalse(resume_thread.is_alive())
            retirement_thread.join(timeout=2)
            self.assertFalse(retirement_thread.is_alive())

        self.assertEqual(resume_errors, [])
        self.assertEqual(retirement_errors, [])
        self.assertEqual(len(retirement_results), 1)
        item = retirement_results[0]["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "execution is started or fence-pending")
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )

        queued_future.set_result(None)
        self.assertNotIn(execution_id, manager._active_cancellations)
        manager._clear_worker_scheduled(execution_id)

    def test_background_failure_persistence_clears_worker_scheduling_marker(self):
        manager = self.manager()
        execution_id = "background-failure-marker"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        manager._record_background_failure(
            execution_id, RuntimeError("background failed"), "a" * 32
        )

        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))
        self.assertNotIn("worker_owner", manager.store._read_record(execution_id))
        self.assertIn(
            "background failed",
            manager.store._read_record(execution_id)["background_error"],
        )
        self.assertEqual(
            manager.store._read_record(execution_id)["background_error_code"],
            "execution_failed",
        )
        self.assertTrue(manager.retire([execution_id])["items"][0]["eligible"])

    def test_background_failure_clears_verified_owner_without_marker(self):
        manager = self.manager()
        execution_id = "background-failure-owner-without-marker"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        manager._record_background_failure(
            execution_id, RuntimeError("worker failed"), "a" * 32
        )

        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertEqual(persisted["background_error_code"], "execution_failed")
        self.assertTrue(manager.retire([execution_id])["items"][0]["eligible"])

    def test_background_failure_preserves_active_lease(self):
        manager = self.manager()
        execution_id = "background-failure-active-lease"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with manager.store.lease(execution_id):
            manager._record_background_failure(
                execution_id, RuntimeError("worker failed"), "a" * 32
            )
            retirement = manager.retire([execution_id])
            self.assertFalse(retirement["items"][0]["eligible"])
            self.assertEqual(
                retirement["items"][0]["reason"], "execution has an active lease"
            )

        persisted = manager.store._read_record(execution_id)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertNotIn("background_error", persisted)
        retirement = manager.retire([execution_id])
        self.assertFalse(retirement["items"][0]["eligible"])
        self.assertEqual(
            retirement["items"][0]["reason"], "execution is started or fence-pending"
        )

    def test_lease_held_background_failure_does_not_reacquire_lease(self):
        manager = self.manager()
        execution_id = "background-failure-lease-held"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with manager.store.lease(execution_id):
            with patch.object(
                manager.store,
                "lease",
                side_effect=AssertionError("failure recording reacquired lease"),
            ):
                manager._record_background_failure(
                    execution_id,
                    RuntimeError("worker failed"),
                    "a" * 32,
                    lease_held=True,
                )

        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_owner", persisted)
        self.assertIn("worker failed", persisted["background_error"])
        self.assertEqual(persisted["background_error_code"], "execution_failed")
        self.assertTrue(manager.retire([execution_id])["items"][0]["eligible"])

    def test_background_failure_persists_before_cross_manager_refresh(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "background-failure-cross-manager-refresh"
        refreshes_during_worker = []

        def fail_after_marker_removal(record, **kwargs):
            self.assertNotIn(
                "worker_scheduled", manager_a.store._read_record(execution_id)
            )
            refreshes_during_worker.append(manager_b.public(execution_id))
            raise RuntimeError("worker failed before phase execution")

        with patch.object(manager_a, "_run", side_effect=fail_after_marker_removal):
            started = manager_a.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )
            future = manager_a._background_futures[started["execution_id"]]
            with self.assertRaisesRegex(
                RuntimeError, "worker failed before phase execution"
            ):
                future.result(timeout=30)

        self.assertEqual(len(refreshes_during_worker), 1)
        active_refresh = refreshes_during_worker[0]
        self.assertTrue(active_refresh["execution_in_progress"])
        self.assertFalse(active_refresh["resume"]["available"])
        self.assertNotIn("background_error", active_refresh)
        self.assertNotIn("background_error_code", active_refresh)

        persisted = manager_b.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertIn(
            "worker failed before phase execution", persisted["background_error"]
        )
        self.assertEqual(persisted["background_error_code"], "execution_failed")

        completed_refresh = manager_b.public(execution_id)
        self.assertFalse(completed_refresh["execution_in_progress"])
        self.assertTrue(completed_refresh["resume"]["available"])
        self.assertIn(
            "worker failed before phase execution",
            completed_refresh["background_error"],
        )
        self.assertEqual(completed_refresh["background_error_code"], "execution_failed")
        self.assertTrue(manager_b.retire([execution_id])["items"][0]["eligible"])

    def test_background_done_callback_does_not_reacquire_lease_after_handled_failure(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "handled-failure-done-callback"
        original_lease = manager.store.lease
        lease_calls = []

        @contextmanager
        def counted_lease(active_id):
            lease_calls.append(active_id)
            with original_lease(active_id):
                yield

        with (
            patch.object(manager.store, "lease", side_effect=counted_lease),
            patch.object(
                manager,
                "_run",
                side_effect=RuntimeError("worker failed before phase execution"),
            ),
        ):
            started = manager.start_background(
                [self.phase("phase", "phase")],
                execution_id=execution_id,
            )
            future = manager._background_futures[started["execution_id"]]
            with self.assertRaisesRegex(
                RuntimeError, "worker failed before phase execution"
            ):
                future.result(timeout=30)

        deadline = time.monotonic() + 30
        while execution_id in manager._background_futures:
            self.assertLess(time.monotonic(), deadline)
            time.sleep(0.01)

        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertIn(
            "worker failed before phase execution", persisted["background_error"]
        )
        self.assertEqual(lease_calls, [execution_id, execution_id])

    def test_background_done_callback_retries_after_transient_load_failure(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "transient-load-failure-done-callback"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        owner_token = "a" * 32
        record["worker_owner"] = owner_token
        manager.store.save(record)

        original_load = manager.store.load
        load_calls = []

        def load_with_transient_failure(*args, **kwargs):
            load_calls.append(args)
            if len(load_calls) == 1:
                raise OSError("transient load failure")
            return original_load(*args, **kwargs)

        with (
            patch.object(
                manager.store, "load", side_effect=load_with_transient_failure
            ),
        ):
            handled = manager._record_background_failure(
                execution_id,
                RuntimeError("worker failed before phase execution"),
                owner_token,
                lease_held=True,
            )

            self.assertFalse(handled)
            future = Future()
            future.set_exception(RuntimeError("worker failed before phase execution"))
            cancellation_event = execution._BackgroundCancellation(owner_token)
            manager._background_futures[execution_id] = future
            manager._active_cancellations[execution_id] = cancellation_event

            manager._finish_background(
                execution_id,
                future,
                cancellation_event,
                failure_recording_handled=handled,
            )

        self.assertEqual(len(load_calls), 2)
        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertIn(
            "worker failed before phase execution", persisted["background_error"]
        )
        self.assertEqual(persisted["background_error_code"], "execution_failed")
        with manager._active_lock:
            self.assertNotIn(execution_id, manager._background_failures)

        public = manager.public(execution_id)
        self.assertFalse(public["execution_in_progress"])
        self.assertTrue(public["resume"]["available"])
        self.assertIn(
            "worker failed before phase execution", public["background_error"]
        )
        self.assertEqual(public["background_error_code"], "execution_failed")

    def test_background_failure_preserves_uncertain_process_fence(self):
        manager = self.manager()
        execution_id = "background-failure-process-fence"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        record["execution_status"] = "interrupted"
        record["partial"] = True
        phase = record["phases"][0]
        phase.update(
            {
                "status": "interrupted",
                "attempts": 1,
                "output_generation": 1,
                "process_fence_pending": True,
            }
        )
        manager.store.save(record)

        manager._record_background_failure(
            execution_id, RuntimeError("worker failed"), "a" * 32
        )

        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_owner", persisted)
        self.assertTrue(persisted["phases"][0]["process_fence_pending"])
        retirement = manager.retire([execution_id])
        self.assertFalse(retirement["items"][0]["eligible"])
        self.assertEqual(
            retirement["items"][0]["reason"], "execution is started or fence-pending"
        )

    def test_background_failure_requires_worker_owner_match(self):
        manager = self.manager()
        execution_id = "background-failure-owner-mismatch"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        manager._record_background_failure(
            execution_id, RuntimeError("other manager"), "b" * 32
        )

        persisted = manager.store._read_record(execution_id)
        self.assertTrue(persisted["worker_scheduled"])
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertNotIn("background_error", persisted)
        self.assertNotIn("background_error_code", persisted)
        self.assertFalse(manager.retire([execution_id])["items"][0]["eligible"])

    def test_background_failure_accepts_legacy_empty_owner_without_marker(self):
        manager = self.manager()
        execution_id = "background-failure-legacy-owner"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        manager._record_background_failure(
            execution_id, RuntimeError("legacy callback failed"), ""
        )

        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_owner", persisted)
        self.assertIn("legacy callback failed", persisted["background_error"])

    def test_cancelled_before_start_requires_worker_owner_match(self):
        manager = self.manager()
        execution_id = "cancelled-worker-owner-mismatch"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        reservation = manager.store._reservation_path(execution_id)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)
        cancelled_future = Future()
        cancelled_future.cancel()

        manager._finish_background(
            execution_id,
            cancelled_future,
            execution._BackgroundCancellation("b" * 32),
        )

        persisted = manager.store._read_record(execution_id)
        self.assertEqual(persisted["execution_status"], "pending")
        self.assertTrue(persisted["worker_scheduled"])
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertTrue(reservation.exists())

    def test_cancelled_before_start_clears_worker_scheduling_marker(self):
        manager = self.manager()
        execution_id = "cancelled-worker-scheduled"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        cancelled_future = Future()
        cancelled_future.cancel()

        manager._finish_background(
            execution_id,
            cancelled_future,
            execution._BackgroundCancellation("a" * 32),
        )

        persisted = manager.store._read_record(execution_id)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        preview = manager.retire([execution_id])
        self.assertEqual(preview["items"][0]["eligible"], True)

    def test_synchronous_resume_preserves_queued_worker_marker(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "synchronous-resume-queued-worker"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        queued_future = Future()

        with patch.object(
            manager._background_executor, "submit", return_value=queued_future
        ):
            manager.resume_background(execution_id)

        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )
        with self.assertRaisesRegex(ExecutionBusyError, "active or queued"):
            manager.resume(execution_id)
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )
        self.assertFalse(manager.retire([execution_id])["items"][0]["eligible"])

        self.assertTrue(queued_future.cancel())
        self.assertNotIn(execution_id, manager._background_futures)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))
        self.assertTrue(manager.retire([execution_id])["items"][0]["eligible"])

    def test_synchronous_resume_clears_worker_scheduling_marker(self):
        manager = self.manager()
        execution_id = "synchronous-resume-worker-scheduled"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        completed = manager.resume(execution_id)

        self.assertEqual(completed["execution_status"], "completed")
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))
        self.assertNotIn("worker_owner", manager.store._read_record(execution_id))
        preview = manager.retire([execution_id])
        self.assertEqual(preview["items"][0]["eligible"], True)

    def test_resume_background_lease_conflict_clears_slot_and_allows_retry(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "resume-background-lease-conflict"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        with manager.store.lease(execution_id):
            with self.assertRaisesRegex(ExecutionBusyError, "already running"):
                manager.resume_background(execution_id)
            self.assertNotIn(execution_id, manager._active_cancellations)
            self.assertNotIn(
                "worker_scheduled", manager.store._read_record(execution_id)
            )

        manager.resume_background(execution_id)
        manager._background_futures[execution_id].result(timeout=2)
        manager.shutdown(1)
        self.assertEqual(manager.public(execution_id)["execution_status"], "completed")
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_worker_lease_times_out_after_handoff_window(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        current_time = 0.0
        sleep_count = 0

        def advance_time(_duration):
            nonlocal current_time, sleep_count
            current_time += 1.0
            sleep_count += 1

        def current_monotonic_time():
            return current_time

        with (
            patch.object(
                manager.store,
                "lease",
                side_effect=ExecutionBusyError("lease remains busy"),
            ),
            patch.object(
                execution.scheduling.time,
                "monotonic",
                side_effect=current_monotonic_time,
            ),
            patch.object(execution.scheduling.time, "sleep", side_effect=advance_time),
        ):
            with self.assertRaisesRegex(ExecutionBusyError, "lease remains busy"):
                with manager._background_worker_lease("worker-lease-timeout"):
                    pass

        self.assertEqual(sleep_count, 30)

    def test_background_worker_lease_checks_cancelled_before_first_attempt(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        cancellation_event = threading.Event()
        cancellation_event.set()

        with patch.object(
            manager.store,
            "lease",
            side_effect=AssertionError("lease should not be attempted"),
        ):
            with self.assertRaisesRegex(
                ExecutionBusyError, "execution lease handoff was cancelled"
            ):
                with manager._background_worker_lease(
                    "worker-lease-already-cancelled",
                    cancellation_event,
                ):
                    pass

    def test_background_worker_lease_aborts_immediately_when_cancelled(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        cancellation_event = threading.Event()
        lease_attempts = 0
        sleep_count = 0

        @contextmanager
        def busy_then_cancelled(active_id):
            nonlocal lease_attempts
            lease_attempts += 1
            cancellation_event.set()
            raise ExecutionBusyError("lease remains busy")

        def count_sleep(_duration):
            nonlocal sleep_count
            sleep_count += 1

        with (
            patch.object(manager.store, "lease", side_effect=busy_then_cancelled),
            patch.object(execution.scheduling.time, "sleep", side_effect=count_sleep),
        ):
            with self.assertRaisesRegex(
                ExecutionBusyError, "execution lease handoff was cancelled"
            ):
                with manager._background_worker_lease(
                    "worker-lease-cancelled",
                    cancellation_event,
                ):
                    pass

        self.assertEqual(lease_attempts, 1)
        self.assertEqual(sleep_count, 0)

    def test_shutdown_cancels_worker_waiting_for_cross_manager_lease(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "shutdown-cross-manager-lease-handoff"
        owner_token = "b" * 32
        manager_b.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_b.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = owner_token
        manager_b.store.save(record)

        original_lease = manager_b.store.lease
        worker_attempted_lease = threading.Event()
        cleanup_started = threading.Event()
        lease_attempts = 0

        @contextmanager
        def tracked_lease(active_id):
            nonlocal lease_attempts
            if active_id == execution_id:
                lease_attempts += 1
                worker_attempted_lease.set()
                if lease_attempts == 2:
                    cleanup_started.set()
            with original_lease(active_id):
                yield

        shutdown_result = {}

        def call_shutdown():
            shutdown_result["report"] = manager_b.shutdown(0.1)

        with (
            manager_a.store.lease(execution_id),
            patch.object(manager_b.store, "lease", side_effect=tracked_lease),
        ):
            manager_b._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token=owner_token,
            )
            self.assertTrue(worker_attempted_lease.wait(timeout=5))

            shutdown_thread = threading.Thread(target=call_shutdown)
            shutdown_thread.start()
            self.assertTrue(cleanup_started.wait(timeout=30))

        shutdown_thread.join(timeout=30)
        self.assertFalse(shutdown_thread.is_alive())
        report = shutdown_result["report"]
        self.assertEqual(report["unfinished_execution_ids"], [])
        self.assertEqual(report["unfinished_execution_count"], 0)
        self.assertNotIn(execution_id, manager_b._background_futures)
        self.assertNotIn(execution_id, manager_b._active_cancellations)
        persisted = manager_b.store.load(execution_id, recover=False)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)

    def test_unsubmitted_background_cleanup_is_cancellation_slot_owned(self):
        manager = self.manager()
        execution_id = "unsubmitted-background-slot-owner"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        old_cancellation = execution._BackgroundCancellation("a" * 32)
        replacement_cancellation = execution._BackgroundCancellation("a" * 32)
        queued_future = Future()
        manager._active_cancellations[execution_id] = old_cancellation

        manager._active_cancellations[execution_id] = replacement_cancellation
        manager._background_futures[execution_id] = queued_future
        manager._release_unsubmitted_background(
            execution_id,
            old_cancellation,
            clear_marker=True,
            owner_token="a" * 32,
        )

        self.assertIs(
            manager._active_cancellations[execution_id], replacement_cancellation
        )
        self.assertIs(manager._background_futures[execution_id], queued_future)
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )
        self.assertFalse(manager.retire([execution_id])["items"][0]["eligible"])

        del manager._background_futures[execution_id]
        manager._release_unsubmitted_background(
            execution_id,
            replacement_cancellation,
            clear_marker=True,
            owner_token="a" * 32,
        )

        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))
        self.assertTrue(manager.retire([execution_id])["items"][0]["eligible"])

    def test_worker_marker_cleanup_is_owner_owned_across_managers(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "cross-manager-worker-owner"
        queued_future_a = Future()
        queued_future_b = Future()

        with patch.object(
            manager_a._background_executor, "submit", return_value=queued_future_a
        ):
            manager_a.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )
        owner_a = manager_a.store._read_record(execution_id)["worker_owner"]

        with patch.object(
            manager_b._background_executor, "submit", return_value=queued_future_b
        ):
            manager_b.resume_background(execution_id)
        owner_b = manager_b.store._read_record(execution_id)["worker_owner"]
        self.assertNotEqual(owner_a, owner_b)

        manager_a._release_unsubmitted_background(
            execution_id,
            manager_a._active_cancellations[execution_id],
            clear_marker=True,
            owner_token=owner_a,
        )

        persisted = manager_b.store._read_record(execution_id)
        self.assertTrue(persisted["worker_scheduled"])
        self.assertEqual(persisted["worker_owner"], owner_b)
        self.assertFalse(manager_b.retire([execution_id])["items"][0]["eligible"])

        queued_future_a.set_result(None)
        queued_future_b.set_result(None)

    def test_stale_background_worker_exits_when_owner_changes(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "stale-background-worker-owner"
        captured = {}
        queued_future = Future()

        def capture_submit(work, *args, **kwargs):
            captured["work"] = work
            return queued_future

        with patch.object(
            manager._background_executor, "submit", side_effect=capture_submit
        ):
            manager.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )

        record = manager.get(execution_id)
        record["worker_owner"] = "b" * 32
        manager.store.save(record)
        with patch.object(
            manager, "_run", side_effect=AssertionError("stale worker ran")
        ):
            result = captured["work"]()

        self.assertEqual(result["execution_status"], "pending")
        persisted = manager.store._read_record(execution_id)
        self.assertTrue(persisted["worker_scheduled"])
        self.assertEqual(persisted["worker_owner"], "b" * 32)
        queued_future.set_result(None)

    def test_background_worker_owner_remains_durable_during_run(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-worker-owner-lifetime"
        captured = {}
        queued_future = Future()

        def capture_submit(work, *args, **kwargs):
            captured["work"] = work
            return queued_future

        with patch.object(
            manager._background_executor, "submit", side_effect=capture_submit
        ):
            manager.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )

        owner_token = manager.store._read_record(execution_id)["worker_owner"]

        def run_while_owner_is_durable(record, **kwargs):
            persisted = manager.store._read_record(execution_id)
            self.assertNotIn("worker_scheduled", persisted)
            self.assertEqual(persisted["worker_owner"], owner_token)
            self.assertFalse(manager.retire([execution_id])["items"][0]["eligible"])
            record["phases"][0]["status"] = "completed"
            record["execution_status"] = "completed"
            record["partial"] = False
            return record

        with patch.object(manager, "_run", side_effect=run_while_owner_is_durable):
            result = captured["work"]()

        self.assertEqual(result["execution_status"], "completed")
        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertTrue(manager.retire([execution_id])["items"][0]["eligible"])
        queued_future.set_result(None)

    def test_delayed_background_failure_requires_durable_owner_match(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "delayed-background-failure-owner"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        failed_future = Future()
        failed_future.set_exception(RuntimeError("stale worker failed"))

        manager._finish_background(
            execution_id,
            failed_future,
            execution._BackgroundCancellation("a" * 32),
        )

        persisted = manager.store._read_record(execution_id)
        self.assertNotIn("background_error", persisted)
        self.assertNotIn(execution_id, manager._background_failures)

    def test_clear_worker_scheduled_if_unclaimed_without_marker(self):
        manager = self.manager()
        execution_id = "unclaimed-worker-without-marker"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        manager._clear_worker_scheduled_if_unclaimed(execution_id, "a" * 32)

        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_clear_worker_scheduled_if_unclaimed_requires_owner_match(self):
        manager = self.manager()
        execution_id = "unclaimed-worker-owner-mismatch"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        manager._clear_worker_scheduled_if_unclaimed(execution_id, "b" * 32)

        persisted = manager.store._read_record(execution_id)
        self.assertTrue(persisted["worker_scheduled"])
        self.assertEqual(persisted["worker_owner"], "a" * 32)

    def test_unsubmitted_background_cleanup_without_marker_removes_slot(self):
        manager = self.manager()
        execution_id = "unsubmitted-background-without-marker-cleanup"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._active_cancellations[execution_id] = cancellation_event

        manager._release_unsubmitted_background(
            execution_id,
            cancellation_event,
            clear_marker=False,
            owner_token="a" * 32,
        )

        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )

    def test_unsubmitted_background_cleanup_stops_if_slot_replaced_during_lease(self):
        manager = self.manager()
        execution_id = "unsubmitted-background-slot-replaced-during-lease"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        old_cancellation = execution._BackgroundCancellation("a" * 32)
        replacement_cancellation = execution._BackgroundCancellation("a" * 32)
        manager._active_cancellations[execution_id] = old_cancellation
        original_lease = manager.store.lease

        @contextmanager
        def replace_slot_during_lease(*args, **kwargs):
            manager._active_cancellations[execution_id] = replacement_cancellation
            with original_lease(*args, **kwargs):
                yield

        with patch.object(manager.store, "lease", replace_slot_during_lease):
            manager._release_unsubmitted_background(
                execution_id,
                old_cancellation,
                clear_marker=True,
                owner_token="a" * 32,
            )

        self.assertIs(
            manager._active_cancellations[execution_id], replacement_cancellation
        )
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )

    def test_unsubmitted_background_cleanup_failure_preserves_original_error(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "unsubmitted-background-cleanup-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        with (
            patch.object(
                manager._background_executor,
                "submit",
                side_effect=RuntimeError("executor rejected work"),
            ),
            patch.object(
                manager,
                "_release_unsubmitted_background",
                side_effect=OSError("cleanup lease conflict"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "executor rejected work"):
                manager.resume_background(execution_id)

        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )
        manager._clear_worker_scheduled(execution_id)

    def test_start_background_releases_reservation_when_submission_fails(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-submission-failure"
        reservation = manager.store._reservation_path(execution_id)

        with patch.object(
            manager._background_executor,
            "submit",
            side_effect=RuntimeError("executor rejected work"),
        ):
            with self.assertRaisesRegex(RuntimeError, "executor rejected work"):
                manager.start_background(
                    [self.phase("phase", "phase")], execution_id=execution_id
                )

        self.assertFalse(reservation.exists())
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_callback_registration_failure_removes_active_slot(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-callback-registration-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        queued_future = Future()

        with (
            patch.object(
                manager._background_executor, "submit", return_value=queued_future
            ),
            patch.object(
                queued_future,
                "add_done_callback",
                side_effect=RuntimeError("callback registration failed"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "callback registration failed"):
                manager.resume_background(execution_id)

        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertIs(manager._background_futures[execution_id], queued_future)
        self.assertTrue(
            manager.store._read_record(execution_id).get("worker_scheduled")
        )
        del manager._background_futures[execution_id]
        manager._clear_worker_scheduled(execution_id)
        self.assertNotIn("worker_scheduled", manager.store._read_record(execution_id))

    def test_background_failure_falls_back_to_memory_when_persistence_fails(self):
        manager = self.manager()
        execution_id = "unpersisted-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager._record_background_failure(
                "unpersisted-error", RuntimeError("background failed"), "a" * 32
            )

        failure = manager._background_failures["unpersisted-error"]
        self.assertIn("RuntimeError: background failed", failure.message)
        self.assertEqual(failure.code, "execution_failed")
        self.assertEqual(failure.output_epoch, record["output_epoch"])
        public = manager.public("unpersisted-error")
        self.assertIn("RuntimeError: background failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")

    def test_background_failure_fallback_preserves_legacy_empty_owner(self):
        manager = self.manager()
        execution_id = "legacy-empty-owner-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        self.assertNotIn("worker_owner", record)

        with patch.object(
            manager.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("background failed"), ""
            )

        failure = manager._background_failures[execution_id]
        self.assertEqual(failure.owner_token, "")
        self.assertEqual(failure.output_epoch, record["output_epoch"])
        public = manager.public(execution_id)
        self.assertIn("RuntimeError: background failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")

    def test_cancelled_before_start_fallback_preserves_legacy_empty_owner(self):
        manager = self.manager()
        execution_id = "legacy-empty-owner-cancel"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        cancelled_future = Future()
        cancelled_future.cancel()

        with patch.object(
            manager.store, "save", side_effect=OSError("cannot checkpoint")
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                execution._BackgroundCancellation(""),
            )

        failure = manager._background_failures[execution_id]
        self.assertEqual(failure.owner_token, "")
        public = manager.public(execution_id)
        self.assertIn("could not be saved", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_storage_error")

    def test_stale_empty_owner_overlay_is_cleared_after_cross_manager_resume(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "cross-manager-empty-owner"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        self.assertNotIn("worker_owner", manager_a.get(execution_id))

        with patch.object(
            manager_a.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager_a._record_background_failure(
                execution_id, RuntimeError("first failure"), ""
            )

        stale_failure = manager_a._background_failures[execution_id]
        self.assertIn(
            "first failure",
            manager_a.public(execution_id)["background_error"],
        )

        completed = manager_b.resume(execution_id)
        self.assertEqual(completed["execution_status"], "completed")

        listed = manager_a.list_public()[0]
        self.assertEqual(listed["execution_status"], "completed")
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertNotIn(execution_id, manager_a._background_failures)

        manager_a._background_failures[execution_id] = stale_failure
        public = manager_a.public(execution_id)
        self.assertEqual(public["execution_status"], "completed")
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_background_failure_fallback_preserves_legacy_output_epoch(self):
        manager = self.manager()
        execution_id = "legacy-unpersisted-error"
        record = self.persist_legacy_record(manager, execution_id)
        original_prepare = execution.storage._prepare_execution_record_for_save

        def mutate_then_fail(saved_record, **kwargs):
            original_prepare(saved_record)
            raise OSError("disk unavailable")

        with patch.object(manager.store, "save", side_effect=mutate_then_fail):
            manager._record_background_failure(
                execution_id, RuntimeError("legacy background failed"), "a" * 32
            )

        failure = manager._background_failures[execution_id]
        self.assertEqual(failure.owner_token, "a" * 32)
        self.assertIsNone(failure.output_epoch)
        self.assertIsNone(
            manager.store.load(execution_id, recover=False)["output_epoch"]
        )
        public = manager.public(execution_id)
        self.assertIn("legacy background failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertEqual(record["output_epoch"], None)

    def test_background_failure_fallback_is_discarded_when_durable_failure_changes(
        self,
    ):
        manager = self.manager()
        execution_id = "durable-failure-changed"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("first failure"), "a" * 32
            )

        self.assertIn(execution_id, manager._background_failures)
        durable = manager.get(execution_id)
        durable["background_error"] = "ExecutionQuotaError: newer failure"
        durable["background_error_code"] = "quota_exceeded"
        durable["background_error_code_binding"] = _background_error_code_binding(
            durable["background_error"], durable["background_error_code"]
        )
        durable["execution_status"] = "partial"
        manager.store.save(durable)

        public = manager.public(execution_id)
        self.assertIn("newer failure", public["background_error"])
        self.assertEqual(public["background_error_code"], "quota_exceeded")
        self.assertNotIn(execution_id, manager._background_failures)

    def test_background_failure_fallback_overrides_stale_durable_error_when_saves_fail(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "current-fallback-over-stale-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        durable = manager.get(execution_id)
        durable["background_error"] = "RuntimeError: old worker failure"
        durable["background_error_code"] = "execution_failed"
        durable["background_error_code_binding"] = _background_error_code_binding(
            durable["background_error"], durable["background_error_code"]
        )
        durable["execution_status"] = "partial"
        durable["partial"] = True
        manager.store.save(durable)

        original_save = manager.store.save
        save_calls = 0

        def fail_clear_and_failure_saves(record, **kwargs):
            nonlocal save_calls
            save_calls += 1
            if save_calls in (2, 3):
                raise OSError("simulated durable save failure")
            return original_save(record, **kwargs)

        with patch.object(
            manager.store, "save", side_effect=fail_clear_and_failure_saves
        ):
            started = manager.resume_background(execution_id)
            deadline = time.monotonic() + 30
            while (
                started["execution_id"] in manager._background_futures
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

        self.assertEqual(save_calls, 3)
        persisted = manager.get(execution_id)
        self.assertEqual(
            persisted["background_error"], "RuntimeError: old worker failure"
        )
        self.assertEqual(persisted["background_error_code"], "execution_failed")
        public = manager.public(execution_id)
        self.assertIn(
            "OSError: simulated durable save failure", public["background_error"]
        )
        self.assertEqual(public["background_error_code"], "execution_storage_error")
        self.assertIn(execution_id, manager._background_failures)

    def test_background_failure_fallback_survives_identical_stale_durable_error(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "current-fallback-over-identical-stale-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        message = "OSError: simulated durable save failure"
        code = "execution_storage_error"
        durable = manager.get(execution_id)
        durable["background_error"] = message
        durable["background_error_code"] = code
        durable["background_error_code_binding"] = _background_error_code_binding(
            message,
            code,
        )
        durable["execution_status"] = "partial"
        durable["partial"] = True
        manager.store.save(durable)

        original_save = manager.store.save
        save_calls = 0

        def fail_clear_and_failure_saves(record, **kwargs):
            nonlocal save_calls
            save_calls += 1
            if save_calls in (2, 3):
                raise OSError("simulated durable save failure")
            return original_save(record, **kwargs)

        with patch.object(
            manager.store, "save", side_effect=fail_clear_and_failure_saves
        ):
            started = manager.resume_background(execution_id)
            deadline = time.monotonic() + 30
            while (
                started["execution_id"] in manager._background_futures
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

        self.assertEqual(save_calls, 3)
        persisted = manager.get(execution_id)
        self.assertEqual(persisted["background_error"], message)
        self.assertEqual(persisted["background_error_code"], code)
        self.assertIs(persisted["worker_scheduled"], True)
        self.assertIn(execution_id, manager._background_failures)

        public = manager.public(execution_id)
        self.assertIn(message, public["background_error"])
        self.assertEqual(public["background_error_code"], code)
        self.assertIn(execution_id, manager._background_failures)

        listed = manager.list_public()[0]
        self.assertIn(
            "OSError: simulated durable save failure", listed["background_error"]
        )
        self.assertEqual(listed["background_error_code"], "execution_storage_error")
        self.assertIn(execution_id, manager._background_failures)

        public = manager.public(execution_id)
        self.assertIn(
            "OSError: simulated durable save failure", public["background_error"]
        )
        self.assertEqual(public["background_error_code"], "execution_storage_error")
        self.assertIn(execution_id, manager._background_failures)

    def test_background_failure_fallback_survives_public_recovery(self):
        execution_id = "fallback-survives-public-recovery"
        manager = self.prepare_recoverable_background_failure(execution_id)

        with self.recovery_patches():
            public = manager.public(execution_id)

        self.assertEqual(public["execution_status"], "interrupted")
        self.assertEqual(public["phases"][0]["status"], "interrupted")
        self.assertIn("RuntimeError: worker failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        persisted = manager.get(execution_id)
        self.assertFalse(persisted["phases"][0]["process_fence_pending"])
        self.assertIn(execution_id, manager._background_failures)

        listed = manager.list_public()[0]
        self.assertIn("RuntimeError: worker failed", listed["background_error"])
        self.assertEqual(listed["background_error_code"], "execution_failed")
        self.assertIn(execution_id, manager._background_failures)

    def test_background_failure_fallback_survives_listing_recovery(self):
        execution_id = "fallback-survives-listing-recovery"
        manager = self.prepare_recoverable_background_failure(execution_id)

        with self.recovery_patches():
            listed = manager.list_public()[0]

        self.assertEqual(listed["execution_status"], "interrupted")
        self.assertEqual(listed["phases"][0]["status"], "interrupted")
        self.assertIn("RuntimeError: worker failed", listed["background_error"])
        self.assertEqual(listed["background_error_code"], "execution_failed")
        persisted = manager.get(execution_id)
        self.assertFalse(persisted["phases"][0]["process_fence_pending"])
        self.assertIn(execution_id, manager._background_failures)

        public = manager.public(execution_id)
        self.assertIn("RuntimeError: worker failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertIn(execution_id, manager._background_failures)

    def test_public_recovery_runs_under_refresh_lease(self):
        execution_id = "public-recovery-under-refresh-lease"
        manager = self.prepare_recoverable_background_failure(execution_id)
        original_load = manager.store.load
        load_calls = 0

        def count_loads(active_id, **kwargs):
            nonlocal load_calls
            load_calls += 1
            return original_load(active_id, **kwargs)

        with (
            self.recovery_patches(),
            patch.object(manager.store, "load", side_effect=count_loads),
        ):
            public = manager.public(execution_id)

        self.assertEqual(load_calls, 2)
        self.assertEqual(public["execution_status"], "interrupted")
        self.assertEqual(public["phases"][0]["status"], "interrupted")
        self.assertIn("RuntimeError: worker failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        persisted = manager.get(execution_id)
        self.assertFalse(persisted["phases"][0]["process_fence_pending"])
        self.assertIn(execution_id, manager._background_failures)

    def test_legacy_background_failure_fallback_survives_public_recovery_backfill(
        self,
    ):
        execution_id = "legacy-fallback-survives-public-recovery"
        manager = self.prepare_recoverable_legacy_background_failure(execution_id)

        with self.recovery_patches():
            public = manager.public(execution_id)

        self.assertEqual(public["execution_status"], "interrupted")
        self.assertEqual(public["phases"][0]["status"], "interrupted")
        self.assertIn("RuntimeError: legacy worker failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        durable = manager.store.load(execution_id, recover=False)
        self.assertFalse(durable["phases"][0]["process_fence_pending"])
        self.assertIsNotNone(durable["output_epoch"])
        self.assertEqual(durable["phases"][0]["output_generation"], 1)
        fallback = manager._background_failures[execution_id]
        self.assertEqual(fallback.output_epoch, durable["output_epoch"])
        self.assertEqual(
            fallback.worker_generation,
            _background_failure_worker_generation(durable),
        )

        listed = manager.list_public()[0]
        self.assertIn("RuntimeError: legacy worker failed", listed["background_error"])
        self.assertEqual(listed["background_error_code"], "execution_failed")
        self.assertIn(execution_id, manager._background_failures)

    def test_legacy_background_failure_fallback_survives_listing_recovery_backfill(
        self,
    ):
        execution_id = "legacy-fallback-survives-listing-recovery"
        manager = self.prepare_recoverable_legacy_background_failure(execution_id)

        with self.recovery_patches():
            listed = manager.list_public()[0]

        self.assertEqual(listed["execution_status"], "interrupted")
        self.assertEqual(listed["phases"][0]["status"], "interrupted")
        self.assertIn("RuntimeError: legacy worker failed", listed["background_error"])
        self.assertEqual(listed["background_error_code"], "execution_failed")
        durable = manager.store.load(execution_id, recover=False)
        self.assertFalse(durable["phases"][0]["process_fence_pending"])
        self.assertIsNotNone(durable["output_epoch"])
        self.assertEqual(durable["phases"][0]["output_generation"], 1)
        fallback = manager._background_failures[execution_id]
        self.assertEqual(fallback.output_epoch, durable["output_epoch"])
        self.assertEqual(
            fallback.worker_generation,
            _background_failure_worker_generation(durable),
        )

        public = manager.public(execution_id)
        self.assertIn("RuntimeError: legacy worker failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertIn(execution_id, manager._background_failures)

    def test_legacy_background_failure_fallback_survives_cross_manager_recovery_backfill(
        self,
    ):
        execution_id = "legacy-fallback-cross-manager-recovery"
        manager_a, manager_b = self.prepare_cross_manager_legacy_fallback(execution_id)

        with self.recovery_patches():
            recovered = manager_b.public(execution_id)

        self.assertEqual(recovered["execution_status"], "interrupted")
        durable = manager_b.get(execution_id)
        self.assertFalse(durable["phases"][0]["process_fence_pending"])
        self.assertIsNotNone(durable["output_epoch"])
        self.assertEqual(durable["phases"][0]["output_generation"], 1)
        self.assertIn(execution_id, manager_a._background_failures)

        public = manager_a.public(execution_id)
        self.assertEqual(public["execution_status"], "interrupted")
        self.assertIn("RuntimeError: legacy worker failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        fallback = manager_a._background_failures[execution_id]
        self.assertEqual(fallback.output_epoch, durable["output_epoch"])
        self.assertEqual(
            fallback.worker_generation,
            _background_failure_worker_generation(durable),
        )

        listed = manager_a.list_public()[0]
        self.assertIn("RuntimeError: legacy worker failed", listed["background_error"])
        self.assertEqual(listed["background_error_code"], "execution_failed")
        self.assertIn(execution_id, manager_a._background_failures)

    def test_legacy_background_failure_rebind_rejects_cross_manager_owner_change(
        self,
    ):
        execution_id = "legacy-rebind-owner-change"
        manager_a, manager_b = self.prepare_cross_manager_legacy_fallback(execution_id)

        with self.recovery_patches():
            manager_b.public(execution_id)
        durable = manager_b.get(execution_id)
        durable["worker_owner"] = "b" * 32
        manager_b.store.save(durable)

        public = manager_a.public(execution_id)
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_legacy_background_failure_rebind_rejects_cross_manager_phase_change(
        self,
    ):
        execution_id = "legacy-rebind-phase-change"
        manager_a, manager_b = self.prepare_cross_manager_legacy_fallback(execution_id)

        with self.recovery_patches():
            manager_b.public(execution_id)
        durable = manager_b.get(execution_id)
        durable["phases"][0]["attempts"] = 2
        durable["phases"][0]["output_generation"] = 2
        manager_b.store.save(durable)

        listed = manager_a.list_public()[0]
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_ownerless_legacy_fallback_requires_creation_identity(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "ownerless-legacy-without-creation-id"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["output_epoch"] = None
        record.pop("creation_id", None)
        for phase in record["phases"]:
            phase["output_generation"] = None
        with patch.object(
            execution.storage,
            "_prepare_execution_record_for_save",
            side_effect=lambda value: dict(value),
        ):
            manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("failure save unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("ownerless legacy failure"), ""
            )

        fallback = manager._background_failures[execution_id]
        self.assertEqual(fallback.owner_token, "")
        self.assertIsNone(fallback.output_epoch)

        public = manager.public(execution_id)
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager._background_failures)

    def test_legacy_ownerless_failure_rebind_rejects_cross_manager_recreation(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "legacy-ownerless-recreation"
        manager_a.create(
            [self.phase("phase", "phase")],
            execution_id=execution_id,
        )
        record = manager_a.get(execution_id)
        record["created_at"] = "2024-01-01T00:00:00+00:00"
        record["output_epoch"] = None
        record.pop("creation_id", None)
        phase = record["phases"][0]
        phase.update(
            {
                "status": "started",
                "attempts": 0,
                "output_generation": None,
                "process_id": 123,
                "process_group_id": 456,
                "process_start_time": "start",
                "process_boot_id": "boot",
                "process_fence_pending": True,
                "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
            }
        )
        manager_a._refresh_overall_status(record)
        with patch.object(
            execution.storage,
            "_prepare_execution_record_for_save",
            side_effect=lambda value: dict(value),
        ):
            manager_a.store.save(record)

        with patch.object(
            manager_a.store, "save", side_effect=OSError("failure save unavailable")
        ):
            manager_a._record_background_failure(
                execution_id, RuntimeError("old ownerless failure"), ""
            )

        fallback = manager_a._background_failures[execution_id]
        self.assertEqual(fallback.owner_token, "")
        self.assertIsNone(fallback.output_epoch)

        with self.recovery_patches():
            manager_b.public(execution_id)
        with tempfile.TemporaryDirectory() as archive_directory:
            retired = manager_b.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "ownerless-reuse.tar"),
                dry_run=False,
            )
            self.assertEqual(retired["status"], "ok")
        manager_b.create(
            [self.phase("phase", "phase")],
            execution_id=execution_id,
        )
        recreated = manager_b.get(execution_id)
        self.assertEqual(recreated["phases"][0]["attempts"], 0)
        self.assertNotEqual(recreated["creation_id"], record.get("creation_id"))
        recreated["created_at"] = record["created_at"]
        manager_b.store.save(recreated)
        self.assertEqual(recreated["created_at"], record["created_at"])

        listed = manager_a.list_public()[0]
        self.assertEqual(listed["execution_status"], "pending")
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertNotIn(execution_id, manager_a._background_failures)

        manager_a._background_failures[execution_id] = fallback
        public = manager_a.public(execution_id)
        self.assertEqual(public["execution_status"], "pending")
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_public_revalidates_fallback_after_concurrent_resume(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "public-concurrent-resume-revalidation"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("old worker failure"), "a" * 32
            )
        self.assertIn(execution_id, manager._background_failures)

        original_public = manager._public
        resume_triggered = []
        worker_release = threading.Event()

        def build_payload_then_resume(record, **kwargs):
            payload = original_public(record, **kwargs)
            if not resume_triggered:
                resume_triggered.append(True)
                manager.resume_background(execution_id)
            return payload

        def blocked_run(record, **kwargs):
            worker_release.wait(30)
            return record

        try:
            with (
                patch.object(manager, "_public", side_effect=build_payload_then_resume),
                patch.object(manager, "_run", side_effect=blocked_run),
            ):
                public = manager.public(execution_id)

            self.assertTrue(public["execution_in_progress"])
            self.assertFalse(public["resume"]["available"])
            self.assertFalse(public["cancellation_requested"])
            self.assertNotIn("background_error", public)
            self.assertNotIn("background_error_code", public)
            self.assertNotIn(execution_id, manager._background_failures)
        finally:
            worker_release.set()
            deadline = time.monotonic() + 30
            while (
                execution_id in manager._background_futures
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

    def test_list_public_revalidates_fallback_after_concurrent_resume(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "list-concurrent-resume-revalidation"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("disk unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("old worker failure"), "a" * 32
            )
        self.assertIn(execution_id, manager._background_failures)

        original_public = manager._public
        resume_triggered = []
        worker_release = threading.Event()

        def build_payload_then_resume(record, **kwargs):
            payload = original_public(record, **kwargs)
            if not resume_triggered:
                resume_triggered.append(True)
                manager.resume_background(execution_id)
            return payload

        def blocked_run(record, **kwargs):
            worker_release.wait(30)
            return record

        try:
            with (
                patch.object(manager, "_public", side_effect=build_payload_then_resume),
                patch.object(manager, "_run", side_effect=blocked_run),
            ):
                listed = manager.list_public()

            self.assertEqual(len(listed), 1)
            item = listed[0]
            self.assertTrue(item["execution_in_progress"])
            self.assertFalse(item["resume"]["available"])
            self.assertNotIn("background_error", item)
            self.assertNotIn("background_error_code", item)
            self.assertNotIn(execution_id, manager._background_failures)
        finally:
            worker_release.set()
            deadline = time.monotonic() + 30
            while (
                execution_id in manager._background_futures
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

    def test_active_work_suppresses_durable_failure_while_worker_is_queued(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "queued-worker-suppresses-durable-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        manager._record_background_failure(
            execution_id, RuntimeError("old worker failed"), "a" * 32
        )
        self.assertNotIn(execution_id, manager._background_failures)

        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        with patch.object(
            manager._background_executor, "submit", side_effect=defer_submit
        ):
            public = manager.resume_background(execution_id)
            listed = manager.list_public()[0]

        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertTrue(listed["execution_in_progress"])
        self.assertFalse(listed["resume"]["available"])
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)

        for future in queued_futures:
            future.cancel()
        deadline = time.monotonic() + 30
        while (
            execution_id in manager._background_futures and time.monotonic() < deadline
        ):
            time.sleep(0.01)

    def test_cross_manager_durable_marker_suppresses_failure_while_worker_is_queued(
        self,
    ):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(directory.name, command_runner=Runner())
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "cross-manager-queued-worker"
        manager_a.create(
            [self.phase("phase", "phase")],
            execution_id=execution_id,
        )
        record = manager_a.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        manager_a._record_background_failure(
            execution_id, RuntimeError("old worker failed"), "a" * 32
        )
        self.assertNotIn(execution_id, manager_a._background_failures)

        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        with patch.object(
            manager_b._background_executor, "submit", side_effect=defer_submit
        ):
            manager_b.resume_background(execution_id)

        public = manager_a.public(execution_id)
        listed = manager_a.list_public()[0]
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertTrue(listed["execution_in_progress"])
        self.assertFalse(listed["resume"]["available"])
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)

        for future in queued_futures:
            future.cancel()
        deadline = time.monotonic() + 30
        while (
            execution_id in manager_b._background_futures
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)

    def test_public_refresh_hands_lease_to_queued_worker(self):
        self.assert_refresh_handoff(
            "public-refresh-queued-worker-handoff",
            lambda manager: manager.public("public-refresh-queued-worker-handoff"),
        )

    def test_list_refresh_hands_lease_to_queued_worker(self):
        self.assert_refresh_handoff(
            "list-refresh-queued-worker-handoff",
            lambda manager: manager.list_public()[0],
        )

    def test_public_and_list_return_active_snapshot_from_started_worker(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        runner_started = threading.Event()
        runner_release = threading.Event()

        def blocking_runner(command, cwd, max_output_bytes, timeout_seconds):
            runner_started.set()
            self.assertTrue(runner_release.wait(30))
            return f"output:{command}", 0, False, len(command), False

        manager_a = PhaseExecutionManager(directory.name, command_runner=Runner())
        manager_b = PhaseExecutionManager(
            directory.name,
            command_runner=blocking_runner,
        )
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "public-list-started-worker-lease-handoff"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)

        manager_b.resume_background(execution_id)
        self.assertTrue(runner_started.wait(30))
        future = manager_b._background_futures[execution_id]

        lease_attempts = []

        @contextmanager
        def busy_lease(active_id):
            lease_attempts.append(active_id)
            raise ExecutionBusyError("worker lease is busy")

        with patch.object(
            manager_a.store,
            "lease",
            side_effect=busy_lease,
        ):
            public = manager_a.public(execution_id)
            listed = manager_a.list_public()[0]

        for payload in (public, listed):
            self.assertTrue(payload["execution_in_progress"])
            self.assertFalse(payload["resume"]["available"])
            self.assertNotIn("background_error", payload)
            self.assertNotIn("background_error_code", payload)

        self.assertEqual(lease_attempts, [execution_id, execution_id])

        runner_release.set()
        future.result(timeout=30)

    def test_public_and_list_refresh_load_each_record_once(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "single-load-public-list-refresh"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        original_load = manager.store.load
        original_list = manager.store.list
        load_calls = []
        list_calls = []

        def count_load(*args, **kwargs):
            load_calls.append(args)
            return original_load(*args, **kwargs)

        def count_list(*args, **kwargs):
            list_calls.append(args)
            return original_list(*args, **kwargs)

        with (
            patch.object(manager.store, "load", side_effect=count_load),
            patch.object(manager.store, "list", side_effect=count_list),
        ):
            public = manager.public(execution_id)
            listed = manager.list_public()[0]

        self.assertEqual(public["execution_id"], execution_id)
        self.assertEqual(listed["execution_id"], execution_id)
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(len(list_calls), 1)

    def test_public_and_list_reload_authoritative_record_when_summary_is_unavailable(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "summary-unavailable-public-list-refresh"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        manager.store._summary_path(execution_id).unlink()

        original_load = manager.store.load
        original_list = manager.store.list
        load_calls = []
        list_calls = []

        def count_load(*args, **kwargs):
            load_calls.append(args)
            return original_load(*args, **kwargs)

        def count_list(*args, **kwargs):
            list_calls.append(args)
            return original_list(*args, **kwargs)

        with (
            patch.object(manager.store, "load", side_effect=count_load),
            patch.object(manager.store, "list", side_effect=count_list),
        ):
            public = manager.public(execution_id)
            listed = manager.list_public()[0]

        self.assertEqual(public["execution_id"], execution_id)
        self.assertEqual(public["execution_status"], "pending")
        self.assertEqual(listed["execution_id"], execution_id)
        self.assertEqual(listed["execution_status"], "pending")
        self.assertEqual(len(load_calls), 3)
        self.assertEqual(len(list_calls), 1)

    def test_public_and_list_reload_authoritative_record_from_malformed_summary(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "malformed-summary-public-list-refresh"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        summary_path = manager.store._summary_path(execution_id)

        for phases in (None, [1]):
            with self.subTest(phases=phases):
                summary_path.write_text(
                    json.dumps({"execution_id": execution_id, "phases": phases}),
                    encoding="utf-8",
                )
                public = manager.public(execution_id)
                listed = manager.list_public()[0]

                self.assertEqual(public["execution_id"], execution_id)
                self.assertEqual(public["execution_status"], "pending")
                self.assertFalse(public["execution_in_progress"])
                self.assertEqual(listed["execution_id"], execution_id)
                self.assertEqual(listed["execution_status"], "pending")
                self.assertFalse(listed["execution_in_progress"])

    def test_public_and_list_reload_authoritative_terminal_record_from_stale_summary(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "stale-summary-terminal-record"
        self.create_record_with_durable_failure(manager, execution_id)
        terminal_record = manager.get(execution_id)
        self.write_stale_worker_summary(manager, execution_id, terminal_record)

        public = manager.public(execution_id)
        listed = manager.list_public()[0]

        for payload in (public, listed):
            self.assertEqual(payload["execution_status"], "partial")
            self.assertFalse(payload["execution_in_progress"])
            self.assertTrue(payload["resume"]["available"])
            self.assertIn("RuntimeError: durable failure", payload["background_error"])
            self.assertEqual(payload["background_error_code"], "execution_failed")

        retirement = manager.retire([execution_id])
        self.assertTrue(retirement["items"][0]["eligible"])

    def test_public_refresh_does_not_recover_started_record_while_lease_is_busy(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "public-marker-to-started-busy-lease"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        stale_record = manager.get(execution_id)
        started_record = manager.get(execution_id)
        started_record["phases"][0].update(
            {"status": "started", "attempts": 1, "output_generation": 1}
        )
        manager._refresh_overall_status(started_record)
        manager.store.save(started_record)
        self.write_stale_worker_summary(manager, execution_id, stale_record)

        load_calls = []

        def load_stale_once(*args, **kwargs):
            load_calls.append(args)
            if len(load_calls) == 1:
                return dict(stale_record)
            raise AssertionError("busy refresh reloaded the authoritative record")

        with (
            patch.object(manager.store, "load", side_effect=load_stale_once),
            patch.object(
                manager.store,
                "save",
                side_effect=AssertionError("busy refresh recovered the record"),
            ),
        ):
            with manager.store.lease(execution_id):
                public = manager.public(execution_id)

        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertEqual(
            manager.store._read_record(execution_id)["phases"][0]["status"],
            "started",
        )

    def test_list_refresh_does_not_recover_started_record_while_lease_is_busy(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "list-marker-to-started-busy-lease"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        stale_record = manager.get(execution_id)
        started_record = manager.get(execution_id)
        started_record["phases"][0].update(
            {"status": "started", "attempts": 1, "output_generation": 1}
        )
        manager._refresh_overall_status(started_record)
        manager.store.save(started_record)
        self.write_stale_worker_summary(manager, execution_id, stale_record)

        list_calls = []

        def list_stale_once(*args, **kwargs):
            list_calls.append(args)
            return [dict(stale_record)]

        with (
            patch.object(manager.store, "list", side_effect=list_stale_once),
            patch.object(
                manager.store,
                "load",
                side_effect=AssertionError("busy refresh reloaded the record"),
            ),
            patch.object(
                manager.store,
                "save",
                side_effect=AssertionError("busy refresh recovered the record"),
            ),
        ):
            with manager.store.lease(execution_id):
                listed = manager.list_public()[0]

        self.assertTrue(listed["execution_in_progress"])
        self.assertFalse(listed["resume"]["available"])
        self.assertEqual(
            manager.store._read_record(execution_id)["phases"][0]["status"],
            "started",
        )

    def test_changed_summary_reload_and_recovery_occur_under_lease(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "changed-summary-refresh-under-lease"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        stale_record = manager.get(execution_id)
        started_record = manager.get(execution_id)
        started_record["phases"][0].update(
            {"status": "started", "attempts": 1, "output_generation": 1}
        )
        manager._refresh_overall_status(started_record)
        manager.store.save(started_record)
        self.write_stale_worker_summary(manager, execution_id, stale_record)

        original_load = manager.store.load
        original_save = manager.store.save
        original_recover = manager._recover_record_with_background_failure
        events = []
        lease_held = threading.Event()

        def tracked_load(*args, **kwargs):
            events.append("load")
            if len(events) == 1:
                return dict(stale_record)
            self.assertTrue(lease_held.is_set())
            return original_load(*args, **kwargs)

        @contextmanager
        def tracked_lease(active_id):
            self.assertEqual(active_id, execution_id)
            events.append("lease")
            lease_held.set()
            try:
                yield
            finally:
                lease_held.clear()

        def tracked_recover(current_record):
            events.append("recover")
            self.assertTrue(lease_held.is_set())
            return original_recover(current_record)

        def tracked_save(*args, **kwargs):
            events.append("save")
            self.assertTrue(lease_held.is_set())
            return original_save(*args, **kwargs)

        with (
            patch.object(manager.store, "load", side_effect=tracked_load),
            patch.object(manager.store, "lease", side_effect=tracked_lease),
            patch.object(
                manager,
                "_recover_record_with_background_failure",
                side_effect=tracked_recover,
            ),
            patch.object(manager.store, "save", side_effect=tracked_save),
        ):
            public = manager.public(execution_id)

        self.assertEqual(
            events,
            ["load", "lease", "load", "recover", "save"],
        )
        self.assertFalse(public["execution_in_progress"])

    def test_public_refresh_returns_snapshot_when_recovery_lease_becomes_busy(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "recovery-lease-busy-refresh"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["phases"][0]["status"] = "started"
        manager._refresh_overall_status(record)
        manager.store.save(record)

        with (
            patch.object(manager.store, "is_locked", return_value=False),
            patch.object(
                manager.store,
                "lease",
                side_effect=ExecutionBusyError("recovery lease is busy"),
            ),
        ):
            public = manager.public(execution_id)

        self.assertEqual(public["execution_id"], execution_id)
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertEqual(
            manager.store.load(execution_id, recover=False)["phases"][0]["status"],
            "started",
        )

    def test_public_refreshes_stale_snapshot_after_cross_manager_queued_reservation(
        self,
    ):
        manager_a, manager_b = self.shared_managers()
        execution_id = "public-stale-snapshot-queued-reservation"
        stale_record = self.create_record_with_durable_failure(
            manager_a,
            execution_id,
        )
        original_load = manager_a.store.load
        public_loaded = threading.Event()
        reservation_queued = threading.Event()
        first_public_load = True

        def load_stale_record(active_id, **kwargs):
            nonlocal first_public_load
            if active_id == execution_id and first_public_load:
                first_public_load = False
                public_loaded.set()
                self.assertTrue(reservation_queued.wait(30))
                return dict(stale_record)
            return original_load(active_id, **kwargs)

        public_results = []
        public_errors = []

        def call_public():
            try:
                public_results.append(manager_a.public(execution_id))
            except BaseException as exc:
                public_errors.append(exc)

        public_thread = threading.Thread(target=call_public)
        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        with (
            patch.object(manager_a.store, "load", side_effect=load_stale_record),
            patch.object(
                manager_b._background_executor, "submit", side_effect=defer_submit
            ),
        ):
            public_thread.start()
            self.assertTrue(public_loaded.wait(30))
            manager_b.resume_background(execution_id)
            reservation_queued.set()
            public_thread.join(30)

        self.assertEqual(public_errors, [])
        self.assertEqual(len(public_results), 1)
        public = public_results[0]
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertIs(manager_a.get(execution_id)["worker_scheduled"], True)
        self.cancel_queued_futures(manager_b, execution_id, queued_futures)

    def test_list_public_refreshes_stale_snapshot_after_cross_manager_queued_reservation(
        self,
    ):
        manager_a, manager_b = self.shared_managers()
        execution_id = "list-stale-snapshot-queued-reservation"
        stale_record = self.create_record_with_durable_failure(
            manager_a,
            execution_id,
        )
        original_list = manager_a.store.list
        list_loaded = threading.Event()
        reservation_queued = threading.Event()
        first_list = True

        def list_stale_record(*args, **kwargs):
            nonlocal first_list
            if first_list:
                first_list = False
                list_loaded.set()
                self.assertTrue(reservation_queued.wait(30))
                return [dict(stale_record)]
            return original_list(*args, **kwargs)

        list_results = []
        list_errors = []

        def call_list():
            try:
                list_results.append(manager_a.list_public())
            except BaseException as exc:
                list_errors.append(exc)

        list_thread = threading.Thread(target=call_list)
        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        with (
            patch.object(manager_a.store, "list", side_effect=list_stale_record),
            patch.object(
                manager_b._background_executor, "submit", side_effect=defer_submit
            ),
        ):
            list_thread.start()
            self.assertTrue(list_loaded.wait(30))
            manager_b.resume_background(execution_id)
            reservation_queued.set()
            list_thread.join(30)

        self.assertEqual(list_errors, [])
        self.assertEqual(len(list_results), 1)
        listed = list_results[0][0]
        self.assertTrue(listed["execution_in_progress"])
        self.assertFalse(listed["resume"]["available"])
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertIs(manager_a.get(execution_id)["worker_scheduled"], True)
        self.cancel_queued_futures(manager_b, execution_id, queued_futures)

    def test_public_rechecks_unchanged_summary_under_lease_after_reservation(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "public-unchanged-summary-recheck-under-lease"
        stale_record = self.create_record_with_durable_failure(
            manager_a,
            execution_id,
        )
        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        with patch.object(
            manager_b._background_executor,
            "submit",
            side_effect=defer_submit,
        ):
            manager_b.resume_background(execution_id)

        original_load = manager_a.store.load
        original_compact = manager_a.store.compact_record
        original_lease = manager_a.store.lease
        lease_held = threading.Event()
        first_load = True
        load_calls = []

        def load_stale_once(active_id, **kwargs):
            nonlocal first_load
            load_calls.append(active_id)
            if active_id == execution_id and first_load:
                first_load = False
                return dict(stale_record)
            return original_load(active_id, **kwargs)

        @contextmanager
        def tracked_lease(active_id):
            self.assertEqual(active_id, execution_id)
            with original_lease(active_id):
                lease_held.set()
                try:
                    yield
                finally:
                    lease_held.clear()

        def compact_with_lease_aware_summary(active_id):
            self.assertEqual(active_id, execution_id)
            if lease_held.is_set():
                return original_compact(active_id)
            return manager_a.store._compact_listing_record(stale_record)

        with (
            patch.object(manager_a.store, "load", side_effect=load_stale_once),
            patch.object(
                manager_a.store,
                "compact_record",
                side_effect=compact_with_lease_aware_summary,
            ),
            patch.object(manager_a.store, "lease", side_effect=tracked_lease),
        ):
            public = manager_a.public(execution_id)

        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertEqual(load_calls, [execution_id, execution_id])
        self.assertIs(manager_a.get(execution_id)["worker_scheduled"], True)
        self.cancel_queued_futures(manager_b, execution_id, queued_futures)

    def test_list_rechecks_unchanged_summary_under_lease_after_reservation(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "list-unchanged-summary-recheck-under-lease"
        stale_record = self.create_record_with_durable_failure(
            manager_a,
            execution_id,
        )
        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        with patch.object(
            manager_b._background_executor,
            "submit",
            side_effect=defer_submit,
        ):
            manager_b.resume_background(execution_id)

        original_list = manager_a.store.list
        original_load = manager_a.store.load
        original_compact = manager_a.store.compact_record
        original_lease = manager_a.store.lease
        lease_held = threading.Event()
        first_list = True
        list_calls = []
        load_calls = []

        def list_stale_once(*args, **kwargs):
            nonlocal first_list
            list_calls.append(args)
            if first_list:
                first_list = False
                return [dict(stale_record)]
            return original_list(*args, **kwargs)

        def count_load(active_id, **kwargs):
            load_calls.append(active_id)
            return original_load(active_id, **kwargs)

        @contextmanager
        def tracked_lease(active_id):
            self.assertEqual(active_id, execution_id)
            with original_lease(active_id):
                lease_held.set()
                try:
                    yield
                finally:
                    lease_held.clear()

        def compact_with_lease_aware_summary(active_id):
            self.assertEqual(active_id, execution_id)
            if lease_held.is_set():
                return original_compact(active_id)
            return manager_a.store._compact_listing_record(stale_record)

        with (
            patch.object(manager_a.store, "list", side_effect=list_stale_once),
            patch.object(manager_a.store, "load", side_effect=count_load),
            patch.object(
                manager_a.store,
                "compact_record",
                side_effect=compact_with_lease_aware_summary,
            ),
            patch.object(manager_a.store, "lease", side_effect=tracked_lease),
        ):
            listed = manager_a.list_public()[0]

        self.assertTrue(listed["execution_in_progress"])
        self.assertFalse(listed["resume"]["available"])
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertEqual(len(list_calls), 1)
        self.assertEqual(load_calls, [execution_id])
        self.assertIs(manager_a.get(execution_id)["worker_scheduled"], True)
        self.cancel_queued_futures(manager_b, execution_id, queued_futures)

    def test_public_suppresses_fallback_during_independent_resume_reservation(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "independent-resume-reservation-race"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with patch.object(
            manager.store, "save", side_effect=OSError("failure save unavailable")
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("old worker failed"), "a" * 32
            )
        self.assertIn(execution_id, manager._background_failures)

        original_load = manager.store.load
        original_save = manager.store.save
        public_loaded = threading.Event()
        reservation_saved = threading.Event()
        resume_continue = threading.Event()
        first_public_load = True

        def load_pre_resume_record(active_id, **kwargs):
            nonlocal first_public_load
            if active_id == execution_id and first_public_load:
                first_public_load = False
                public_loaded.set()
                self.assertTrue(reservation_saved.wait(30))
                return record
            return original_load(active_id, **kwargs)

        def pause_after_reservation_save(saved_record, **kwargs):
            original_save(saved_record, **kwargs)
            if saved_record.get("worker_owner") != "a" * 32:
                reservation_saved.set()
                self.assertTrue(resume_continue.wait(30))

        public_results = []
        public_errors = []

        def call_public():
            try:
                public_results.append(manager.public(execution_id))
            except BaseException as exc:
                public_errors.append(exc)

        resume_results = []
        resume_errors = []

        def call_resume():
            try:
                resume_results.append(manager.resume_background(execution_id))
            except BaseException as exc:
                resume_errors.append(exc)

        queued_futures = []

        def defer_submit(work, *args, **kwargs):
            future = Future()
            queued_futures.append(future)
            return future

        public_thread = threading.Thread(target=call_public)
        resume_thread = threading.Thread(target=call_resume)
        with (
            patch.object(manager.store, "load", side_effect=load_pre_resume_record),
            patch.object(
                manager.store, "save", side_effect=pause_after_reservation_save
            ),
            patch.object(
                manager._background_executor, "submit", side_effect=defer_submit
            ),
        ):
            public_thread.start()
            self.assertTrue(public_loaded.wait(30))
            resume_thread.start()
            self.assertTrue(reservation_saved.wait(30))
            public_thread.join(30)
            resume_continue.set()
            resume_thread.join(30)

        self.assertEqual(public_errors, [])
        self.assertEqual(resume_errors, [])
        self.assertEqual(len(public_results), 1)
        public = public_results[0]
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)

        for future in queued_futures:
            future.cancel()
        deadline = time.monotonic() + 30
        while (
            execution_id in manager._background_futures and time.monotonic() < deadline
        ):
            time.sleep(0.01)

    def test_public_busy_lease_does_not_evict_fallback_from_stale_snapshot(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "public-busy-lease-stale-fallback"
        stale_record = self.prepare_ownerless_fallback(manager_a, execution_id)
        original_load = manager_a.store.load
        public_loaded = threading.Event()
        replacement_saved = threading.Event()
        public_finished = threading.Event()
        first_public_load = True

        def load_stale_record(active_id, **kwargs):
            nonlocal first_public_load
            if active_id == execution_id and first_public_load:
                first_public_load = False
                public_loaded.set()
                self.assertTrue(replacement_saved.wait(30))
                return dict(stale_record)
            return original_load(active_id, **kwargs)

        public_results = []
        public_errors = []

        def call_public():
            try:
                public_results.append(manager_a.public(execution_id))
            except BaseException as exc:
                public_errors.append(exc)
            finally:
                public_finished.set()

        public_thread = threading.Thread(target=call_public)
        with patch.object(manager_a.store, "load", side_effect=load_stale_record):
            public_thread.start()
            with manager_b.store.lease(execution_id):
                self.assertTrue(public_loaded.wait(30))
                replacement = manager_b.get(execution_id)
                replacement["worker_scheduled"] = True
                replacement["worker_owner"] = "b" * 32
                manager_b.store.save(replacement)
                replacement_saved.set()
                self.assertTrue(public_finished.wait(30))
            public_thread.join(30)

        self.assertEqual(public_errors, [])
        self.assertEqual(len(public_results), 1)
        public = public_results[0]
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertIn(execution_id, manager_a._background_failures)

        refreshed = manager_a.public(execution_id)
        self.assertTrue(refreshed["execution_in_progress"])
        self.assertFalse(refreshed["resume"]["available"])
        self.assertNotIn("background_error", refreshed)
        self.assertNotIn("background_error_code", refreshed)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_list_public_busy_lease_does_not_evict_fallback_from_stale_snapshot(
        self,
    ):
        manager_a, manager_b = self.shared_managers()
        execution_id = "list-busy-lease-stale-fallback"
        stale_record = self.prepare_ownerless_fallback(manager_a, execution_id)
        original_list = manager_a.store.list
        list_loaded = threading.Event()
        replacement_saved = threading.Event()
        list_finished = threading.Event()
        first_list = True

        def list_stale_record(*args, **kwargs):
            nonlocal first_list
            if first_list:
                first_list = False
                list_loaded.set()
                self.assertTrue(replacement_saved.wait(30))
                return [dict(stale_record)]
            return original_list(*args, **kwargs)

        list_results = []
        list_errors = []

        def call_list():
            try:
                list_results.append(manager_a.list_public())
            except BaseException as exc:
                list_errors.append(exc)
            finally:
                list_finished.set()

        list_thread = threading.Thread(target=call_list)
        with patch.object(manager_a.store, "list", side_effect=list_stale_record):
            list_thread.start()
            with manager_b.store.lease(execution_id):
                self.assertTrue(list_loaded.wait(30))
                replacement = manager_b.get(execution_id)
                replacement["worker_scheduled"] = True
                replacement["worker_owner"] = "b" * 32
                manager_b.store.save(replacement)
                replacement_saved.set()
                self.assertTrue(list_finished.wait(30))
            list_thread.join(30)

        self.assertEqual(list_errors, [])
        self.assertEqual(len(list_results), 1)
        listed = list_results[0][0]
        self.assertTrue(listed["execution_in_progress"])
        self.assertFalse(listed["resume"]["available"])
        self.assertNotIn("background_error", listed)
        self.assertNotIn("background_error_code", listed)
        self.assertIn(execution_id, manager_a._background_failures)

        refreshed = manager_a.list_public()[0]
        self.assertTrue(refreshed["execution_in_progress"])
        self.assertFalse(refreshed["resume"]["available"])
        self.assertNotIn("background_error", refreshed)
        self.assertNotIn("background_error_code", refreshed)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_public_refreshes_recreated_record_before_fallback_reconciliation(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "public-stale-snapshot-recreated-record"
        stale_record = self.prepare_ownerless_fallback(manager_a, execution_id)
        original_load = manager_a.store.load
        public_loaded = threading.Event()
        recreation_finished = threading.Event()
        first_public_load = True

        def load_stale_record(active_id, **kwargs):
            nonlocal first_public_load
            if active_id == execution_id and first_public_load:
                first_public_load = False
                public_loaded.set()
                self.assertTrue(recreation_finished.wait(30))
                return dict(stale_record)
            return original_load(active_id, **kwargs)

        public_results = []
        public_errors = []

        def call_public():
            try:
                public_results.append(manager_a.public(execution_id))
            except BaseException as exc:
                public_errors.append(exc)

        public_thread = threading.Thread(target=call_public)
        with (
            patch.object(manager_a.store, "load", side_effect=load_stale_record),
            tempfile.TemporaryDirectory() as archive_directory,
        ):
            public_thread.start()
            self.assertTrue(public_loaded.wait(30))
            manager_b.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "recreated.tar"),
                dry_run=False,
            )
            manager_b.create(
                [self.phase("phase", "phase")],
                execution_id=execution_id,
            )
            recreation_finished.set()
            public_thread.join(30)

        self.assertEqual(public_errors, [])
        self.assertEqual(len(public_results), 1)
        public = public_results[0]
        self.assertEqual(public["execution_status"], "pending")
        self.assertFalse(public["execution_in_progress"])
        self.assertTrue(public["resume"]["available"])
        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager_a._background_failures)

    def test_background_failure_fallback_is_discarded_when_recovery_owner_changes(
        self,
    ):
        execution_id = "fallback-discarded-recovery-owner-change"
        manager = self.prepare_recoverable_background_failure(execution_id)
        original_recover_started = manager.store._recover_started

        def change_owner_during_recovery(record):
            changed = original_recover_started(record)
            record["worker_owner"] = "b" * 32
            return changed

        with (
            self.recovery_patches(),
            patch.object(
                manager.store,
                "_recover_started",
                side_effect=change_owner_during_recovery,
            ),
        ):
            public = manager.public(execution_id)

        self.assertNotIn("background_error", public)
        self.assertNotIn("background_error_code", public)
        self.assertNotIn(execution_id, manager._background_failures)

    def test_background_failure_recovery_rebind_preserves_replacement_during_recovery(
        self,
    ):
        execution_id = "fallback-replacement-during-recovery"
        manager = self.prepare_recoverable_background_failure(execution_id)
        original_failure = manager._background_failures[execution_id]
        replacement = BackgroundFailure(
            "RuntimeError: replacement failure",
            "execution_failed",
            original_failure.owner_token,
            original_failure.output_epoch,
            original_failure.worker_generation,
        )
        original_recover_started = manager.store._recover_started

        def replace_fallback_during_recovery(record):
            changed = original_recover_started(record)
            manager._background_failures[execution_id] = replacement
            return changed

        with (
            self.recovery_patches(),
            patch.object(
                manager.store,
                "_recover_started",
                side_effect=replace_fallback_during_recovery,
            ),
        ):
            public = manager.public(execution_id)

        self.assertIn("RuntimeError: replacement failure", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertEqual(manager._background_failures[execution_id], replacement)

    def test_background_failure_recovery_rebind_rejects_identity_changes(self):
        before = {
            "execution_id": "same",
            "output_epoch": "a" * 32,
            "phases": [{"name": "phase", "attempts": 1, "output_generation": 1}],
        }

        execution_id_changed = dict(before)
        execution_id_changed["execution_id"] = "different"
        self.assertFalse(
            PhaseExecutionManager._background_failure_recovery_rebind_allowed(
                before, execution_id_changed
            )
        )

        epoch_changed = dict(before)
        epoch_changed["output_epoch"] = "b" * 32
        self.assertFalse(
            PhaseExecutionManager._background_failure_recovery_rebind_allowed(
                before, epoch_changed
            )
        )

        phase_count_changed = dict(before)
        phase_count_changed["phases"] = [
            *before["phases"],
            {"name": "other", "attempts": 1, "output_generation": 1},
        ]
        self.assertFalse(
            PhaseExecutionManager._background_failure_recovery_rebind_allowed(
                before, phase_count_changed
            )
        )

        phase_type_changed = dict(before)
        phase_type_changed["phases"] = ["not-a-dict"]
        self.assertFalse(
            PhaseExecutionManager._background_failure_recovery_rebind_allowed(
                before, phase_type_changed
            )
        )

        phase_name_changed = dict(before)
        phase_name_changed["phases"] = [
            {"name": "changed", "attempts": 1, "output_generation": 1}
        ]
        self.assertFalse(
            PhaseExecutionManager._background_failure_recovery_rebind_allowed(
                before, phase_name_changed
            )
        )

        generation_changed = dict(before)
        generation_changed["phases"] = [
            {"name": "phase", "attempts": 1, "output_generation": 2}
        ]
        self.assertFalse(
            PhaseExecutionManager._background_failure_recovery_rebind_allowed(
                before, generation_changed
            )
        )

    def test_background_failure_fallback_replacement_wins_during_recovery(self):
        execution_id = "fallback-replacement-wins-during-recovery"
        manager = self.prepare_recoverable_background_failure(execution_id)
        original_failure = manager._background_failures[execution_id]
        replacement = BackgroundFailure(
            "RuntimeError: replacement failure",
            "execution_failed",
            original_failure.owner_token,
            original_failure.output_epoch,
            original_failure.worker_generation,
        )
        original_load = manager.store.load
        load_calls = 0

        def replace_fallback_on_recovery(active_id, **kwargs):
            nonlocal load_calls
            load_calls += 1
            record = original_load(active_id, **kwargs)
            if load_calls == 2:
                manager._background_failures[active_id] = replacement
            return record

        with (
            self.recovery_patches(),
            patch.object(
                manager.store, "load", side_effect=replace_fallback_on_recovery
            ),
        ):
            public = manager.public(execution_id)

        self.assertEqual(load_calls, 2)
        self.assertIn("RuntimeError: replacement failure", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertEqual(manager._background_failures[execution_id], replacement)

    def test_list_public_preserves_diagnostics_and_skips_uninspectable_records(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        diagnostic_id = "list-diagnostic-record"
        inspect_failure_id = "list-inspect-failure-record"
        generic_failure_id = "list-generic-failure-record"
        for execution_id in (
            diagnostic_id,
            inspect_failure_id,
            generic_failure_id,
        ):
            manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        def fail_recovery(record):
            execution_id = record["execution_id"]
            if execution_id in {diagnostic_id, inspect_failure_id}:
                raise ExecutionRecordError("record unavailable")
            raise ValueError("unexpected record shape")

        def inspect(active_id, _error):
            if active_id == diagnostic_id:
                return {
                    "execution_id": active_id,
                    "status": "invalid_record",
                }
            raise OSError("inspect unavailable")

        with (
            patch.object(
                manager,
                "_recover_record_with_background_failure",
                side_effect=fail_recovery,
            ),
            patch.object(manager.store, "inspect_record", side_effect=inspect),
        ):
            listed = manager.list_public()

        self.assertEqual(
            listed,
            [{"execution_id": diagnostic_id, "status": "invalid_record"}],
        )

    def test_background_failure_falls_back_when_replacement_verification_fails(self):
        manager = self.manager()
        execution_id = "unverified-post-replacement-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        original_load = manager.store.load
        original_save = manager.store.save
        load_calls = 0

        def fail_verification_load(active_id, **kwargs):
            nonlocal load_calls
            load_calls += 1
            if load_calls == 1:
                return original_load(active_id, **kwargs)
            raise OSError("record unavailable")

        def save_then_raise(saved_record, **kwargs):
            original_save(saved_record, **kwargs)
            raise OSError("directory sync failed")

        with (
            patch.object(manager.store, "load", side_effect=fail_verification_load),
            patch.object(manager.store, "save", side_effect=save_then_raise),
        ):
            manager._record_background_failure(
                execution_id, RuntimeError("background failed"), "a" * 32
            )

        self.assertEqual(load_calls, 2)
        failure = manager._background_failures[execution_id]
        self.assertIn("RuntimeError: background failed", failure.message)
        self.assertEqual(failure.code, "execution_failed")
        self.assertEqual(failure.output_epoch, record["output_epoch"])
        public = manager.public(execution_id)
        self.assertIn("RuntimeError: background failed", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_failed")
        self.assertNotIn(execution_id, manager._background_failures)

    def test_background_manager_guards_capacity_and_submission_failures(self):
        manager = self.manager()
        manager.create(
            [self.phase("phase", "phase")], execution_id="guarded-background"
        )

        manager._closing = True
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            manager._submit_background("guarded-background", resume=True, options={})
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            manager.resume_background("guarded-background")
        manager._closing = False

        manager._active_cancellations["guarded-background"] = threading.Event()
        with self.assertRaises(ExecutionBusyError):
            manager._submit_background("guarded-background", resume=True, options={})
        manager._active_cancellations.clear()

        manager._background_futures = {
            f"queued-{index}": object()
            for index in range(execution.MAX_BACKGROUND_EXECUTIONS)
        }
        with self.assertRaises(ExecutionBusyError):
            manager._submit_background("guarded-background", resume=True, options={})
        manager._background_futures.clear()

        with patch.object(
            manager._background_executor,
            "submit",
            side_effect=RuntimeError("executor rejected work"),
        ):
            with self.assertRaisesRegex(RuntimeError, "rejected work"):
                manager._submit_background(
                    "guarded-background", resume=True, options={}
                )
        self.assertNotIn("guarded-background", manager._active_cancellations)

        manager._closing = True
        with self.assertRaisesRegex(RuntimeError, "shutting down"):
            manager.start_background([self.phase("phase", "phase")])
        manager._closing = False
        manager._background_futures = {
            f"queued-{index}": object()
            for index in range(execution.MAX_BACKGROUND_EXECUTIONS)
        }
        with self.assertRaises(ExecutionBusyError):
            manager.start_background([self.phase("phase", "phase")])
        manager._background_futures.clear()

        manager.shutdown(0)

    def test_background_worker_clears_old_error_recovers_and_resumes(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        manager.create([self.phase("phase", "phase")], execution_id="resume-background")
        record = manager.store.load("resume-background", recover=False)
        record["background_error"] = "old worker failure"
        record["execution_status"] = "partial"
        record["partial"] = True
        manager.store.save(record)

        with patch.object(
            manager.store, "_recover_started", return_value=True
        ) as recover:
            manager.resume_background("resume-background")
            deadline = time.monotonic() + 30
            while (
                "resume-background" in manager._background_futures
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

        recover.assert_called_once()
        self.assertNotIn("resume-background", manager._background_futures)
        self.assertEqual(
            manager.public("resume-background")["execution_status"], "completed"
        )
        self.assertNotIn("background_error", manager.get("resume-background"))

    def test_background_resume_restores_phase_status_when_clearing_error(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        manager.create(
            [self.phase("phase", "phase")],
            execution_id="clear-background-error",
        )
        record = manager.store.load("clear-background-error", recover=False)
        record["background_error"] = "old worker failure"
        record["execution_status"] = "partial"
        record["partial"] = True
        manager.store.save(record)
        observed = []

        def capture_record(record, **kwargs):
            observed.append(dict(record))
            return record

        with patch.object(manager, "_run", side_effect=capture_record):
            started = manager.resume_background("clear-background-error")
            deadline = time.monotonic() + 30
            while (
                started["execution_id"] in manager._background_futures
                and time.monotonic() < deadline
            ):
                time.sleep(0.01)

        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0]["execution_status"], "pending")
        self.assertTrue(observed[0]["partial"])
        self.assertNotIn("background_error", observed[0])
        persisted = manager.store.load("clear-background-error", recover=False)
        self.assertEqual(persisted["execution_status"], "pending")
        self.assertTrue(persisted["partial"])
        self.assertNotIn("background_error", persisted)

    def test_synchronous_resume_clears_background_error_before_running(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "sync-clear-background-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.store.load(execution_id, recover=False)
        record["background_error"] = "old worker failure"
        record["worker_owner"] = "a" * 32
        record["execution_status"] = "partial"
        record["partial"] = True
        manager.store.save(record)
        worker_generation = _background_failure_worker_generation(record)
        manager._background_failures[execution_id] = (
            execution.records.BackgroundFailure(
                "old worker failure",
                "execution_failed",
                "a" * 32,
                record["output_epoch"],
                worker_generation,
            )
        )
        self.assertEqual(
            manager.public(execution_id)["background_error"], "old worker failure"
        )
        listed = manager.list_public()[0]
        self.assertEqual(listed["background_error"], "old worker failure")
        self.assertEqual(listed["background_error_code"], "execution_failed")
        observed = []

        def run_and_validate_running(resumed, **kwargs):
            observed.append(dict(resumed))
            self.assertNotIn("background_error", resumed)
            phase = resumed["phases"][0]
            phase["status"] = "started"
            phase["attempts"] = 1
            phase["output_generation"] = 1
            manager._refresh_overall_status(resumed)
            manager.store.save(resumed)
            running = manager.store.load(execution_id, recover=False)
            self.assertEqual(running["execution_status"], "running")
            self.assertTrue(running["partial"])
            self.assertNotIn("background_error", running)
            phase["status"] = "completed"
            manager._refresh_overall_status(resumed)
            manager.store.save(resumed)
            return resumed

        with patch.object(manager, "_run", side_effect=run_and_validate_running):
            completed = manager.resume(execution_id)

        self.assertEqual(observed[0]["execution_status"], "pending")
        self.assertTrue(observed[0]["partial"])
        self.assertEqual(completed["execution_status"], "completed")
        self.assertFalse(completed["partial"])
        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(persisted["execution_status"], "completed")
        self.assertFalse(persisted["partial"])
        self.assertNotIn("background_error", persisted)
        self.assertNotIn(execution_id, manager._background_failures)
        self.assertNotIn("background_error", manager.public(execution_id))
        listed = next(
            item
            for item in manager.list_public()
            if item.get("execution_id") == execution_id
        )
        self.assertNotIn("background_error", listed)

    def test_background_done_callback_records_unexpected_and_cancelled_failures(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "unexpected-background"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        failed_future = Future()
        failed_future.set_exception(RuntimeError("callback-only failure"))
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures["unexpected-background"] = failed_future
        manager._active_cancellations["unexpected-background"] = cancellation_event

        manager._finish_background(
            "unexpected-background", failed_future, cancellation_event
        )

        self.assertIn(
            "RuntimeError: callback-only failure",
            manager.public("unexpected-background")["background_error"],
        )
        self.assertNotIn("unexpected-background", manager._background_futures)

        manager.create(
            [self.phase("phase", "phase")], execution_id="cancelled-background"
        )
        record = manager.get("cancelled-background")
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease("cancelled-background"):
            manager.store.reserve_checkpoint("cancelled-background", 1024)
        cancelled_future = Future()
        cancelled_future.cancel()
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures["cancelled-background"] = cancelled_future
        manager._active_cancellations["cancelled-background"] = cancellation_event
        manager._finish_background(
            "cancelled-background", cancelled_future, cancellation_event
        )

        cancelled = manager.public("cancelled-background")
        self.assertEqual(cancelled["execution_status"], "interrupted")
        self.assertFalse(
            manager.store._reservation_path("cancelled-background").exists()
        )

        manager.create(
            [self.phase("phase", "phase")], execution_id="cancel-save-failure"
        )
        record = manager.get("cancel-save-failure")
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        cancelled_future = Future()
        cancelled_future.cancel()
        with patch.object(
            manager.store, "save", side_effect=OSError("cannot checkpoint cancellation")
        ):
            manager._finish_background(
                "cancel-save-failure",
                cancelled_future,
                execution._BackgroundCancellation("a" * 32),
            )
        failure = manager._background_failures["cancel-save-failure"]
        self.assertIn("could not be saved", failure.message)
        self.assertEqual(failure.code, "execution_storage_error")
        self.assertEqual(failure.output_epoch, record["output_epoch"])
        public = manager.public("cancel-save-failure")
        self.assertIn("could not be saved", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_storage_error")

    def test_pre_lease_cancellation_cleans_up_without_busy_failure(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "pre-lease-cancellation-cleanup"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        original_lease = manager.store.lease
        lease_attempts = 0

        def lease_busy_once_then_delegate(active_id):
            nonlocal lease_attempts
            lease_attempts += 1
            if lease_attempts == 1:
                manager._active_cancellations[active_id].set()
                raise ExecutionBusyError("execution lease busy")
            return original_lease(active_id)

        submitted = {}

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            submitted["run"] = run_background
            return future

        with (
            patch.object(
                manager._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                manager.store,
                "lease",
                side_effect=lease_busy_once_then_delegate,
            ),
        ):
            manager._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            submitted["run"]()
            submitted["future"].set_result(None)

        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertFalse(manager.store._reservation_path(execution_id).exists())
        self.assertNotIn(execution_id, manager._background_failures)
        self.assertNotIn(execution_id, manager._background_futures)
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertNotIn("background_error", manager.public(execution_id))

    def test_pre_lease_cancellation_waits_for_cross_manager_lease(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "pre-lease-cancellation-cross-manager-lease"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        with manager_a.store.lease(execution_id):
            manager_a.store.reserve_checkpoint(execution_id, 1024)

        submitted = {}

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            submitted["run"] = run_background
            return future

        lease_acquired = threading.Event()
        lease_release = threading.Event()

        def hold_lease():
            with manager_b.store.lease(execution_id):
                lease_acquired.set()
                self.assertTrue(lease_release.wait(30))

        lease_thread = threading.Thread(target=hold_lease)
        lease_thread.start()
        self.assertTrue(lease_acquired.wait(30))

        cleanup_started = threading.Event()
        original_lease = manager_a.store.lease

        def tracked_lease(active_id):
            if active_id == execution_id and not cleanup_started.is_set():
                cleanup_started.set()
            return original_lease(active_id)

        with (
            patch.object(
                manager_a._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                manager_a.store,
                "lease",
                side_effect=tracked_lease,
            ),
        ):
            manager_a._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            manager_a._active_cancellations[execution_id].set()
            worker_thread = threading.Thread(target=submitted["run"])
            worker_thread.start()
            self.assertTrue(cleanup_started.wait(30))
            lease_release.set()
            worker_thread.join(30)
            submitted["future"].set_result(None)

        lease_thread.join(30)
        self.assertFalse(lease_thread.is_alive())
        self.assertFalse(worker_thread.is_alive())

        persisted = manager_a.store.load(execution_id, recover=False)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertFalse(manager_a.store._reservation_path(execution_id).exists())
        self.assertNotIn(execution_id, manager_a._background_failures)
        self.assertNotIn(execution_id, manager_a._background_futures)
        self.assertNotIn(execution_id, manager_a._active_cancellations)

        public = manager_b.public(execution_id)
        self.assertFalse(public["execution_in_progress"])
        self.assertTrue(public["resume"]["available"])
        self.assertNotIn("background_error", public)

    def test_pre_lease_cancellation_timeout_retains_active_slot(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "pre-lease-cancellation-timeout"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        with manager_a.store.lease(execution_id):
            manager_a.store.reserve_checkpoint(execution_id, 1024)

        submitted = {}

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            submitted["run"] = run_background
            return future

        lease_acquired = threading.Event()
        lease_release = threading.Event()

        def hold_lease():
            with manager_b.store.lease(execution_id):
                lease_acquired.set()
                self.assertTrue(lease_release.wait(30))

        lease_thread = threading.Thread(target=hold_lease)
        lease_thread.start()
        self.assertTrue(lease_acquired.wait(30))

        current_time = 0.0
        sleep_count = 0

        def advance_time(_duration):
            nonlocal current_time, sleep_count
            current_time += 1.0
            sleep_count += 1

        def current_monotonic_time():
            return current_time

        with (
            patch.object(
                manager_a._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                execution.scheduling.time,
                "monotonic",
                side_effect=current_monotonic_time,
            ),
            patch.object(
                execution.scheduling.time,
                "sleep",
                side_effect=advance_time,
            ),
        ):
            manager_a._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            manager_a._active_cancellations[execution_id].set()
            worker_thread = threading.Thread(target=submitted["run"])
            worker_thread.start()
            worker_thread.join(30)
            self.assertFalse(worker_thread.is_alive())
            submitted["future"].set_result(None)

        lease_release.set()
        lease_thread.join(30)
        self.assertFalse(lease_thread.is_alive())

        self.assertEqual(sleep_count, 30)
        self.assertIn(execution_id, manager_a._background_futures)
        self.assertIn(execution_id, manager_a._active_cancellations)
        persisted = manager_a.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)

        public = manager_b.public(execution_id)
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])

        capacity = manager_a.capacity()
        self.assertEqual(capacity["background_execution_active"], 1)
        self.assertEqual(capacity["background_execution_queued"], 0)
        self.assertEqual(
            capacity["background_execution_limit"]
            - capacity["background_execution_active"]
            - capacity["background_execution_queued"],
            MAX_BACKGROUND_EXECUTIONS - 1,
        )

        report = manager_a.shutdown(0.1)
        self.assertEqual(report["unfinished_execution_ids"], [execution_id])
        self.assertEqual(report["unfinished_execution_count"], 1)
        self.assertIn(execution_id, manager_a._background_futures)
        self.assertIn(execution_id, manager_a._active_cancellations)

        manager_c = PhaseExecutionManager(
            manager_a.store.state_dir,
            command_runner=Runner(),
        )
        self.addCleanup(manager_c.shutdown, 1)
        resumed = manager_c.resume(execution_id)
        self.assertEqual(resumed["execution_status"], "completed")
        persisted = manager_c.store.load(execution_id, recover=False)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)

    def test_shutdown_cancellation_cleanup_is_bounded_by_grace_deadline(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "shutdown-cancellation-grace-deadline"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        with manager_a.store.lease(execution_id):
            manager_a.store.reserve_checkpoint(execution_id, 1024)

        submitted = {}

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            return future

        def cancel_queued_work(**_kwargs):
            submitted["future"].cancel()

        lease_acquired = threading.Event()
        lease_release = threading.Event()

        def hold_lease():
            with manager_b.store.lease(execution_id):
                lease_acquired.set()
                self.assertTrue(lease_release.wait(30))

        lease_thread = threading.Thread(target=hold_lease)
        lease_thread.start()
        self.assertTrue(lease_acquired.wait(30))

        busy_wait_calls = 0

        def record_busy_wait(_duration):
            nonlocal busy_wait_calls
            busy_wait_calls += 1

        with (
            patch.object(
                manager_a._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                manager_a._background_executor,
                "shutdown",
                side_effect=cancel_queued_work,
            ),
            patch.object(
                execution.scheduling.time,
                "sleep",
                side_effect=record_busy_wait,
            ),
        ):
            manager_a._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            self.assertIn(execution_id, manager_a._background_futures)
            shutdown_started = time.perf_counter()
            report = manager_a.shutdown(0)
            shutdown_elapsed = time.perf_counter() - shutdown_started

        lease_release.set()
        lease_thread.join(30)
        self.assertFalse(lease_thread.is_alive())

        self.assertLess(shutdown_elapsed, 5.0)
        self.assertEqual(busy_wait_calls, 0)
        self.assertEqual(report["unfinished_execution_ids"], [execution_id])
        self.assertEqual(report["unfinished_execution_count"], 1)
        cancellation_event = manager_a._active_cancellations[execution_id]
        self.assertTrue(cancellation_event.cleanup_pending)
        self.assertFalse(cancellation_event.reservation_release_pending)
        self.assertIn(execution_id, manager_a._background_futures)
        self.assertIn(execution_id, manager_a._active_cancellations)
        persisted = manager_a.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertTrue(manager_a.store._reservation_path(execution_id).exists())

        capacity = manager_a.capacity()
        self.assertEqual(capacity["background_execution_active"], 1)
        self.assertEqual(capacity["background_execution_queued"], 0)

    def test_pre_lease_cancellation_transient_load_failure_retries_cleanup(self):
        manager_a, manager_b = self.shared_managers()
        execution_id = "pre-lease-cancellation-transient-load"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        with manager_a.store.lease(execution_id):
            manager_a.store.reserve_checkpoint(execution_id, 1024)

        submitted = {}

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            submitted["run"] = run_background
            return future

        original_load = manager_a.store.load
        load_calls = []

        def load_fails_twice(*args, **kwargs):
            load_calls.append(args)
            if len(load_calls) <= 2:
                raise OSError("transient load failure")
            return original_load(*args, **kwargs)

        with (
            patch.object(
                manager_a._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                manager_a.store,
                "load",
                side_effect=load_fails_twice,
            ),
        ):
            manager_a._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            cancellation_event = manager_a._active_cancellations[execution_id]
            cancellation_event.set()
            submitted["run"]()
            submitted["future"].set_result(None)

        self.assertEqual(len(load_calls), 2)
        self.assertTrue(cancellation_event.cleanup_pending)
        self.assertIn(execution_id, manager_a._background_futures)
        self.assertIn(execution_id, manager_a._active_cancellations)
        persisted = manager_a.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertTrue(manager_a.store._reservation_path(execution_id).exists())

        public = manager_b.public(execution_id)
        self.assertTrue(public["execution_in_progress"])
        self.assertFalse(public["resume"]["available"])

        capacity = manager_a.capacity()
        self.assertEqual(capacity["background_execution_active"], 1)
        self.assertEqual(capacity["background_execution_queued"], 0)

        report = manager_a.shutdown(0.1)
        self.assertEqual(report["unfinished_execution_ids"], [execution_id])
        self.assertEqual(report["unfinished_execution_count"], 1)

        manager_a._finish_background(
            execution_id,
            submitted["future"],
            cancellation_event,
        )

        persisted = manager_a.store.load(execution_id, recover=False)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertFalse(manager_a.store._reservation_path(execution_id).exists())
        self.assertNotIn(execution_id, manager_a._background_failures)
        self.assertNotIn(execution_id, manager_a._background_futures)
        self.assertNotIn(execution_id, manager_a._active_cancellations)

        public = manager_b.public(execution_id)
        self.assertFalse(public["execution_in_progress"])
        self.assertTrue(public["resume"]["available"])
        self.assertNotIn("background_error", public)

    def test_pre_lease_cancellation_release_failure_retries_release_from_callback(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "pre-lease-cancellation-release-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        submitted = {}

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            submitted["run"] = run_background
            return future

        original_release = manager.store.release_checkpoint
        release_calls = 0

        def fail_first_release(active_id):
            nonlocal release_calls
            release_calls += 1
            if release_calls == 1:
                raise OSError("reservation release failed")
            return original_release(active_id)

        with (
            patch.object(
                manager._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=fail_first_release,
            ),
        ):
            manager._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            manager._active_cancellations[execution_id].set()
            worker_thread = threading.Thread(target=submitted["run"])
            worker_thread.start()
            worker_thread.join(30)
            self.assertFalse(worker_thread.is_alive())

            cancellation_event = manager._active_cancellations[execution_id]
            self.assertTrue(cancellation_event.cleanup_pending)
            self.assertTrue(cancellation_event.reservation_release_pending)
            self.assertIn(execution_id, manager._background_futures)

            submitted["future"].set_result(None)

        self.assertEqual(release_calls, 2)
        self.assertFalse(cancellation_event.cleanup_pending)
        self.assertFalse(cancellation_event.reservation_release_pending)
        self.assertNotIn(execution_id, manager._background_futures)
        self.assertNotIn(execution_id, manager._active_cancellations)
        self.assertFalse(manager.store._reservation_path(execution_id).exists())
        persisted = manager.store.load(execution_id, recover=False)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertEqual(persisted["execution_status"], "interrupted")

    def test_cancelled_future_cleanup_timeout_retains_active_slot(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancelled-future-cleanup-timeout"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        cancelled_future = Future()
        cancelled_future.cancel()
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures[execution_id] = cancelled_future
        manager._active_cancellations[execution_id] = cancellation_event

        with patch.object(
            manager.store,
            "lease",
            side_effect=ExecutionBusyError("lease remains busy"),
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
                lease_deadline=0.0,
            )

        self.assertTrue(cancellation_event.cleanup_pending)
        self.assertIn(execution_id, manager._background_futures)
        self.assertIn(execution_id, manager._active_cancellations)
        persisted = manager.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)

        capacity = manager.capacity()
        self.assertEqual(capacity["background_execution_active"], 1)
        self.assertEqual(capacity["background_execution_queued"], 0)

    def test_cancelled_cleanup_storage_errors_require_retry(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancelled-cleanup-storage-errors"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        with patch.object(
            manager.store,
            "lease",
            side_effect=OSError("lease storage failed"),
        ):
            result = manager._record_cancelled_before_start(
                execution_id,
                "a" * 32,
            )

        self.assertIs(
            result,
            execution.scheduling._CancelledCleanupResult.RETRY_REQUIRED,
        )
        persisted = manager.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertTrue(manager.store._reservation_path(execution_id).exists())

        with patch.object(
            manager.store,
            "release_checkpoint",
            side_effect=OSError("reservation release failed"),
        ):
            result = manager._record_cancelled_before_start(
                execution_id,
                "a" * 32,
            )

        self.assertIs(
            result,
            execution.scheduling._CancelledCleanupResult.RELEASE_PENDING,
        )
        persisted = manager.store.load(execution_id, recover=False)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertTrue(manager.store._reservation_path(execution_id).exists())

    def test_cancelled_cleanup_reservation_release_failure_retries_release_only(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancelled-cleanup-reservation-release-retry"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        cancelled_future = Future()
        cancelled_future.cancel()
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures[execution_id] = cancelled_future
        manager._active_cancellations[execution_id] = cancellation_event

        original_load = manager.store.load
        original_release = manager.store.release_checkpoint
        load_calls = 0
        release_failures_remaining = 2

        def track_load(active_id, recover=True):
            nonlocal load_calls
            load_calls += 1
            return original_load(active_id, recover=recover)

        def fail_first_two_releases(active_id):
            nonlocal release_failures_remaining
            if release_failures_remaining > 0:
                release_failures_remaining -= 1
                raise OSError("reservation release failed")
            return original_release(active_id)

        with (
            patch.object(manager.store, "load", side_effect=track_load),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=fail_first_two_releases,
            ),
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
            )
            self.assertEqual(load_calls, 1)
            self.assertTrue(cancellation_event.cleanup_pending)
            self.assertTrue(cancellation_event.reservation_release_pending)
            self.assertIn(execution_id, manager._background_futures)
            self.assertIn(execution_id, manager._active_cancellations)

            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
            )
            self.assertEqual(load_calls, 1)
            self.assertTrue(cancellation_event.cleanup_pending)
            self.assertTrue(cancellation_event.reservation_release_pending)
            self.assertIn(execution_id, manager._background_futures)
            self.assertIn(execution_id, manager._active_cancellations)

            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
            )
            self.assertEqual(load_calls, 1)
            self.assertFalse(cancellation_event.cleanup_pending)
            self.assertFalse(cancellation_event.reservation_release_pending)
            self.assertNotIn(execution_id, manager._background_futures)
            self.assertNotIn(execution_id, manager._active_cancellations)

        persisted = manager.store.load(execution_id, recover=False)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")
        self.assertFalse(manager.store._reservation_path(execution_id).exists())

    def test_unverified_cancelled_cleanup_release_failure_requires_full_retry(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancelled-cleanup-unverified-release-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        with (
            patch.object(
                manager.store,
                "save",
                side_effect=OSError("cannot checkpoint cancellation"),
            ),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=OSError("reservation release failed"),
            ),
        ):
            result = manager._record_cancelled_before_start(
                execution_id,
                "a" * 32,
            )

        self.assertIs(
            result,
            execution.scheduling._CancelledCleanupResult.RETRY_REQUIRED,
        )
        persisted = manager.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertTrue(manager.store._reservation_path(execution_id).exists())
        failure = manager._background_failures[execution_id]
        self.assertIn("could not be saved", failure.message)

    def test_cancelled_cleanup_save_failure_before_commit_retains_cleanup_state(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancelled-cleanup-save-failure-before-commit"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        cancelled_future = Future()
        cancelled_future.cancel()
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures[execution_id] = cancelled_future
        manager._active_cancellations[execution_id] = cancellation_event

        with patch.object(
            manager.store,
            "save",
            side_effect=OSError("cannot checkpoint cancellation"),
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
            )

        self.assertTrue(cancellation_event.cleanup_pending)
        self.assertFalse(cancellation_event.reservation_release_pending)
        self.assertIn(execution_id, manager._background_futures)
        self.assertIn(execution_id, manager._active_cancellations)
        persisted = manager.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertEqual(persisted["phases"][0]["status"], "pending")
        self.assertTrue(manager.store._reservation_path(execution_id).exists())
        failure = manager._background_failures[execution_id]
        self.assertIn("could not be saved", failure.message)
        self.assertEqual(
            manager.capacity()["background_execution_active"],
            1,
        )

    def test_running_worker_shutdown_cleanup_uses_shutdown_deadline(self):
        manager_a, manager_b = self.shared_managers()
        self.addCleanup(manager_a.shutdown, 1)
        self.addCleanup(manager_b.shutdown, 1)
        execution_id = "running-worker-shutdown-deadline"
        manager_a.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager_a.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager_a.store.save(record)
        with manager_a.store.lease(execution_id):
            manager_a.store.reserve_checkpoint(execution_id, 1024)

        lease_acquired = threading.Event()
        lease_release = threading.Event()

        def hold_lease():
            with manager_b.store.lease(execution_id):
                lease_acquired.set()
                self.assertTrue(lease_release.wait(30))

        lease_thread = threading.Thread(target=hold_lease)
        lease_thread.start()
        self.assertTrue(lease_acquired.wait(30))

        submitted = {}
        worker_waiting = threading.Event()
        worker_done = threading.Event()

        def capture_submit(run_background):
            future = Future()
            submitted["future"] = future
            submitted["run"] = run_background
            return future

        def record_worker_wait(_duration):
            worker_waiting.set()

        def run_worker():
            submitted["run"]()
            worker_done.set()

        with (
            patch.object(
                execution.scheduling,
                "_BACKGROUND_LEASE_WAIT_SECONDS",
                10.0,
            ),
            patch.object(
                manager_a._background_executor,
                "submit",
                side_effect=capture_submit,
            ),
            patch.object(
                execution.scheduling.time,
                "sleep",
                side_effect=record_worker_wait,
            ),
        ):
            manager_a._submit_background(
                execution_id,
                resume=False,
                options={},
                owner_token="a" * 32,
            )
            worker_thread = threading.Thread(target=run_worker)
            worker_thread.start()
            self.assertTrue(worker_waiting.wait(30))
            shutdown_started = time.perf_counter()
            report = manager_a.shutdown(0)
            worker_elapsed = time.perf_counter() - shutdown_started

        self.assertTrue(worker_done.wait(1))
        worker_thread.join(1)
        self.assertFalse(worker_thread.is_alive())
        self.assertLess(worker_elapsed, 0.5)
        self.assertEqual(report["unfinished_execution_ids"], [execution_id])
        cancellation_event = manager_a._active_cancellations[execution_id]
        self.assertTrue(cancellation_event.cleanup_pending)
        self.assertFalse(cancellation_event.reservation_release_pending)
        self.assertIn(execution_id, manager_a._background_futures)
        self.assertIn(execution_id, manager_a._active_cancellations)
        persisted = manager_a.store.load(execution_id, recover=False)
        self.assertIn("worker_scheduled", persisted)
        self.assertEqual(persisted["worker_owner"], "a" * 32)
        self.assertTrue(manager_a.store._reservation_path(execution_id).exists())

        lease_release.set()
        lease_thread.join(30)
        self.assertFalse(lease_thread.is_alive())

    def test_reservation_release_failure_schedules_release_only_retry(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "reservation-release-automatic-retry"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        cancelled_future = Future()
        cancelled_future.cancel()
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures[execution_id] = cancelled_future
        manager._active_cancellations[execution_id] = cancellation_event

        original_load = manager.store.load
        original_release = manager.store.release_checkpoint
        load_calls = 0
        release_calls = 0
        release_succeeded = threading.Event()

        def track_load(active_id, recover=True):
            nonlocal load_calls
            load_calls += 1
            return original_load(active_id, recover=recover)

        def fail_first_release(active_id):
            nonlocal release_calls
            release_calls += 1
            if release_calls == 1:
                raise OSError("reservation release failed")
            result = original_release(active_id)
            release_succeeded.set()
            return result

        with (
            patch.object(
                execution.scheduling,
                "_RESERVATION_RELEASE_RETRY_DELAY_SECONDS",
                0.0,
            ),
            patch.object(manager.store, "load", side_effect=track_load),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=fail_first_release,
            ),
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
            )
            self.assertTrue(release_succeeded.wait(1))

        self.assertEqual(load_calls, 1)
        self.assertEqual(release_calls, 2)
        self.assertFalse(cancellation_event.cleanup_pending)
        self.assertFalse(cancellation_event.reservation_release_pending)
        self.assertFalse(cancellation_event.reservation_release_retry_scheduled)
        self.assertNotIn(execution_id, manager._background_futures)
        self.assertNotIn(execution_id, manager._active_cancellations)
        persisted = manager.store.load(execution_id, recover=False)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")
        self.assertFalse(manager.store._reservation_path(execution_id).exists())

    def test_reservation_release_retry_is_bounded_after_second_failure(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "reservation-release-bounded-retry"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        with manager.store.lease(execution_id):
            manager.store.reserve_checkpoint(execution_id, 1024)

        cancelled_future = Future()
        cancelled_future.cancel()
        cancellation_event = execution._BackgroundCancellation("a" * 32)
        manager._background_futures[execution_id] = cancelled_future
        manager._active_cancellations[execution_id] = cancellation_event

        original_load = manager.store.load
        load_calls = 0
        release_calls = 0
        second_failure = threading.Event()

        def track_load(active_id, recover=True):
            nonlocal load_calls
            load_calls += 1
            return original_load(active_id, recover=recover)

        def fail_first_two_releases(active_id):
            nonlocal release_calls
            release_calls += 1
            if release_calls == 2:
                second_failure.set()
            if release_calls <= 2:
                raise OSError("reservation release failed")
            return manager.store.release_checkpoint(active_id)

        with (
            patch.object(
                execution.scheduling,
                "_RESERVATION_RELEASE_RETRY_DELAY_SECONDS",
                0.0,
            ),
            patch.object(manager.store, "load", side_effect=track_load),
            patch.object(
                manager.store,
                "release_checkpoint",
                side_effect=fail_first_two_releases,
            ),
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                cancellation_event,
            )
            self.assertTrue(second_failure.wait(1))
            time.sleep(0.05)

        self.assertEqual(load_calls, 1)
        self.assertEqual(release_calls, 2)
        self.assertTrue(cancellation_event.cleanup_pending)
        self.assertTrue(cancellation_event.reservation_release_pending)
        self.assertTrue(cancellation_event.reservation_release_retry_scheduled)
        self.assertIn(execution_id, manager._background_futures)
        self.assertIn(execution_id, manager._active_cancellations)
        self.assertTrue(manager.store._reservation_path(execution_id).exists())

    def test_cancelled_before_start_fallback_preserves_legacy_output_epoch(self):
        manager = self.manager()
        execution_id = "legacy-cancel-save-failure"
        self.persist_legacy_record(manager, execution_id)
        cancelled_future = Future()
        cancelled_future.cancel()
        original_prepare = execution.storage._prepare_execution_record_for_save

        def mutate_then_fail(saved_record, **kwargs):
            original_prepare(saved_record)
            raise OSError("cannot checkpoint cancellation")

        with patch.object(manager.store, "save", side_effect=mutate_then_fail):
            manager._finish_background(
                execution_id,
                cancelled_future,
                execution._BackgroundCancellation("a" * 32),
            )

        failure = manager._background_failures[execution_id]
        self.assertEqual(failure.owner_token, "a" * 32)
        self.assertIsNone(failure.output_epoch)
        self.assertIsNone(
            manager.store.load(execution_id, recover=False)["output_epoch"]
        )
        public = manager.public(execution_id)
        self.assertIn("could not be saved", public["background_error"])
        self.assertEqual(public["background_error_code"], "execution_storage_error")

    def test_cancelled_before_start_fallback_rebinds_after_committed_save_failure(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancel-save-committed-fsync-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        original_save = manager.store.save
        cancelled_future = Future()
        cancelled_future.cancel()

        def save_then_raise(saved_record, **kwargs):
            original_save(saved_record, **kwargs)
            raise OSError("directory sync failed")

        with patch.object(manager.store, "save", side_effect=save_then_raise):
            manager._finish_background(
                execution_id,
                cancelled_future,
                execution._BackgroundCancellation("a" * 32),
            )

        persisted = manager.store.load(execution_id, recover=False)
        self.assertNotIn("worker_scheduled", persisted)
        self.assertNotIn("worker_owner", persisted)
        self.assertEqual(persisted["execution_status"], "interrupted")
        self.assertEqual(persisted["phases"][0]["status"], "interrupted")

        failure = manager._background_failures[execution_id]
        self.assertIn("directory sync failed", failure.message)
        self.assertEqual(failure.code, "execution_storage_error")
        self.assertEqual(failure.owner_token, "")
        self.assertEqual(failure.output_epoch, persisted["output_epoch"])
        self.assertEqual(
            failure.worker_generation,
            _background_failure_worker_generation(persisted),
        )

        public = manager.public(execution_id)
        listed = next(
            item
            for item in manager.list_public()
            if item.get("execution_id") == execution_id
        )
        for payload in (public, listed):
            self.assertIn("directory sync failed", payload["background_error"])
            self.assertEqual(
                payload["background_error_code"], "execution_storage_error"
            )

    def test_cancelled_before_start_fallback_preserves_pre_save_identity_when_verify_fails(
        self,
    ):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "cancel-save-committed-verify-failure"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)
        pre_save_output_epoch = record["output_epoch"]
        pre_save_worker_generation = _background_failure_worker_generation(record)

        original_save = manager.store.save
        original_load = manager.store.load
        cancelled_future = Future()
        cancelled_future.cancel()
        load_attempts = 0

        def save_then_raise(saved_record, **kwargs):
            original_save(saved_record, **kwargs)
            raise OSError("directory sync failed")

        def load_once_then_fail(active_id, recover=True):
            nonlocal load_attempts
            load_attempts += 1
            if load_attempts == 1:
                return original_load(active_id, recover=recover)
            raise OSError("verification load failed")

        with (
            patch.object(manager.store, "save", side_effect=save_then_raise),
            patch.object(manager.store, "load", side_effect=load_once_then_fail),
        ):
            manager._finish_background(
                execution_id,
                cancelled_future,
                execution._BackgroundCancellation("a" * 32),
            )

        persisted = manager.store.load(execution_id, recover=False)
        self.assertNotIn("worker_owner", persisted)
        self.assertEqual(persisted["execution_status"], "interrupted")

        failure = manager._background_failures[execution_id]
        self.assertIn("directory sync failed", failure.message)
        self.assertEqual(failure.code, "execution_storage_error")
        self.assertEqual(failure.owner_token, "a" * 32)
        self.assertEqual(failure.output_epoch, pre_save_output_epoch)
        self.assertEqual(failure.worker_generation, pre_save_worker_generation)
        self.assertNotIn("background_error", manager.public(execution_id))

    def test_background_shutdown_cancels_active_work_and_reports_unfinished_ids(self):
        manager = self.manager()
        cancellation_event = threading.Event()
        future = Future()
        manager._active_cancellations["unfinished"] = cancellation_event
        manager._background_futures["unfinished"] = future

        with patch.object(
            manager._background_executor, "shutdown"
        ) as executor_shutdown:
            report = manager.shutdown(0)

        self.assertTrue(cancellation_event.is_set())
        self.assertEqual(report["unfinished_execution_ids"], ["unfinished"])
        executor_shutdown.assert_called_once_with(wait=False, cancel_futures=True)

    def test_shutdown_waits_for_background_resume_submission(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-resume-shutdown-submission"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)

        slow_future = Future()
        manager._active_cancellations["slow-background"] = threading.Event()
        manager._background_futures["slow-background"] = slow_future

        worker_entered = threading.Event()
        worker_release = threading.Event()
        shutdown_waiting = threading.Event()
        shutdown_reports = []
        shutdown_errors = []

        class ObservableRetirementLock:
            def __init__(self):
                self._lock = threading.RLock()
                self._owner = None

            def __enter__(self):
                current_thread = threading.current_thread()
                if self._owner is not None and self._owner is not current_thread:
                    shutdown_waiting.set()
                self._lock.acquire()
                if self._owner is None:
                    self._owner = current_thread
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                self._lock.release()
                if not self._lock._is_owned():
                    self._owner = None

        original_lock = manager._retirement_lock
        original_reserve = manager._reserve_background_resume
        original_submit = manager._background_executor.submit
        manager._retirement_lock = ObservableRetirementLock()
        shutdown_thread = None

        def run_shutdown():
            try:
                shutdown_reports.append(manager.shutdown(0))
            except BaseException as exc:
                shutdown_errors.append(exc)

        def reserve_then_start_shutdown(*args, **kwargs):
            nonlocal shutdown_thread
            original_reserve(*args, **kwargs)
            shutdown_thread = threading.Thread(
                target=run_shutdown, name="shutdown-race"
            )
            shutdown_thread.start()
            self.assertTrue(shutdown_waiting.wait(timeout=5))

        def blocked_run(record, **kwargs):
            worker_entered.set()
            self.assertTrue(worker_release.wait(timeout=5))
            return record

        def submit_and_wait_for_worker(worker):
            future = original_submit(worker)
            self.assertTrue(worker_entered.wait(timeout=5))
            return future

        try:
            with (
                patch.object(manager, "_run", side_effect=blocked_run),
                patch.object(
                    manager,
                    "_reserve_background_resume",
                    side_effect=reserve_then_start_shutdown,
                ),
                patch.object(
                    manager._background_executor,
                    "submit",
                    side_effect=submit_and_wait_for_worker,
                ),
            ):
                manager.resume_background(execution_id)

            deadline = time.monotonic() + 5
            while not shutdown_reports and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertFalse(shutdown_errors)
            self.assertEqual(len(shutdown_reports), 1)
            report = shutdown_reports[0]
            self.assertEqual(
                set(report["unfinished_execution_ids"]),
                {"slow-background", execution_id},
            )

            resumed_future = manager._background_futures[execution_id]
            worker_release.set()
            resumed_future.result(timeout=5)
            deadline = time.monotonic() + 5
            while execution_id in manager._background_futures and (
                time.monotonic() < deadline
            ):
                time.sleep(0.01)
            self.assertNotIn(execution_id, manager._background_futures)
        finally:
            worker_release.set()
            if shutdown_thread is not None:
                shutdown_thread.join(timeout=5)
            manager._retirement_lock = original_lock

    def test_cancel_request_reports_active_and_inactive_executions(self):
        manager = self.manager()
        manager.create([self.phase("phase", "phase")], execution_id="cancel-request")
        cancellation_event = threading.Event()
        manager._active_cancellations["cancel-request"] = cancellation_event

        active = manager.request_cancel("cancel-request")
        self.assertTrue(cancellation_event.is_set())
        self.assertTrue(active["execution_in_progress"])
        self.assertTrue(active["cancellation_requested"])

        manager._active_cancellations.clear()
        inactive = manager.request_cancel("cancel-request")
        self.assertFalse(inactive["cancellation_requested"])
