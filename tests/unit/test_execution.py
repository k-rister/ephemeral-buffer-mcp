"""Tests for durable phase-level execution and resume behavior."""

import ctypes
import errno
import io
import json
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ephemeral_buffer_mcp.execution as execution
import ephemeral_buffer_mcp.process_control as process_control
import ephemeral_buffer_mcp.process_tree as process_tree
from ephemeral_buffer_mcp.capture_utils import BoundedCommandResult
from ephemeral_buffer_mcp.execution import (
    MAX_EXECUTION_PHASES,
    MAX_PHASE_ATTEMPTS,
    MAX_PHASE_NAME_BYTES,
    ExecutionBusyError,
    ExecutionStore,
    PhaseExecutionManager,
)


class Runner:
    def __init__(self, results=None):
        self.results = results or {}
        self.calls = []

    def __call__(self, command, cwd, max_output_bytes, timeout_seconds):
        self.calls.append((command, cwd, max_output_bytes, timeout_seconds))
        result = self.results.get(
            command, (f"output:{command}", 0, False, len(command), False)
        )
        if isinstance(result, BaseException):
            raise result
        if callable(result):
            return result(command, cwd, max_output_bytes, timeout_seconds)
        return result


class TestPhaseExecutionManager(unittest.TestCase):
    def manager(self, runner=None, max_output_bytes=4096, process_cleanup=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        return PhaseExecutionManager(
            directory.name,
            max_output_bytes=max_output_bytes,
            command_runner=runner or Runner(),
            process_cleanup=process_cleanup,
        )

    @staticmethod
    def phase(name, command, **overrides):
        value = {"name": name, "command": command}
        value.update(overrides)
        return value

    def partial_retirement(self, manager, execution_id, archive_path):
        record_path = manager.store._path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", fail_record_unlink):
            return manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

    @staticmethod
    def pending_archive(archive_path):
        with tarfile.open(archive_path, "w") as archive:
            info = tarfile.TarInfo("pending.txt")
            info.size = 1
            archive.addfile(info, io.BytesIO(b"x"))
        return archive_path

    def test_success_persists_output_and_fresh_manager_skips_completed_phases(self):
        runner = Runner()
        manager = self.manager(runner)
        result = manager.start(
            [self.phase("prepare", "prepare"), self.phase("verify", "verify")],
            execution_id="successful-execution",
            label="release preparation",
            cwd="/tmp",
            timeout_seconds=4,
            max_output_bytes=1024,
        )

        self.assertEqual(result["execution_status"], "completed")
        self.assertFalse(result["partial"])
        self.assertEqual(result["completed_phase_count"], 2)
        self.assertEqual([call[0] for call in runner.calls], ["prepare", "verify"])
        self.assertEqual(
            [event["status"] for event in result["phases"][0]["events"]],
            ["started", "completed"],
        )
        self.assertEqual(result["phases"][0]["output_bytes"], len("output:prepare"))
        self.assertEqual(result["resume"]["available"], False)

        fresh_runner = Runner({"prepare": AssertionError("completed phase reran")})
        fresh = PhaseExecutionManager(
            manager.store.state_dir, command_runner=fresh_runner
        )
        self.assertEqual(
            fresh.public("successful-execution")["execution_status"], "completed"
        )
        self.assertEqual(
            fresh.output("successful-execution", "prepare")["phases"][0]["output"],
            "output:prepare",
        )
        self.assertEqual(fresh_runner.calls, [])
        self.assertEqual(
            fresh.get("successful-execution")["label"], "release preparation"
        )

    def test_get_returns_internal_record_with_phase_output(self):
        manager = self.manager()
        manager.start(
            [self.phase("build", "build")],
            execution_id="get-output",
        )

        self.assertEqual(
            manager.get("get-output")["phases"][0]["output"],
            "output:build",
        )

    def test_failed_phase_requires_explicit_retry_and_later_phases_wait(self):
        attempts = {"tests": 0}

        def test_result(*_args):
            attempts["tests"] += 1
            return (
                "failure" if attempts["tests"] == 1 else "pass",
                1 if attempts["tests"] == 1 else 0,
                False,
                7,
                False,
            )

        runner = Runner({"tests": test_result})
        manager = self.manager(runner)
        phases = [
            self.phase("tests", "tests"),
            self.phase("deploy", "deploy", side_effects="unsafe"),
        ]
        first = manager.start(phases, execution_id="retry-execution")
        self.assertEqual(first["execution_status"], "partial")
        self.assertEqual(
            [phase["status"] for phase in first["phases"]], ["failed", "pending"]
        )

        unchanged = manager.resume("retry-execution")
        self.assertEqual(unchanged["phases"][0]["attempts"], 1)
        self.assertTrue(unchanged["resume"]["retry_required"])
        self.assertEqual(len(runner.calls), 1)

        completed = manager.resume("retry-execution", retry_failed=True)
        self.assertEqual(completed["execution_status"], "completed")
        self.assertEqual(
            [call[0] for call in runner.calls], ["tests", "tests", "deploy"]
        )
        self.assertEqual(len(completed["phases"][0]["attempt_results"]), 2)
        self.assertEqual(completed["phases"][0]["attempt_results"][0]["exit_code"], 1)

    def test_timed_out_unsafe_phase_requires_confirmation(self):
        attempts = {"deploy": 0}

        def timeout_then_success(*_args):
            attempts["deploy"] += 1
            return (
                "partial deploy",
                124 if attempts["deploy"] == 1 else 0,
                False,
                13,
                attempts["deploy"] == 1,
            )

        runner = Runner({"deploy": timeout_then_success})
        manager = self.manager(runner, process_cleanup=lambda: None)
        initial = manager.start(
            [
                self.phase(
                    "deploy",
                    "deploy",
                    unsafe_side_effects=True,
                    idempotency_key="deploy-v1",
                )
            ],
            execution_id="unsafe-timeout",
        )
        self.assertEqual(initial["phases"][0]["status"], "timed_out")
        self.assertTrue(initial["resume"]["unsafe_confirmation_required"])

        blocked = manager.resume("unsafe-timeout", retry_failed=True)
        self.assertEqual(blocked["phases"][0]["attempts"], 1)
        self.assertEqual(len(runner.calls), 1)

        completed = manager.resume(
            "unsafe-timeout", retry_failed=True, confirm_unsafe=True
        )
        self.assertEqual(completed["execution_status"], "completed")
        self.assertEqual(completed["phases"][0]["attempts"], 2)

    def test_attempt_limit_is_terminal_and_does_not_grow_retry_history(self):
        manager = self.manager()
        manager.create(
            [self.phase("limited", "limited")], execution_id="terminal-limit"
        )
        record = manager.get("terminal-limit")
        record["phases"][0]["status"] = "failed"
        record["phases"][0]["attempts"] = MAX_PHASE_ATTEMPTS
        manager._refresh_overall_status(record)
        manager.store.save(record)
        observed = manager.public("terminal-limit")
        self.assertTrue(observed["resume"]["attempt_limit_reached"])
        self.assertFalse(observed["resume"]["available"])
        self.assertFalse(observed["resume"]["retry_required"])
        first = manager.resume("terminal-limit", retry_failed=True)
        event_count = len(first["phases"][0]["events"])
        attempt_count = len(first["phases"][0]["attempt_results"])
        second = manager.resume("terminal-limit", retry_failed=True)
        self.assertEqual(len(second["phases"][0]["events"]), event_count)
        self.assertEqual(len(second["phases"][0]["attempt_results"]), attempt_count)
        self.assertFalse(second["resume"]["retry_required"])
        self.assertFalse(second["resume"]["available"])

    def test_concurrent_manager_cannot_rerun_live_phase_and_status_remains_visible(
        self,
    ):
        started = threading.Event()
        release = threading.Event()

        def blocking_runner(*_args):
            started.set()
            self.assertTrue(release.wait(timeout=30))
            return ("done", 0, False, 4, False)

        first_runner = Runner({"live": blocking_runner})
        first = self.manager(first_runner)
        second = PhaseExecutionManager(first.store.state_dir, command_runner=Runner())
        outcome = []

        def run_first():
            outcome.append(
                first.start(
                    [self.phase("live", "live", side_effects="unsafe")],
                    execution_id="live-execution",
                )
            )

        worker = threading.Thread(target=run_first)
        worker.start()
        self.assertTrue(started.wait(timeout=30))
        observed = second.public("live-execution")
        self.assertEqual(observed["execution_status"], "running")
        self.assertFalse(observed["resume"]["available"])
        with self.assertRaises(ExecutionBusyError):
            second.resume("live-execution", retry_failed=True, confirm_unsafe=True)
        release.set()
        worker.join(timeout=30)
        self.assertFalse(worker.is_alive())
        self.assertEqual(outcome[0]["execution_status"], "completed")

    def test_cross_process_lease_blocks_duplicate_execution(self):
        manager = self.manager()
        marker = Path(manager.store.state_dir) / "child-ready"
        code = (
            "import sys, time; "
            "from pathlib import Path; "
            "from ephemeral_buffer_mcp.execution import ExecutionStore; "
            "store = ExecutionStore(sys.argv[1]); "
            "lease = store.lease('cross-process'); "
            "lease.__enter__(); "
            "Path(sys.argv[2]).write_text('ready', encoding='ascii'); "
            "time.sleep(60); "
            "lease.__exit__(None, None, None)"
        )
        child = subprocess.Popen(
            [sys.executable, "-c", code, str(manager.store.state_dir), str(marker)]
        )

        def cleanup_child():
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=30)

        self.addCleanup(cleanup_child)
        deadline = time.monotonic() + 30
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(
            marker.exists(),
            "child did not acquire the execution lease before the deadline",
        )
        with self.assertRaises(ExecutionBusyError):
            with manager.store.lease("cross-process"):
                pass
        child.terminate()
        child.wait(timeout=30)

    def test_allow_unsafe_policy_allows_explicit_retry_without_confirmation(self):
        runner = Runner({"publish": ("no", 2, False, 2, False)})
        manager = self.manager(runner)
        failed = manager.start(
            [self.phase("publish", "publish", side_effects="unsafe")],
            execution_id="allow-unsafe",
            resume_policy="allow-unsafe",
        )
        self.assertEqual(failed["resume"]["unsafe_confirmation_required"], False)
        runner.results["publish"] = ("yes", 0, False, 3, False)
        retried = manager.resume("allow-unsafe", retry_failed=True)
        self.assertEqual(retried["execution_status"], "completed")

    def test_process_restart_recovers_started_phase_as_interrupted(self):
        runner = Runner()
        manager = self.manager(runner)
        manager.create(
            [self.phase("long", "long")], execution_id="interrupted-execution"
        )
        record = manager.get("interrupted-execution")
        record["phases"][0]["status"] = "started"
        record["phases"][0]["attempts"] = 1
        record["phases"][0]["process_id"] = 123
        record["phases"][0]["process_group_id"] = 456
        record["phases"][0]["process_start_time"] = "start"
        record["phases"][0]["process_boot_id"] = "boot"
        record["phases"][0]["process_containment"] = (
            process_control.PROCESS_CONTAINMENT_SUBREAPER
        )
        manager._refresh_overall_status(record)
        manager.store.save(record)

        fresh_runner = Runner()
        fresh = PhaseExecutionManager(
            manager.store.state_dir, command_runner=fresh_runner
        )
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
        ):
            recovered = fresh.public("interrupted-execution")
        self.assertEqual(recovered["execution_status"], "interrupted")
        self.assertEqual(recovered["phases"][0]["status"], "interrupted")
        self.assertIn(
            "process restart recovery", recovered["phases"][0]["events"][-1]["reason"]
        )
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
        ):
            resumed = fresh.resume("interrupted-execution")
        self.assertEqual(resumed["execution_status"], "completed")
        self.assertEqual(
            [event["status"] for event in resumed["phases"][0]["events"]],
            ["interrupted", "started", "completed"],
        )

    def test_v1_records_normalize_in_memory_without_rewriting_the_record(self):
        manager = self.manager()
        manager.create([self.phase("legacy", "legacy")], execution_id="schema-v1")
        path = manager.store._path("schema-v1")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = execution.LEGACY_EXECUTION_SCHEMA_VERSION
        raw["future_record_field"] = {"preserved": True}
        raw["phases"][0].pop("blocked_reason_code")
        raw["phases"][0]["future_phase_field"] = "preserved"
        raw["phases"][0].pop("process_fence_pending")
        raw["phases"][0].pop("events")
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load("schema-v1", recover=False)

        self.assertEqual(
            normalized["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertIsNone(normalized["phases"][0]["blocked_reason_code"])
        self.assertFalse(normalized["phases"][0]["process_fence_pending"])
        self.assertEqual(normalized["phases"][0]["events"], [])
        self.assertEqual(normalized["future_record_field"], {"preserved": True})
        self.assertEqual(normalized["phases"][0]["future_phase_field"], "preserved")
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"], 1
        )
        listed = manager.list_public()
        self.assertEqual(
            listed[0]["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertIsNone(listed[0]["phases"][0]["blocked_reason_code"])

        malformed_legacy = json.loads(path.read_text(encoding="utf-8"))
        malformed_legacy["phases"] = [None]
        path.write_text(json.dumps(malformed_legacy), encoding="utf-8")
        with self.assertRaisesRegex(
            execution.ExecutionRecordError,
            r"phases\[0\] must be an object",
        ):
            manager.store.load("schema-v1", recover=False)

    def test_v2_background_cleanup_crash_state_normalizes_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        execution_id = "schema-v2-background-cleanup-crash"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load(execution_id, recover=False)

        self.assertEqual(normalized["schema_version"], 3)
        self.assertEqual(normalized["execution_status"], "pending")
        self.assertTrue(normalized["partial"])
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"], 2
        )

        resumed = manager.resume(execution_id)

        self.assertEqual(resumed["execution_status"], "completed")
        self.assertFalse(resumed["partial"])
        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(persisted["schema_version"], 3)
        self.assertEqual(persisted["execution_status"], "completed")

    def test_v2_mixed_phase_cleanup_state_normalizes_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        execution_id = "schema-v2-mixed-phase-cleanup"
        manager.create(
            [
                self.phase("first", "first"),
                self.phase("second", "second"),
            ],
            execution_id=execution_id,
        )
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw["execution_status"] = "partial"
        raw["partial"] = True
        raw["phases"][0]["status"] = "completed"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0]["result"] = {}
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load(execution_id, recover=False)

        self.assertEqual(normalized["schema_version"], 3)
        self.assertEqual(normalized["execution_status"], "pending")
        self.assertTrue(normalized["partial"])
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"], 2
        )

        resumed = manager.resume(execution_id)

        self.assertEqual(resumed["execution_status"], "completed")
        self.assertEqual(resumed["phases"][0]["status"], "completed")
        self.assertEqual(resumed["phases"][1]["status"], "completed")
        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(persisted["schema_version"], 3)
        self.assertEqual(persisted["execution_status"], "completed")

    def test_v2_mixed_phase_running_cleanup_state_normalizes(self):
        manager = self.manager()
        execution_id = "schema-v2-mixed-phase-running"
        manager.create(
            [
                self.phase("first", "first"),
                self.phase("second", "second"),
            ],
            execution_id=execution_id,
        )
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw["execution_status"] = "partial"
        raw["partial"] = True
        raw["phases"][0]["status"] = "completed"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0]["result"] = {}
        raw["phases"][1]["status"] = "started"
        raw["phases"][1]["attempts"] = 1
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load(execution_id, recover=False)

        self.assertEqual(normalized["schema_version"], 3)
        self.assertEqual(normalized["execution_status"], "running")
        self.assertTrue(normalized["partial"])

    def test_v2_background_error_remains_readable_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        self.addCleanup(manager.shutdown, 1)
        execution_id = "schema-v2-background-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw["background_error"] = "old worker failure"
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        loaded = manager.store.load(execution_id, recover=False)

        self.assertEqual(loaded["schema_version"], 3)
        self.assertEqual(loaded["execution_status"], "partial")
        self.assertEqual(loaded["background_error"], "old worker failure")

        started = manager.resume_background(execution_id)
        self.assertEqual(started["execution_id"], execution_id)
        deadline = time.monotonic() + 30
        while (
            execution_id in manager._background_futures and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        self.assertNotIn(execution_id, manager._background_futures)
        completed = manager.public(execution_id)
        self.assertEqual(completed["execution_status"], "completed")
        self.assertNotIn("background_error", completed)

    def test_v3_status_invariant_is_enforced(self):
        manager = self.manager()
        execution_id = "schema-v3-status-mismatch"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        with self.assertRaisesRegex(
            execution.ExecutionRecordError,
            "execution_status disagrees with the phase statuses",
        ):
            manager.store.load(execution_id, recover=False)

    def test_list_returns_read_only_diagnostic_for_unsupported_schema(self):
        manager = self.manager()
        manager.create([self.phase("future", "future")], execution_id="list-future")
        record = manager.store.load("list-future", recover=False)
        record["schema_version"] = 999
        manager.store.save(record)

        listed = manager.list_public()

        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["status"], "unsupported_record")
        self.assertEqual(listed[0]["schema_version"], 999)
        self.assertTrue(listed[0]["read_only"])
        with patch.object(
            manager.store, "inspect_record", side_effect=ValueError("unreadable")
        ):
            self.assertEqual(manager.store.list(), [])

    def test_unsupported_record_is_inspectable_and_never_recovered(self):
        runner = Runner()
        manager = self.manager(runner)
        manager.create([self.phase("future", "future")], execution_id="schema-future")
        path = manager.store._path("schema-future")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 999
        raw["phases"][0]["status"] = "started"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0]["process_fence_pending"] = True
        raw["phases"][0]["command"] = (
            "curl --user alice:sensitive-command-secret https://example.invalid"
        )
        raw["phases"][0]["output"] = "private phase output"
        path.write_text(json.dumps(raw), encoding="utf-8")
        original = path.read_bytes()

        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            side_effect=AssertionError("unsupported record reached recovery"),
        ):
            inspected = manager.public("schema-future")

        self.assertEqual(inspected["status"], "unsupported_record")
        self.assertEqual(inspected["reason_code"], "UNSUPPORTED_SCHEMA_VERSION")
        self.assertEqual(inspected["schema_version"], 999)
        self.assertTrue(inspected["read_only"])
        self.assertIn('"schema_version": 999', inspected["record_preview"])
        self.assertTrue(inspected["record_preview_redacted"])
        self.assertNotIn("sensitive-command-secret", inspected["record_preview"])
        self.assertNotIn("private phase output", inspected["record_preview"])
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "unsupported schema version"
        ):
            manager.resume("schema-future")
        self.assertEqual(runner.calls, [])
        self.assertEqual(path.read_bytes(), original)

    def test_malformed_recovery_fields_are_inspectable_without_side_effects(self):
        runner = Runner()
        manager = self.manager(runner)
        manager.create(
            [self.phase("malformed", "malformed")], execution_id="bad-record"
        )
        path = manager.store._path("bad-record")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["phases"][0]["status"] = "started"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0]["process_fence_pending"] = True
        raw["phases"][0]["process_id"] = "123"
        path.write_text(json.dumps(raw), encoding="utf-8")
        original = path.read_bytes()

        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            side_effect=AssertionError("malformed record reached recovery"),
        ):
            inspected = manager.public("bad-record")

        self.assertEqual(inspected["status"], "invalid_record")
        self.assertEqual(inspected["reason_code"], "MALFORMED_RECORD")
        self.assertTrue(inspected["read_only"])
        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "process_id is invalid"
        ):
            manager.resume("bad-record")
        self.assertEqual(runner.calls, [])
        self.assertEqual(path.read_bytes(), original)

    def test_record_validation_rejects_malformed_versions_and_fields(self):
        manager = self.manager()
        manager.create([self.phase("valid", "valid")], execution_id="validation-cases")
        path = manager.store._path("validation-cases")
        base = json.loads(path.read_text(encoding="utf-8"))

        def phase_value(key, value):
            return lambda record: record["phases"][0].__setitem__(key, value)

        def record_value(key, value):
            return lambda record: record.__setitem__(key, value)

        def failed_with_pending_status(record):
            record["phases"][0]["status"] = "failed"
            record["execution_status"] = "pending"

        def completed_with_partial_flag(record):
            record["phases"][0]["status"] = "completed"
            record["execution_status"] = "completed"
            record["partial"] = True

        cases = [
            ("schema version type", record_value("schema_version", True)),
            ("record identity", record_value("execution_id", "different")),
            ("missing label", record_value("label", None)),
            ("unencodable label", record_value("label", "\ud800")),
            ("oversized label", record_value("label", "x" * 1025)),
            ("overall status", record_value("execution_status", "unknown")),
            (
                "overall/phase status mismatch",
                record_value("execution_status", "completed"),
            ),
            ("pending status with failed phase", failed_with_pending_status),
            ("partial flag", record_value("partial", 1)),
            ("partial/phase mismatch", record_value("partial", False)),
            ("partial flag with completed phases", completed_with_partial_flag),
            ("background error", record_value("background_error", {})),
            ("resume policy", record_value("resume_policy", "always")),
            ("empty phases", record_value("phases", [])),
            ("phase object", record_value("phases", [None])),
            (
                "duplicate phase name",
                record_value("phases", [base["phases"][0], base["phases"][0]]),
            ),
            ("phase status", phase_value("status", "unknown")),
            ("attempt count", phase_value("attempts", True)),
            ("fence flag", phase_value("process_fence_pending", 1)),
            ("side effects", phase_value("side_effects", "maybe")),
            ("unsafe flag", phase_value("unsafe_side_effects", "yes")),
            ("side effect mismatch", phase_value("unsafe_side_effects", True)),
            ("events", phase_value("events", [None])),
            ("attempt results", phase_value("attempt_results", [None])),
            ("result", phase_value("result", [])),
            ("output", phase_value("output", {})),
            ("error", phase_value("error", {})),
            ("metrics object", phase_value("structured_metrics", [])),
            (
                "metrics limit",
                phase_value(
                    "structured_metrics",
                    {"large": "x" * execution.MAX_STRUCTURED_METRICS_BYTES},
                ),
            ),
            ("timeout", phase_value("timeout_seconds", 0)),
            (
                "missing timeout",
                lambda record: record["phases"][0].pop("timeout_seconds"),
            ),
            ("overflowing timeout", phase_value("timeout_seconds", 10**400)),
            ("output limit", phase_value("max_output_bytes", 511)),
            ("process id", phase_value("process_id", True)),
            ("process identity", phase_value("process_start_time", "")),
            ("non-ASCII launch token", phase_value("process_launch_token", "é")),
            ("containment", phase_value("process_containment", 1)),
            ("blocked reason", phase_value("blocked_reason_code", "x" * 65)),
            ("non-finite additive field", record_value("future_field", float("nan"))),
        ]

        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "record must be an object"
        ):
            path.write_text("[]", encoding="utf-8")
            manager.store.load("validation-cases", recover=False)

        for name, update in cases:
            with self.subTest(name=name):
                candidate = json.loads(json.dumps(base))
                update(candidate)
                path.write_text(json.dumps(candidate), encoding="utf-8")
                with self.assertRaises(execution.ExecutionRecordError) as raised:
                    manager.store.load("validation-cases", recover=False)
                self.assertEqual(raised.exception.reason_code, "MALFORMED_RECORD")

    def test_record_size_limits_are_checked_before_and_after_normalization(self):
        manager = self.manager()
        manager.create([self.phase("size", "size")], execution_id="size-limits")
        path = manager.store._path("size-limits")
        record = json.loads(path.read_text(encoding="utf-8"))
        record["phases"][0]["max_output_bytes"] = 512
        compact = json.dumps(record, separators=(",", ":"))
        path.write_text(compact, encoding="utf-8")

        with (
            patch.object(
                execution.records, "MAX_EXECUTION_STATE_BYTES", len(compact) + 1
            ),
            patch.object(
                execution.storage, "MAX_EXECUTION_STATE_BYTES", len(compact) + 1
            ),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionRecordError, "record exceeds the size limit"
            ):
                manager.store.load("size-limits", recover=False)

        with (
            patch.object(execution.records, "MAX_EXECUTION_STATE_BYTES", 16),
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionRecordError, "record exceeds the size limit"
            ):
                manager.store.load("size-limits", recover=False)

        original_open = Path.open

        def overlong_open(target, mode="r", *args, **kwargs):
            if target == path and mode == "rb":
                return io.BytesIO(b"x" * 33)
            return original_open(target, mode, *args, **kwargs)

        path.write_bytes(b"{}")
        with (
            patch.object(execution.records, "MAX_EXECUTION_STATE_BYTES", 32),
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 32),
            patch.object(Path, "open", new=overlong_open),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionRecordError, "record exceeds the size limit"
            ):
                manager.store.load("size-limits", recover=False)

    def test_record_reader_rejects_non_regular_file_and_inspector_is_bounded(self):
        manager = self.manager()
        manager.create(
            [self.phase("inspect", "inspect")], execution_id="inspection-cases"
        )
        path = manager.store._path("inspection-cases")
        error = execution.ExecutionRecordError("invalid", schema_version="v" * 80)

        missing_error = execution.ExecutionRecordError("missing")
        with self.assertRaises(KeyError):
            manager.store.inspect_record("does-not-exist", missing_error)

        path.unlink()
        os.mkfifo(path, 0o600)
        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "not a regular file"
        ):
            manager.store.load("inspection-cases", recover=False)
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            manager.store.inspect_record("inspection-cases", error)
        path.unlink()

        path.write_bytes(b"x" * (execution.MAX_EXECUTION_RECORD_PREVIEW_BYTES + 32))
        inspected = manager.store.inspect_record("inspection-cases", error)
        self.assertEqual(
            inspected["record_preview"],
            "[preview omitted because it could not be safely sanitized]",
        )
        self.assertTrue(inspected["record_preview_sanitized"])
        self.assertTrue(inspected["record_preview_truncated"])
        self.assertEqual(len(inspected["schema_version"]), 64)

        malformed_version = execution.ExecutionRecordError(
            "malformed",
            schema_version={"not": "a scalar"},
        )
        self.assertIsNone(
            manager.store.inspect_record("inspection-cases", malformed_version)[
                "schema_version"
            ]
        )

        original_open = Path.open

        def unavailable_open(target, mode="r", *args, **kwargs):
            if target == path and mode == "rb":
                raise OSError("read unavailable")
            return original_open(target, mode, *args, **kwargs)

        with patch.object(Path, "open", new=unavailable_open):
            with self.assertRaisesRegex(ValueError, "unreadable state"):
                manager.store.inspect_record("inspection-cases", error)

    def test_read_only_inspection_handles_unparseable_integer_schema_version(self):
        manager = self.manager()
        manager.create(
            [self.phase("large-version", "large-version")], execution_id="large-version"
        )
        path = manager.store._path("large-version")
        path.write_text(
            '{"execution_id":"large-version","schema_version":' + "9" * 5000 + "}",
            encoding="utf-8",
        )

        inspected = manager.public("large-version")

        self.assertEqual(inspected["status"], "invalid_record")
        self.assertEqual(inspected["reason_code"], "MALFORMED_RECORD")
        self.assertTrue(inspected["read_only"])

        path.write_text(
            '{"execution_id":"large-version","schema_version":1e10000}',
            encoding="utf-8",
        )
        non_finite = manager.public("large-version")
        self.assertEqual(non_finite["status"], "invalid_record")
        self.assertIsNone(non_finite["schema_version"])
        json.dumps(non_finite, allow_nan=False)

    def test_invalid_record_previews_allowlist_fields_and_omit_unknown_shapes(self):
        manager = self.manager()
        manager.create(
            [self.phase("preview", "preview")], execution_id="preview-shapes"
        )
        path = manager.store._path("preview-shapes")
        malformed = {
            "execution_id": "preview-shapes",
            "schema_version": True,
            "execution_status": "unknown",
            "partial": 1,
            "phases": [
                None,
                {
                    "status": "unknown",
                    "attempts": -1,
                    "side_effects": "maybe",
                    "unsafe_side_effects": "yes",
                    "process_fence_pending": 1,
                    "credential": "private phase value",
                },
            ],
            "credential": "private record value",
        }
        path.write_text(json.dumps(malformed), encoding="utf-8")

        inspected = manager.public("preview-shapes")

        self.assertEqual(inspected["status"], "invalid_record")
        self.assertTrue(inspected["record_preview_sanitized"])
        self.assertTrue(inspected["record_preview_redacted"])
        self.assertNotIn("private phase value", inspected["record_preview"])
        self.assertNotIn("private record value", inspected["record_preview"])
        self.assertEqual(json.loads(inspected["record_preview"])["phases"], [{}])

        malformed["phases"] = {}
        path.write_text(json.dumps(malformed), encoding="utf-8")
        wrong_phases_shape = manager.public("preview-shapes")
        self.assertTrue(wrong_phases_shape["record_preview_truncated"])

        path.write_text("[]", encoding="utf-8")
        non_object = manager.public("preview-shapes")
        self.assertTrue(non_object["record_preview_truncated"])

    def test_worker_scheduling_metadata_is_validated(self):
        manager = self.manager()
        execution_id = "invalid-worker-scheduled-marker"
        manager.create(
            [self.phase("validate-marker", "validate-marker")],
            execution_id=execution_id,
        )
        path = manager.store._path(execution_id)
        record = manager.store._read_record(execution_id)

        for invalid_marker in (1, "true", None):
            with self.subTest(worker_scheduled=invalid_marker):
                record["worker_scheduled"] = invalid_marker
                record.pop("worker_owner", None)
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(
                    execution.ExecutionRecordError,
                    "worker_scheduled must be a boolean",
                ):
                    manager.store.load(execution_id, recover=False)

        for invalid_owner in (None, 1, "not-a-token", "A" * 32, "a" * 31):
            with self.subTest(worker_owner=invalid_owner):
                record["worker_scheduled"] = True
                record["worker_owner"] = invalid_owner
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(
                    execution.ExecutionRecordError,
                    "worker_owner must be a 32-character lowercase hexadecimal token",
                ):
                    manager.store.load(execution_id, recover=False)

        record["worker_scheduled"] = False
        record["worker_owner"] = "a" * 32
        path.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(manager.store.load(execution_id, recover=False), record)

    def test_record_listing_helpers_handle_unencodable_ids_and_stat_errors(self):
        manager = self.manager()
        store = manager.store
        self.assertFalse(store._matches_record_filename("\ud800", "0" * 64 + ".json"))

        path = store.state_dir / ("0" * 64 + ".json")
        with patch.object(Path, "stat", side_effect=OSError("stat unavailable")):
            diagnostic = store._listing_file_diagnostic(path)
            sort_time = store._listing_file_sort_time(path)

        self.assertEqual(diagnostic["record_bytes"], 0)
        self.assertEqual(sort_time, "")

    def test_list_uses_name_order_when_summary_disappears_during_stat(self):
        manager = self.manager()
        store = manager.store
        execution_ids = ["stat-race-b", "stat-race-a"]
        for execution_id in execution_ids:
            manager.create(
                [self.phase("phase", execution_id)], execution_id=execution_id
            )

        disappearing_symlink_check = store._summary_path(execution_ids[0])
        disappearing_stat = store._summary_path(execution_ids[1])
        original_stat = Path.stat

        def disappear_during_stat(path, *args, **kwargs):
            if (
                path == disappearing_symlink_check
                and kwargs.get("follow_symlinks") is False
            ):
                raise FileNotFoundError("summary removed during symlink check")
            if path == disappearing_stat and kwargs.get("follow_symlinks") is not False:
                raise FileNotFoundError("summary removed during listing")
            return original_stat(path, *args, **kwargs)

        with patch.object(Path, "stat", new=disappear_during_stat):
            listed = store.list()

        expected = sorted(execution_ids, key=store._filename)
        self.assertEqual([item["execution_id"] for item in listed], expected)

    def test_list_surfaces_unreadable_record_diagnostics_across_summary_races(self):
        manager = self.manager()
        store = manager.store
        store._ensure_state_dir()

        retry_behaviors = {
            "list-summary-recovered": "valid",
            "list-summary-unreadable": "raise",
            "list-summary-nonobject": "nonobject",
        }
        summary_paths = {}
        for execution_id in retry_behaviors:
            main_path = store._path(execution_id)
            main_path.write_text("not json", encoding="utf-8")
            summary_path = store._summary_path(execution_id)
            summary_path.write_text(
                json.dumps(
                    {
                        "execution_id": execution_id,
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            newer_time_ns = main_path.stat().st_mtime_ns + 1_000_000
            os.utime(summary_path, ns=(newer_time_ns, newer_time_ns))
            summary_paths[summary_path] = retry_behaviors[execution_id]

        orphan_summary = store._summary_path("list-orphan-summary")
        orphan_summary.write_text("not json", encoding="utf-8")
        unpaired_main = store._path("list-unpaired-main")
        unpaired_main.write_text("not json", encoding="utf-8")

        original_open = Path.open
        summary_reads = {path: 0 for path in summary_paths}

        def change_summary_between_reads(path, mode="r", *args, **kwargs):
            if path in summary_paths and mode == "r":
                summary_reads[path] += 1
                if summary_reads[path] == 1:
                    return io.StringIO("not json")
                behavior = summary_paths[path]
                if behavior == "raise":
                    raise OSError("summary became unreadable")
                if behavior == "nonobject":
                    return io.StringIO("[]")
            return original_open(path, mode, *args, **kwargs)

        with (
            patch.object(Path, "open", new=change_summary_between_reads),
            patch.object(
                store,
                "inspect_record",
                side_effect=ValueError("record cannot be inspected"),
            ),
        ):
            listed = store.list()

        diagnostics = {item.get("execution_id"): item for item in listed}
        self.assertEqual(len(listed), 4)
        self.assertEqual(
            diagnostics["list-summary-recovered"]["status"],
            "invalid_record",
        )
        self.assertTrue(
            diagnostics["list-summary-recovered"]["record_preview_truncated"]
        )
        self.assertEqual(sum(item.get("execution_id") is None for item in listed), 3)

    def test_blocked_recovery_reason_is_stable_public_and_correlated_to_event(self):
        manager = self.manager()
        manager.create([self.phase("blocked", "blocked")], execution_id="reason-code")
        record = manager.get("reason-code")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase["process_fence_pending"] = True
        manager._refresh_overall_status(record)
        manager.store.save(record)
        outcome = process_control.CleanupOutcome(
            False,
            "PROCESS_STATE_UNVERIFIABLE",
        )

        with patch.object(
            process_control, "_terminate_stale_process_outcome", return_value=outcome
        ):
            blocked = manager.public("reason-code")
        self.assertFalse(blocked["resume"]["available"])
        self.assertEqual(
            blocked["resume"]["blocked_reason"]["code"],
            "PROCESS_STATE_UNVERIFIABLE",
        )
        self.assertTrue(blocked["resume"]["blocked_reason"]["remedy"])
        event_count = len(blocked["phases"][0]["events"])
        persisted_record = manager.store._path("reason-code").read_bytes()
        persisted_summary = json.loads(
            manager.store._summary_path("reason-code").read_text(encoding="utf-8")
        )
        self.assertEqual(
            persisted_summary["phases"][0]["blocked_reason_code"],
            "PROCESS_STATE_UNVERIFIABLE",
        )
        self.assertEqual(
            blocked["phases"][0]["events"][-1]["blocked_reason_code"],
            "PROCESS_STATE_UNVERIFIABLE",
        )
        with patch.object(
            process_control, "_terminate_stale_process_outcome", return_value=outcome
        ):
            listed = manager.list_public()
        self.assertEqual(
            listed[0]["phases"][0]["blocked_reason_code"],
            "PROCESS_STATE_UNVERIFIABLE",
        )
        self.assertEqual(
            listed[0]["phases"][0]["blocked_reason"],
            blocked["phases"][0]["blocked_reason"],
        )
        with patch.object(
            process_control, "_terminate_stale_process_outcome", return_value=outcome
        ):
            manager.public("reason-code")
        self.assertEqual(
            manager.store._path("reason-code").read_bytes(),
            persisted_record,
        )
        self.assertEqual(
            len(
                manager.store.load("reason-code", recover=False)["phases"][0]["events"]
            ),
            event_count,
        )

        manager.create(
            [self.phase("failed", "failed")], execution_id="failed-recovery-block"
        )
        failed_record = manager.get("failed-recovery-block")
        failed_phase = failed_record["phases"][0]
        failed_phase["status"] = "failed"
        failed_phase["attempts"] = 1
        failed_phase["process_fence_pending"] = True
        manager._refresh_overall_status(failed_record)
        manager.store.save(failed_record)
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=process_control.CleanupOutcome(
                False,
                "PROCESS_NOT_CONFIRMED_GONE",
            ),
        ):
            failed_block = manager.public("failed-recovery-block")
        self.assertEqual(failed_block["phases"][0]["status"], "failed")
        self.assertEqual(
            failed_block["phases"][0]["events"][-1]["status"],
            "blocked",
        )
        self.assertEqual(
            failed_block["phases"][0]["events"][-1]["blocked_reason_code"],
            "PROCESS_NOT_CONFIRMED_GONE",
        )
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=process_control.CleanupOutcome(True),
        ):
            recovered_failed = manager.public("failed-recovery-block")
        self.assertFalse(
            manager.store.load(
                "failed-recovery-block",
                recover=False,
            )["phases"][0]["process_fence_pending"]
        )
        self.assertIsNone(recovered_failed["resume"]["blocked_reason"])
        self.assertIsNone(recovered_failed["phases"][0]["error"])

    def test_stale_process_cleanup_reports_incomplete_identity(self):
        outcome = process_control._terminate_stale_process_outcome({})
        self.assertFalse(outcome.confirmed)
        self.assertEqual(outcome.blocked_reason_code, "PROCESS_IDENTITY_INCOMPLETE")

    def test_process_tree_helpers_parse_proc_metadata_and_fail_closed(self):
        with patch.object(process_tree.Path, "read_text", side_effect=OSError("gone")):
            self.assertEqual(process_tree.proc_identity(123), (None, None))
        with patch.object(
            process_tree.Path,
            "read_text",
            side_effect=["boot-id\n", "123 (name) S 1"],
        ):
            self.assertEqual(process_tree.proc_identity(123), (None, "boot-id"))
        stat_line = f"123 (name) {' '.join(str(i) for i in range(21))}"
        with patch.object(
            process_tree.Path, "read_text", side_effect=["boot-id\n", stat_line]
        ):
            self.assertEqual(process_tree.proc_identity(123), ("19", "boot-id"))
        with patch.object(process_tree.os, "listdir", side_effect=OSError("gone")):
            self.assertIsNone(process_tree.process_descendants(123))
        with (
            patch.object(
                process_tree.os, "listdir", return_value=["1", "not-a-pid", "2"]
            ),
            patch.object(
                process_tree.Path,
                "read_text",
                side_effect=[OSError("gone"), "2 (name) S 1 20"],
            ),
        ):
            self.assertEqual(process_tree.process_descendants(1), {2})
        with (
            patch.object(process_tree.os, "listdir", return_value=["1", "2", "3"]),
            patch.object(
                process_tree.Path,
                "read_text",
                side_effect=[
                    "1 (name) S 3 20",
                    "2 (name) S 1 20",
                    "3 (name) S 2 20",
                ],
            ),
        ):
            self.assertEqual(process_tree.process_descendants(1), {1, 2, 3})

    def test_subreaper_recovery_snapshots_and_terminates_descendants_in_order(self):
        phase = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
            "process_launch_token": "marker",
            "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
        }
        calls = []

        def snapshot(process_id):
            calls.append(("snapshot", process_id))
            return {789: ("child-start", "boot")}

        def terminate(process_id, **kwargs):
            calls.append(("terminate", process_id, kwargs.get("termination_timeout")))
            return True

        def marker(marker_value):
            calls.append(("marker", marker_value))
            return True

        def descendant_snapshot(identities):
            calls.append(("descendant-snapshot", tuple(sorted(identities))))
            return True

        def group_absent(process_group_id, expected_leader=None):
            calls.append(("group", process_group_id, expected_leader))
            return True

        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(
                process_control,
                "_snapshot_descendant_identities",
                side_effect=snapshot,
            ),
            patch.object(process_control, "_terminate_pidfd", side_effect=terminate),
            patch.object(
                process_control,
                "_terminate_marker_processes",
                side_effect=marker,
            ),
            patch.object(
                process_control,
                "_terminate_descendant_snapshot",
                side_effect=descendant_snapshot,
            ),
            patch.object(
                process_control,
                "_process_group_is_absent",
                side_effect=group_absent,
            ),
        ):
            outcome = process_control._terminate_stale_process_outcome(phase)

        self.assertTrue(outcome.confirmed)
        self.assertEqual(
            calls,
            [
                ("snapshot", 123),
                ("terminate", 123, 3.0),
                ("marker", "marker"),
                ("descendant-snapshot", (789,)),
                ("marker", "marker"),
                ("group", 456, (123, ("start", "boot"))),
            ],
        )

    def test_subreaper_recovery_terminates_descendant_that_appears_after_snapshot(self):
        calls = []

        def descendants(process_id):
            calls.append(("descendants", process_id))
            return {999} if process_id == 789 else set()

        def identity(process_id):
            calls.append(("identity", process_id))
            return ("late-child-start", "boot")

        def terminate(process_id, expected_identity=None):
            calls.append(("terminate", process_id, expected_identity))
            return True

        with (
            patch.object(
                process_control,
                "process_descendants",
                side_effect=descendants,
            ),
            patch.object(process_control, "_proc_identity", side_effect=identity),
            patch.object(process_control, "_terminate_pidfd", side_effect=terminate),
        ):
            confirmed = process_control._terminate_descendant_snapshot(
                {789: ("child-start", "boot")}
            )

        self.assertTrue(confirmed)
        self.assertEqual(
            calls,
            [
                ("descendants", 789),
                ("identity", 999),
                ("terminate", 789, ("child-start", "boot")),
                ("descendants", 999),
                ("terminate", 999, ("late-child-start", "boot")),
            ],
        )

    def test_subreaper_recovery_fails_closed_when_post_cleanup_marker_returns(self):
        phase = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
            "process_launch_token": "marker",
            "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
        }
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(
                process_control,
                "_snapshot_descendant_identities",
                return_value={789: ("child-start", "boot")},
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
            patch.object(
                process_control,
                "_terminate_marker_processes",
                side_effect=[True, False],
            ),
            patch.object(
                process_control,
                "_terminate_descendant_snapshot",
                return_value=True,
            ),
        ):
            outcome = process_control._terminate_stale_process_outcome(phase)

        self.assertFalse(outcome.confirmed)
        self.assertEqual(outcome.blocked_reason_code, "PROCESS_NOT_CONFIRMED_GONE")

    def test_terminate_descendant_snapshot_expands_children_and_fails_closed(self):
        identities = {123: ("parent-start", "boot")}
        self.assertTrue(process_control._terminate_descendant_snapshot({}))

        with patch.object(process_control, "process_descendants", return_value=None):
            self.assertFalse(process_control._terminate_descendant_snapshot(identities))

        for identity, terminated in (
            ((None, None), True),
            (("child-start", "boot"), False),
            (("child-start", "boot"), True),
        ):
            with (
                patch.object(
                    process_control,
                    "process_descendants",
                    side_effect=[{124}, set()],
                ),
                patch.object(process_control, "_proc_identity", return_value=identity),
                patch.object(
                    process_control, "_terminate_pidfd", return_value=terminated
                ) as terminate,
            ):
                self.assertEqual(
                    process_control._terminate_descendant_snapshot(identities),
                    identity[0] is not None and terminated,
                )
            if identity[0] is not None:
                self.assertEqual(terminate.call_count, 1 if not terminated else 2)

    def test_terminate_descendant_snapshot_skips_already_known_children(self):
        identities = {
            123: ("parent-start", "boot"),
            124: ("known-child-start", "boot"),
        }
        with (
            patch.object(
                process_control,
                "process_descendants",
                side_effect=lambda process_id: (
                    {124, 125} if process_id == 123 else set()
                ),
            ),
            patch.object(
                process_control, "_proc_identity", return_value=("new-start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
        ):
            self.assertTrue(process_control._terminate_descendant_snapshot(identities))

    def test_snapshot_descendant_identities_pins_every_descendant(self):
        with patch.object(process_control, "process_descendants", return_value=None):
            self.assertIsNone(process_control._snapshot_descendant_identities(123))
        for identity in ((None, "boot"), ("start", None), ("start", "boot")):
            with (
                patch.object(
                    process_control, "process_descendants", return_value={124}
                ),
                patch.object(process_control, "_proc_identity", return_value=identity),
            ):
                self.assertEqual(
                    process_control._snapshot_descendant_identities(123),
                    None if None in identity else {124: identity},
                )

    def test_subreaper_recovery_fails_closed_at_each_cleanup_stage(self):
        phase = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
            "process_launch_token": "marker",
            "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
        }
        cases = (
            (None, True, True, True, True, "PROCESS_STATE_UNVERIFIABLE"),
            ({}, True, False, True, True, "PROCESS_NOT_CONFIRMED_GONE"),
            ({}, True, True, False, True, "PROCESS_NOT_CONFIRMED_GONE"),
            ({}, False, True, True, True, "PROCESS_CLEANUP_UNCONFIRMED"),
        )
        for snapshot, terminated, marker, descendants, group, reason in cases:
            with self.subTest(reason=reason):
                with (
                    patch.object(
                        process_control,
                        "_proc_identity",
                        return_value=("start", "boot"),
                    ),
                    patch.object(
                        process_control,
                        "_snapshot_descendant_identities",
                        return_value=snapshot,
                    ),
                    patch.object(
                        process_control, "_terminate_pidfd", return_value=terminated
                    ),
                    patch.object(
                        process_control,
                        "_terminate_marker_processes",
                        return_value=marker,
                    ),
                    patch.object(
                        process_control,
                        "_terminate_descendant_snapshot",
                        return_value=descendants,
                    ),
                    patch.object(
                        process_control,
                        "_process_group_is_absent",
                        return_value=group,
                    ),
                ):
                    outcome = process_control._terminate_stale_process_outcome(phase)
                self.assertFalse(outcome.confirmed)
                self.assertEqual(outcome.blocked_reason_code, reason)

    def test_recovery_terminates_stale_process_group_before_resume(self):
        manager = self.manager()
        manager.create([self.phase("stale", "stale")], execution_id="stale-process")
        record = manager.get("stale-process")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase["process_id"] = 123
        phase["process_group_id"] = 456
        phase["process_start_time"] = "start"
        phase["process_boot_id"] = "boot"
        phase["process_containment"] = process_control.PROCESS_CONTAINMENT_SUBREAPER
        manager._refresh_overall_status(record)
        manager.store.save(record)
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(
                process_control, "_terminate_pidfd", return_value=True
            ) as terminate,
        ):
            recovered = PhaseExecutionManager(
                manager.store.state_dir, command_runner=Runner()
            ).public("stale-process")
        self.assertEqual(recovered["phases"][0]["status"], "interrupted")
        terminate.assert_called_once_with(
            123, expected_identity=("start", "boot"), expected_group=456
        )
        stale = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
            "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
        }
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(
                process_control, "_terminate_pidfd", return_value=True
            ) as terminate,
        ):
            self.assertTrue(process_control._terminate_stale_process(stale))
        terminate.assert_called_once_with(
            123, expected_identity=("start", "boot"), expected_group=456
        )
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=False),
        ):
            self.assertFalse(process_control._terminate_stale_process(stale))
        with patch.object(execution.os, "killpg") as killpg:
            self.assertFalse(
                process_control._terminate_stale_process(
                    {"process_id": 0, "process_group_id": 456}
                )
            )
        self.assertEqual(killpg.call_count, 1)
        killpg.assert_called_with(456, 0)

    def _assert_recovery_cleans_marked_descendant(self, *, detached):
        with tempfile.TemporaryDirectory() as directory:
            marker = f"restart-recovery-{os.getpid()}-{time.monotonic_ns()}"
            pid_path = Path(directory) / "child-pid"
            child_script = (
                "import os, signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "open(sys.argv[1], 'w', encoding='ascii').write(str(os.getpid())); "
                "time.sleep(60)"
            )
            supervisor_script = (
                "import subprocess, sys, time; "
                "subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], "
                "start_new_session=bool(int(sys.argv[3])), "
                "stdout=subprocess.DEVNULL, "
                "stderr=subprocess.DEVNULL); "
                "time.sleep(60)"
            )
            environment = os.environ.copy()
            environment[process_control.PROCESS_MARKER_ENV] = marker
            supervisor = None
            child_pid = None
            child_reaper = None
            reaper_result = []
            libc = ctypes.CDLL(None, use_errno=True)
            previous_subreaper = ctypes.c_int()
            self.assertEqual(
                libc.prctl(37, ctypes.byref(previous_subreaper), 0, 0, 0),
                0,
                "PR_GET_CHILD_SUBREAPER failed",
            )
            self.assertEqual(
                libc.prctl(36, 1, 0, 0, 0),
                0,
                "PR_SET_CHILD_SUBREAPER failed",
            )
            try:
                supervisor = subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        supervisor_script,
                        child_script,
                        str(pid_path),
                        "1" if detached else "0",
                    ],
                    env=environment,
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                for _ in range(200):
                    if pid_path.exists():
                        try:
                            child_pid = int(pid_path.read_text(encoding="ascii"))
                        except (OSError, ValueError):
                            pass
                        else:
                            break
                    if supervisor.poll() is not None:
                        self.fail(
                            "test supervisor exited before creating its phase child"
                        )
                    time.sleep(0.01)
                self.assertIsNotNone(child_pid)
                process_start, process_boot = process_control._proc_identity(
                    supervisor.pid
                )
                self.assertIsNotNone(process_start)
                self.assertIsNotNone(process_boot)
                supervisor_group = os.getpgid(supervisor.pid)

                manager = PhaseExecutionManager(
                    Path(directory) / "state", command_runner=Runner()
                )
                manager.create(
                    [self.phase("detached", "detached")],
                    execution_id="reaped-supervisor",
                )
                record = manager.store.load("reaped-supervisor", recover=False)
                phase = record["phases"][0]
                phase.update(
                    {
                        "status": "started",
                        "attempts": 1,
                        "process_id": supervisor.pid,
                        "process_group_id": supervisor_group,
                        "process_start_time": process_start,
                        "process_boot_id": process_boot,
                        "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
                        "process_launch_token": marker,
                        "process_fence_pending": True,
                    }
                )
                manager._refresh_overall_status(record)
                manager.store.save(record)

                terminate_pidfd = process_control._terminate_pidfd

                def terminate_and_reap(process_id, **kwargs):
                    nonlocal child_reaper
                    if process_id == supervisor.pid:
                        os.kill(process_id, signal.SIGTERM)
                        supervisor.wait(timeout=5)
                        child_reaper = threading.Thread(
                            target=lambda: reaper_result.append(
                                os.waitpid(child_pid, 0)
                            ),
                            daemon=True,
                        )
                        child_reaper.start()
                        if "expected_group" in kwargs:
                            return process_control._process_group_is_absent(
                                kwargs["expected_group"]
                            )
                        return True
                    result = terminate_pidfd(process_id, **kwargs)
                    if process_id == child_pid and child_reaper is not None:
                        child_reaper.join(timeout=5)
                        self.assertFalse(child_reaper.is_alive())
                    return result

                with (
                    patch.object(
                        process_control,
                        "_terminate_pidfd",
                        side_effect=terminate_and_reap,
                    ),
                    patch.object(
                        process_control,
                        "_marker_processes",
                        side_effect=[{child_pid}, set(), set()],
                    ),
                ):
                    recovered = PhaseExecutionManager(
                        manager.store.state_dir, command_runner=Runner()
                    ).public("reaped-supervisor")

                self.assertEqual(recovered["phases"][0]["status"], "interrupted")
                self.assertTrue(recovered["resume"]["available"], recovered)
                self.assertEqual(len(reaper_result), 1)
                self.assertEqual(reaper_result[0][0], child_pid)
            finally:
                if supervisor is not None and supervisor.poll() is None:
                    supervisor.terminate()
                if supervisor is not None:
                    try:
                        supervisor.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        supervisor.kill()
                        supervisor.wait(timeout=5)
                if child_pid is not None:
                    try:
                        os.kill(child_pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                if child_reaper is not None:
                    child_reaper.join(timeout=5)
                elif child_pid is not None:
                    try:
                        os.waitpid(child_pid, 0)
                    except ChildProcessError:
                        pass
                libc.prctl(36, previous_subreaper.value, 0, 0, 0)

    @unittest.skipUnless(
        sys.platform.startswith("linux"), "process recovery requires Linux"
    )
    def test_recovery_cleans_marked_detached_descendant_after_supervisor_is_reaped(
        self,
    ):
        self._assert_recovery_cleans_marked_descendant(detached=True)

    @unittest.skipUnless(
        sys.platform.startswith("linux"), "process recovery requires Linux"
    )
    def test_recovery_cleans_marked_same_group_descendant_after_supervisor_is_reaped(
        self,
    ):
        self._assert_recovery_cleans_marked_descendant(detached=False)

    def test_recovery_refuses_a_reused_process_id(self):
        stale = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "old-start",
            "process_boot_id": "boot",
            "process_containment": process_control.PROCESS_CONTAINMENT_SUBREAPER,
        }
        with patch.object(
            process_control, "_proc_identity", return_value=("new-start", "boot")
        ):
            with patch.object(execution.os, "killpg", return_value=None):
                self.assertFalse(process_control._terminate_stale_process(stale))

        with (
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(
                execution.os, "killpg", side_effect=OSError(errno.ESRCH, "gone")
            ),
        ):
            self.assertTrue(process_control._terminate_stale_process(stale))

        with patch.object(
            process_control, "_process_group_is_absent", return_value=True
        ) as group_is_absent:
            self.assertTrue(
                process_control._terminate_stale_process(
                    {
                        "process_id": 123,
                        "process_group_id": 456,
                        "process_fence_pending": False,
                    }
                )
            )
        group_is_absent.assert_called_once_with(456)
        with patch.object(
            process_control, "_proc_identity", return_value=("old-start", "new-boot")
        ):
            self.assertTrue(process_control._terminate_stale_process(stale))

    def test_process_identity_handles_missing_proc_metadata(self):
        with patch.object(execution.Path, "read_text", side_effect=OSError("missing")):
            self.assertEqual(process_control._proc_identity(123), (None, None))

    def test_pidfd_termination_is_pinned_and_fails_closed(self):
        with patch.object(
            process_control.select, "select", side_effect=OSError("select failed")
        ):
            self.assertFalse(process_control._pidfd_terminated(9))
        with patch.object(process_control.select, "select", return_value=([9], [], [])):
            self.assertTrue(process_control._pidfd_terminated(9))

        with patch.object(execution.os, "pidfd_open", None):
            self.assertFalse(process_control._terminate_pidfd(123))
        with patch.object(execution.os, "getpid", return_value=123):
            self.assertFalse(process_control._terminate_pidfd(123))
        with patch.object(
            execution.os, "pidfd_open", side_effect=OSError(errno.EPERM, "denied")
        ):
            self.assertFalse(process_control._terminate_pidfd(123))
        with patch.object(
            execution.os, "pidfd_open", side_effect=OSError(errno.ESRCH, "gone")
        ):
            self.assertTrue(process_control._terminate_pidfd(123))
        with (
            patch.object(
                execution.os, "pidfd_open", side_effect=OSError(errno.ESRCH, "gone")
            ),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
        ):
            self.assertTrue(process_control._terminate_pidfd(123, expected_group=456))
        with (
            patch.object(
                execution.os, "pidfd_open", side_effect=OSError(errno.ESRCH, "gone")
            ),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ) as group_absent,
        ):
            self.assertTrue(
                process_control._terminate_pidfd(
                    123,
                    expected_identity=("start", "boot"),
                    expected_group=456,
                )
            )
        group_absent.assert_called_once_with(
            456, expected_leader=(123, ("start", "boot"))
        )

        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(
                process_control, "_proc_identity", return_value=("new", "boot")
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertFalse(
                process_control._terminate_pidfd(123, expected_identity=("old", "boot"))
            )
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(process_control, "_pidfd_terminated", return_value=True),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(
                process_control._terminate_pidfd(123, expected_identity=("old", "boot"))
            )
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(process_control, "_pidfd_terminated", return_value=True),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(
                process_control._terminate_pidfd(
                    123, expected_identity=("old", "boot"), expected_group=456
                )
            )

        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(
                process_control, "_proc_identity", return_value=("old", "boot")
            ),
            patch.object(execution.os, "getpgid", return_value=789),
            patch.object(execution.os, "close"),
        ):
            self.assertFalse(
                process_control._terminate_pidfd(
                    123, expected_identity=("old", "boot"), expected_group=456
                )
            )
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(
                process_control, "_proc_identity", return_value=("old", "boot")
            ),
            patch.object(
                execution.os, "getpgid", side_effect=OSError(errno.EPERM, "denied")
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertFalse(
                process_control._terminate_pidfd(
                    123, expected_identity=("old", "boot"), expected_group=456
                )
            )
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(
                process_control, "_proc_identity", return_value=("old", "boot")
            ),
            patch.object(
                execution.os, "getpgid", side_effect=OSError(errno.ESRCH, "gone")
            ),
            patch.object(process_control, "_pidfd_terminated", return_value=True),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(
                process_control._terminate_pidfd(
                    123, expected_identity=("old", "boot"), expected_group=456
                )
            )

        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(
                process_control.signal,
                "pidfd_send_signal",
                side_effect=ProcessLookupError(),
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(process_control._terminate_pidfd(123))
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(execution.os, "getpid", return_value=999999),
            patch.object(execution.os, "getpgid", return_value=456),
            patch.object(
                process_control.signal,
                "pidfd_send_signal",
                side_effect=ProcessLookupError(),
            ),
            patch.object(process_control, "_pidfd_terminated", return_value=True),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(process_control._terminate_pidfd(123, expected_group=456))
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(process_control.signal, "pidfd_send_signal"),
            patch.object(
                process_control, "_pidfd_terminated", side_effect=[False, True]
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(process_control._terminate_pidfd(123))
        with (
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(
                process_control.signal,
                "pidfd_send_signal",
                side_effect=[None, ProcessLookupError()],
            ),
            patch.object(
                process_control, "_pidfd_terminated", side_effect=[False, False]
            ),
            patch.object(execution.os, "close"),
        ):
            self.assertFalse(process_control._terminate_pidfd(123))

    def test_process_group_termination_proves_group_absence(self):
        with (
            patch.object(execution.os, "getpgrp", return_value=456),
            patch.object(execution.os, "killpg") as killpg,
        ):
            self.assertFalse(process_control._terminate_process_group(456))
        killpg.assert_not_called()
        with (
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(
                execution.os, "killpg", side_effect=OSError(errno.ESRCH, "gone")
            ) as killpg,
        ):
            self.assertTrue(process_control._terminate_process_group(456))
        self.assertEqual(killpg.call_count, 1)
        for side_effect, expected_calls in (
            ([None, OSError(errno.ESRCH, "gone")], 2),
            ([None, None, OSError(errno.ESRCH, "gone")], 3),
        ):
            with (
                self.subTest(side_effect=side_effect),
                patch.object(execution.os, "getpgrp", return_value=1),
                patch.object(execution.os, "killpg", side_effect=side_effect) as killpg,
            ):
                self.assertTrue(process_control._terminate_process_group(456))
            self.assertEqual(killpg.call_count, expected_calls)
        for side_effect, expected in (
            ([None, None, None, OSError(errno.ESRCH, "gone")], True),
            ([None, None, None, OSError(errno.EPERM, "denied")], False),
            ([None, None, None, None], False),
        ):
            with (
                self.subTest(side_effect=side_effect),
                patch.object(execution.os, "getpgrp", return_value=1),
                patch.object(execution.os, "killpg", side_effect=side_effect),
            ):
                self.assertEqual(
                    process_control._terminate_process_group(456), expected
                )

    @unittest.skipUnless(
        sys.platform.startswith("linux") and hasattr(os, "waitid"),
        "unreaped process-group recovery requires Linux waitid",
    )
    def test_process_group_with_only_unreaped_zombies_is_terminated(self):
        read_fd, write_fd = os.pipe()
        child_pid = os.fork()
        if child_pid == 0:
            os.close(read_fd)
            os.setsid()
            os.write(write_fd, b"1")
            os.close(write_fd)
            os._exit(0)

        os.close(write_fd)
        child_reaped = False
        try:
            self.assertEqual(os.read(read_fd, 1), b"1")
            for _ in range(200):
                result = os.waitid(
                    os.P_PID,
                    child_pid,
                    os.WEXITED | os.WNOWAIT | os.WNOHANG,
                )
                if result is not None and result.si_pid == child_pid:
                    break
                time.sleep(0.01)
            else:
                self.fail("test child did not exit before the timeout")

            expected_identity = process_control._proc_identity(child_pid)
            self.assertTrue(all(expected_identity))
            os.killpg(child_pid, 0)
            self.assertTrue(
                process_control._process_group_is_absent(
                    child_pid,
                    expected_leader=(child_pid, expected_identity),
                )
            )
            child_reaped = True
        finally:
            os.close(read_fd)
            if not child_reaped:
                try:
                    os.kill(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                try:
                    os.waitpid(child_pid, 0)
                except ChildProcessError:
                    pass

    def test_process_group_reaping_fails_closed_on_wait_errors(self):
        for wait_result in (
            ChildProcessError(),
            OSError(errno.ECHILD, "no children"),
        ):
            with (
                self.subTest(wait_result=wait_result),
                patch.object(
                    process_control, "_proc_identity", return_value=("leader", "boot")
                ),
                patch.object(execution.os, "getpgrp", return_value=1),
                patch.object(execution.os, "killpg", side_effect=[None, None]),
                patch.object(
                    execution.os, "waitpid", side_effect=wait_result
                ) as waitpid,
            ):
                self.assertFalse(
                    process_control._process_group_is_absent(
                        456, expected_leader=(456, ("leader", "boot"))
                    )
                )
                waitpid.assert_called_once_with(-456, os.WNOHANG)

        with (
            patch.object(
                process_control, "_proc_identity", return_value=("leader", "boot")
            ),
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(execution.os, "killpg") as killpg,
            patch.object(
                execution.os, "waitpid", side_effect=OSError(errno.EPERM, "denied")
            ),
        ):
            self.assertFalse(
                process_control._process_group_is_absent(
                    456, expected_leader=(456, ("leader", "boot"))
                )
            )
        killpg.assert_called_once_with(456, 0)

        with (
            patch.object(execution.sys, "platform", "linux"),
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(
                execution.os,
                "killpg",
                side_effect=[None, OSError(errno.ESRCH, "group gone")],
            ) as killpg,
            patch.object(
                execution.os,
                "kill",
                side_effect=OSError(errno.ESRCH, "leader gone"),
            ) as kill,
            patch.object(
                execution.os, "waitpid", side_effect=ChildProcessError()
            ) as waitpid,
        ):
            self.assertTrue(
                process_control._process_group_is_absent(
                    456, expected_leader=(456, ("leader", "boot"))
                )
            )
        kill.assert_called_once_with(456, 0)
        waitpid.assert_called_once_with(-456, os.WNOHANG)
        self.assertEqual(killpg.call_count, 2)

        with (
            patch.object(execution.sys, "platform", "linux"),
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(execution.os, "killpg") as killpg,
            patch.object(
                execution.os, "kill", side_effect=OSError(errno.EPERM, "denied")
            ),
            patch.object(execution.os, "waitpid") as waitpid,
        ):
            self.assertFalse(
                process_control._process_group_is_absent(
                    456, expected_leader=(456, ("leader", "boot"))
                )
            )
        killpg.assert_called_once_with(456, 0)
        waitpid.assert_not_called()

        with (
            patch.object(
                process_control, "_proc_identity", return_value=("leader", "boot")
            ),
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(execution.os, "killpg", side_effect=[None, None]),
            patch.object(execution.os, "waitpid", return_value=(0, 0)),
        ):
            self.assertFalse(
                process_control._process_group_is_absent(
                    456, expected_leader=(456, ("leader", "boot"))
                )
            )

        with (
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(execution.os, "killpg", return_value=None),
            patch.object(execution.os, "waitpid") as waitpid,
        ):
            self.assertFalse(
                process_control._process_group_is_absent(
                    456, expected_leader=(456, (None, None))
                )
            )
        waitpid.assert_not_called()

        with (
            patch.object(execution.sys, "platform", "win32"),
            patch.object(execution.os, "getpgrp") as getpgrp,
            patch.object(execution.os, "killpg") as killpg,
            patch.object(execution.os, "waitpid") as waitpid,
        ):
            self.assertFalse(process_control._process_group_is_absent(456))
        waitpid.assert_not_called()
        getpgrp.assert_not_called()
        killpg.assert_not_called()

        with (
            patch.object(execution.os, "getpgrp", return_value=456),
            patch.object(execution.os, "killpg") as killpg,
            patch.object(execution.os, "waitpid") as waitpid,
        ):
            self.assertFalse(process_control._process_group_is_absent(456))
        waitpid.assert_not_called()
        killpg.assert_not_called()

    def test_proc_visibility_detection_fails_closed_for_hidepid_or_unknown_mounts(self):
        for mounts, restricted in (
            ("proc /proc proc rw,nosuid,nodev 0 0\n", False),
            ("proc /proc proc rw,hidepid=off 0 0\n", False),
            ("proc /proc proc rw,hidepid=1 0 0\n", False),
            ("proc /proc proc rw,hidepid=noaccess 0 0\n", False),
            ("proc /proc proc rw,hidepid=2,gid=1000 0 0\n", True),
            ("proc /proc proc rw,hidepid=invisible 0 0\n", True),
            ("proc /proc proc rw,hidepid=4 0 0\n", True),
            ("proc /proc proc rw,hidepid=ptraceable 0 0\n", True),
            ("sysfs /sys sysfs rw 0 0\n", True),
        ):
            with (
                self.subTest(mounts=mounts),
                patch.object(execution.Path, "read_text", return_value=mounts),
                patch.object(execution.os, "getgroups", return_value=[3000]),
                patch.object(execution.os, "getgid", return_value=2000),
                patch.object(execution.os, "getegid", return_value=2001),
            ):
                self.assertEqual(
                    process_control._proc_visibility_restricted(), restricted
                )
        for mounts in (
            "proc /proc proc rw,hidepid=2,hidepid=4 0 0\n",
            "proc /proc proc rw,hidepid=unknown 0 0\n",
            "proc /proc proc rw,hidepid=3 0 0\n",
            "proc /proc proc rw,hidepid=2,gid=invalid 0 0\n",
        ):
            with (
                self.subTest(mounts=mounts),
                patch.object(execution.Path, "read_text", return_value=mounts),
                patch.object(execution.os, "getgroups", return_value=[1000]),
                patch.object(execution.os, "getgid", return_value=2000),
                patch.object(execution.os, "getegid", return_value=2001),
            ):
                self.assertTrue(process_control._proc_visibility_restricted())
        with (
            patch.object(
                execution.Path,
                "read_text",
                return_value="proc /proc proc rw,hidepid=2,gid=1000 0 0\n",
            ),
            patch.object(
                execution.os, "getgroups", side_effect=OSError("groups unavailable")
            ),
        ):
            self.assertTrue(process_control._proc_visibility_restricted())
        for groups, real_gid, effective_gid in (
            ([1000], 2000, 2001),
            ([3000], 1000, 2001),
            ([3000], 2000, 1000),
        ):
            with (
                self.subTest(
                    groups=groups, real_gid=real_gid, effective_gid=effective_gid
                ),
                patch.object(
                    execution.Path,
                    "read_text",
                    return_value="proc /proc proc rw,hidepid=2,gid=1000 0 0\n",
                ),
                patch.object(execution.os, "getgroups", return_value=groups),
                patch.object(execution.os, "getgid", return_value=real_gid),
                patch.object(execution.os, "getegid", return_value=effective_gid),
            ):
                self.assertFalse(process_control._proc_visibility_restricted())
        with patch.object(
            execution.Path, "read_text", side_effect=OSError("mounts unavailable")
        ):
            self.assertTrue(process_control._proc_visibility_restricted())

    def test_process_recovery_capability_probe_and_startup_gate(self):
        with patch.object(execution.sys, "platform", "win32"):
            self.assertFalse(process_control._process_recovery_supported())
        with patch.object(process_control, "fcntl", None):
            self.assertFalse(process_control._process_recovery_supported())
        with patch.object(execution.os, "pidfd_open", None):
            self.assertFalse(process_control._process_recovery_supported())
        with patch.object(process_control.signal, "pidfd_send_signal", None):
            self.assertFalse(process_control._process_recovery_supported())
        with patch.object(execution.Path, "is_dir", return_value=False):
            self.assertFalse(process_control._process_recovery_supported())
        with (
            patch.object(execution.Path, "is_dir", return_value=True),
            patch.object(execution.Path, "read_text", return_value="boot"),
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
        ):
            self.assertFalse(process_control._process_recovery_supported())
        with (
            patch.object(execution.Path, "is_dir", return_value=True),
            patch.object(
                execution.Path, "read_text", side_effect=OSError("boot id missing")
            ),
        ):
            self.assertFalse(process_control._process_recovery_supported())

        manager = self.manager(runner=execution.run_command_bounded)
        with patch.object(
            process_control, "_process_recovery_supported", return_value=False
        ):
            with self.assertRaisesRegex(RuntimeError, "pidfd"):
                manager.start(
                    [self.phase("blocked", "blocked")],
                    execution_id="unsupported-recovery",
                )

        with (
            patch.object(execution.Path, "is_dir", return_value=True),
            patch.object(execution.Path, "read_text", return_value="boot"),
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(execution.os, "pidfd_open", return_value=9),
            patch.object(process_control.signal, "pidfd_send_signal"),
            patch.object(process_control.select, "select", return_value=([], [], [])),
            patch.object(execution.os, "close"),
        ):
            self.assertTrue(process_control._process_recovery_supported())

    def test_marker_recovery_fences_process_group_without_checkpointed_identity(self):
        phase = {
            "process_id": None,
            "process_group_id": None,
            "process_launch_token": "marker",
        }
        with (
            patch.object(
                process_control,
                "_marker_process_identities",
                side_effect=[{123: ("start", "boot")}, {}],
            ),
            patch.object(
                process_control, "_terminate_pidfd", return_value=True
            ) as terminate,
        ):
            self.assertTrue(process_control._terminate_stale_process(phase))
        terminate.assert_called_once_with(123, expected_identity=("start", "boot"))
        with patch.object(
            process_control, "_marker_process_identities", return_value={}
        ):
            self.assertTrue(process_control._terminate_stale_process(phase))
        with (
            patch.object(
                process_control,
                "_marker_process_identities",
                return_value={123: ("start", "boot")},
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=False),
        ):
            self.assertFalse(process_control._terminate_stale_process(phase))
        phase["process_group_id"] = 456
        with (
            patch.object(
                process_control,
                "_marker_process_identities",
                side_effect=[{123: ("start", "boot")}, {}],
            ),
            patch.object(
                process_control, "_terminate_pidfd", return_value=True
            ) as terminate,
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
        ):
            self.assertTrue(process_control._terminate_stale_process(phase))
        terminate.assert_called_once_with(123, expected_identity=("start", "boot"))
        with (
            patch.object(
                process_control,
                "_marker_process_identities",
                return_value={123: ("start", "boot")},
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=False),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
        ):
            self.assertFalse(process_control._terminate_stale_process(phase))
        with patch.object(
            execution.os, "killpg", side_effect=OSError(errno.ESRCH, "gone")
        ):
            self.assertTrue(
                process_control._terminate_stale_process(
                    {"process_id": 0, "process_group_id": 456}
                )
            )

    def test_recovery_keeps_fence_when_unmarked_group_member_survives_marker_cleanup(
        self,
    ):
        phase = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
            "process_launch_token": "marker",
        }
        with (
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(
                process_control,
                "_marker_process_identities",
                side_effect=[{789: ("child-start", "boot")}, {}],
            ),
            patch.object(
                process_control, "_terminate_pidfd", return_value=True
            ) as terminate,
            patch.object(
                process_control, "_process_group_is_absent", return_value=False
            ) as group_absent,
        ):
            self.assertFalse(process_control._terminate_stale_process(phase))
        terminate.assert_called_once_with(
            789, expected_identity=("child-start", "boot")
        )
        group_absent.assert_called_once_with(
            456, expected_leader=(123, ("start", "boot"))
        )

    @patch.object(process_control, "_proc_visibility_restricted", return_value=False)
    def test_marker_process_scan_fails_closed_for_unavailable_proc_metadata(
        self, _proc_visibility
    ):
        with patch.object(execution.sys, "platform", "win32"):
            self.assertIsNone(process_control._marker_process_groups("marker"))
        with patch.object(
            process_control, "_proc_visibility_restricted", return_value=True
        ):
            self.assertIsNone(process_control._marker_process_groups("marker"))
        with patch.object(
            execution.os, "listdir", side_effect=OSError("proc unavailable")
        ):
            self.assertIsNone(process_control._marker_process_groups("marker"))
        with (
            patch.object(execution.os, "listdir", return_value=["not-a-pid", "123"]),
            patch.object(execution.Path, "read_bytes", side_effect=FileNotFoundError()),
        ):
            self.assertEqual(process_control._marker_process_groups("marker"), set())
        with (
            patch.object(execution.os, "listdir", return_value=["123"]),
            patch.object(execution.Path, "read_bytes", return_value=b"OTHER=value\0"),
        ):
            self.assertEqual(process_control._marker_process_groups("marker"), set())
        with (
            patch.object(execution.os, "listdir", return_value=["123"]),
            patch.object(
                execution.Path,
                "read_bytes",
                return_value=b"EPHEMERAL_EXECUTION_PROCESS_MARKER=marker\0",
            ),
        ):
            self.assertEqual(process_control._marker_processes("marker"), {123})
        with (
            patch.object(execution.os, "listdir", return_value=["123"]),
            patch.object(
                execution.Path,
                "read_bytes",
                side_effect=OSError(errno.EIO, "environ read failed"),
            ),
        ):
            self.assertIsNone(process_control._marker_process_groups("marker"))
        with (
            patch.object(execution.os, "listdir", return_value=["123"]),
            patch.object(
                execution.Path,
                "read_bytes",
                side_effect=PermissionError(errno.EACCES, "environ unavailable"),
            ),
        ):
            self.assertIsNone(process_control._marker_process_groups("marker"))
        with (
            patch.object(execution.os, "listdir", return_value=["123"]),
            patch.object(
                execution.Path,
                "read_bytes",
                return_value=b"EPHEMERAL_EXECUTION_PROCESS_MARKER=marker\0",
            ),
            patch.object(
                execution.os, "getpgid", side_effect=OSError(errno.ESRCH, "gone")
            ),
        ):
            self.assertEqual(process_control._marker_process_groups("marker"), set())
        with (
            patch.object(execution.os, "listdir", return_value=["123"]),
            patch.object(
                execution.Path,
                "read_bytes",
                return_value=b"EPHEMERAL_EXECUTION_PROCESS_MARKER=marker\0",
            ),
            patch.object(
                execution.os, "getpgid", side_effect=OSError(errno.EPERM, "denied")
            ),
        ):
            self.assertIsNone(process_control._marker_process_groups("marker"))
        with patch.object(
            process_control, "_marker_process_identities", return_value=None
        ):
            self.assertFalse(
                process_control._terminate_stale_process(
                    {"process_launch_token": "marker"}
                )
            )

        with patch.object(
            process_control, "_marker_process_identities", return_value=None
        ):
            self.assertFalse(
                process_control._terminate_stale_process(
                    {"process_group_id": 456, "process_launch_token": "marker"}
                )
            )
        with (
            patch.object(
                process_control, "_marker_process_identities", return_value={}
            ),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
        ):
            self.assertTrue(
                process_control._terminate_stale_process(
                    {"process_group_id": 456, "process_launch_token": "marker"}
                )
            )
        with (
            patch.object(
                process_control, "_marker_process_identities", return_value={}
            ),
            patch.object(
                process_control, "_process_group_is_absent", return_value=False
            ),
        ):
            self.assertFalse(
                process_control._terminate_stale_process(
                    {
                        "process_id": 123,
                        "process_group_id": 456,
                        "process_launch_token": "marker",
                    }
                )
            )
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("other", "boot")
            ),
            patch.object(
                process_control, "_marker_process_identities", return_value={}
            ),
            patch.object(
                process_control, "_process_group_is_absent", return_value=True
            ),
        ):
            self.assertTrue(
                process_control._terminate_stale_process(
                    {
                        "process_id": 123,
                        "process_group_id": 456,
                        "process_start_time": "start",
                        "process_boot_id": "boot",
                        "process_launch_token": "marker",
                    }
                )
            )

    def test_marker_process_identities_pin_scan_results(self):
        with patch.object(process_control, "_marker_processes", return_value=None):
            self.assertIsNone(process_control._marker_process_identities("marker"))
        with patch.object(process_control, "_marker_processes", return_value=set()):
            self.assertEqual(process_control._marker_process_identities("marker"), {})
        with (
            patch.object(process_control, "_marker_processes", return_value={123}),
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
        ):
            self.assertEqual(
                process_control._marker_process_identities("marker"),
                {123: ("start", "boot")},
            )
        with (
            patch.object(process_control, "_marker_processes", return_value={123}),
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
        ):
            self.assertIsNone(process_control._marker_process_identities("marker"))

    def test_recovery_fences_when_durable_marker_is_not_observable(self):
        manager = self.manager()
        manager.create(
            [self.phase("launching", "launching")], execution_id="marker-gone"
        )
        record = manager.get("marker-gone")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase["process_launch_token"] = "marker"
        phase["process_fence_pending"] = True
        manager._refresh_overall_status(record)
        manager.store.save(record)
        with patch.object(
            process_control, "_marker_process_identities", return_value=None
        ):
            recovered = manager.public("marker-gone")
        self.assertEqual(recovered["phases"][0]["status"], "interrupted")
        self.assertFalse(recovered["resume"]["available"])
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=process_control.CleanupOutcome(True),
        ):
            retried = manager.get("marker-gone")
        self.assertFalse(retried["phases"][0]["process_fence_pending"])

    def test_recovery_reports_unconfirmed_group_fence(self):
        stale = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
        }
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(execution.os, "getpgrp", return_value=1),
            patch.object(
                execution.os, "killpg", side_effect=[None, None, None, OSError("alive")]
            ),
        ):
            self.assertFalse(process_control._terminate_stale_process(stale))

    def test_recovery_requires_identity_and_distinguishes_permission_from_absence(self):
        stale = {
            "process_id": 123,
            "process_group_id": 456,
            "process_start_time": "start",
            "process_boot_id": "boot",
        }
        for identity in ((None, None), ("start", None), (None, "boot")):
            with (
                self.subTest(identity=identity),
                patch.object(process_control, "_proc_identity", return_value=identity),
                patch.object(execution.os, "killpg", return_value=None),
            ):
                self.assertFalse(process_control._terminate_stale_process(stale))
        for missing in (
            {},
            {"process_start_time": "start"},
            {"process_boot_id": "boot"},
        ):
            incomplete = {key: stale[key] for key in ("process_id", "process_group_id")}
            incomplete.update(missing)
            with (
                self.subTest(missing=missing),
                patch.object(execution.os, "killpg", return_value=None),
            ):
                self.assertFalse(process_control._terminate_stale_process(incomplete))
        with (
            patch.object(process_control, "_proc_identity", return_value=(None, None)),
            patch.object(
                execution.os, "killpg", side_effect=OSError(errno.ESRCH, "gone")
            ),
        ):
            self.assertTrue(process_control._terminate_stale_process(stale))

    def test_crash_before_process_checkpoint_blocks_recovery(self):
        manager = self.manager()
        manager.create(
            [self.phase("launching", "launching")], execution_id="launch-window"
        )
        record = manager.get("launch-window")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase["process_fence_pending"] = True
        manager._refresh_overall_status(record)
        manager.store.save(record)
        recovered = manager.public("launch-window")
        self.assertFalse(recovered["resume"]["available"])
        self.assertTrue(
            manager.get("launch-window")["phases"][0]["process_fence_pending"]
        )

    def test_legacy_started_record_is_recovered_fail_closed(self):
        manager = self.manager()
        manager.create([self.phase("legacy", "legacy")], execution_id="legacy-started")
        record = manager.get("legacy-started")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase.pop("process_fence_pending", None)
        record["schema_version"] = execution.LEGACY_EXECUTION_SCHEMA_VERSION
        phase.pop("blocked_reason_code", None)
        manager._refresh_overall_status(record)
        manager.store.save(record)
        recovered = manager.public("legacy-started")
        self.assertFalse(recovered["resume"]["available"])
        self.assertTrue(
            manager.get("legacy-started")["phases"][0]["process_fence_pending"]
        )

    def test_pending_process_fence_blocks_resume(self):
        manager = self.manager()
        manager.create([self.phase("pending", "pending")], execution_id="pending-fence")
        record = manager.get("pending-fence")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase["process_id"] = 123
        phase["process_group_id"] = 456
        phase["process_fence_pending"] = True
        manager._refresh_overall_status(record)
        manager.store.save(record)
        blocked_outcome = process_control.CleanupOutcome(
            False,
            "PROCESS_STATE_UNVERIFIABLE",
        )
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=blocked_outcome,
        ):
            recovered = manager.resume("pending-fence")
        self.assertFalse(recovered["resume"]["available"])
        self.assertTrue(
            manager.store.load("pending-fence", recover=False)["phases"][0][
                "process_fence_pending"
            ]
        )
        self.assertEqual(manager.command_runner.calls, [])
        event_count = len(
            manager.store.load("pending-fence", recover=False)["phases"][0]["events"]
        )
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=blocked_outcome,
        ):
            manager.resume("pending-fence")
        self.assertEqual(
            len(
                manager.store.load("pending-fence", recover=False)["phases"][0][
                    "events"
                ]
            ),
            event_count,
        )

    def test_default_runner_persists_and_clears_process_identity(self):
        base = self.manager()
        manager = PhaseExecutionManager(
            base.store.state_dir,
            command_runner=execution.run_command_bounded,
        )
        result = manager.start(
            [self.phase("identity", "printf identity")],
            execution_id="process-identity",
        )
        self.assertEqual(result["execution_status"], "completed")
        persisted = manager.get("process-identity")
        self.assertIsNone(persisted["phases"][0]["process_id"])
        self.assertIsNone(persisted["phases"][0]["process_group_id"])

    def test_default_runner_cleanup_failure_retries_interruption_fence_on_read(self):
        base = self.manager()
        interrupted = KeyboardInterrupt("interrupted")
        interrupted.cleanup_confirmed = False

        def interrupted_runner(*_args, **kwargs):
            kwargs["process_started"](123, 456)
            raise interrupted

        with (
            patch.object(
                execution.recovery,
                "run_command_bounded",
                side_effect=interrupted_runner,
            ),
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
        ):
            manager = PhaseExecutionManager(
                base.store.state_dir,
                command_runner=execution.recovery.run_command_bounded,
            )
            with self.assertRaises(KeyboardInterrupt):
                manager.start(
                    [self.phase("unsafe", "unsafe")], execution_id="default-fence"
                )
        record = manager.store.load("default-fence", recover=False)
        phase = record["phases"][0]
        self.assertTrue(phase["process_fence_pending"])
        self.assertEqual(
            (
                phase["process_id"],
                phase["process_group_id"],
                phase["process_start_time"],
                phase["process_boot_id"],
            ),
            (123, 456, "start", "boot"),
        )
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=process_control.CleanupOutcome(True),
        ):
            recovered = manager.public("default-fence")
        self.assertFalse(
            manager.store.load("default-fence", recover=False)["phases"][0][
                "process_fence_pending"
            ]
        )
        self.assertTrue(recovered["resume"]["available"])

    def test_default_runner_exception_cleanup_failure_retries_fence_on_read(self):
        base = self.manager()
        failure = RuntimeError("runner failed")
        failure.cleanup_confirmed = False

        def failed_runner(*_args, **kwargs):
            kwargs["process_started"](123, 456)
            raise failure

        with (
            patch.object(
                execution.recovery,
                "run_command_bounded",
                side_effect=failed_runner,
            ),
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
        ):
            manager = PhaseExecutionManager(
                base.store.state_dir,
                command_runner=execution.recovery.run_command_bounded,
            )
            result = manager.start(
                [self.phase("failed", "failed")], execution_id="default-error-fence"
            )
        self.assertEqual(result["phases"][0]["status"], "failed")
        phase = manager.store.load("default-error-fence", recover=False)["phases"][0]
        self.assertTrue(phase["process_fence_pending"])
        self.assertEqual(
            (
                phase["process_id"],
                phase["process_group_id"],
                phase["process_start_time"],
                phase["process_boot_id"],
            ),
            (123, 456, "start", "boot"),
        )
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=process_control.CleanupOutcome(True),
        ):
            recovered = manager.get("default-error-fence")
        self.assertFalse(recovered["phases"][0]["process_fence_pending"])

    def test_default_runner_non_timeout_cleanup_failure_retries_fence_on_read(self):
        base = self.manager()
        result = BoundedCommandResult(
            "partial",
            1,
            False,
            7,
            False,
            cleanup_confirmed=False,
        )

        def failed_runner(*_args, **kwargs):
            kwargs["process_started"](123, 456)
            return result

        with (
            patch.object(
                execution.recovery,
                "run_command_bounded",
                side_effect=failed_runner,
            ) as runner,
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=False),
        ):
            manager = PhaseExecutionManager(
                base.store.state_dir,
                command_runner=execution.recovery.run_command_bounded,
            )
            first = manager.start(
                [self.phase("failed", "failed")],
                execution_id="default-non-timeout-fence",
            )
            self.assertEqual(first["phases"][0]["status"], "failed")
            self.assertTrue(
                manager.get("default-non-timeout-fence")["phases"][0][
                    "process_fence_pending"
                ]
            )
            manager.resume(
                "default-non-timeout-fence",
                retry_failed=True,
            )
        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            return_value=process_control.CleanupOutcome(True),
        ):
            recovered = manager.get("default-non-timeout-fence")
        self.assertFalse(recovered["phases"][0]["process_fence_pending"])
        self.assertEqual(runner.call_count, 1)

    def test_unsafe_started_phase_is_recovered_before_resume_confirmation(self):
        runner = Runner()
        manager = self.manager(runner)
        manager.create(
            [self.phase("publish", "publish", side_effects="unsafe")],
            execution_id="unsafe-started",
        )
        record = manager.get("unsafe-started")
        record["phases"][0]["status"] = "started"
        record["phases"][0]["attempts"] = 1
        record["phases"][0]["process_id"] = 123
        record["phases"][0]["process_group_id"] = 456
        record["phases"][0]["process_start_time"] = "start"
        record["phases"][0]["process_boot_id"] = "boot"
        record["phases"][0]["process_containment"] = (
            process_control.PROCESS_CONTAINMENT_SUBREAPER
        )
        manager._refresh_overall_status(record)
        manager.store.save(record)
        fresh = PhaseExecutionManager(manager.store.state_dir, command_runner=runner)
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
        ):
            blocked = fresh.resume("unsafe-started")
        self.assertEqual(blocked["phases"][0]["status"], "interrupted")
        self.assertTrue(blocked["resume"]["unsafe_confirmation_required"])
        self.assertEqual(runner.calls, [])
        with (
            patch.object(
                process_control, "_proc_identity", return_value=("start", "boot")
            ),
            patch.object(process_control, "_terminate_pidfd", return_value=True),
        ):
            completed = fresh.resume("unsafe-started", confirm_unsafe=True)
        self.assertEqual(completed["execution_status"], "completed")

    def test_runner_error_is_persisted_and_can_be_retried(self):
        runner = Runner(
            {
                "broken": RuntimeError("runner unavailable"),
                "long-error": RuntimeError("x" * 5000),
            }
        )
        manager = self.manager(runner, process_cleanup=lambda: None)
        failed = manager.start(
            [self.phase("broken", "broken")], execution_id="runner-error"
        )
        self.assertEqual(failed["phases"][0]["status"], "failed")
        self.assertEqual(failed["phases"][0]["result"]["error_type"], "RuntimeError")
        runner.results["broken"] = ("fixed", 0, False, 5, False)
        recovered = manager.resume("runner-error", retry_failed=True)
        self.assertEqual(recovered["execution_status"], "completed")
        long_error = manager.start(
            [self.phase("long-error", "long-error")], execution_id="long-error"
        )
        self.assertEqual(len(long_error["phases"][0]["error"].encode("utf-8")), 4096)

    def test_runner_interrupt_is_persisted_and_reraised(self):
        runner = Runner({"interrupt": KeyboardInterrupt()})
        manager = self.manager(runner)
        with self.assertRaises(KeyboardInterrupt):
            manager.start(
                [self.phase("interrupt", "interrupt")],
                execution_id="keyboard-interrupt",
            )
        record = manager.get("keyboard-interrupt")
        self.assertEqual(record["phases"][0]["status"], "interrupted")
        self.assertTrue(record["phases"][0]["process_fence_pending"])
        self.assertFalse(manager.public("keyboard-interrupt")["resume"]["available"])

    def test_runner_interrupt_uses_cleanup_hook_before_allowing_resume(self):
        runner = Runner({"interrupt": KeyboardInterrupt()})
        cleanup_calls = []
        manager = self.manager(
            runner,
            process_cleanup=lambda: cleanup_calls.append("cleaned"),
        )
        with self.assertRaises(KeyboardInterrupt):
            manager.start(
                [self.phase("interrupt", "interrupt")], execution_id="clean-interrupt"
            )
        self.assertEqual(cleanup_calls, ["cleaned"])
        record = manager.get("clean-interrupt")
        self.assertEqual(record["phases"][0]["status"], "interrupted")
        self.assertFalse(record["phases"][0]["process_fence_pending"])
        self.assertTrue(manager.public("clean-interrupt")["resume"]["available"])

    def test_failed_opaque_cleanup_is_retried_before_runner_resume(self):
        attempts = {"runner": 0, "cleanup": 0}

        def runner(*_args):
            attempts["runner"] += 1
            if attempts["runner"] == 1:
                raise KeyboardInterrupt()
            return ("clean", 0, False, 5, False)

        def cleanup():
            attempts["cleanup"] += 1
            if attempts["cleanup"] == 1:
                raise RuntimeError("cleanup unavailable")

        manager = self.manager(runner, process_cleanup=cleanup)
        with self.assertRaises(KeyboardInterrupt):
            manager.start([self.phase("opaque", "opaque")], execution_id="opaque-retry")
        self.assertTrue(
            manager.get("opaque-retry")["phases"][0]["process_fence_pending"]
        )
        resumed = manager.resume("opaque-retry")
        self.assertEqual(resumed["execution_status"], "completed")
        self.assertEqual(attempts, {"runner": 2, "cleanup": 2})

    def test_timeout_without_cleanup_confirmation_blocks_retry(self):
        runner = Runner({"timeout": ("partial", 124, False, 7, True)})
        manager = self.manager(runner)
        result = manager.start(
            [self.phase("timeout", "timeout")], execution_id="timeout-fence"
        )
        self.assertEqual(result["phases"][0]["status"], "timed_out")
        self.assertTrue(
            manager.get("timeout-fence")["phases"][0]["process_fence_pending"]
        )
        blocked = manager.resume("timeout-fence", retry_failed=True)
        self.assertEqual(blocked["phases"][0]["attempts"], 1)
        self.assertEqual([call[0] for call in runner.calls], ["timeout"])
        self.assertFalse(manager.list_public()[0]["resume"]["available"])

    def test_successful_leader_with_confirmed_cleanup_is_completed(self):
        runner = Runner(
            {
                "successful": BoundedCommandResult(
                    "leader output", 0, False, 13, False, cleanup_confirmed=True
                )
            }
        )
        manager = self.manager(runner)

        result = manager.start(
            [self.phase("successful", "successful")],
            execution_id="successful-leader",
        )

        phase = result["phases"][0]
        self.assertEqual(phase["status"], "completed")
        self.assertEqual(phase["result"]["exit_code"], 0)
        self.assertFalse(phase["result"]["timed_out"])
        self.assertEqual(
            manager.output("successful-leader", "successful")["phases"][0]["output"],
            "leader output",
        )

    def test_recovery_preserves_failed_and_timed_out_status_for_retry_policy(self):
        for status in ("failed", "timed_out"):
            with self.subTest(status=status):
                runner = Runner()
                manager = self.manager(runner)
                execution_id = f"pending-{status}"
                manager.create([self.phase(status, status)], execution_id=execution_id)
                record = manager.get(execution_id)
                phase = record["phases"][0]
                phase["status"] = status
                phase["attempts"] = 1
                phase["process_id"] = 123
                phase["process_group_id"] = 456
                phase["process_start_time"] = "start"
                phase["process_boot_id"] = "boot"
                phase["process_containment"] = (
                    process_control.PROCESS_CONTAINMENT_SUBREAPER
                )
                phase["process_fence_pending"] = True
                manager._refresh_overall_status(record)
                manager.store.save(record)

                with patch.object(
                    process_control,
                    "_terminate_stale_process_outcome",
                    return_value=process_control.CleanupOutcome(True),
                ):
                    recovered = manager.resume(execution_id)

                self.assertEqual(recovered["phases"][0]["status"], status)
                self.assertEqual(runner.calls, [])

    def test_interruption_fence_handles_default_and_failed_custom_cleanup(self):
        base = self.manager()
        default = PhaseExecutionManager(
            base.store.state_dir,
            command_runner=execution.run_command_bounded,
        )
        self.assertTrue(default._fence_interrupted_runner(True).confirmed)
        self.assertFalse(default._fence_interrupted_runner(False).confirmed)

        def failing_cleanup():
            raise RuntimeError("cleanup unavailable")

        custom = PhaseExecutionManager(
            base.store.state_dir,
            command_runner=Runner(),
            process_cleanup=failing_cleanup,
        )
        self.assertFalse(custom._fence_interrupted_runner().confirmed)
        self.assertEqual(
            custom._fence_interrupted_runner().blocked_reason_code,
            "CLEANUP_HOOK_FAILED",
        )

        no_hook = PhaseExecutionManager(
            base.store.state_dir,
            command_runner=Runner(),
        )
        self.assertEqual(
            no_hook._fence_interrupted_runner().blocked_reason_code,
            "CLEANUP_HOOK_UNAVAILABLE",
        )

    def test_output_handler_and_structured_metrics_are_retained(self):
        runner = Runner()
        manager = self.manager(runner)
        seen = []

        def handler(phase, output, result):
            seen.append((phase["name"], output, result["exit_code"]))
            return "cap_phase"

        result = manager.start(
            [self.phase("metric", "metric", structured_metrics={"items": 3})],
            execution_id="metrics-execution",
            output_handler=handler,
        )
        self.assertEqual(seen, [("metric", "output:metric", 0)])
        self.assertEqual(result["phases"][0]["result"]["capture_id"], "cap_phase")
        self.assertEqual(
            result["phases"][0]["result"]["structured_metrics"], {"items": 3}
        )
        self.assertEqual(result["phases"][0]["structured_metrics"], {"items": 3})
        self.assertNotIn(
            "structured_metrics", result["phases"][0]["attempt_results"][0]
        )

    def test_output_handler_failure_does_not_lose_completed_result(self):
        manager = self.manager()

        def handler(*_args):
            raise OSError("capture unavailable")

        result = manager.start(
            [self.phase("captured", "captured")],
            execution_id="handler-error",
            output_handler=handler,
        )
        self.assertEqual(result["execution_status"], "completed")
        self.assertEqual(
            result["phases"][0]["result"]["capture_error"], "capture unavailable"
        )

    def test_output_handler_receives_execution_provenance(self):
        runner = Runner()
        manager = self.manager(runner)
        seen = []

        def handler(phase, output, result):
            seen.append(
                {
                    "execution_id": result["execution_id"],
                    "phase_name": phase["name"],
                    "attempt": phase["attempts"],
                    "status": phase["status"],
                    "exit_code": result["exit_code"],
                }
            )
            return "cap_provenance"

        result = manager.start(
            [self.phase("provenance", "provenance")],
            execution_id="provenance-execution",
            output_handler=handler,
        )
        self.assertEqual(len(seen), 1)
        self.assertEqual(
            seen[0],
            {
                "execution_id": "provenance-execution",
                "phase_name": "provenance",
                "attempt": 1,
                "status": "completed",
                "exit_code": 0,
            },
        )
        self.assertEqual(result["phases"][0]["result"]["capture_id"], "cap_provenance")
        self.assertEqual(
            result["phases"][0]["result"]["execution_id"],
            "provenance-execution",
        )

    def test_final_save_failure_preserves_capture_provenance(self):
        runner = Runner()
        manager = self.manager(runner)
        capture_results = []

        def handler(phase, output, result):
            capture_results.append(
                {
                    "execution_id": result["execution_id"],
                    "phase_name": phase["name"],
                    "attempt": phase["attempts"],
                    "status": phase["status"],
                }
            )
            return "cap_orphan_test"

        original_save = manager.store.save
        save_calls = 0

        def fail_final_save(record, **kwargs):
            nonlocal save_calls
            save_calls += 1
            if save_calls == 3:
                raise OSError("final save failed")
            return original_save(record, **kwargs)

        with patch.object(manager.store, "save", side_effect=fail_final_save):
            with self.assertRaisesRegex(OSError, "final save failed"):
                manager.start(
                    [self.phase("orphan", "orphan")],
                    execution_id="orphan-execution",
                    output_handler=handler,
                )

        self.assertEqual(len(capture_results), 1)
        self.assertEqual(
            capture_results[0],
            {
                "execution_id": "orphan-execution",
                "phase_name": "orphan",
                "attempt": 1,
                "status": "completed",
            },
        )

    def test_retry_runner_error_clears_previous_attempt_output(self):
        attempts = {"retry": 0}

        def results(*_args):
            attempts["retry"] += 1
            if attempts["retry"] == 1:
                return ("old output", 1, False, 10, False)
            raise RuntimeError("retry failed before output")

        manager = self.manager(Runner({"retry": results}))
        manager.start([self.phase("retry", "retry")], execution_id="stale-output")
        retried = manager.resume("stale-output", retry_failed=True)
        self.assertEqual(retried["phases"][0]["status"], "failed")
        self.assertEqual(manager.output("stale-output")["phases"][0]["output"], "")

    def test_paths_flags_and_resource_bounds_are_explicit(self):
        manager = self.manager(max_output_bytes=4096)
        relative = manager.create(
            [self.phase("path", "path", cwd=".", unsafe_side_effects=False)],
            execution_id="absolute-path",
        )
        self.assertTrue(Path(relative["phases"][0]["cwd"]).is_absolute())
        with self.assertRaisesRegex(ValueError, "contradictory"):
            manager.create(
                [
                    self.phase(
                        "conflict",
                        "conflict",
                        side_effects="unsafe",
                        unsafe_side_effects=False,
                    )
                ],
                execution_id="conflicting-safety",
            )
        with self.assertRaisesRegex(ValueError, "boolean"):
            manager.create(
                [self.phase("bad-flag", "bad-flag", unsafe_side_effects="false")],
                execution_id="bad-safety-type",
            )
        with self.assertRaisesRegex(ValueError, "JSON-compatible"):
            manager.create(
                [self.phase("bad-metrics", "bad-metrics", structured_metrics=object())],
                execution_id="bad-metrics",
            )
        with self.assertRaisesRegex(ValueError, "exceeds"):
            manager.create(
                [
                    self.phase(
                        "large-metrics",
                        "large-metrics",
                        structured_metrics={"x": "y" * 20000},
                    )
                ],
                execution_id="large-metrics",
            )
        with self.assertRaisesRegex(ValueError, "at most"):
            manager.create(
                [
                    self.phase(str(index), "noop")
                    for index in range(MAX_EXECUTION_PHASES + 1)
                ],
                execution_id="too-many-phases",
            )
        with patch.object(
            execution.records, "MAX_EXECUTION_STATE_BYTES", 1024 * 1024 + 6 * 1024
        ):
            with self.assertRaisesRegex(ValueError, "cannot exceed"):
                manager.create(
                    [self.phase("a", "a", max_output_bytes=1024), self.phase("b", "b")],
                    execution_id="aggregate-output-limit",
                )
        self.assertEqual(manager.list_public(limit=1, offset=1), [])
        with self.assertRaisesRegex(ValueError, "between"):
            manager.list_public(limit=101)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            manager.list_public(offset=-1)
        with self.assertRaisesRegex(ValueError, "integer"):
            manager.list_public(limit=True)

    def test_lease_and_store_defensive_limits(self):
        manager = self.manager()
        with patch.object(execution.sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "Linux platform"):
                with manager.store.lease("unsupported-platform"):
                    pass
        with patch.object(execution.storage, "fcntl", None):
            with self.assertRaisesRegex(RuntimeError, "Linux file-locking"):
                with manager.store.lease("unsupported"):
                    pass
            self.assertFalse(manager.store.is_locked("unsupported"))
            manager.store.save({"execution_id": "unsupported-save"})

        with patch.object(
            execution.fcntl, "flock", side_effect=OSError(1, "not permitted")
        ):
            with self.assertRaisesRegex(OSError, "not permitted"):
                with manager.store.lease("lease-error"):
                    pass
        lock_path = manager.store._lock_path("probe-error")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.touch()
        with patch.object(
            execution.fcntl, "flock", side_effect=OSError(1, "not permitted")
        ):
            with self.assertRaisesRegex(OSError, "not permitted"):
                manager.store.is_locked("probe-error")
        self.assertFalse(manager.store.is_locked("missing-lock"))
        with patch.object(execution.fcntl, "flock", side_effect=BlockingIOError()):
            self.assertTrue(manager.store.is_locked("probe-error"))
        with patch.object(execution.fcntl, "flock", return_value=None):
            self.assertFalse(manager.store.is_locked("probe-error"))

        with patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "state exceeds"):
                manager.store.save({"execution_id": "too-large"})
        manager.store.save({"execution_id": "record-one"})
        with patch.object(execution.storage, "MAX_EXECUTION_RECORDS", 3):
            manager.store.save({"execution_id": "record-two"})
        with patch.object(execution.storage, "MAX_EXECUTION_RECORDS", 3):
            with self.assertRaisesRegex(ValueError, "maximum"):
                manager.store.save({"execution_id": "record-three"})

        manager.create([self.phase("limited", "limited")], execution_id="attempt-limit")
        limited = manager.get("attempt-limit")
        limited["phases"][0]["status"] = "failed"
        limited["phases"][0]["attempts"] = MAX_PHASE_ATTEMPTS
        manager._refresh_overall_status(limited)
        manager.store.save(limited)
        result = manager.resume("attempt-limit", retry_failed=True)
        self.assertIn("attempt limit", result["phases"][0]["error"])
        record_lock = manager.store.state_dir / ".records.lock"
        record_lock.unlink()
        lock_target = manager.store.state_dir.parent / "external-record-lock"
        lock_target.touch()
        record_lock.symlink_to(lock_target)
        with self.assertRaisesRegex(ValueError, "record-count lock file"):
            manager.store.save({"execution_id": "lock-symlink"})

    def test_validation_and_duplicate_boundaries(self):
        with self.assertRaisesRegex(ValueError, "at least 512"):
            self.manager(max_output_bytes=511)
        manager = self.manager(max_output_bytes=1024)
        cases = [
            ([], "non-empty list"),
            (["phase"], "must be an object"),
            ([{}], "name must be"),
            ([{"name": "x"}], "command must be"),
            ([self.phase("x", "x", cwd=1)], "cwd must be"),
            ([self.phase("x", "x", timeout_seconds=0)], "positive number"),
            ([self.phase("x", "x", timeout_seconds=True)], "positive number"),
            ([self.phase("x", "x", max_output_bytes=511)], "at least 512"),
            ([self.phase("x", "x", max_output_bytes=2048)], "cannot exceed"),
            ([self.phase("x", "x", side_effects="maybe")], "side_effects"),
            ([self.phase("x", "x", idempotency_key=1)], "idempotency_key"),
            ([self.phase("x", "x", structured_metrics=[])], "structured_metrics"),
        ]
        cases.append(
            ([self.phase("x", "x", structured_metrics=object())], "JSON-compatible")
        )
        for index, (phases, message) in enumerate(cases):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                manager.create(phases, execution_id=f"invalid-{index}")
        with self.assertRaisesRegex(ValueError, "unique"):
            manager.create(
                [self.phase("same", "one"), self.phase("same", "two")],
                execution_id="duplicate",
            )
        with self.assertRaisesRegex(ValueError, "resume_policy"):
            manager.create(
                [self.phase("x", "x")],
                execution_id="bad-policy",
                resume_policy="always",
            )
        with self.assertRaisesRegex(ValueError, "label"):
            manager.create(
                [self.phase("x", "x")], execution_id="label", label="x" * 1025
            )
        with self.assertRaisesRegex(ValueError, "execution_id"):
            manager.create([self.phase("x", "x")], execution_id="x" * 257)
        generated = manager.create([self.phase("generated", "generated")])
        self.assertTrue(generated["execution_id"].startswith("exec_"))
        manager.create([self.phase("x", "x")], execution_id="duplicate-id")
        with self.assertRaisesRegex(ValueError, "already exists"):
            manager.create([self.phase("x", "x")], execution_id="duplicate-id")

    def test_bounded_error_encodes_surrogates_and_stays_bounded(self):
        self.assertEqual(
            execution._bounded_error("short " + chr(0xD800) + " error"),
            "short " + chr(92) + "ud800 error",
        )
        value = "long error message \ud800 after surrogate"
        with patch.object(execution.records, "MAX_ERROR_BYTES", 8):
            bounded = execution._bounded_error(value)
        self.assertLessEqual(len(bounded.encode("utf-8")), 8)

    def test_phase_cwd_is_validated_after_expansion(self):
        manager = self.manager()
        home = "/" + "h" * 2000
        cwd = "~/" + "x" * 2500
        with patch.dict(os.environ, {"HOME": home}):
            with self.assertRaisesRegex(ValueError, "cwd exceeds"):
                manager.create([self.phase("path", "path", cwd=cwd)])

    def test_store_missing_corrupt_and_list_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            with self.assertRaisesRegex(KeyError, "not found"):
                store.load("missing")
            self.assertEqual(store.list(), [])
            with tempfile.TemporaryDirectory() as missing_directory:
                self.assertEqual(
                    ExecutionStore(Path(missing_directory) / "missing").list(), []
                )
            corrupt = Path(directory) / "corrupt.json"
            corrupt.write_text("not json", encoding="utf-8")
            valid = Path(directory) / "valid.json"
            valid.write_text("[]", encoding="utf-8")
            self.assertEqual(store.list(), [])
            manager = PhaseExecutionManager(directory, command_runner=Runner())
            manager.create([self.phase("x", "x")], execution_id="listed")
            self.assertEqual(store.list()[0]["execution_id"], "listed")
            self.assertEqual(store.state_dir.stat().st_mode & 0o777, 0o700)
            summary_path = next(store.state_dir.glob("*.summary.json"))
            self.assertNotIn('"output"', summary_path.read_text(encoding="utf-8"))
            reconciled = manager.get("listed")
            reconciled["label"] = "reconciled"
            replace_calls = 0
            original_replace = execution.os.replace

            def replace_main_only(source, destination):
                nonlocal replace_calls
                replace_calls += 1
                if replace_calls == 2:
                    raise OSError("summary replace failed")
                return original_replace(source, destination)

            with patch(
                "ephemeral_buffer_mcp.execution.os.replace",
                side_effect=replace_main_only,
            ):
                with self.assertRaisesRegex(OSError, "summary replace failed"):
                    store.save(reconciled)
            self.assertFalse(summary_path.exists())
            listed_after_partial_save = {
                item["execution_id"]: item for item in store.list()
            }
            self.assertEqual(listed_after_partial_save["listed"]["label"], "reconciled")
            retirement_preview = store.retire(["listed"], dry_run=True)
            self.assertEqual(retirement_preview["blocked_count"], 1)
            self.assertIn(
                "summary is missing", retirement_preview["items"][0]["reason"]
            )
            invalid_state = store._path("invalid-state")
            invalid_state.write_text(
                json.dumps({"execution_id": "other"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "invalid state"):
                store.load("invalid-state")
            unreadable = store._path("unreadable")
            unreadable.write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unreadable state"):
                store.load("unreadable")
            started = manager.get("listed")
            started["phases"][0]["status"] = "started"
            started["phases"][0]["attempts"] = 1
            manager._refresh_overall_status(started)
            store.save(started)
            listed_records = {item["execution_id"]: item for item in store.list()}
            self.assertEqual(
                listed_records["listed"]["execution_status"], "interrupted"
            )
            self.assertEqual(store.list(offset=100), [])
            orphan_summary = store._summary_path("orphan")
            orphan_summary.write_text(
                json.dumps(
                    {
                        "execution_id": "orphan",
                        "updated_at": "9999-01-01T00:00:00Z",
                        "phases": [{"status": "started"}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(store.list(limit=1), [])
            with patch(
                "ephemeral_buffer_mcp.execution.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    store.save({"execution_id": "replace-failure"})
            with tempfile.TemporaryDirectory() as outside_directory:
                outside = Path(outside_directory) / "outside-record.json"
                outside.write_text(
                    json.dumps({"execution_id": "outside"}), encoding="utf-8"
                )
                record_path = store._path("listed")
                record_path.unlink()
                record_path.symlink_to(outside)
                with self.assertRaisesRegex(ValueError, "record file"):
                    store.load("listed")
            self.assertFalse(store._path("replace-failure").exists())

    def test_save_rejects_non_finite_values_without_replacing_record_pair(self):
        manager = self.manager()
        manager.create([self.phase("phase", "phase")], execution_id="non-finite-save")
        record_path = manager.store._path("non-finite-save")
        summary_path = manager.store._summary_path("non-finite-save")
        original_record = record_path.read_bytes()
        original_summary = summary_path.read_bytes()
        record = manager.store.load("non-finite-save", recover=False)
        record["phases"][0]["result"] = {"metric": float("nan")}

        with self.assertRaises(ValueError):
            manager.store.save(record)

        self.assertEqual(record_path.read_bytes(), original_record)
        self.assertEqual(summary_path.read_bytes(), original_summary)
        self.assertEqual(
            manager.store.load("non-finite-save", recover=False)["phases"][0]["result"],
            None,
        )

    def test_summary_write_failure_without_old_summary_keeps_pair_incomplete(self):
        manager = self.manager()
        manager.create(
            [self.phase("phase", "phase")], execution_id="missing-old-summary"
        )
        record = manager.store.load("missing-old-summary", recover=False)
        record["label"] = "new record"
        summary_path = manager.store._summary_path("missing-old-summary")
        summary_path.unlink()
        replace_calls = 0
        original_replace = execution.os.replace

        def fail_summary_replace(source, destination):
            nonlocal replace_calls
            replace_calls += 1
            if replace_calls == 2:
                raise OSError("summary replace failed")
            return original_replace(source, destination)

        with patch(
            "ephemeral_buffer_mcp.execution.os.replace",
            side_effect=fail_summary_replace,
        ):
            with self.assertRaisesRegex(OSError, "summary replace failed"):
                manager.store.save(record)

        self.assertFalse(summary_path.exists())
        self.assertEqual(manager.store.list()[0]["label"], "new record")
        retirement_preview = manager.store.retire(["missing-old-summary"], dry_run=True)
        self.assertEqual(retirement_preview["blocked_count"], 1)

    def test_public_resume_and_output_errors(self):
        manager = self.manager()
        with self.assertRaisesRegex(KeyError, "not found"):
            manager.public("missing")
        with self.assertRaisesRegex(KeyError, "not found"):
            manager.resume("missing")
        with self.assertRaisesRegex(KeyError, "not found"):
            manager.resume_background("missing")
        self.assertFalse(manager.store._lock_path("missing").exists())
        manager.create([self.phase("x", "x")], execution_id="lookup")
        self.assertEqual(
            manager.public("lookup", include_output=True)["phases"][0]["output"], ""
        )
        pending = manager.get("lookup")
        pending["phases"][0]["output"] = "x" * 1024
        manager.store.save(pending)
        paged = manager.output("lookup", max_bytes=512)
        self.assertEqual(len(paged["phases"][0]["output"]), 512)
        pending = manager.get("lookup")
        pending["phases"][0]["output"] = None
        manager.store.save(pending)
        self.assertEqual(manager.public("lookup")["phases"][0]["output_bytes"], 0)
        self.assertEqual(manager.output("lookup")["phases"][0]["output"], "")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            manager.output("lookup", offset=-1)
        with self.assertRaisesRegex(ValueError, "integer"):
            manager.output("lookup", max_bytes="512")
        with self.assertRaisesRegex(ValueError, "between"):
            manager.output("lookup", max_bytes=511)
        with self.assertRaisesRegex(ValueError, "requires phase_name"):
            manager.output("lookup", offset=1)
        with self.assertRaisesRegex(KeyError, "Phase"):
            manager.output("lookup", "missing-phase")
        with self.assertRaisesRegex(ValueError, "phase_name"):
            manager.output("lookup", "x" * (MAX_PHASE_NAME_BYTES + 1))
        listed = manager.list_public()[0]
        self.assertEqual(listed["execution_id"], "lookup")
        self.assertNotIn("events", listed["phases"][0])

    def test_phase_output_can_be_paged_by_name_after_all_phase_budget(self):
        manager = self.manager()
        manager.create(
            [self.phase("first", "first"), self.phase("second", "second")],
            execution_id="output-pagination",
        )
        record = manager.store.load("output-pagination", recover=False)
        record["phases"][0]["output"] = "a" * 700
        record["phases"][1]["output"] = "b" * 700
        manager.store.save(record)

        all_phases = manager.output("output-pagination", max_bytes=512)
        second_page = manager.output(
            "output-pagination", "second", offset=512, max_bytes=512
        )

        self.assertEqual(len(all_phases["phases"][0]["output"]), 512)
        self.assertEqual(all_phases["phases"][1]["output"], "")
        self.assertEqual(second_page["phases"][0]["offset"], 512)
        self.assertEqual(second_page["phases"][0]["output"], "b" * 188)

    def test_phase_output_paging_uses_utf8_byte_offsets(self):
        manager = self.manager()
        manager.create(
            [self.phase("unicode", "unicode")], execution_id="unicode-output"
        )
        record = manager.store.load("unicode-output", recover=False)
        original = "a" * 511 + "é🙂" + "b" * 700
        record["phases"][0]["output"] = original
        manager.store.save(record)

        pages = []
        offset = 0
        while True:
            phase = manager.output(
                "unicode-output", "unicode", offset=offset, max_bytes=512
            )["phases"][0]
            pages.append(phase)
            self.assertLessEqual(len(phase["output"].encode("utf-8")), 512)
            self.assertEqual(
                phase["next_offset"],
                phase["offset"] + len(phase["output"].encode("utf-8")),
            )
            self.assertEqual(phase["output_byte_size"], len(original.encode("utf-8")))
            if not phase["truncated"]:
                break
            offset = phase["next_offset"]

        self.assertEqual(pages[0]["output"], "a" * 511)
        self.assertEqual(pages[0]["next_offset"], 511)
        self.assertEqual("".join(page["output"] for page in pages), original)
        self.assertEqual(pages[-1]["next_offset"], len(original.encode("utf-8")))

    def test_phase_output_byte_offset_advances_to_utf8_boundary(self):
        manager = self.manager()
        manager.create(
            [self.phase("unicode", "unicode")], execution_id="unicode-offset"
        )
        record = manager.store.load("unicode-offset", recover=False)
        original = "é🙂tail"
        record["phases"][0]["output"] = original
        manager.store.save(record)

        middle_of_character = manager.output("unicode-offset", "unicode", offset=1)[
            "phases"
        ][0]
        self.assertEqual(middle_of_character["offset"], 2)
        self.assertEqual(middle_of_character["output"], "🙂tail")
        self.assertEqual(
            middle_of_character["next_offset"], len(original.encode("utf-8"))
        )

        beyond_end = manager.output(
            "unicode-offset", "unicode", offset=len(original.encode("utf-8")) + 10
        )["phases"][0]
        self.assertEqual(beyond_end["offset"], len(original.encode("utf-8")))
        self.assertEqual(beyond_end["output"], "")
        self.assertEqual(beyond_end["next_offset"], len(original.encode("utf-8")))
        self.assertFalse(beyond_end["truncated"])

    def test_state_directory_rejects_symlink_redirection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "state"
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks are unavailable on this platform")
            manager = PhaseExecutionManager(link, command_runner=Runner())
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.create([self.phase("x", "x")], execution_id="symlink-state")
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.store.list()
            with self.assertRaisesRegex(ValueError, "state directory"):
                manager.store.is_locked("symlink-state")
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.resume("symlink-state")
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.retire(["symlink-state"])

            real_parent = root / "real-parent"
            real_parent.mkdir()
            parent_link = root / "parent-link"
            parent_link.symlink_to(real_parent, target_is_directory=True)
            parent_manager = PhaseExecutionManager(
                parent_link / "state", command_runner=Runner()
            )
            with self.assertRaisesRegex(ValueError, "path component"):
                parent_manager.create(
                    [self.phase("x", "x")], execution_id="parent-link"
                )

    def test_state_directory_rejects_non_directory_after_creation(self):
        manager = self.manager()
        with patch.object(Path, "is_dir", return_value=False):
            with self.assertRaisesRegex(ValueError, "not a private directory"):
                manager.store._validate_state_dir()

    def test_state_directory_rejects_foreign_owner(self):
        manager = self.manager()
        manager.create([self.phase("owned", "owned")], execution_id="owned-state")
        current_uid = os.getuid()
        with patch.object(os, "getuid", return_value=current_uid + 1):
            with self.assertRaisesRegex(ValueError, "not owned"):
                manager.store._ensure_state_dir()
            with self.assertRaisesRegex(ValueError, "not owned"):
                manager.public("owned-state")
            with self.assertRaisesRegex(ValueError, "not owned"):
                manager.store.list()

    def test_state_directory_security_rejects_missing_and_non_private_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ExecutionStore(Path(directory) / "missing")
            with self.assertRaisesRegex(ValueError, "does not exist"):
                missing._validate_state_dir()
            os.chmod(manager_path := Path(directory), 0o755)
            try:
                with self.assertRaisesRegex(ValueError, "not private"):
                    ExecutionStore(manager_path)._validate_state_dir()
            finally:
                os.chmod(manager_path, 0o700)

        with tempfile.TemporaryDirectory() as directory:
            absent = ExecutionStore(Path(directory) / "absent")
            self.assertFalse(absent.is_locked("missing"))
            self.assertIsNone(absent._read_retirement_journal("missing"))

    def test_store_rejects_memory_and_relative_state_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            previous_directory = os.getcwd()
            try:
                os.chdir(directory)
                for value in (":memory:", "relative-state", "./relative-state"):
                    with self.subTest(value=value):
                        with self.assertRaisesRegex(
                            ValueError,
                            "absolute filesystem path",
                        ):
                            ExecutionStore(value)
                        self.assertFalse((Path(directory) / value).exists())
                with self.assertRaisesRegex(TypeError, "string path"):
                    ExecutionStore(b"relative-state")
            finally:
                os.chdir(previous_directory)

    def test_capacity_reports_pairs_and_does_not_run_recovery(self):
        manager = self.manager()
        manager.create(
            [self.phase("inspect", "inspect")], execution_id="capacity-record"
        )
        record = manager.get("capacity-record")
        record["phases"][0]["status"] = "started"
        record["phases"][0]["process_fence_pending"] = True
        manager._refresh_overall_status(record)
        manager.store.save(record)
        extra = manager.store.state_dir / "unmanaged.bin"
        extra.write_bytes(b"other")

        with patch(
            "ephemeral_buffer_mcp.process_control._terminate_stale_process",
            side_effect=AssertionError("capacity must not recover"),
        ):
            capacity = manager.capacity()

        self.assertEqual(capacity["record_count"], 1)
        self.assertEqual(capacity["summary_count"], 1)
        self.assertEqual(capacity["paired_record_count"], 1)
        self.assertEqual(capacity["fence_pending_record_count"], 1)
        self.assertEqual(capacity["other_file_bytes"], 5)
        self.assertEqual(
            capacity["committed_bytes"],
            capacity["record_bytes"] + capacity["summary_bytes"],
        )
        self.assertTrue(capacity["capacity_confident"])

    def test_capacity_reports_missing_paths_and_uncertain_filesystem_or_leases(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ExecutionStore(Path(directory) / "missing")
            capacity = missing.capacity()
            self.assertFalse(capacity["state_directory_exists"])
            self.assertEqual(capacity["record_count"], 0)

        manager = self.manager()
        manager.create(
            [self.phase("capacity", "capacity")], execution_id="capacity-lock"
        )
        with (
            patch(
                "ephemeral_buffer_mcp.execution.shutil.disk_usage",
                side_effect=OSError("no statvfs"),
            ),
            patch.object(manager.store, "is_locked", side_effect=OSError("lock error")),
        ):
            capacity = manager.capacity()
        self.assertIsNone(capacity["filesystem"]["free_bytes"])
        self.assertGreater(capacity["uncertain_lock_count"], 0)
        self.assertFalse(capacity["capacity_confident"])
        self.assertEqual(capacity["available_bytes"], 0)

    def test_invalid_checkpoint_reservation_fails_capacity_closed(self):
        manager = self.manager()
        (manager.store.state_dir / ".checkpoint-invalid.json").write_text(
            "not json", encoding="utf-8"
        )
        capacity = manager.capacity()
        self.assertEqual(capacity["invalid_reservation_count"], 1)
        self.assertFalse(capacity["capacity_confident"])
        self.assertEqual(capacity["available_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "reservation is unreadable"):
            manager.store.save({"execution_id": "quota-fail-closed", "phases": []})

    def test_capacity_reports_symlink_checkpoint_reservation(self):
        manager = self.manager()
        target = manager.store.state_dir / "reservation-target"
        target.write_text("{}", encoding="utf-8")
        reservation = manager.store.state_dir / ".checkpoint-symlink.json"
        try:
            reservation.symlink_to(target)
        except OSError:
            self.skipTest("symlinks are unavailable on this platform")

        capacity = manager.capacity()
        self.assertEqual(capacity["symlink_count"], 1)
        self.assertEqual(capacity["invalid_reservation_count"], 1)
        self.assertFalse(capacity["capacity_confident"])
        self.assertEqual(capacity["available_bytes"], 0)

    def test_aggregate_quota_and_checkpoint_reservation_are_accounted(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 4096),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=10 * 1024,
                checkpoint_reserve_bytes=4096,
            )
            store.save({"execution_id": "quota-a", "payload": "a" * 1100})
            store.save({"execution_id": "quota-b", "payload": "b" * 1100})
            with self.assertRaisesRegex(
                execution.ExecutionQuotaError, "aggregate quota"
            ):
                store.save({"execution_id": "quota-c", "payload": "c" * 1100})

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=4096,
                checkpoint_reserve_bytes=1024,
            )
            store.save({"execution_id": "reserved", "phases": []})
            with store.lease("reserved"):
                store.reserve_checkpoint("reserved", 512)
                capacity = store.capacity()
                self.assertEqual(capacity["active_reserved_bytes"], 512)
                with self.assertRaisesRegex(ValueError, "exceeded its reserved growth"):
                    store.save(
                        {
                            "execution_id": "reserved",
                            "phases": [],
                            "large": "x" * 800,
                        }
                    )
                store.save({"execution_id": "reserved", "phases": [], "updated": True})
                store.release_checkpoint("reserved")
                store.reserve_checkpoint("reserved", 512)
                store.save(
                    {
                        "execution_id": "reserved",
                        "phases": [],
                        "updated": True,
                        "result": "done",
                    },
                    consume_checkpoint_reservation=True,
                )
                store.release_checkpoint("reserved")
            self.assertEqual(store.capacity()["active_reserved_bytes"], 0)

            with store.lease("reserved"):
                store.reserve_checkpoint("reserved", 512)
            self.assertEqual(store.capacity()["stale_reserved_bytes"], 512)
            store.save({"execution_id": "after-stale", "phases": []})
            self.assertEqual(store.capacity()["stale_reserved_bytes"], 0)

            with store.lease("reserved"):
                with self.assertRaisesRegex(
                    execution.ExecutionQuotaError, "insufficient checkpoint headroom"
                ):
                    store.reserve_checkpoint("reserved", 3000)

            with (
                store.lease("reserved"),
                patch(
                    "ephemeral_buffer_mcp.execution.shutil.disk_usage",
                    return_value=SimpleNamespace(total=4096, used=4096, free=0),
                ),
            ):
                with self.assertRaisesRegex(
                    execution.ExecutionDiskSpaceError,
                    "filesystem has insufficient free space",
                ):
                    store.reserve_checkpoint("reserved", 512)

    def test_storage_limits_and_checkpoint_reservation_validate_inputs(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            with self.assertRaisesRegex(ValueError, "quota must be a positive integer"):
                ExecutionStore(directory, quota_bytes=0, checkpoint_reserve_bytes=1024)
            with self.assertRaisesRegex(ValueError, "at least 1,024 bytes"):
                ExecutionStore(
                    directory, quota_bytes=4096, checkpoint_reserve_bytes=512
                )
            with self.assertRaisesRegex(ValueError, "smaller than the quota"):
                ExecutionStore(
                    directory, quota_bytes=1024, checkpoint_reserve_bytes=1024
                )

            store = ExecutionStore(
                directory,
                quota_bytes=4096,
                checkpoint_reserve_bytes=1024,
            )
            with self.assertRaisesRegex(RuntimeError, "require the execution lease"):
                store.reserve_checkpoint("no-lease", 100)
            with store.lease("no-lease"):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    store.reserve_checkpoint("no-lease", True)
            store.release_checkpoint("no-reservation")

    def test_retirement_dry_run_and_archive_preserve_record_pair(self):
        manager = self.manager()
        manager.create(
            [self.phase("archive", "archive")],
            execution_id="archive-me",
            label="archive label",
        )
        record_path = manager.store._path("archive-me")
        summary_path = manager.store._summary_path("archive-me")
        expected_bytes = record_path.stat().st_size + summary_path.stat().st_size

        preview = manager.retire(["archive-me"])
        self.assertTrue(preview["dry_run"])
        self.assertEqual(preview["eligible_count"], 1)
        self.assertEqual(preview["projected_reclaimed_bytes"], expected_bytes)
        self.assertTrue(record_path.exists())
        self.assertTrue(summary_path.exists())

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "execution-records.tar"
            result = manager.retire(
                ["archive-me"],
                archive_path=str(archive_path),
                dry_run=False,
            )
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["projected_reclaimed_bytes"], expected_bytes)
            self.assertFalse(record_path.exists())
            self.assertFalse(summary_path.exists())
            self.assertEqual(archive_path.stat().st_mode & 0o777, 0o600)
            with tarfile.open(archive_path, "r") as archive:
                manifest = json.load(archive.extractfile("manifest.json"))
                names = set(archive.getnames())
            self.assertEqual(manifest["executions"][0]["execution_id"], "archive-me")
            self.assertIn(f"records/{manager.store._filename('archive-me')}", names)
            self.assertIn(
                f"records/{manager.store._filename('archive-me')[:-5]}.summary.json",
                names,
            )

    def test_retirement_refuses_active_fence_pending_and_in_directory_archives(self):
        manager = self.manager()
        manager.create([self.phase("protected", "protected")], execution_id="protected")
        with manager.store.lease("protected"):
            preview = manager.retire(["protected"])
            self.assertFalse(preview["items"][0]["eligible"])
            self.assertIn("active lease", preview["items"][0]["reason"])

        record = manager.get("protected")
        record["phases"][0]["process_fence_pending"] = True
        manager.store.save(record)
        preview = manager.retire(["protected"])
        self.assertFalse(preview["items"][0]["eligible"])
        self.assertIn("fence-pending", preview["items"][0]["reason"])

        with self.assertRaisesRegex(ValueError, "outside"):
            manager.retire(
                ["protected"],
                archive_path=str(manager.store.state_dir / "archive.tar"),
                dry_run=False,
            )

    def test_retirement_validates_ids_and_archive_destination(self):
        manager = self.manager()
        manager.create(
            [self.phase("archive", "archive")], execution_id="archive-validation"
        )
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            manager.retire([])
        with self.assertRaisesRegex(ValueError, "at most"):
            manager.retire(
                [
                    f"retire-{index}"
                    for index in range(execution.MAX_EXECUTION_RETIRE_BATCH + 1)
                ]
            )
        with self.assertRaisesRegex(ValueError, "duplicates"):
            manager.retire(["archive-validation", "archive-validation"])
        with self.assertRaisesRegex(ValueError, "execution_id"):
            manager.retire([""])
        with self.assertRaisesRegex(ValueError, "boolean"):
            manager.retire(["archive-validation"], dry_run=1)
        with self.assertRaisesRegex(ValueError, "archive_path is required"):
            manager.retire(["archive-validation"], dry_run=False)

        with tempfile.TemporaryDirectory() as archive_directory:
            with self.assertRaisesRegex(ValueError, "non-empty"):
                manager.retire(["archive-validation"], archive_path="", dry_run=False)
            with self.assertRaisesRegex(ValueError, "too long"):
                manager.retire(
                    ["archive-validation"], archive_path="x" * 4097, dry_run=False
                )
            with self.assertRaisesRegex(ValueError, "already exist"):
                manager.retire(
                    ["archive-validation"],
                    archive_path=str(
                        Path(archive_directory) / "missing" / "archive.tar"
                    ),
                    dry_run=False,
                )
            existing = Path(archive_directory) / "existing.tar"
            existing.touch()
            with self.assertRaisesRegex(ValueError, "already exists"):
                manager.retire(
                    ["archive-validation"], archive_path=str(existing), dry_run=False
                )
            symlink = Path(archive_directory) / "archive-link.tar"
            try:
                symlink.symlink_to(existing)
            except OSError:
                pass
            else:
                with self.assertRaisesRegex(ValueError, "symlink"):
                    manager.retire(
                        ["archive-validation"], archive_path=str(symlink), dry_run=False
                    )
                real_parent = Path(archive_directory) / "real-parent"
                real_parent.mkdir()
                parent_link = Path(archive_directory) / "parent-link"
                parent_link.symlink_to(real_parent, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(parent_link / "archive.tar"),
                        dry_run=False,
                    )

            with patch("ephemeral_buffer_mcp.execution.os.access", return_value=False):
                with self.assertRaisesRegex(ValueError, "not writable"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(Path(archive_directory) / "unwritable.tar"),
                        dry_run=False,
                    )

            parent_mode = os.stat(archive_directory).st_mode & 0o777
            try:
                os.chmod(archive_directory, 0o777)
                with self.assertRaisesRegex(ValueError, "group/world writable"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(Path(archive_directory) / "unsafe.tar"),
                        dry_run=False,
                    )
            finally:
                os.chmod(archive_directory, parent_mode)

            foreign_uid = os.stat(archive_directory).st_uid + 1
            with (
                patch.object(manager.store, "_validate_state_dir", return_value=True),
                patch(
                    "ephemeral_buffer_mcp.execution.os.getuid",
                    return_value=foreign_uid,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "owned by the current user"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(Path(archive_directory) / "foreign.tar"),
                        dry_run=False,
                    )

    def test_retirement_preview_reports_missing_and_unpaired_records(self):
        manager = self.manager()
        missing = manager.retire(["missing-record"])
        self.assertFalse(missing["items"][0]["eligible"])
        self.assertIn("missing", missing["items"][0]["reason"])

        manager.create(
            [self.phase("unpaired", "unpaired")], execution_id="unpaired-record"
        )
        manager.store._summary_path("unpaired-record").unlink()
        unpaired = manager.retire(["unpaired-record"])
        self.assertFalse(unpaired["items"][0]["eligible"])
        self.assertEqual(unpaired["projected_reclaimed_bytes"], 0)
        capacity = manager.capacity()
        self.assertEqual(capacity["unpaired_record_count"], 1)
        (manager.store.state_dir / "invalid.json").write_text(
            "not json", encoding="utf-8"
        )
        self.assertEqual(manager.capacity()["invalid_record_count"], 1)

        manager.create([self.phase("corrupt", "corrupt")], execution_id="corrupt-pair")
        manager.store._summary_path("corrupt-pair").write_text(
            "not json", encoding="utf-8"
        )
        corrupt = manager.retire(["corrupt-pair"])
        self.assertFalse(corrupt["items"][0]["eligible"])
        self.assertIn("unreadable", corrupt["items"][0]["reason"])

    def test_retirement_revalidates_races_and_leaves_sources_on_archive_failure(self):
        manager = self.manager()
        manager.create([self.phase("race", "race")], execution_id="retire-race")
        store = manager.store
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "raced.tar"
            original_writer = store._write_archive_temp

            def change_record_after_archiving(
                target, snapshots, *, source_digests=None
            ):
                temporary = original_writer(
                    target,
                    snapshots,
                    source_digests=source_digests,
                )
                record_path = snapshots[0][2]
                record_path.write_bytes(
                    record_path.read_bytes().replace(b"race", b"racy", 1)
                )
                return temporary

            with patch.object(
                store, "_write_archive_temp", side_effect=change_record_after_archiving
            ):
                with self.assertRaisesRegex(ValueError, "state changed"):
                    manager.retire(
                        ["retire-race"],
                        archive_path=str(archive_path),
                        dry_run=False,
                    )
            self.assertTrue(store._path("retire-race").exists())
            self.assertFalse(archive_path.exists())

        manager.create([self.phase("busy", "busy")], execution_id="retire-busy")
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "busy.tar"
            with patch.object(store, "lease", side_effect=ExecutionBusyError("busy")):
                refused = manager.retire(
                    ["retire-busy"],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            self.assertEqual(refused["status"], "refused")
            self.assertIn("became active", refused["reason"])
            self.assertFalse(archive_path.exists())

        manager.create(
            [self.phase("archive-failure", "archive-failure")],
            execution_id="archive-failure",
        )
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "failed.tar"
            with patch.object(
                store, "_write_archive_temp", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    manager.retire(
                        ["archive-failure"],
                        archive_path=str(archive_path),
                        dry_run=False,
                    )
            self.assertTrue(store._path("archive-failure").exists())
            self.assertFalse(archive_path.exists())

    def test_archive_temp_cleanup_when_a_source_disappears(self):
        manager = self.manager()
        manager.create(
            [self.phase("archive-temp", "archive-temp")], execution_id="archive-temp"
        )
        item, record, record_path, summary_path = manager.store._retirement_snapshot(
            "archive-temp"
        )
        record_path.unlink()
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "temporary.tar"
            with self.assertRaises(FileNotFoundError):
                manager.store._write_archive_temp(
                    archive_path,
                    [(item, record, record_path, summary_path)],
                )
            self.assertEqual(
                list(Path(archive_directory).glob(".ephemeral-executions-archive-*")),
                [],
            )

    def test_managed_file_inventory_handles_disappearing_and_unmanaged_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ExecutionStore(Path(directory) / "missing")
            self.assertEqual(missing._managed_file_sizes(), (0, 0, 0, 0))
            missing._cleanup_temporary_files_locked()

            missing.state_dir.mkdir(mode=0o700)
            state_dir = missing.state_dir
            (state_dir / "record.json").write_bytes(b"rec")
            (state_dir / "record.summary.json").write_bytes(b"sum!")
            (state_dir / "tmp-crash-leftover").write_bytes(b"temp")
            (state_dir / "readme.txt").write_bytes(b"ignored")
            vanished = state_dir / "vanished.json"
            vanished.write_bytes(b"gone")
            original_stat = Path.stat
            vanished_stat_calls = 0

            def stat_with_disappearing_file(path, *args, **kwargs):
                nonlocal vanished_stat_calls
                if path == vanished:
                    vanished_stat_calls += 1
                    if vanished_stat_calls > 1:
                        raise FileNotFoundError(path)
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", stat_with_disappearing_file):
                self.assertEqual(missing._managed_file_sizes(), (3, 4, 1, 4))

            (state_dir / "not-a-record.json").mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                missing._managed_file_sizes()

    def test_save_and_checkpoint_reservation_clean_temporary_files_before_quota_checks(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=8192,
                checkpoint_reserve_bytes=1024,
            )
            store._ensure_state_dir()
            save_leftover = store.state_dir / "tmp-save-leftover"
            save_leftover.write_bytes(b"x" * 10000)

            store.save({"execution_id": "cleanup-before-save", "phases": []})
            self.assertFalse(save_leftover.exists())
            self.assertEqual(store.capacity()["temporary_file_bytes"], 0)

            reserve_leftover = store.state_dir / "tmp-reservation-leftover"
            reserve_leftover.write_bytes(b"y" * 10000)
            with store.lease("cleanup-before-save"):
                store.reserve_checkpoint("cleanup-before-save", 64)
                self.assertFalse(reserve_leftover.exists())
                self.assertEqual(store.capacity()["active_reserved_bytes"], 64)
                store.release_checkpoint("cleanup-before-save")

    def test_temporary_cleanup_preserves_and_accounts_symlinks_and_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            store._ensure_state_dir()
            state_dir = store.state_dir
            temporary = state_dir / "tmp-regular"
            temporary.write_bytes(b"remove me")
            temporary_directory = state_dir / "tmp-directory"
            temporary_directory.mkdir()
            directory_bytes = temporary_directory.stat(follow_symlinks=False).st_size
            target = state_dir / "ordinary-target"
            target.write_bytes(b"target")
            temporary_symlink = state_dir / "tmp-symlink"
            try:
                temporary_symlink.symlink_to(target)
            except OSError:
                self.skipTest("symlinks are unavailable on this platform")
            symlink_bytes = temporary_symlink.stat(follow_symlinks=False).st_size
            ordinary_entry = state_dir / "notes.txt"
            ordinary_entry.write_bytes(b"keep")

            with store._record_lease():
                store._cleanup_temporary_files_locked()

            self.assertFalse(temporary.exists())
            self.assertTrue(temporary_directory.is_dir())
            self.assertTrue(temporary_symlink.is_symlink())
            self.assertTrue(target.exists())
            self.assertTrue(ordinary_entry.exists())
            expected_temporary_bytes = directory_bytes + symlink_bytes
            self.assertEqual(store._managed_file_sizes()[3], expected_temporary_bytes)
            capacity = store.capacity()
            self.assertEqual(capacity["temporary_file_bytes"], expected_temporary_bytes)
            self.assertEqual(capacity["symlink_count"], 1)

    def test_temporary_cleanup_failure_remains_in_quota_accounting(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=4096,
                checkpoint_reserve_bytes=1024,
            )
            store._ensure_state_dir()
            leftover = store.state_dir / "tmp-unremovable"
            leftover.write_bytes(b"x" * 3500)
            original_unlink = Path.unlink

            def fail_temporary_unlink(path, *args, **kwargs):
                if path == leftover:
                    raise PermissionError("temporary cleanup denied")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_temporary_unlink):
                with self.assertRaisesRegex(
                    execution.ExecutionQuotaError, "aggregate quota"
                ):
                    store.save({"execution_id": "cleanup-failed", "phases": []})

            self.assertTrue(leftover.exists())
            self.assertEqual(store._managed_file_sizes()[3], 3500)
            self.assertEqual(store.capacity()["temporary_file_bytes"], 3500)

    def test_temporary_cleanup_handles_entries_disappearing_during_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            store._ensure_state_dir()
            stat_leftover = store.state_dir / "tmp-stat-race"
            stat_leftover.write_bytes(b"remains after stat race")
            original_stat = Path.stat

            def disappear_during_stat(path, *args, **kwargs):
                if path == stat_leftover:
                    raise FileNotFoundError(path)
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", disappear_during_stat):
                with store._record_lease():
                    store._cleanup_temporary_files_locked()
            self.assertTrue(stat_leftover.exists())

            unlink_leftover = store.state_dir / "tmp-unlink-race"
            unlink_leftover.write_bytes(b"removed by another writer")
            original_unlink = Path.unlink

            def disappear_during_unlink(path, *args, **kwargs):
                if path == unlink_leftover:
                    original_unlink(path, *args, **kwargs)
                    raise FileNotFoundError(path)
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", disappear_during_unlink):
                with store._record_lease():
                    store._cleanup_temporary_files_locked()
            self.assertFalse(unlink_leftover.exists())

    def test_temporary_cleanup_waits_for_shared_record_lock(self):
        if execution.fcntl is None:
            self.skipTest("shared record locking is unavailable on this platform")
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            store._ensure_state_dir()
            leftover = store.state_dir / "tmp-locked-writer"
            leftover.write_bytes(b"preserve until writer lock is available")
            cleanup_entered = threading.Event()
            writer_lock_attempted = threading.Event()
            writer_done = threading.Event()
            writer_errors = []
            original_cleanup = store._cleanup_temporary_files_locked
            original_flock = execution.fcntl.flock
            writer = None

            def track_cleanup():
                cleanup_entered.set()
                original_cleanup()

            def write_record():
                try:
                    store.save({"execution_id": "lock-cleanup", "phases": []})
                except BaseException as exc:
                    writer_errors.append(exc)
                finally:
                    writer_done.set()

            def observe_writer_lock_attempt(fd, operation):
                if (
                    writer is not None
                    and threading.current_thread() is writer
                    and operation == execution.fcntl.LOCK_EX
                ):
                    writer_lock_attempted.set()
                return original_flock(fd, operation)

            with (
                patch.object(
                    execution.fcntl, "flock", side_effect=observe_writer_lock_attempt
                ),
                patch.object(
                    store,
                    "_cleanup_temporary_files_locked",
                    side_effect=track_cleanup,
                ),
            ):
                with store._record_lease():
                    writer = threading.Thread(target=write_record, daemon=True)
                    writer.start()
                    attempted_lock = writer_lock_attempted.wait(30)
                    cleanup_ran_while_locked = cleanup_entered.is_set()
                    leftover_remained_while_locked = leftover.exists()

                writer.join(timeout=30)

            self.assertTrue(
                attempted_lock, "writer did not attempt the exclusive record lock"
            )
            self.assertFalse(cleanup_ran_while_locked)
            self.assertTrue(leftover_remained_while_locked)
            self.assertFalse(writer.is_alive())
            self.assertTrue(writer_done.is_set())
            self.assertTrue(cleanup_entered.is_set())
            self.assertFalse(leftover.exists())
            self.assertEqual(writer_errors, [])

    def test_reservation_scans_and_checkpoint_cleanup_handle_races(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(Path(directory) / "state")
            self.assertEqual(store._reservation_entries(), [])
            store.state_dir.mkdir(mode=0o700)

            fifo = store.state_dir / ".checkpoint-fifo.json"
            try:
                os.mkfifo(fifo)
            except (AttributeError, OSError):
                self.skipTest("FIFO creation is unavailable on this platform")
            fifo_entries = store._reservation_entries()
            self.assertEqual(len(fifo_entries), 1)
            self.assertTrue(fifo_entries[0]["invalid"])
            fifo.unlink()

            execution_id = "reservation-scan"
            reservation = store._reservation_path(execution_id)
            reservation.write_text(
                json.dumps({"execution_id": execution_id, "reserved_bytes": 9}),
                encoding="utf-8",
            )
            with patch(
                "ephemeral_buffer_mcp.execution.stat.S_ISREG", side_effect=[True, False]
            ):
                scanned = store._reservation_entries()
            self.assertTrue(scanned[0]["invalid"])
            reservation.write_text(
                json.dumps({"execution_id": "different-id", "reserved_bytes": 9}),
                encoding="utf-8",
            )
            self.assertTrue(store._reservation_entries()[0]["invalid"])
            reservation.unlink()

            store._write_reservation_locked("stale-reservation", 11)
            stale_path = store._reservation_path("stale-reservation")
            original_unlink = Path.unlink

            def stale_reservation_disappears(path, *args, **kwargs):
                if path == stale_path:
                    raise FileNotFoundError(path)
                return original_unlink(path, *args, **kwargs)

            with (
                patch.object(store, "is_locked", return_value=False),
                patch.object(Path, "unlink", stale_reservation_disappears),
            ):
                self.assertEqual(
                    store._reserved_checkpoint_bytes_locked(clean_stale=True), 0
                )

            store._write_reservation_locked("counted-reservation", 37)
            self.assertEqual(
                store._reserved_checkpoint_bytes_locked(
                    exclude_execution_id="stale-reservation"
                ),
                37,
            )

            store._write_reservation_locked("own-stale-reservation", 17)
            store.save({"execution_id": "own-stale-reservation", "phases": []})
            self.assertFalse(store._reservation_path("own-stale-reservation").exists())

            replacement_failure = store._reservation_path("replace-failure")
            with patch(
                "ephemeral_buffer_mcp.execution.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    store._write_reservation_locked("replace-failure", 1)
            self.assertFalse(replacement_failure.exists())
            self.assertEqual(list(store.state_dir.glob("tmp*")), [])

    def test_consumed_reservation_disappearing_during_unlink_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            execution_id = "consume-race"
            store.save({"execution_id": execution_id, "phases": []})
            with store.lease(execution_id):
                store.reserve_checkpoint(execution_id, 256)
                reservation = store._reservation_path(execution_id)
                original_unlink = Path.unlink

                def consume_reservation_race(path, *args, **kwargs):
                    if path == reservation:
                        original_unlink(path, *args, **kwargs)
                        raise FileNotFoundError(path)
                    return original_unlink(path, *args, **kwargs)

                with patch.object(Path, "unlink", consume_reservation_race):
                    store.save(
                        {"execution_id": execution_id, "phases": [], "saved": True},
                        consume_checkpoint_reservation=True,
                    )
            self.assertFalse(reservation.exists())

    def test_capacity_skips_vanished_nonregular_and_temporary_entries(self):
        manager = self.manager()
        manager.create(
            [self.phase("capacity-race", "capacity-race")], execution_id="capacity-race"
        )
        state_dir = manager.store.state_dir
        (state_dir / "not-a-file").mkdir()
        (state_dir / ".diagnostic-note").write_bytes(b"hidden")
        (state_dir / "tmp-orphan").write_bytes(b"orphan")
        (state_dir / "mismatched.json").write_text(
            json.dumps({"execution_id": "wrong-id", "phases": []}), encoding="utf-8"
        )
        vanished = state_dir / "vanished-during-scan.json"
        vanished.write_text("{}", encoding="utf-8")
        manager.store._write_reservation_locked("uncertain-reservation", 73)
        original_stat = Path.stat

        def stat_with_disappearing_file(path, *args, **kwargs):
            if path == vanished:
                raise FileNotFoundError(path)
            return original_stat(path, *args, **kwargs)

        with (
            patch.object(Path, "stat", stat_with_disappearing_file),
            patch.object(
                manager.store,
                "is_locked",
                side_effect=OSError("lease state unavailable"),
            ),
        ):
            capacity = manager.capacity()

        self.assertEqual(capacity["temporary_file_bytes"], len(b"orphan"))
        self.assertTrue((state_dir / "tmp-orphan").exists())
        self.assertEqual(capacity["other_file_bytes"], len(b"hidden"))
        self.assertGreaterEqual(capacity["invalid_record_count"], 1)
        self.assertGreaterEqual(capacity["uncertain_lock_count"], 1)
        self.assertFalse(capacity["capacity_confident"])

    def test_retirement_snapshot_normalizes_metadata_and_rejects_bad_state(self):
        manager = self.manager()
        store = manager.store
        store._ensure_state_dir()

        invalid_phases_id = "retirement-invalid-phases"
        phases_path = store._path(invalid_phases_id)
        phases_path.write_text(
            json.dumps({"execution_id": invalid_phases_id, "phases": None}),
            encoding="utf-8",
        )
        store._summary_path(invalid_phases_id).write_text("{}", encoding="utf-8")
        invalid_phases = store._retirement_snapshot(invalid_phases_id)[0]
        self.assertIn("ValueError", invalid_phases["reason"])

        invalid_summary_id = "retirement-invalid-summary"
        manager.create(
            [self.phase("summary", "summary")], execution_id=invalid_summary_id
        )
        store._summary_path(invalid_summary_id).write_text("[]", encoding="utf-8")
        invalid_summary = store._retirement_snapshot(invalid_summary_id)[0]
        self.assertIn("unreadable", invalid_summary["reason"])

        metadata_id = "retirement-metadata"
        manager.create([self.phase("metadata", "metadata")], execution_id=metadata_id)
        metadata, *_ = store._retirement_snapshot(metadata_id)
        self.assertEqual(metadata["execution_status"], "pending")
        self.assertEqual(metadata["label"], metadata_id)
        self.assertIsInstance(metadata["updated_at"], str)

        with patch.object(store, "is_locked", side_effect=OSError("uncertain lease")):
            uncertain = store._retirement_snapshot(metadata_id)[0]
        self.assertIn("lease state is uncertain", uncertain["reason"])

    def test_retirement_refusal_revalidation_and_removal_failures(self):
        manager = self.manager()
        store = manager.store
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_root = Path(archive_directory)

            manager.create(
                [self.phase("fenced", "fenced")], execution_id="retire-fenced"
            )
            fenced = manager.get("retire-fenced")
            fenced["phases"][0]["process_fence_pending"] = True
            store.save(fenced)
            refused = manager.retire(
                ["retire-fenced"],
                archive_path=str(archive_root / "fenced.tar"),
                dry_run=False,
            )
            self.assertEqual(refused["status"], "refused")

            refresh_id = "retire-refresh"
            manager.create([self.phase("refresh", "refresh")], execution_id=refresh_id)
            original_snapshot = store._retirement_snapshot
            snapshot_calls = 0

            def become_fence_pending(execution_id, *, ignore_active_lease=False):
                nonlocal snapshot_calls
                snapshot_calls += 1
                if snapshot_calls == 2:
                    record = store._read_record(execution_id)
                    record["phases"][0]["process_fence_pending"] = True
                    store.save(record)
                return original_snapshot(
                    execution_id, ignore_active_lease=ignore_active_lease
                )

            with patch.object(
                store, "_retirement_snapshot", side_effect=become_fence_pending
            ):
                changed = manager.retire(
                    [refresh_id],
                    archive_path=str(archive_root / "refresh.tar"),
                    dry_run=False,
                )
            self.assertEqual(changed["status"], "refused")
            self.assertIn("no longer eligible", changed["reason"])

            nonregular_id = "retire-nonregular-reservation"
            manager.create(
                [self.phase("reservation", "reservation")], execution_id=nonregular_id
            )
            store._reservation_path(nonregular_id).mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                manager.retire(
                    [nonregular_id],
                    archive_path=str(archive_root / "nonregular.tar"),
                    dry_run=False,
                )
            self.assertTrue(store._path(nonregular_id).exists())
            store._reservation_path(nonregular_id).rmdir()

            unlink_id = "retire-record-unlink-failure"
            manager.create([self.phase("unlink", "unlink")], execution_id=unlink_id)
            record_path = store._path(unlink_id)
            original_unlink = Path.unlink

            def fail_record_unlink(path, *args, **kwargs):
                if path == record_path:
                    raise PermissionError("record removal denied")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_record_unlink):
                removal = manager.retire(
                    [unlink_id],
                    archive_path=str(archive_root / "unlink.tar"),
                    dry_run=False,
                )
            self.assertEqual(removal["status"], "partial")
            self.assertEqual(removal["retired_count"], 0)
            self.assertTrue(record_path.exists())

            reservation_id = "retire-reservation-unlink-failure"
            manager.create(
                [self.phase("reservation-remove", "reservation-remove")],
                execution_id=reservation_id,
            )
            reservation_path = store._reservation_path(reservation_id)
            store._write_reservation_locked(reservation_id, 32)

            def fail_reservation_unlink(path, *args, **kwargs):
                if path == reservation_path:
                    raise PermissionError("reservation removal denied")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_reservation_unlink):
                reservation_removal = manager.retire(
                    [reservation_id],
                    archive_path=str(archive_root / "reservation.tar"),
                    dry_run=False,
                )
            self.assertEqual(reservation_removal["status"], "partial")
            self.assertEqual(reservation_removal["retired_count"], 1)
            self.assertTrue(reservation_path.exists())

            fsync_id = "retire-directory-fsync-failure"
            manager.create([self.phase("fsync", "fsync")], execution_id=fsync_id)
            original_fsync_directory = store._fsync_directory

            def fail_state_directory_fsync(path):
                if path == store.state_dir:
                    raise OSError("state directory fsync failed")
                return original_fsync_directory(path)

            with patch.object(
                store, "_fsync_directory", side_effect=fail_state_directory_fsync
            ):
                with self.assertRaisesRegex(OSError, "state directory fsync failed"):
                    manager.retire(
                        [fsync_id],
                        archive_path=str(archive_root / "fsync.tar"),
                        dry_run=False,
                    )
            self.assertTrue(store._path(fsync_id).exists())
            self.assertTrue(store._retirement_journal_path(fsync_id).exists())

    def test_manual_recovery_archive_and_capacity_after_removing_fenced_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_dir = root / "state"
            protected_dir = root / "protected"
            protected_dir.mkdir(mode=0o700)
            store = ExecutionStore(state_dir)
            manager = PhaseExecutionManager(state_dir, command_runner=Runner())
            execution_id = "manual-fenced-recovery"
            manager.create([self.phase("fenced", "fenced")], execution_id=execution_id)
            record = store._read_record(execution_id)
            record["phases"][0]["status"] = "started"
            record["phases"][0]["attempts"] = 1
            record["phases"][0]["process_fence_pending"] = True
            manager._refresh_overall_status(record)
            store.save(record)
            unreadable_reservation = state_dir / ".checkpoint-unreadable.json"
            unreadable_reservation.write_text("not json", encoding="utf-8")

            before = store.capacity()
            self.assertEqual(before["fence_pending_record_count"], 1)
            self.assertEqual(before["invalid_reservation_count"], 1)
            with tempfile.TemporaryDirectory() as archive_parent:
                refused = manager.retire(
                    [execution_id],
                    archive_path=str(Path(archive_parent) / "refused.tar"),
                    dry_run=False,
                )
            self.assertEqual(refused["status"], "refused")

            archive_path = protected_dir / "execution-state.tar"
            with tarfile.open(archive_path, "w") as archive:
                archive.add(state_dir, arcname="state")
            archive_path.chmod(0o600)
            with tarfile.open(archive_path, "r") as archive:
                archived_names = set(archive.getnames())
            self.assertIn(f"state/{store._path(execution_id).name}", archived_names)
            self.assertIn(
                f"state/{store._summary_path(execution_id).name}", archived_names
            )
            self.assertIn(f"state/{unreadable_reservation.name}", archived_names)
            self.assertNotEqual(archive_path.parent, state_dir)
            self.assertEqual(archive_path.stat().st_mode & 0o777, 0o600)

            store._summary_path(execution_id).unlink()
            store._path(execution_id).unlink()
            unreadable_reservation.unlink()

            restarted = ExecutionStore(state_dir)
            after = restarted.capacity()
            self.assertEqual(after["invalid_reservation_count"], 0)
            self.assertEqual(after["invalid_record_count"], 0)
            self.assertEqual(after["unpaired_record_count"], 0)
            self.assertEqual(after["unpaired_summary_count"], 0)
            self.assertGreater(after["available_bytes"], before["available_bytes"])

    def test_retirement_archive_temp_cleanup_tolerates_missing_temp_files(self):
        manager = self.manager()
        store = manager.store
        manager.create(
            [self.phase("archive-temp-race", "archive-temp-race")],
            execution_id="archive-temp-race",
        )
        item, metadata, record_path, summary_path = store._retirement_snapshot(
            "archive-temp-race"
        )
        record_path.unlink()
        original_unlink = Path.unlink

        def archive_temp_disappears(path, *args, **kwargs):
            if path.name.startswith(".ephemeral-executions-archive-"):
                original_unlink(path, *args, **kwargs)
                raise FileNotFoundError(path)
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            with patch.object(Path, "unlink", archive_temp_disappears):
                with self.assertRaises(FileNotFoundError):
                    store._write_archive_temp(
                        Path(archive_directory) / "missing-source.tar",
                        [(item, metadata, record_path, summary_path)],
                    )

            manager.create(
                [self.phase("retire-temp-race", "retire-temp-race")],
                execution_id="retire-temp-race",
            )
            original_writer = store._write_archive_temp
            temporary_archives = []

            def remember_archive_temp(*args, **kwargs):
                temporary = original_writer(*args, **kwargs)
                temporary_archives.append(temporary)
                return temporary

            def final_archive_temp_disappears(path, *args, **kwargs):
                if temporary_archives and path == temporary_archives[0]:
                    original_unlink(path, *args, **kwargs)
                    raise FileNotFoundError(path)
                return original_unlink(path, *args, **kwargs)

            with (
                patch.object(
                    store, "_write_archive_temp", side_effect=remember_archive_temp
                ),
                patch.object(
                    store, "_file_digest", side_effect=OSError("digest failed")
                ),
                patch.object(Path, "unlink", final_archive_temp_disappears),
            ):
                with self.assertRaisesRegex(OSError, "digest failed"):
                    manager.retire(
                        ["retire-temp-race"],
                        archive_path=str(Path(archive_directory) / "retire-temp.tar"),
                        dry_run=False,
                    )

    def test_retirement_journal_allows_cleanup_retry_after_partial_removal(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-retry"
        manager.create([self.phase("retry", "retry")], execution_id=execution_id)
        record_path = store._path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "retirement-journal.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["retired_count"], 0)
            self.assertTrue(archive_path.is_file())
            self.assertTrue(record_path.exists())
            self.assertTrue(journal_path.exists())

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        self.assertEqual(retried["status"], "ok")
        self.assertEqual(retried["retired_count"], 1)
        self.assertFalse(record_path.exists())
        self.assertFalse(store._summary_path(execution_id).exists())
        self.assertFalse(journal_path.exists())

    def test_pending_retirement_retry_rejects_digest_mismatch(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-digest-mismatch"
        manager.create([self.phase("digest", "digest")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "digest-mismatch.tar"
            partial = self.partial_retirement(manager, execution_id, archive_path)
            self.assertEqual(partial["status"], "partial")

            journal_path = store._retirement_journal_path(execution_id)
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            journal["archive"]["digest"] = "0" * 64
            journal_path.write_text(json.dumps(journal), encoding="utf-8")

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        item = retried["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive digest does not match")
        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_pending_retirement_retry_rejects_truncated_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-truncated-archive"
        manager.create([self.phase("truncate", "truncate")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "truncated.tar"
            partial = self.partial_retirement(manager, execution_id, archive_path)
            self.assertEqual(partial["status"], "partial")

            original_bytes = archive_path.read_bytes()
            archive_path.write_bytes(original_bytes[: max(1, len(original_bytes) // 2)])

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        item = retried["items"][0]
        self.assertFalse(item["eligible"])
        self.assertIn(
            item["reason"],
            (
                "retirement archive digest does not match",
                "retirement archive size does not match",
                "retirement archive is unreadable: ReadError",
            ),
        )
        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_pending_retirement_retry_rejects_wrong_expected_members(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-wrong-members"
        manager.create([self.phase("members", "members")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "wrong-members.tar"
            partial = self.partial_retirement(manager, execution_id, archive_path)
            self.assertEqual(partial["status"], "partial")

            journal_path = store._retirement_journal_path(execution_id)
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            journal["archive"]["members"] = {
                "unexpected.txt": next(iter(journal["archive"]["members"].values()))
            }
            journal_path.write_text(json.dumps(journal), encoding="utf-8")

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        item = retried["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive members do not match")
        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_pending_retirement_retry_rejects_size_and_member_mismatches(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-member-metadata"
        manager.create(
            [self.phase("member-metadata", "member-metadata")],
            execution_id=execution_id,
        )

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "member-metadata.tar"
            self.partial_retirement(manager, execution_id, archive_path)
            journal_path = store._retirement_journal_path(execution_id)

            for field, expected_reason in (
                ("size", "retirement archive size does not match"),
                ("digest", "retirement archive member does not match"),
            ):
                with self.subTest(field=field):
                    journal = json.loads(journal_path.read_text(encoding="utf-8"))
                    journal["archive"]["size"] = store._archive_metadata(archive_path)[
                        "size"
                    ]
                    if field == "size":
                        journal["archive"]["size"] += 1
                    else:
                        member = next(iter(journal["archive"]["members"].values()))
                        member["digest"] = "0" * 64
                    journal_path.write_text(json.dumps(journal), encoding="utf-8")

                    retried = manager.retire(
                        [execution_id],
                        archive_path=str(archive_path),
                        dry_run=False,
                    )

                    item = retried["items"][0]
                    self.assertFalse(item["eligible"])
                    self.assertEqual(item["reason"], expected_reason)

        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_retirement_journal_rejects_invalid_archive_metadata(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-invalid-archive-metadata"
        manager.create(
            [self.phase("invalid-metadata", "invalid-metadata")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)
        journal_path.write_text(
            json.dumps(
                {
                    "archive_path": "/tmp/archive.tar",
                    "execution_id": execution_id,
                    "archive": None,
                }
            ),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])

    def test_archive_metadata_validation_rejects_invalid_shapes(self):
        with self.assertRaisesRegex(ValueError, "archive metadata is invalid"):
            ExecutionStore._validate_archive_metadata(
                {"digest": "0" * 64, "size": 0, "members": {}}
            )
        with self.assertRaisesRegex(ValueError, "archive member metadata is invalid"):
            ExecutionStore._validate_archive_metadata(
                {
                    "digest": "0" * 64,
                    "size": 1,
                    "members": {
                        "member": {"digest": "invalid", "size": 1},
                    },
                }
            )

    def test_archive_metadata_rejects_nonregular_and_racing_descriptors(self):
        manager = self.manager()
        store = manager.store

        with tempfile.TemporaryDirectory() as archive_directory:
            directory = Path(archive_directory) / "directory"
            directory.mkdir()
            archive_path = self.pending_archive(Path(archive_directory) / "archive.tar")

            with self.assertRaisesRegex(ValueError, "not a regular file"):
                store._archive_metadata(directory)

            directory_descriptor = os.open(directory, os.O_RDONLY)
            with patch.object(execution.os, "open", return_value=directory_descriptor):
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    store._archive_metadata(archive_path)

            changed_descriptor = SimpleNamespace(
                st_mode=execution.stat.S_IFREG,
                st_size=archive_path.stat().st_size + 1,
            )
            with patch.object(execution.os, "fstat", return_value=changed_descriptor):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive changed while being read"
                ):
                    store._archive_metadata(archive_path)

    def test_archive_metadata_rejects_invalid_members(self):
        manager = self.manager()
        store = manager.store

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "archive.tar"
            directory_archive = Path(archive_directory) / "directory.tar"
            duplicate_archive = Path(archive_directory) / "duplicate.tar"

            self.pending_archive(archive_path)
            with tarfile.open(directory_archive, "w") as archive:
                info = tarfile.TarInfo("directory")
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            with tarfile.open(duplicate_archive, "w") as archive:
                for _ in range(2):
                    info = tarfile.TarInfo("member.txt")
                    info.size = 1
                    archive.addfile(info, io.BytesIO(b"x"))

            with self.assertRaisesRegex(
                ValueError, "retirement archive member is not a file"
            ):
                store._archive_metadata(directory_archive)
            with self.assertRaisesRegex(
                ValueError, "retirement archive member is duplicated"
            ):
                store._archive_metadata(duplicate_archive)
            with patch.object(tarfile.TarFile, "extractfile", return_value=None):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive member is unreadable"
                ):
                    store._archive_metadata(archive_path)
            with patch.object(
                tarfile.TarFile, "extractfile", return_value=io.BytesIO(b"")
            ):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive member is truncated"
                ):
                    store._archive_metadata(archive_path)

            opened_descriptors = []

            def short_stream(descriptor, *args, **kwargs):
                opened_descriptors.append(descriptor)
                return io.BytesIO(b"short")

            with patch.object(execution.os, "fdopen", side_effect=short_stream):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive changed while being read"
                ):
                    store._archive_metadata(archive_path)
            for descriptor in opened_descriptors:
                os.close(descriptor)

    def test_pending_retirement_snapshot_rejects_legacy_journal_without_metadata(self):
        manager = self.manager()
        store = manager.store
        execution_id = "legacy-pending-retirement-without-metadata"
        manager.create([self.phase("legacy", "legacy")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "legacy.tar"
            archive_path.touch()
            store._write_retirement_journal(execution_id, archive_path)

            preview = manager.retire([execution_id])

        item = preview["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(
            item["reason"], "retirement journal lacks archive integrity metadata"
        )

    def test_resume_is_refused_while_retirement_is_pending(self):
        manager = self.manager()
        store = manager.store
        execution_id = "resume-pending-retirement"
        manager.create([self.phase("pending", "pending")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "pending-retirement.tar"
            archive_path.touch()
            store._write_retirement_journal(execution_id, archive_path)

            with self.assertRaisesRegex(ValueError, "pending retirement"):
                manager.resume(execution_id)
            with self.assertRaisesRegex(ValueError, "pending retirement"):
                manager.resume_background(execution_id)

    def test_mixed_retirement_preserves_pending_cleanup_on_archive_failure(self):
        manager = self.manager()
        store = manager.store
        pending_id = "mixed-retirement-pending"
        normal_id = "mixed-retirement-normal"
        manager.create([self.phase("pending", "pending")], execution_id=pending_id)
        manager.create([self.phase("normal", "normal")], execution_id=normal_id)
        with store.lease(pending_id):
            store.reserve_checkpoint(pending_id, 1024)
        pending_record = store._path(pending_id)
        pending_summary = store._summary_path(pending_id)
        pending_reservation = store._reservation_path(pending_id)
        pending_journal = store._retirement_journal_path(pending_id)
        normal_record = store._path(normal_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            pending_archive = Path(archive_directory) / "pending.tar"
            self.pending_archive(pending_archive)
            normal_archive = Path(archive_directory) / "normal.tar"
            store._write_retirement_journal(
                pending_id,
                pending_archive,
                archive_metadata=store._archive_metadata(pending_archive),
            )

            with patch.object(
                store, "_write_archive_temp", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    manager.retire(
                        [pending_id, normal_id],
                        archive_path=str(normal_archive),
                        dry_run=False,
                    )

            self.assertTrue(pending_record.exists())
            self.assertTrue(pending_summary.exists())
            self.assertTrue(pending_reservation.exists())
            self.assertTrue(pending_journal.exists())
            self.assertTrue(normal_record.exists())
            self.assertFalse(normal_archive.exists())

            completed = manager.retire(
                [pending_id, normal_id],
                archive_path=str(normal_archive),
                dry_run=False,
            )
            self.assertTrue(normal_archive.exists())

        self.assertEqual(completed["status"], "ok")
        self.assertEqual(completed["retired_count"], 2)
        retired = {item["execution_id"]: item for item in completed["retired"]}
        self.assertEqual(retired[pending_id]["archive_path"], str(pending_archive))
        self.assertIs(retired[pending_id]["pending_retirement"], True)
        self.assertEqual(retired[normal_id]["archive_path"], str(normal_archive))
        self.assertIs(retired[normal_id]["pending_retirement"], False)
        self.assertEqual(completed["archive_path"], str(normal_archive))
        self.assertFalse(pending_record.exists())
        self.assertFalse(pending_summary.exists())
        self.assertFalse(pending_reservation.exists())
        self.assertFalse(pending_journal.exists())
        self.assertFalse(normal_record.exists())

    def test_pending_retirement_reports_each_archive(self):
        manager = self.manager()
        store = manager.store
        first_id = "pending-retirement-first-archive"
        second_id = "pending-retirement-second-archive"
        manager.create([self.phase("first", "first")], execution_id=first_id)
        manager.create([self.phase("second", "second")], execution_id=second_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            first_archive = Path(archive_directory) / "first.tar"
            second_archive = Path(archive_directory) / "second.tar"
            requested_archive = Path(archive_directory) / "requested.tar"
            self.pending_archive(first_archive)
            self.pending_archive(second_archive)
            store._write_retirement_journal(
                first_id,
                first_archive,
                archive_metadata=store._archive_metadata(first_archive),
            )
            store._write_retirement_journal(
                second_id,
                second_archive,
                archive_metadata=store._archive_metadata(second_archive),
            )

            completed = manager.retire(
                [first_id, second_id],
                archive_path=str(requested_archive),
                dry_run=False,
            )

        retired = {item["execution_id"]: item for item in completed["retired"]}
        self.assertEqual(completed["status"], "ok")
        self.assertEqual(completed["retired_count"], 2)
        self.assertEqual(retired[first_id]["archive_path"], str(first_archive))
        self.assertIs(retired[first_id]["pending_retirement"], True)
        self.assertEqual(retired[second_id]["archive_path"], str(second_archive))
        self.assertIs(retired[second_id]["pending_retirement"], True)
        self.assertEqual(completed["archive_path"], str(first_archive))

    def test_pending_retirement_blocks_execution_id_reuse_until_retry_completes(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-id-reuse"
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "pending-id-reuse.tar"
            self.pending_archive(archive_path)
            store._write_retirement_journal(
                execution_id,
                archive_path,
                archive_metadata=store._archive_metadata(archive_path),
            )

            with self.assertRaisesRegex(
                ValueError, "pending retirement and cannot be recreated"
            ):
                manager.create(
                    [self.phase("recreated", "recreated")],
                    execution_id=execution_id,
                )

            self.assertFalse(record_path.exists())
            self.assertFalse(summary_path.exists())

            retry = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

            self.assertEqual(retry["status"], "ok")
            self.assertEqual(retry["retired_count"], 1)
            self.assertFalse(store._retirement_journal_path(execution_id).exists())

        recreated = manager.create(
            [self.phase("recreated", "recreated")],
            execution_id=execution_id,
        )
        self.assertEqual(recreated["execution_id"], execution_id)
        self.assertTrue(record_path.exists())
        self.assertTrue(summary_path.exists())

    def test_pending_retirement_snapshot_handles_legacy_journals_and_invalid_state(
        self,
    ):
        manager = self.manager()
        store = manager.store
        execution_id = "legacy-pending-retirement"
        manager.create(
            [self.phase("legacy-pending", "legacy-pending")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "legacy-pending.tar"
            archive_path.touch()
            store._write_retirement_journal(execution_id, archive_path)

            preview = manager.retire([execution_id])
            item = preview["items"][0]
            self.assertFalse(item["eligible"])
            self.assertEqual(
                item["reason"], "retirement journal lacks archive integrity metadata"
            )
            self.assertEqual(item["record_bytes"], record_path.stat().st_size)
            self.assertEqual(item["summary_bytes"], summary_path.stat().st_size)

            summary_path.unlink()
            summary_path.mkdir()
            refused = manager.retire([execution_id])

        item = refused["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(
            item["reason"], "pending retirement state is unreadable: ValueError"
        )

    def test_retirement_retry_cleans_reservation_and_reports_original_bytes(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-reservation-retry"
        manager.create(
            [self.phase("reservation-retry", "reservation-retry")],
            execution_id=execution_id,
        )
        with store.lease(execution_id):
            store.reserve_checkpoint(execution_id, 1024)
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)
        reservation = store._reservation_path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_record_bytes = record_path.stat().st_size
        original_summary_bytes = summary_path.stat().st_size
        original_remove_reservation = store._remove_checkpoint_reservation
        reservation_removals = 0

        def fail_reservation_removal(active_id):
            nonlocal reservation_removals
            reservation_removals += 1
            if reservation_removals <= 2:
                raise PermissionError("reservation removal denied")
            return original_remove_reservation(active_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "reservation-retry.tar"
            with patch.object(
                store,
                "_remove_checkpoint_reservation",
                side_effect=fail_reservation_removal,
            ):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

                self.assertEqual(partial["status"], "partial")
                self.assertEqual(partial["retired_count"], 1)
                self.assertEqual(
                    partial["projected_reclaimed_bytes"],
                    original_record_bytes + original_summary_bytes,
                )
                self.assertEqual(
                    partial["retired"][0]["record_bytes"], original_record_bytes
                )
                self.assertEqual(
                    partial["retired"][0]["summary_bytes"], original_summary_bytes
                )
                self.assertFalse(record_path.exists())
                self.assertFalse(summary_path.exists())
                self.assertTrue(reservation.exists())
                self.assertTrue(journal_path.exists())
                self.assertEqual(reservation_removals, 1)

                retry_partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
                self.assertEqual(retry_partial["status"], "partial")
                self.assertEqual(retry_partial["retired_count"], 1)
                self.assertEqual(
                    retry_partial["projected_reclaimed_bytes"],
                    original_record_bytes + original_summary_bytes,
                )
                self.assertEqual(
                    retry_partial["retired"][0]["record_bytes"], original_record_bytes
                )
                self.assertEqual(
                    retry_partial["retired"][0]["summary_bytes"], original_summary_bytes
                )

                retried = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(retried["status"], "ok")
        self.assertEqual(retried["retired_count"], 1)
        self.assertEqual(
            retried["projected_reclaimed_bytes"],
            original_record_bytes + original_summary_bytes,
        )
        self.assertEqual(retried["retired"][0]["record_bytes"], original_record_bytes)
        self.assertEqual(retried["retired"][0]["summary_bytes"], original_summary_bytes)
        self.assertFalse(reservation.exists())
        self.assertFalse(journal_path.exists())

    def test_retirement_journal_rejects_invalid_and_duplicate_records(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-validation"
        manager.create([self.phase("validate", "validate")], execution_id=execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        journal_path.write_text(
            json.dumps({"execution_id": execution_id}), encoding="utf-8"
        )

        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])

    def test_retirement_journal_rejects_invalid_archive_paths(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-archive-path-validation"
        manager.create(
            [self.phase("validate-archive-path", "validate-archive-path")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)

        for archive_path in ("x" * 4097, "\ud800"):
            with self.subTest(archive_path=archive_path):
                journal_path.write_text(
                    json.dumps(
                        {
                            "archive_path": archive_path,
                            "execution_id": execution_id,
                        },
                        ensure_ascii=True,
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                    manager.retire([execution_id])

        journal_path.write_text(
            json.dumps(
                {"archive_path": "/tmp/archive.tar", "execution_id": execution_id}
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "already has a retirement journal"):
            store._write_retirement_journal(execution_id, Path("/tmp/archive.tar"))

        journal_path.write_text(
            json.dumps(
                {
                    "archive_path": "/tmp/archive.tar",
                    "execution_id": execution_id,
                    "record_bytes": -1,
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])

    def test_retirement_journal_rejects_nonregular_and_oversized_files(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-file-validation"
        manager.create(
            [self.phase("validate-file", "validate-file")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)

        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable on this platform")
        os.mkfifo(journal_path)
        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])
        journal_path.unlink()

        journal_path.write_text("x" * 32, encoding="utf-8")
        with patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

    def test_retirement_journal_rechecks_open_descriptor_and_read_size(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-open-race"
        manager.create(
            [self.phase("validate-open-race", "validate-open-race")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)
        journal_path.write_text("{}", encoding="utf-8")

        fifo_descriptor = SimpleNamespace(st_mode=execution.stat.S_IFIFO, st_size=0)
        with patch.object(execution.os, "fstat", return_value=fifo_descriptor):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

        oversized_descriptor = SimpleNamespace(
            st_mode=execution.stat.S_IFREG,
            st_size=execution.MAX_EXECUTION_STATE_BYTES + 1,
        )
        with patch.object(execution.os, "fstat", return_value=oversized_descriptor):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

        class OversizedStream:
            def __init__(self, descriptor, mode="rb"):
                self.descriptor = descriptor

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                os.close(self.descriptor)

            def read(self, limit):
                return b"x" * (limit + 1)

        journal_path.write_text("x" * 16, encoding="utf-8")
        with (
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16),
            patch.object(execution.os, "fdopen", OversizedStream),
        ):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

    def test_retirement_journal_temp_file_is_cleaned_after_replace_failure(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-temp-cleanup"
        manager.create(
            [self.phase("temp-cleanup", "temp-cleanup")],
            execution_id=execution_id,
        )
        before = {path.name for path in store.state_dir.iterdir()}

        with patch(
            "ephemeral_buffer_mcp.execution.os.replace",
            side_effect=OSError("replace failed"),
        ):
            with self.assertRaisesRegex(OSError, "replace failed"):
                store._write_retirement_journal(execution_id, Path("/tmp/archive.tar"))

        after = {path.name for path in store.state_dir.iterdir()}
        self.assertEqual(after, before)

    def test_retirement_reports_missing_pending_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-missing-archive"
        manager.create(
            [self.phase("missing-archive", "missing-archive")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "missing-archive.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            self.assertEqual(partial["status"], "partial")
            archive_path.unlink()

            preview = manager.retire([execution_id])

        item = preview["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive is missing")
        self.assertTrue(item["pending_retirement"])

    def test_retirement_reports_unreadable_pending_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-unreadable-archive"
        manager.create(
            [self.phase("unreadable-archive", "unreadable-archive")],
            execution_id=execution_id,
        )
        original_stat = Path.stat

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "unreadable-archive.tar"
            self.pending_archive(archive_path)
            store._write_retirement_journal(
                execution_id,
                archive_path,
                archive_metadata=store._archive_metadata(archive_path),
            )

            def fail_archive_stat(path, *args, **kwargs):
                if path == archive_path:
                    raise OSError("archive stat failed")
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", fail_archive_stat):
                preview = manager.retire([execution_id])

        item = preview["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive is unreadable: OSError")
        self.assertTrue(item["pending_retirement"])

    def test_retirement_rejects_symlinked_pending_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-symlinked-archive"
        manager.create(
            [self.phase("symlinked-archive", "symlinked-archive")],
            execution_id=execution_id,
        )
        with store.lease(execution_id):
            store.reserve_checkpoint(execution_id, 1024)
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)
        reservation_path = store._reservation_path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_summary_unlink(path, *args, **kwargs):
            if path == summary_path:
                raise PermissionError("summary removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "symlinked-archive.tar"
            replacement_archive = Path(archive_directory) / "replacement.tar"
            replacement_archive.touch()
            with patch.object(Path, "unlink", fail_summary_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            self.assertEqual(partial["status"], "partial")

            archive_path.unlink()
            archive_path.symlink_to(replacement_archive)
            refused = manager.retire(
                [execution_id], archive_path=str(archive_path), dry_run=False
            )

        self.assertEqual(refused["status"], "refused")
        item = refused["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive is unreadable: ValueError")
        self.assertTrue(item["pending_retirement"])
        self.assertTrue(record_path.exists())
        self.assertTrue(summary_path.exists())
        self.assertTrue(reservation_path.exists())
        self.assertTrue(journal_path.exists())

    def test_retirement_pending_journal_unlink_failures_are_handled(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-pending-journal-unlink"
        manager.create(
            [self.phase("pending-journal", "pending-journal")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        def missing_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise FileNotFoundError("journal already removed")
            return original_unlink(path, *args, **kwargs)

        def denied_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise PermissionError("journal removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "pending-journal-unlink.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            with patch.object(Path, "unlink", missing_journal_unlink):
                missing = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            with patch.object(Path, "unlink", denied_journal_unlink):
                denied = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(partial["status"], "partial")
        self.assertEqual(missing["status"], "ok")
        self.assertEqual(denied["status"], "partial")
        self.assertTrue(journal_path.exists())

    def test_retirement_normal_journal_unlink_failures_are_handled(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-normal-journal-unlink"
        manager.create(
            [self.phase("normal-journal", "normal-journal")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def missing_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise FileNotFoundError("journal already removed")
            return original_unlink(path, *args, **kwargs)

        def denied_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise PermissionError("journal removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "normal-journal-unlink.tar"
            with patch.object(Path, "unlink", missing_journal_unlink):
                missing = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(missing["status"], "ok")
        self.assertTrue(journal_path.exists())

        manager = self.manager()
        store = manager.store
        execution_id = "retirement-normal-journal-denied"
        manager.create(
            [self.phase("normal-journal-denied", "normal-journal-denied")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "normal-journal-denied.tar"
            with patch.object(Path, "unlink", denied_journal_unlink):
                denied = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(denied["status"], "partial")
        self.assertTrue(journal_path.exists())

    def test_retirement_journal_retry_failure_is_reported(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-retry-failure"
        manager.create(
            [self.phase("retry-failure", "retry-failure")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "retry-failure.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
                retry = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(partial["status"], "partial")
        self.assertEqual(retry["status"], "partial")
        self.assertEqual(retry["retired_count"], 0)
        self.assertTrue(record_path.exists())
        self.assertTrue(journal_path.exists())

    def test_retirement_reports_state_directory_fsync_failure(self):
        manager = self.manager()
        execution_id = "retirement-fsync-failure"
        manager.create(
            [self.phase("fsync-failure", "fsync-failure")],
            execution_id=execution_id,
        )
        original_fsync = manager.store._fsync_directory
        state_directory_fsync_calls = 0

        def fail_final_state_directory_fsync(path):
            nonlocal state_directory_fsync_calls
            if path == manager.store.state_dir:
                state_directory_fsync_calls += 1
                if state_directory_fsync_calls == 2:
                    raise OSError("fsync failed")
            return original_fsync(path)

        with tempfile.TemporaryDirectory() as archive_directory:
            with patch.object(
                manager.store,
                "_fsync_directory",
                side_effect=fail_final_state_directory_fsync,
            ):
                result = manager.retire(
                    [execution_id],
                    archive_path=str(Path(archive_directory) / "fsync-failure.tar"),
                    dry_run=False,
                )

        self.assertEqual(result["status"], "partial")
        self.assertIn(
            {"execution_id": None, "error": "OSError"}, result["removal_errors"]
        )

    def test_retirement_refuses_while_worker_handoff_is_pending(self):
        manager = self.manager()
        execution_id = "retirement-worker-scheduled"
        manager.create([self.phase("pending", "pending")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with tempfile.TemporaryDirectory() as archive_directory:
            refused = manager.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "worker-scheduled.tar"),
                dry_run=False,
            )

        self.assertEqual(refused["status"], "refused")
        self.assertIn("started or fence-pending", refused["items"][0]["reason"])
        self.assertTrue(manager.store._path(execution_id).exists())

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
        self.assertIn("RuntimeError: runner exploded", public["background_error"])
        self.assertEqual(public["execution_status"], "partial")
        self.assertIn("RuntimeError: runner exploded", listed["background_error"])
        self.assertEqual(
            manager.store._compact_listing_record(
                manager.store.load("failed-background", recover=False)
            )["background_error"],
            public["background_error"],
        )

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

    def test_start_background_releases_reservation_when_worker_reservation_fails(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)
        execution_id = "background-second-reservation-failure"
        reservation = manager.store._reservation_path(execution_id)
        original_reserve = manager.store.reserve_checkpoint
        original_release = manager.store.release_checkpoint
        reserve_calls = []
        release_calls = []

        def fail_second_reservation(active_id, reserved_bytes):
            reserve_calls.append(active_id)
            if len(reserve_calls) == 1:
                return original_reserve(active_id, reserved_bytes)
            raise execution.ExecutionQuotaError("second reservation failed")

        def record_release(active_id):
            release_calls.append(active_id)
            return original_release(active_id)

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
            started = manager.start_background(
                [self.phase("phase", "phase")], execution_id=execution_id
            )
            future = manager._background_futures[started["execution_id"]]
            with self.assertRaisesRegex(
                execution.ExecutionQuotaError, "second reservation failed"
            ):
                future.result(timeout=30)

        self.assertEqual(reserve_calls, [execution_id, execution_id])
        self.assertEqual(release_calls, [execution_id])
        self.assertFalse(reservation.exists())
        result = manager.public(execution_id)
        self.assertIn(
            "ExecutionQuotaError: second reservation failed", result["background_error"]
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

        self.assertIn(
            "RuntimeError: background failed",
            manager._background_failures["unpersisted-error"],
        )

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
        record["execution_status"] = "partial"
        record["partial"] = True
        manager.store.save(record)
        manager._background_failures[execution_id] = "old worker failure"
        self.assertEqual(
            manager.public(execution_id)["background_error"], "old worker failure"
        )
        observed = []

        def run_and_validate_running(resumed, **kwargs):
            observed.append(dict(resumed))
            self.assertNotIn("background_error", resumed)
            phase = resumed["phases"][0]
            phase["status"] = "started"
            phase["attempts"] = 1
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
        self.assertIn(
            "could not be saved", manager._background_failures["cancel-save-failure"]
        )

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


if __name__ == "__main__":
    unittest.main()
