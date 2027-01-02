"""Split durable-execution contract tests."""

import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import ephemeral_buffer_mcp.execution as execution
import ephemeral_buffer_mcp.process_control as process_control
from ephemeral_buffer_mcp.execution import (
    MAX_BACKGROUND_EXECUTIONS,
    MAX_PHASE_ATTEMPTS,
    ExecutionBusyError,
    PhaseExecutionManager,
)
from ephemeral_buffer_mcp.execution.records import ExecutionOutputGenerationError

from tests.unit.execution_test_helpers import ExecutionTestCase, Runner


class TestExecutionManager(ExecutionTestCase):
    def test_output_generation_rejects_stale_continuation_after_equal_length_retry(
        self,
    ):
        attempts = 0

        def replace_equal_length_output(*_args):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return ("A" * 1024, 1, False, 1024, False)
            return ("B" * 1024, 0, False, 1024, False)

        runner = Runner({"phase": replace_equal_length_output})
        manager = self.manager(runner)
        manager.start(
            [self.phase("phase", "phase")],
            execution_id="equal-length-retry",
        )

        first_page = manager.output(
            "equal-length-retry", "phase", offset=0, max_bytes=512
        )
        first_phase = first_page["phases"][0]
        old_generation = first_phase["output_generation"]
        self.assertTrue(old_generation.endswith(":1"))
        self.assertEqual(first_phase["output"], "A" * 512)

        manager.resume("equal-length-retry", retry_failed=True)
        current_page = manager.output(
            "equal-length-retry", "phase", offset=0, max_bytes=1024
        )
        current_phase = current_page["phases"][0]
        current_generation = current_phase["output_generation"]
        self.assertTrue(current_generation.endswith(":2"))
        self.assertNotEqual(current_generation, old_generation)

        with self.assertRaises(ExecutionOutputGenerationError) as stale_context:
            manager.output(
                "equal-length-retry",
                "phase",
                offset=512,
                max_bytes=512,
                output_generation=old_generation,
            )
        self.assertEqual(stale_context.exception.code, "stale_output_generation")
        self.assertEqual(
            stale_context.exception.details,
            {
                "execution_id": "equal-length-retry",
                "phase_name": "phase",
                "output_generation": current_generation,
                "restart_offset": 0,
            },
        )

        first_current_page = manager.output(
            "equal-length-retry",
            "phase",
            offset=0,
            max_bytes=512,
            output_generation=current_generation,
        )
        second_current_page = manager.output(
            "equal-length-retry",
            "phase",
            offset=512,
            max_bytes=512,
            output_generation=current_generation,
        )
        reconstructed = (
            first_current_page["phases"][0]["output"]
            + second_current_page["phases"][0]["output"]
        )
        self.assertEqual(reconstructed, "B" * 1024)

        offset_only = manager.output(
            "equal-length-retry", "phase", offset=512, max_bytes=512
        )
        self.assertEqual(offset_only["phases"][0]["output"], "B" * 512)
        self.assertEqual(
            offset_only["phases"][0]["output_generation"], current_generation
        )

    def test_output_generation_rejects_token_after_execution_id_reuse(self):
        attempts = 0

        def reuse_output(*_args):
            nonlocal attempts
            attempts += 1
            return (f"attempt-{attempts}", 0, False, 9, False)

        runner = Runner({"phase": reuse_output})
        manager = self.manager(runner)
        manager.start([self.phase("phase", "phase")], execution_id="reused-id")
        old_generation = manager.output("reused-id", "phase")["phases"][0][
            "output_generation"
        ]

        with tempfile.TemporaryDirectory() as archive_directory:
            retired = manager.retire(
                ["reused-id"],
                archive_path=str(Path(archive_directory) / "reused-id.tar"),
                dry_run=False,
            )
            self.assertEqual(retired["status"], "ok")

        manager.start([self.phase("phase", "phase")], execution_id="reused-id")
        current_page = manager.output("reused-id", "phase")
        current_generation = current_page["phases"][0]["output_generation"]
        self.assertNotEqual(current_generation, old_generation)
        self.assertEqual(current_page["phases"][0]["output"], "attempt-2")

        with self.assertRaises(ExecutionOutputGenerationError) as stale_context:
            manager.output("reused-id", "phase", output_generation=old_generation)
        self.assertEqual(stale_context.exception.code, "stale_output_generation")
        self.assertEqual(
            stale_context.exception.details["output_generation"], current_generation
        )

        accepted = manager.output(
            "reused-id", "phase", output_generation=current_generation
        )
        self.assertEqual(accepted["phases"][0]["output"], "attempt-2")

    def test_output_generation_tokens_are_bound_to_phase_identity(self):
        runner = Runner(
            {
                "phase-one": ("phase one output", 0, False, 17, False),
                "phase-two": ("phase two output", 0, False, 17, False),
            }
        )
        manager = self.manager(runner)
        manager.start(
            [
                self.phase("phase-one", "phase-one"),
                self.phase("phase-two", "phase-two"),
            ],
            execution_id="phase-scoped-tokens",
        )

        one_token = manager.output("phase-scoped-tokens", "phase-one")["phases"][0][
            "output_generation"
        ]
        two_page = manager.output("phase-scoped-tokens", "phase-two")
        two_token = two_page["phases"][0]["output_generation"]

        self.assertTrue(one_token.endswith(":1"))
        self.assertTrue(two_token.endswith(":1"))
        self.assertNotEqual(one_token, two_token)

        with self.assertRaises(ExecutionOutputGenerationError) as stale_context:
            manager.output(
                "phase-scoped-tokens",
                "phase-two",
                output_generation=one_token,
            )
        self.assertEqual(stale_context.exception.code, "stale_output_generation")
        self.assertEqual(
            stale_context.exception.details,
            {
                "execution_id": "phase-scoped-tokens",
                "phase_name": "phase-two",
                "output_generation": two_token,
                "restart_offset": 0,
            },
        )

        accepted = manager.output(
            "phase-scoped-tokens",
            "phase-one",
            output_generation=one_token,
        )
        self.assertEqual(accepted["phases"][0]["output"], "phase one output")

    def test_output_pages_advance_to_the_next_utf8_character_boundary(self):
        runner = Runner({"phase": ("é" * 600, 0, False, 1200, False)})
        manager = self.manager(runner)
        manager.start([self.phase("phase", "phase")], execution_id="utf8-boundary")

        first_page = manager.output("utf8-boundary", "phase", offset=1, max_bytes=512)
        first_phase = first_page["phases"][0]
        self.assertEqual(first_phase["offset"], 2)
        self.assertEqual(first_phase["output"], "é" * 256)
        self.assertEqual(first_phase["next_offset"], 514)

        second_page = manager.output(
            "utf8-boundary",
            "phase",
            offset=514,
            max_bytes=512,
            output_generation=first_phase["output_generation"],
        )
        second_phase = second_page["phases"][0]
        self.assertEqual(second_phase["offset"], 514)
        self.assertEqual(second_phase["output"], "é" * 256)
        self.assertEqual(second_phase["next_offset"], 1026)

    def test_output_page_factory_rejects_invalid_page_bytes(self):
        manager = self.manager(Runner({"phase": ("output", 0, False, 6, False)}))
        manager.start([self.phase("phase", "phase")], execution_id="page-factory")
        render_page = manager.output_page_factory("page-factory", "phase")

        with self.assertRaisesRegex(ValueError, r"max_bytes must be between"):
            render_page(511)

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
        record["phases"][0]["output_generation"] = MAX_PHASE_ATTEMPTS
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
        record["phases"][0]["output_generation"] = 1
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

    def test_cleanup_pending_slots_are_counted_as_active_capacity(self):
        manager = self.manager()
        self.addCleanup(manager.shutdown, 1)

        for index in range(MAX_BACKGROUND_EXECUTIONS):
            execution_id = f"cleanup-pending-{index}"
            manager.create([self.phase("phase", "phase")], execution_id=execution_id)
            future = Future()
            future.set_result(None)
            cancellation_event = execution._BackgroundCancellation("a" * 32)
            cancellation_event.cleanup_pending = True
            manager._background_futures[execution_id] = future
            manager._active_cancellations[execution_id] = cancellation_event

        capacity = manager.capacity()
        self.assertEqual(
            capacity["background_execution_active"], MAX_BACKGROUND_EXECUTIONS
        )
        self.assertEqual(capacity["background_execution_queued"], 0)

        with self.assertRaises(ExecutionBusyError):
            manager.start_background(
                [self.phase("phase", "phase")],
                execution_id="cleanup-pending-extra",
            )
