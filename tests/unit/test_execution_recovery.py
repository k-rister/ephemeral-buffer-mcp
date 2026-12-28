"""Split durable-execution contract tests."""

import errno
import json
import os
import signal
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import ephemeral_buffer_mcp.execution as execution
import ephemeral_buffer_mcp.process_control as process_control
import ephemeral_buffer_mcp.process_tree as process_tree
from ephemeral_buffer_mcp.capture_utils import BoundedCommandResult
from ephemeral_buffer_mcp.execution import (
    MAX_EXECUTION_PHASES,
    PhaseExecutionManager,
)

from tests.unit.execution_test_helpers import ExecutionTestCase, Runner


class TestExecutionRecovery(ExecutionTestCase):
    def test_blocked_recovery_reason_is_stable_public_and_correlated_to_event(self):
        manager = self.manager()
        manager.create([self.phase("blocked", "blocked")], execution_id="reason-code")
        record = manager.get("reason-code")
        phase = record["phases"][0]
        phase["status"] = "started"
        phase["attempts"] = 1
        phase["output_generation"] = 1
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
        failed_phase["output_generation"] = 1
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
        phase["output_generation"] = 1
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
        phase["output_generation"] = 1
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
        phase["output_generation"] = 1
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
        phase["output_generation"] = 1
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
        phase["output_generation"] = 1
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
                phase["output_generation"] = 1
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
