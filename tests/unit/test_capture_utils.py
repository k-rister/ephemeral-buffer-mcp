"""Tests for bounded command-output capture."""

import errno
import math
import os
import shlex
import signal

try:
    import fcntl
except ImportError:
    fcntl = None
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import ephemeral_buffer_mcp.capture_utils as capture_utils
from ephemeral_buffer_mcp.capture_utils import (
    _BoundedCapture,
    _drain_available_output,
    _run_command_bounded,
    _terminate_process_group,
    bound_chunks,
    read_file_bounded,
    run_command_bounded,
)


def _pipe_resize_is_supported(size):
    read_fd, write_fd = os.pipe()
    try:
        fcntl.fcntl(write_fd, fcntl.F_SETPIPE_SZ, size)
    except PermissionError:
        return False
    finally:
        os.close(read_fd)
        os.close(write_fd)
    return True


class TestBoundedCommandCapture(unittest.TestCase):
    def assert_process_is_gone(self, process_id, message):
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if capture_utils._supervisor_process_absent(process_id):
                return
            time.sleep(0.01)
        self.fail(message)

    def test_cleanup_status_attachment_ignores_immutable_exception(self):
        capture_utils._attach_cleanup_status(object(), False)

    def test_empty_and_followup_chunks_update_bounded_capture(self):
        capture = _BoundedCapture(512)

        capture.add(b"")
        capture.add(b"A" * 300)
        capture.add(b"B" * 300)

        output, truncated, total_bytes = capture.finish()

        self.assertTrue(truncated)
        self.assertEqual(total_bytes, 600)
        self.assertLessEqual(len(output.encode("utf-8")), 512)
        self.assertIn("B", output)

    def test_first_truncation_transition_handles_short_tail_chunk(self):
        capture = _BoundedCapture(512)

        capture.add(b"A" * 160)
        capture.add(b"B" * 100)

        self.assertTrue(capture.truncated)
        self.assertEqual(bytes(capture.head), b"A" * 128)
        self.assertEqual(bytes(capture.tail), b"A" * 28 + b"B" * 100)
        self.assertEqual(capture.total_bytes, 260)

    def test_truncation_marker_is_bounded(self):
        capture = _BoundedCapture(512)
        capture.add(b"x" * 300)
        capture.total_bytes = 10**300

        output, truncated, _ = capture.finish()

        self.assertTrue(truncated)
        self.assertLessEqual(len(output.encode("utf-8")), 512)

    def test_truncation_marker_can_be_bounded_to_zero_bytes(self):
        self.assertEqual(_BoundedCapture._truncate_text_to_bytes("text", 0), "")

    def test_oversized_truncation_marker_is_bounded(self):
        capture = _BoundedCapture(512)
        capture.add(b"x" * 300)
        capture.total_bytes = 10**1000

        output, truncated, _ = capture.finish()

        self.assertTrue(truncated)
        self.assertLessEqual(len(output.encode("utf-8")), 512)

    def test_large_output_keeps_head_and_tail(self):
        command = (
            f"{shlex.quote(sys.executable)} -c "
            "\"import sys; sys.stdout.write('HEAD' * 1000); sys.stdout.write('TAIL')\""
        )
        output, exit_code, truncated, original_size, timed_out = run_command_bounded(
            command, None, 1024
        )

        self.assertEqual(exit_code, 0)
        self.assertTrue(truncated)
        self.assertFalse(timed_out)
        self.assertGreater(original_size, len(output.encode("utf-8")))
        self.assertLessEqual(len(output.encode("utf-8")), 1024)
        self.assertIn("output truncated", output)
        self.assertIn("TAIL", output)

    def test_small_output_is_complete(self):
        command = f"{shlex.quote(sys.executable)} -c \"print('complete')\""
        output, exit_code, truncated, original_size, timed_out = run_command_bounded(
            command, None, 1024
        )

        self.assertEqual(exit_code, 0)
        self.assertFalse(truncated)
        self.assertFalse(timed_out)
        self.assertEqual(original_size, len(output.encode("utf-8")))
        self.assertEqual(output, "complete\n")

    def test_process_marker_is_passed_to_child_environment(self):
        command = (
            f"{shlex.quote(sys.executable)} -c "
            "\"import os; print(os.environ['EPHEMERAL_EXECUTION_PROCESS_MARKER'])\""
        )
        output, exit_code, truncated, _original_size, timed_out = run_command_bounded(
            command,
            None,
            1024,
            process_marker="marker-for-recovery",
        )

        self.assertEqual(
            (output, exit_code, truncated, timed_out),
            ("marker-for-recovery\n", 0, False, False),
        )

    def test_supervisor_terminates_detached_descendants(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "detached-pid"
            script = (
                "import subprocess, sys; "
                "child = subprocess.Popen(['setsid', 'sleep', '60'], "
                "stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                "open(sys.argv[1], 'w', encoding='ascii').write(str(child.pid))"
            )
            command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)} {shlex.quote(str(pid_path))}"
            result = run_command_bounded(
                command, None, 1024, process_marker="detached-descendant"
            )
            detached_pid = int(pid_path.read_text(encoding="ascii"))
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                try:
                    os.kill(detached_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.01)
            else:
                self.fail("detached descendant survived supervisor cleanup")
            self.assertTrue(result.cleanup_confirmed)

    def test_supervisor_timeout_waits_for_detached_cleanup_handshake(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "detached-pid"
            child_script = (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "open(sys.argv[1], 'w', encoding='ascii').write(str(__import__('os').getpid())); "
                "time.sleep(60)"
            )
            parent_script = (
                "import subprocess, sys, time; "
                f"subprocess.Popen(['setsid', sys.executable, '-c', {child_script!r}, "
                f"sys.argv[1]], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); "
                "time.sleep(60)"
            )
            command = (
                f"{shlex.quote(sys.executable)} -c {shlex.quote(parent_script)} "
                f"{shlex.quote(str(pid_path))}"
            )

            def wait_for_detached_child(_pid, _process_group_id):
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    if pid_path.exists():
                        return
                    time.sleep(0.01)
                self.fail("detached descendant did not become ready before timeout")

            result = run_command_bounded(
                command,
                None,
                1024,
                timeout_seconds=0.1,
                process_started=wait_for_detached_child,
                process_marker="detached-timeout-handshake",
            )
            detached_pid = int(pid_path.read_text(encoding="ascii"))
            try:
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    try:
                        os.kill(detached_pid, 0)
                    except ProcessLookupError:
                        break
                    time.sleep(0.01)
                else:
                    self.fail("detached descendant survived timeout cleanup")
            finally:
                try:
                    os.kill(detached_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.assertTrue(result.cleanup_confirmed)

    def test_supervised_command_completion_is_separate_from_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "detached-pid"
            child_script = (
                "import pathlib, signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "open(sys.argv[1], 'w', encoding='ascii').write(str(__import__('os').getpid())); "
                "time.sleep(60)"
            )
            parent_script = (
                "import pathlib, subprocess, sys, time; "
                "print('leader output', flush=True); "
                "subprocess.Popen(['setsid', sys.executable, '-c', "
                f"{child_script!r}, sys.argv[1]]); "
                "time.sleep(0.1)"
            )
            command = (
                f"{shlex.quote(sys.executable)} -c {shlex.quote(parent_script)} "
                f"{shlex.quote(str(pid_path))}"
            )

            def wait_for_detached_child(_pid, _process_group_id):
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    if pid_path.exists():
                        return
                    time.sleep(0.01)
                self.fail("detached descendant did not become ready before timeout")

            result = run_command_bounded(
                command,
                None,
                1024,
                timeout_seconds=1.0,
                process_started=wait_for_detached_child,
                process_marker="leader-completion",
            )

            self.assertEqual(result[0], "leader output\n")
            self.assertEqual(result[1], 0)
            self.assertFalse(result[4])
            self.assertTrue(result.cleanup_confirmed)
            self.assert_process_is_gone(
                int(pid_path.read_text(encoding="ascii")),
                "descendant survived supervised cleanup after leader completion",
            )

    def test_supervised_cleanup_and_marker_scan_fail_closed(self):
        self.assertFalse(
            capture_utils._terminate_supervised_process(Mock(pid=None), None, "marker")
        )
        process = Mock(pid=42, returncode=0)
        with (
            patch.object(capture_utils.os, "killpg", side_effect=ProcessLookupError()),
            patch.object(capture_utils, "_marker_processes", return_value=set()),
        ):
            self.assertTrue(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process = Mock(pid=42, returncode=0)
        with (
            patch.object(
                capture_utils.os, "killpg", side_effect=OSError("term failed")
            ),
            patch.object(process, "terminate", side_effect=OSError("fallback failed")),
        ):
            self.assertFalse(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process = Mock(pid=42, returncode=0)
        with (
            patch.object(
                capture_utils.os, "killpg", side_effect=OSError("term failed")
            ),
            patch.object(capture_utils, "_marker_processes", return_value=set()),
        ):
            self.assertTrue(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process = Mock(pid=42, returncode=0)
        process.wait.side_effect = [subprocess.TimeoutExpired("command", 3), None]
        with (
            patch.object(capture_utils.os, "killpg", return_value=None),
            patch.object(capture_utils, "_marker_processes", return_value=set()),
        ):
            self.assertFalse(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process = Mock(pid=42, returncode=0)
        process.wait.side_effect = [subprocess.TimeoutExpired("command", 3), None]
        with (
            patch.object(
                capture_utils.os,
                "killpg",
                side_effect=[None, ProcessLookupError()],
            ),
            patch.object(capture_utils, "_marker_processes", return_value=set()),
        ):
            self.assertFalse(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process = Mock(pid=42, returncode=0)
        process.wait.side_effect = [subprocess.TimeoutExpired("command", 3), None]
        with (
            patch.object(
                capture_utils.os, "killpg", side_effect=[None, OSError("kill failed")]
            ),
            patch.object(process, "kill", side_effect=OSError("fallback failed")),
        ):
            self.assertFalse(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process = Mock(pid=42, returncode=0)
        process.wait.side_effect = [
            subprocess.TimeoutExpired("command", 3),
            subprocess.TimeoutExpired("command", 1),
        ]
        with patch.object(capture_utils.os, "killpg", return_value=None):
            self.assertFalse(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )

    def test_leader_permission_denial_fails_cleanup_closed(self):
        process = Mock(pid=42)
        process.terminate.side_effect = PermissionError("protected leader")
        with patch.object(
            capture_utils.os, "killpg", side_effect=PermissionError("protected group")
        ):
            self.assertFalse(_terminate_process_group(process))
        process.terminate.assert_called_once_with()

        process = Mock(pid=42)
        process.wait.side_effect = subprocess.TimeoutExpired("command", 1)
        process.kill.side_effect = PermissionError("protected leader")
        with patch.object(
            capture_utils.os,
            "killpg",
            side_effect=[None, PermissionError("protected group")],
        ):
            self.assertFalse(_terminate_process_group(process))
        process.kill.assert_called_once_with()

        process = Mock(pid=42)
        process.terminate.side_effect = PermissionError("protected supervisor")
        with patch.object(
            capture_utils.os, "killpg", side_effect=PermissionError("protected group")
        ):
            self.assertFalse(
                capture_utils._terminate_supervised_process(process, 42, "marker")
            )
        process.terminate.assert_called_once_with()

        with patch.object(capture_utils.sys, "platform", "win32"):
            self.assertIsNone(capture_utils._marker_processes("marker"))
        with patch.object(
            capture_utils.os, "listdir", side_effect=OSError("proc missing")
        ):
            self.assertIsNone(capture_utils._marker_processes("marker"))
        stat = type("Stat", (), {"st_uid": 10})()
        with (
            patch.object(
                capture_utils.os, "listdir", return_value=["not-a-pid", "123"]
            ),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(
                capture_utils.os,
                "stat",
                return_value=type("Stat", (), {"st_uid": 11})(),
            ),
        ):
            self.assertEqual(capture_utils._marker_processes("marker"), set())
        with (
            patch.object(capture_utils.os, "listdir", return_value=["123"]),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(capture_utils.os, "stat", side_effect=FileNotFoundError()),
        ):
            self.assertEqual(capture_utils._marker_processes("marker"), set())
        with (
            patch.object(capture_utils.os, "listdir", return_value=["123"]),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(capture_utils.os, "stat", side_effect=OSError("stat failed")),
        ):
            self.assertIsNone(capture_utils._marker_processes("marker"))
        with (
            patch.object(capture_utils.os, "listdir", return_value=["123"]),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(capture_utils.os, "stat", return_value=stat),
            patch.object(
                capture_utils.Path, "read_bytes", side_effect=FileNotFoundError()
            ),
        ):
            self.assertEqual(capture_utils._marker_processes("marker"), set())
        with (
            patch.object(capture_utils.os, "listdir", return_value=["123"]),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(capture_utils.os, "stat", return_value=stat),
            patch.object(
                capture_utils.Path, "read_bytes", side_effect=OSError("read failed")
            ),
        ):
            self.assertIsNone(capture_utils._marker_processes("marker"))
        with (
            patch.object(capture_utils.os, "listdir", return_value=["123", "456"]),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(capture_utils.os, "stat", return_value=stat),
            patch.object(
                capture_utils.Path,
                "read_bytes",
                side_effect=[
                    PermissionError("protected"),
                    b"EPHEMERAL_EXECUTION_PROCESS_MARKER=marker\0",
                ],
            ),
        ):
            self.assertEqual(capture_utils._marker_processes("marker"), {456})
        with (
            patch.object(capture_utils.os, "listdir", return_value=["123"]),
            patch.object(capture_utils.os, "getuid", return_value=10),
            patch.object(capture_utils.os, "stat", return_value=stat),
            patch.object(
                capture_utils.Path,
                "read_bytes",
                return_value=b"EPHEMERAL_EXECUTION_PROCESS_MARKER=marker\0",
            ),
        ):
            self.assertEqual(capture_utils._marker_processes("marker"), {123})

    def test_marker_process_absence_waits_for_proc_settle(self):
        with (
            patch.object(
                capture_utils,
                "_marker_processes",
                side_effect=[{123}, set()],
            ),
            patch.object(
                capture_utils.time,
                "monotonic",
                side_effect=[0, 0.1],
            ),
            patch.object(capture_utils.time, "sleep") as sleep,
        ):
            self.assertTrue(capture_utils._marker_processes_absent("marker"))
        sleep.assert_called_once_with(0.01)

        with (
            patch.object(capture_utils, "_marker_processes", side_effect=[None, set()]),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 0.1]),
            patch.object(capture_utils.time, "sleep") as sleep,
        ):
            self.assertTrue(capture_utils._marker_processes_absent("marker"))
        sleep.assert_called_once_with(0.01)

        with (
            patch.object(capture_utils, "_marker_processes", return_value=None),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 1]),
        ):
            self.assertIsNone(capture_utils._marker_processes_absent("marker"))

        with (
            patch.object(capture_utils, "_marker_processes", return_value={123}),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 1]),
            patch.object(capture_utils.time, "sleep") as sleep,
        ):
            self.assertFalse(capture_utils._marker_processes_absent("marker"))
        sleep.assert_not_called()

    def test_supervisor_helpers_fail_closed_and_reap_descendants(self):
        with patch.object(capture_utils.sys, "platform", "win32"):
            self.assertFalse(capture_utils._enable_subreaper())
        fake_prctl = Mock(return_value=0)
        fake_libc = type("Libc", (), {"prctl": fake_prctl})()
        with (
            patch.object(capture_utils.sys, "platform", "linux"),
            patch.object(capture_utils.ctypes, "CDLL", return_value=fake_libc),
        ):
            self.assertTrue(capture_utils._enable_subreaper())
            fake_prctl.return_value = 1
            self.assertFalse(capture_utils._enable_subreaper())
        with patch.object(
            capture_utils.ctypes, "CDLL", side_effect=AttributeError("missing")
        ):
            self.assertFalse(capture_utils._enable_subreaper())

        with patch.object(
            capture_utils.os, "listdir", side_effect=OSError("proc missing")
        ):
            self.assertIsNone(capture_utils._supervisor_descendants(1))
        stat_lines = {
            1: "1 (root) S 0 0",
            2: "2 (child) S 1 0",
            3: "3 (grandchild) S 2 0",
            4: "4 (short)",
            5: "5 (invalid) S not-an-int",
        }
        with (
            patch.object(
                capture_utils.os,
                "listdir",
                return_value=["not-a-pid", *[str(pid) for pid in stat_lines]],
            ),
            patch.object(
                capture_utils.Path, "read_text", side_effect=list(stat_lines.values())
            ),
        ):
            self.assertEqual(capture_utils._supervisor_descendants(1), {2, 3})

        with patch.object(capture_utils.os, "waitpid", side_effect=[(1, 0), (0, 0)]):
            self.assertFalse(capture_utils._supervisor_reap())
        with patch.object(capture_utils.os, "waitpid", side_effect=ChildProcessError):
            self.assertTrue(capture_utils._supervisor_reap())
        with patch.object(
            capture_utils.os, "waitpid", side_effect=OSError("wait failed")
        ):
            self.assertFalse(capture_utils._supervisor_reap())

        with patch.object(capture_utils, "_supervisor_descendants", return_value=None):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils, "_supervisor_descendants", side_effect=[{2}, set()]
            ),
            patch.object(
                capture_utils,
                "_supervisor_signal_descendants",
                side_effect=[True, True],
            ),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 0.1, 0.2]),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertTrue(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(capture_utils, "_supervisor_descendants", return_value=set()),
            patch.object(capture_utils, "_supervisor_reap", return_value=False),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils, "_supervisor_descendants", side_effect=[{2}, None]
            ),
            patch.object(
                capture_utils, "_supervisor_signal_descendants", return_value=True
            ),
            patch.object(capture_utils.time, "monotonic", return_value=0),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils, "_supervisor_descendants", side_effect=[{2}, None]
            ),
            patch.object(
                capture_utils, "_supervisor_signal_descendants", return_value=True
            ),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 0.1]),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(capture_utils, "_supervisor_descendants", return_value={2}),
            patch.object(
                capture_utils,
                "_supervisor_signal_descendants",
                side_effect=[True, True],
            ),
            patch.object(
                capture_utils.time, "monotonic", side_effect=[0, 0.1, 2, 2, 0.1, 4]
            ),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(capture_utils, "_supervisor_descendants", return_value={2}),
            patch.object(
                capture_utils,
                "_supervisor_signal_descendants",
                side_effect=[True, False, False],
            ),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 2, 2, 4]),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils, "_supervisor_descendants", side_effect=[{2}, None]
            ),
            patch.object(
                capture_utils, "_supervisor_signal_descendants", return_value=True
            ),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 2, 2, 0.1]),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils, "_supervisor_descendants", side_effect=[{2}, None]
            ),
            patch.object(
                capture_utils, "_supervisor_signal_descendants", return_value=False
            ),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils, "_supervisor_descendants", side_effect=[{2}, None]
            ),
            patch.object(
                capture_utils,
                "_supervisor_signal_descendants",
                side_effect=[True, False],
            ),
            patch.object(capture_utils.time, "monotonic", side_effect=[0, 2]),
            patch.object(capture_utils, "_supervisor_reap"),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))

    def test_supervisor_signal_descendants_pins_process_generations(self):
        self.assertTrue(
            capture_utils._supervisor_signal_descendants(set(), signal.SIGTERM)
        )
        with patch.object(capture_utils.os, "pidfd_open", None):
            self.assertFalse(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils, "_supervisor_process_identity", return_value=None
            ),
            patch.object(
                capture_utils, "_supervisor_process_absent", return_value=True
            ),
        ):
            self.assertTrue(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils, "_supervisor_process_identity", return_value=None
            ),
            patch.object(
                capture_utils, "_supervisor_process_absent", return_value=False
            ),
        ):
            self.assertFalse(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        missing = OSError(errno.ESRCH, "gone")
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                return_value=("start", "boot"),
            ),
            patch.object(capture_utils.os, "pidfd_open", side_effect=missing),
        ):
            self.assertTrue(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                return_value=("start", "boot"),
            ),
            patch.object(
                capture_utils.os, "pidfd_open", side_effect=OSError("open failed")
            ),
        ):
            self.assertFalse(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), None, None, None],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(
                capture_utils, "_supervisor_pidfd_terminated", return_value=True
            ),
            patch.object(capture_utils.signal, "pidfd_send_signal") as send,
            patch.object(capture_utils.os, "close"),
        ):
            self.assertTrue(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
            send.assert_not_called()
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), None, None, None],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(
                capture_utils, "_supervisor_pidfd_terminated", return_value=False
            ),
            patch.object(capture_utils.os, "close"),
        ):
            self.assertFalse(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), ("new", "boot")],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(capture_utils.os, "close"),
        ):
            self.assertFalse(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), ("start", "boot")],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(
                capture_utils.signal,
                "pidfd_send_signal",
                side_effect=[ProcessLookupError(), OSError("send failed")],
            ),
            patch.object(capture_utils.os, "close"),
        ):
            self.assertTrue(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), ("start", "boot")],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(
                capture_utils.signal,
                "pidfd_send_signal",
                side_effect=OSError("send failed"),
            ),
            patch.object(
                capture_utils, "_supervisor_pidfd_terminated", return_value=False
            ),
            patch.object(capture_utils.os, "close"),
        ):
            self.assertFalse(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), ("start", "boot")],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(
                capture_utils.signal, "pidfd_send_signal", side_effect=OSError("gone")
            ),
            patch.object(
                capture_utils, "_supervisor_pidfd_terminated", return_value=True
            ),
            patch.object(capture_utils.os, "close"),
        ):
            self.assertTrue(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )

    def test_supervisor_identity_and_pidfd_helpers_fail_closed(self):
        with patch.object(
            capture_utils.Path, "read_text", side_effect=OSError("proc missing")
        ):
            self.assertIsNone(capture_utils._supervisor_process_identity(123))
        with patch.object(capture_utils.Path, "read_text", side_effect=["", "stat"]):
            self.assertIsNone(capture_utils._supervisor_process_identity(123))
        with patch.object(
            capture_utils.Path, "read_text", side_effect=["boot", "1 (name) S"]
        ):
            self.assertIsNone(capture_utils._supervisor_process_identity(123))
        stat_line = "1 (name) S " + " ".join(["0"] * 18 + ["123"])
        with patch.object(
            capture_utils.Path, "read_text", side_effect=["boot", stat_line]
        ):
            self.assertEqual(
                capture_utils._supervisor_process_identity(123), ("123", "boot")
            )
        with patch.object(capture_utils.os, "kill", side_effect=ProcessLookupError()):
            self.assertTrue(capture_utils._supervisor_process_absent(123))
        with (
            patch.object(capture_utils.os, "kill", return_value=None),
            patch.object(
                capture_utils.Path, "read_text", return_value="123 (zombie) Z 0 0"
            ),
        ):
            self.assertTrue(capture_utils._supervisor_process_absent(123))
        with patch.object(
            capture_utils.os, "kill", side_effect=OSError("permission denied")
        ):
            self.assertFalse(capture_utils._supervisor_process_absent(123))
        with (
            patch.object(capture_utils.os, "kill", return_value=None),
            patch.object(
                capture_utils.Path, "read_text", return_value="123 (live) S 0 0"
            ),
        ):
            self.assertFalse(capture_utils._supervisor_process_absent(123))
        with (
            patch.object(capture_utils.os, "kill", return_value=None),
            patch.object(
                capture_utils.Path, "read_text", side_effect=OSError("read failed")
            ),
        ):
            self.assertFalse(capture_utils._supervisor_process_absent(123))
        with patch.object(capture_utils.select, "select", return_value=([9], [], [])):
            self.assertTrue(capture_utils._supervisor_pidfd_terminated(9))
        with patch.object(capture_utils.select, "select", return_value=([], [], [])):
            self.assertFalse(capture_utils._supervisor_pidfd_terminated(9))
        with patch.object(
            capture_utils.select,
            "select",
            side_effect=[OSError("bad fd"), ValueError("bad fd")],
        ):
            self.assertFalse(capture_utils._supervisor_pidfd_terminated(9))
            self.assertFalse(capture_utils._supervisor_pidfd_terminated(9))
        with (
            patch.object(capture_utils, "_supervisor_descendants", return_value={2}),
            patch.object(
                capture_utils, "_supervisor_signal_descendants", return_value=False
            ),
        ):
            self.assertFalse(capture_utils._supervisor_cleanup(1))
        with (
            patch.object(
                capture_utils,
                "_supervisor_process_identity",
                side_effect=[("start", "boot"), ("start", "boot")],
            ),
            patch.object(capture_utils.os, "pidfd_open", return_value=9),
            patch.object(capture_utils.signal, "pidfd_send_signal"),
            patch.object(
                capture_utils.os, "close", side_effect=OSError("close failed")
            ),
        ):
            self.assertTrue(
                capture_utils._supervisor_signal_descendants({123}, signal.SIGTERM)
            )

        with patch.object(capture_utils, "_enable_subreaper", return_value=False):
            self.assertEqual(
                capture_utils._supervisor_main("true"),
                capture_utils._SUPERVISOR_CLEANUP_FAILURE,
            )
        handlers = {}

        def install(signum, handler):
            handlers[signum] = handler

        child = Mock()
        child.wait.return_value = 7
        with (
            patch.object(capture_utils, "_enable_subreaper", return_value=True),
            patch.object(capture_utils.signal, "signal", side_effect=install),
            patch.object(capture_utils.subprocess, "Popen", return_value=child),
            patch.object(capture_utils, "_supervisor_cleanup", return_value=True),
        ):
            self.assertEqual(capture_utils._supervisor_main("true"), 7)
        with (
            patch.object(capture_utils, "_enable_subreaper", return_value=True),
            patch.object(capture_utils.signal, "signal", side_effect=install),
            patch.object(capture_utils.subprocess, "Popen", return_value=child),
            patch.object(capture_utils, "_supervisor_cleanup", return_value=False),
        ):
            self.assertEqual(
                capture_utils._supervisor_main("true"),
                capture_utils._SUPERVISOR_CLEANUP_FAILURE,
            )
        with (
            patch.object(capture_utils, "_enable_subreaper", return_value=True),
            patch.object(capture_utils.signal, "signal", side_effect=install),
            patch.object(
                capture_utils.subprocess, "Popen", side_effect=OSError("launch failed")
            ),
            patch.object(capture_utils, "_supervisor_cleanup", return_value=True),
        ):
            self.assertEqual(
                capture_utils._supervisor_main("true"),
                capture_utils._SUPERVISOR_CLEANUP_FAILURE,
            )
        with (
            patch.object(capture_utils, "_enable_subreaper", return_value=True),
            patch.object(capture_utils.signal, "signal", side_effect=install),
            patch.object(
                capture_utils.subprocess, "Popen", side_effect=OSError("launch failed")
            ),
            patch.object(
                capture_utils,
                "_supervisor_cleanup",
                side_effect=OSError("cleanup failed"),
            ),
        ):
            self.assertEqual(
                capture_utils._supervisor_main("true"),
                capture_utils._SUPERVISOR_CLEANUP_FAILURE,
            )
        with (
            patch.object(capture_utils, "_supervisor_cleanup", return_value=True),
            patch.object(capture_utils.os, "_exit", side_effect=RuntimeError("exited")),
        ):
            with self.assertRaisesRegex(RuntimeError, "exited"):
                handlers[capture_utils.signal.SIGTERM](15, None)

    def test_supervisor_completion_record_is_written_and_parsed(self):
        read_fd, write_fd = os.pipe()
        capture_utils._write_completion_record(write_fd, 7)
        self.assertEqual(capture_utils._read_completion_record(read_fd), 7)
        os.close(read_fd)
        os.close(write_fd)

        read_fd, write_fd = os.pipe()
        os.write(write_fd, b"\x01\x02")
        os.close(write_fd)
        self.assertIsNone(capture_utils._read_completion_record(read_fd))
        os.close(read_fd)

        with patch.object(capture_utils.os, "read", side_effect=OSError("read failed")):
            self.assertIsNone(capture_utils._read_completion_record(9))

        read_fd, write_fd = os.pipe()
        os.close(read_fd)
        capture_utils._write_completion_record(write_fd, -15)
        os.close(write_fd)

    def test_supervisor_main_closes_completion_pipe_and_reports_leader_code(self):
        read_fd, write_fd = os.pipe()
        child = Mock()
        child.wait.return_value = 7
        with (
            patch.object(capture_utils, "_enable_subreaper", return_value=True),
            patch.object(capture_utils.signal, "signal"),
            patch.object(capture_utils.subprocess, "Popen", return_value=child),
            patch.object(capture_utils, "_supervisor_cleanup", return_value=True),
        ):
            self.assertEqual(capture_utils._supervisor_main("true", write_fd), 7)

        self.assertEqual(capture_utils._read_completion_record(read_fd), 7)
        os.close(read_fd)
        with self.assertRaises(OSError):
            os.close(write_fd)

    def test_supervised_completion_record_preserves_command_exit_code(self):
        stream = Mock()
        stream.read1.return_value = b"leader output"
        selector = Mock()
        selector.get_map.side_effect = [
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
        ]
        zero_time_selects = []

        def select(timeout):
            completion_fd = selector.register.call_args_list[-1].args[0]
            if timeout == 0:
                zero_time_selects.append(None)
                if len(zero_time_selects) <= 2:
                    return [(type("Key", (), {"fileobj": stream})(), None)]
                return []
            return [(type("Key", (), {"fileobj": completion_fd})(), None)]

        selector.select.side_effect = select
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.wait.side_effect = [
            subprocess.TimeoutExpired("supervisor", 3),
            0,
        ]
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils._read_completion_record",
                return_value=7,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_supervised_process",
                return_value=True,
            ) as terminate,
            patch(
                "ephemeral_buffer_mcp.capture_utils._marker_processes_absent",
                return_value=True,
            ),
        ):
            result = _run_command_bounded(
                "ignored", None, 1024, timeout_seconds=1, process_marker="completion"
            )

        self.assertEqual(result[0], "leader output")
        self.assertEqual(result[1], 7)
        self.assertFalse(result[4])
        self.assertTrue(result.cleanup_confirmed)
        terminate.assert_called_once_with(process, 123, "completion")

    def test_supervised_drain_deadline_marks_command_timed_out(self):
        stream = Mock()
        stream.read1.return_value = b"leader output"
        selector = Mock()
        selector.get_map.side_effect = [
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
        ]
        zero_time_selects = []

        def select(timeout):
            completion_fd = selector.register.call_args_list[-1].args[0]
            if timeout == 0:
                zero_time_selects.append(None)
                fileobj = completion_fd if len(zero_time_selects) == 1 else stream
                return [(type("Key", (), {"fileobj": fileobj})(), None)]
            return []

        selector.select.side_effect = select
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.wait.return_value = 0
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0.05, 0.1],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._read_completion_record",
                return_value=7,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_supervised_process",
                return_value=True,
            ) as terminate,
            patch(
                "ephemeral_buffer_mcp.capture_utils._marker_processes_absent",
                return_value=True,
            ),
        ):
            result = _run_command_bounded(
                "ignored", None, 1024, timeout_seconds=0.1, process_marker="completion"
            )

        self.assertEqual(result[0], "leader output")
        self.assertEqual(result[1], 124)
        self.assertTrue(result[4])
        self.assertTrue(result.cleanup_confirmed)
        terminate.assert_called_once_with(process, 123, "completion")

    def test_supervised_completion_before_deadline_prevents_timeout_race(self):
        stream = Mock()
        stream.read1.return_value = b"leader output"
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {"stdout": object()}, {}]
        zero_time_selects = []

        def select(timeout):
            completion_fd = selector.register.call_args_list[-1].args[0]
            if timeout == 0:
                zero_time_selects.append(None)
                if len(zero_time_selects) == 2:
                    return [(type("Key", (), {"fileobj": completion_fd})(), None)]
                return []
            return [(type("Key", (), {"fileobj": stream})(), None)]

        selector.select.side_effect = select
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.wait.return_value = 0
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0.1],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._read_completion_record",
                return_value=7,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_supervised_process",
                return_value=True,
            ) as terminate,
            patch(
                "ephemeral_buffer_mcp.capture_utils._marker_processes_absent",
                return_value=True,
            ),
        ):
            result = _run_command_bounded(
                "ignored",
                None,
                1024,
                timeout_seconds=1,
                process_marker="completion-race",
            )

        self.assertEqual(result[0], "leader output")
        self.assertEqual(result[1], 7)
        self.assertFalse(result[4])
        self.assertTrue(result.cleanup_confirmed)
        terminate.assert_not_called()

    def test_invalid_supervised_completion_record_fails_cleanup(self):
        selector = Mock()
        selector.get_map.return_value = {"stdout": object()}

        def select(_timeout):
            completion_fd = selector.register.call_args_list[-1].args[0]
            return [(type("Key", (), {"fileobj": completion_fd})(), None)]

        selector.select.side_effect = select
        process = Mock(stdout=Mock(), returncode=0, pid=123)
        process.wait.return_value = 0
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils._read_completion_record",
                return_value=None,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_supervised_process",
                return_value=True,
            ) as terminate,
            patch(
                "ephemeral_buffer_mcp.capture_utils._marker_processes_absent",
                return_value=True,
            ),
        ):
            result = _run_command_bounded(
                "ignored", None, 1024, timeout_seconds=1, process_marker="completion"
            )

        self.assertEqual(result[1], capture_utils._SUPERVISOR_CLEANUP_FAILURE)
        self.assertFalse(result[4])
        self.assertFalse(result.cleanup_confirmed)
        terminate.assert_called_once_with(process, 123, "completion")

    def test_supervised_pipe_ends_close_on_launch_and_selector_failures(self):
        original_pipe = os.pipe
        created_pipes = []

        def tracked_pipe():
            pipe = original_pipe()
            created_pipes.append(pipe)
            return pipe

        process = Mock(stdout=Mock(), returncode=130, pid=123)
        process.wait.return_value = 0
        with (
            patch.object(capture_utils.os, "pipe", side_effect=tracked_pipe),
            patch.object(
                capture_utils.subprocess, "Popen", side_effect=OSError("launch failed")
            ),
        ):
            with self.assertRaisesRegex(OSError, "launch failed"):
                _run_command_bounded(
                    "ignored",
                    None,
                    1024,
                    timeout_seconds=1,
                    process_marker="launch-failure",
                )

        read_fd, write_fd = created_pipes.pop()
        with self.assertRaises(OSError):
            os.close(read_fd)

        with self.assertRaises(OSError):
            os.close(write_fd)

        with (
            patch.object(capture_utils.os, "pipe", side_effect=tracked_pipe),
            patch.object(capture_utils.subprocess, "Popen", return_value=process),
            patch.object(
                capture_utils.selectors,
                "DefaultSelector",
                side_effect=KeyboardInterrupt,
            ),
            patch.object(
                capture_utils, "_terminate_supervised_process", return_value=True
            ),
        ):
            with self.assertRaises(KeyboardInterrupt):
                _run_command_bounded(
                    "ignored",
                    None,
                    1024,
                    timeout_seconds=1,
                    process_marker="selector-failure",
                )

        read_fd, write_fd = created_pipes.pop()
        with self.assertRaises(OSError):
            os.close(read_fd)
        with self.assertRaises(OSError):
            os.close(write_fd)

    def test_supervisor_main_closes_completion_pipe_when_subreaper_setup_fails(self):
        read_fd, write_fd = os.pipe()
        with patch.object(capture_utils, "_enable_subreaper", return_value=False):
            self.assertEqual(
                capture_utils._supervisor_main("true", write_fd),
                capture_utils._SUPERVISOR_CLEANUP_FAILURE,
            )

        with self.assertRaises(OSError):
            os.close(write_fd)
        os.close(read_fd)

    def test_supervised_pipe_read_end_closes_after_callback_failure(self):
        original_pipe = os.pipe
        created_pipes = []

        def tracked_pipe():
            pipe = original_pipe()
            created_pipes.append(pipe)
            return pipe

        process = Mock(stdout=Mock(), returncode=130, pid=123)
        process.wait.return_value = 0

        def fail(_process_id, _process_group_id):
            raise RuntimeError("callback failed")

        with (
            patch.object(capture_utils.os, "pipe", side_effect=tracked_pipe),
            patch.object(capture_utils.subprocess, "Popen", return_value=process),
            patch.object(
                capture_utils, "_terminate_supervised_process", return_value=True
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "callback failed"):
                _run_command_bounded(
                    "ignored",
                    None,
                    1024,
                    timeout_seconds=1,
                    process_started=fail,
                    process_marker="callback-failure",
                )

        read_fd, _write_fd = created_pipes.pop()
        with self.assertRaises(OSError):
            os.close(read_fd)

    def test_process_started_callback_receives_process_identity(self):
        identities = []
        result = run_command_bounded(
            "true",
            None,
            1024,
            process_started=lambda process_id, process_group_id: identities.append(
                (process_id, process_group_id)
            ),
        )
        self.assertEqual(result[1], 0)
        self.assertEqual(len(identities), 1)
        self.assertGreater(identities[0][0], 0)
        self.assertGreater(identities[0][1], 0)

    def test_process_started_callback_failure_terminates_process(self):
        process_ids = []

        def fail(process_id, _process_group_id):
            process_ids.append(process_id)
            raise RuntimeError("cannot persist process identity")

        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "cannot persist"):
            run_command_bounded(
                f'{shlex.quote(sys.executable)} -c "import time; time.sleep(5)"',
                None,
                1024,
                process_started=fail,
            )
        self.assertLess(time.monotonic() - started, 3)
        self.assertEqual(len(process_ids), 1)
        self.assert_process_is_gone(
            process_ids[0],
            "process survived a process_started callback failure",
        )

    def test_early_eof_waits_for_process_within_deadline(self):
        script = "import os, time; os.close(1); time.sleep(0.2)"
        command = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(script)}"

        output, exit_code, truncated, original_size, timed_out = run_command_bounded(
            command, None, 1024, timeout_seconds=5
        )

        self.assertEqual(
            (output, exit_code, truncated, original_size, timed_out),
            ("", 0, False, 0, False),
        )

    def test_early_eof_without_deadline_does_not_invent_timeout(self):
        script = "import os, time; os.close(1); time.sleep(0.2)"
        command = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(script)}"

        output, exit_code, truncated, original_size, timed_out = run_command_bounded(
            command, None, 1024
        )

        self.assertEqual(
            (output, exit_code, truncated, original_size, timed_out),
            ("", 0, False, 0, False),
        )

    def test_early_eof_still_honors_expired_deadline(self):
        script = "import os, time; os.close(1); time.sleep(2)"
        command = f"exec {shlex.quote(sys.executable)} -c {shlex.quote(script)}"

        output, exit_code, truncated, original_size, timed_out = run_command_bounded(
            command, None, 1024, timeout_seconds=0.1
        )

        self.assertEqual(
            (output, exit_code, truncated, original_size, timed_out),
            ("", 124, False, 0, True),
        )

    def test_post_eof_wait_timeout_uses_timeout_cleanup(self):
        class FakeStream:
            def read1(self, _size):
                return b""

            def close(self):
                pass

        stream = FakeStream()

        class FakeSelector:
            def __init__(self):
                self.active = True

            def register(self, _stream, _event):
                pass

            def get_map(self):
                return {"stdout": object()} if self.active else {}

            def select(self, _timeout):
                return [(type("Key", (), {"fileobj": stream})(), None)]

            def unregister(self, _stream):
                self.active = False

            def close(self):
                pass

        class FakeProcess:
            stdout = stream
            returncode = 0

            def poll(self):
                return None

            def __init__(self):
                self.wait_calls = 0

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.wait_calls == 1:
                    raise subprocess.TimeoutExpired("ignored", timeout)

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=FakeSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 0],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group"
            ) as terminate,
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=1)

        self.assertEqual(result[1], 124)
        self.assertTrue(result[4])
        terminate.assert_called_once_with(process)

    def test_direct_final_wait_rechecks_leader_before_timeout(self):
        stream = Mock()
        stream.read1.return_value = b"leader output"
        selector = Mock()
        selector.get_map.side_effect = [
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
        ]
        selector.select.side_effect = [
            [],
            [(type("Key", (), {"fileobj": stream})(), None)],
            [],
        ]
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.side_effect = [None, 0]
        process.wait.return_value = 0

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 0.05, 0.05],
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ) as terminate,
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=0.1)

        self.assertEqual(result[0], "leader output")
        self.assertEqual(result[1], 0)
        self.assertFalse(result[4])
        self.assertTrue(result.cleanup_confirmed)
        terminate.assert_called_once_with(process, 123)

    def test_direct_drain_deadline_marks_command_timed_out(self):
        stream = Mock()
        stream.read1.return_value = b"leader output"
        selector = Mock()
        selector.get_map.side_effect = [
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
        ]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = 0
        process.wait.return_value = 0

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0.05, 0.1],
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ) as terminate,
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=0.1)

        self.assertEqual(result[0], "leader output")
        self.assertEqual(result[1], 124)
        self.assertTrue(result[4])
        self.assertTrue(result.cleanup_confirmed)
        terminate.assert_called_once_with(process, 123)

    def test_direct_leader_poll_completes_before_output_eof(self):
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = []
        process = Mock(stdout=Mock(), returncode=0, pid=123)
        process.poll.return_value = 0
        process.wait.return_value = 0

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.time.monotonic", return_value=0),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=1)

        self.assertEqual(result[1], 0)
        self.assertFalse(result[4])
        self.assertTrue(result.cleanup_confirmed)

    def test_timeout_cleanup_failure_is_raised_without_prior_error(self):
        class FakeSelector:
            def register(self, _stream, _event):
                pass

            def get_map(self):
                return {"stdout": object()}

            def select(self, _timeout):
                return []

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            stdout = FakeStream()
            returncode = 0

            def poll(self):
                return None

            def wait(self, timeout=None):
                return None

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=FakeSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 2],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                side_effect=RuntimeError("cleanup failed"),
            ) as terminate,
        ):
            with self.assertRaisesRegex(RuntimeError, "cleanup failed") as raised:
                _run_command_bounded("ignored", None, 1024, timeout_seconds=1)

        terminate.assert_called_once_with(process)
        self.assertFalse(raised.exception.cleanup_confirmed)

    def test_command_timeout_terminates_process_group(self):
        command = f"{shlex.quote(sys.executable)} -c \"import time; print('started', flush=True); time.sleep(10)\""
        with self.assertLogs("ephemeral_buffer.capture", level="WARNING") as events:
            output, exit_code, truncated, original_size, timed_out = (
                run_command_bounded(command, None, 1024, timeout_seconds=0.1)
            )

        self.assertEqual(exit_code, 124)
        self.assertTrue(timed_out)
        self.assertIn("started", output)
        self.assertFalse(truncated)
        self.assertGreater(original_size, 0)
        self.assertTrue(any("command_timeout" in event for event in events.output))
        self.assertTrue(all(command not in event for event in events.output))

    def test_leader_completion_cleans_descendant_and_preserves_output(self):
        with tempfile.TemporaryDirectory() as directory:
            pid_path = Path(directory) / "descendant-pid"
            child_script = (
                "import os, sys, time\n"
                "temporary_path = sys.argv[1] + '.tmp'\n"
                "with open(temporary_path, 'w', encoding='ascii') as pid_file:\n"
                "    pid_file.write(str(os.getpid()))\n"
                "os.replace(temporary_path, sys.argv[1])\n"
                "os.write(int(sys.argv[2]), b'R')\n"
                "time.sleep(10)\n"
            )
            parent_script = (
                "import os, subprocess, sys\n"
                f"pid_path = {str(pid_path)!r}\n"
                "read_fd, write_fd = os.pipe()\n"
                "subprocess.Popen(\n"
                "    [sys.executable, '-c', "
                f"{child_script!r}, pid_path, str(write_fd)],\n"
                "    pass_fds=(write_fd,),\n"
                ")\n"
                "os.close(write_fd)\n"
                "if os.read(read_fd, 1) != b'R':\n"
                "    raise RuntimeError('descendant readiness signal missing')\n"
                "os.close(read_fd)\n"
                "print('leader-output', flush=True)\n"
            )
            command = f"{shlex.quote(sys.executable)} -c {shlex.quote(parent_script)}"
            started = time.monotonic()
            result = run_command_bounded(command, None, 1024, timeout_seconds=15)
            output, exit_code, _truncated, _, timed_out = result

            self.assertLess(time.monotonic() - started, 30)
            self.assertEqual(output, "leader-output\n")
            self.assertEqual(exit_code, 0)
            self.assertFalse(timed_out)
            self.assertTrue(result.cleanup_confirmed)
            self.assertTrue(pid_path.is_file(), "descendant did not record its pid")
            descendant_pid = int(pid_path.read_text(encoding="ascii"))
            self.assert_process_is_gone(
                descendant_pid,
                "descendant survived timeout process-group cleanup",
            )

    @unittest.skipUnless(
        sys.platform.startswith("linux")
        and hasattr(fcntl, "F_SETPIPE_SZ")
        and _pipe_resize_is_supported(262144),
        "Linux pipe resizing is required",
    )
    def test_leader_completion_drains_all_output_from_enlarged_pipe(self):
        script = (
            "import fcntl, sys\n"
            "fcntl.fcntl(sys.stdout.fileno(), fcntl.F_SETPIPE_SZ, 262144)\n"
            "sys.stdout.buffer.write(b'x' * 200000)\n"
        )
        command = f"{shlex.quote(sys.executable)} -c {shlex.quote(script)}"

        result = run_command_bounded(
            command,
            None,
            262144,
            timeout_seconds=5,
        )
        output, exit_code, truncated, original_size, timed_out = result

        self.assertEqual(exit_code, 0)
        self.assertFalse(timed_out)
        self.assertFalse(truncated)
        self.assertEqual(original_size, 200000)
        self.assertEqual(output, "x" * 200000)
        self.assertTrue(result.cleanup_confirmed)

    @unittest.skipUnless(
        sys.platform.startswith("linux") and hasattr(fcntl, "F_SETPIPE_SZ"),
        "Linux pipe resizing is required",
    )
    def test_pipe_resize_preflight_only_skips_permission_errors_and_closes_descriptors(
        self,
    ):
        read_fd, write_fd = object(), object()

        with (
            patch.object(os, "pipe", return_value=(read_fd, write_fd)),
            patch("fcntl.fcntl", side_effect=PermissionError),
            patch.object(os, "close") as close,
        ):
            supported = _pipe_resize_is_supported(262144)

        self.assertFalse(supported)
        self.assertEqual(close.call_args_list, [call(read_fd), call(write_fd)])

    def test_timeout_must_be_finite_and_positive(self):
        for timeout in (math.nan, math.inf, -math.inf, 0, -1):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(
                    ValueError,
                    "timeout_seconds must be a finite positive number",
                ):
                    run_command_bounded("true", None, 1024, timeout_seconds=timeout)

    def test_leader_output_drain_is_bounded(self):
        class FakeStream:
            def __init__(self):
                self.chunks = [b"first ", b"second ", b"third", b""]

            def read1(self, _size):
                return self.chunks.pop(0)

        stream = FakeStream()
        event = type("Key", (), {"fileobj": stream})()

        selector = Mock()
        selector.get_map.side_effect = [
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
            {},
        ]
        selector.select.side_effect = [
            [(event, None)],
            [(event, None)],
            [(event, None)],
            [(event, None)],
        ]
        capture = _BoundedCapture(1024)

        cleanup_required, timed_out = _drain_available_output(selector, capture, None)

        self.assertFalse(cleanup_required)
        self.assertFalse(timed_out)
        self.assertEqual(selector.select.call_count, 4)
        selector.unregister.assert_called_once_with(stream)
        self.assertEqual(capture.finish()[0], "first second third")

    def test_leader_output_drain_reads_all_immediately_available_chunks(self):
        stream = Mock()
        stream.read1.side_effect = [b"a" * 65536, b"b" * 65536, b"c" * 65536, b""]
        event = type("Key", (), {"fileobj": stream})()
        selector = Mock()
        selector.get_map.side_effect = [
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
            {"stdout": object()},
            {},
        ]
        selector.select.side_effect = [
            [(event, None)],
            [(event, None)],
            [(event, None)],
            [(event, None)],
        ]
        capture = _BoundedCapture(262144)

        cleanup_required, timed_out = _drain_available_output(selector, capture, None)

        self.assertFalse(cleanup_required)
        self.assertFalse(timed_out)
        self.assertEqual(selector.select.call_count, 4)
        selector.unregister.assert_called_once_with(stream)
        output, truncated, original_size = capture.finish()
        self.assertEqual(len(output), 196608)
        self.assertEqual(output, "a" * 65536 + "b" * 65536 + "c" * 65536)
        self.assertFalse(truncated)
        self.assertEqual(original_size, 196608)

    def test_leader_output_drain_stops_at_deadline(self):
        stream = Mock()
        stream.read1.return_value = b"leader output"
        selector = Mock()
        selector.get_map.return_value = {"stdout": object()}
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]

        with patch("ephemeral_buffer_mcp.capture_utils.time.monotonic") as monotonic:
            monotonic.side_effect = [9.9, 10.0]
            cleanup_required, timed_out = _drain_available_output(
                selector, _BoundedCapture(1024), 10.0
            )

        self.assertTrue(cleanup_required)
        self.assertTrue(timed_out)
        self.assertEqual(selector.select.call_count, 1)
        self.assertEqual(stream.read1.call_count, 1)

    def test_leader_output_drain_without_ready_output_requires_cleanup(self):
        selector = Mock()
        selector.get_map.return_value = {"stdout": object()}
        selector.select.return_value = []

        cleanup_required, timed_out = _drain_available_output(
            selector, _BoundedCapture(1024), None
        )

        self.assertTrue(cleanup_required)
        self.assertFalse(timed_out)
        selector.select.assert_called_once_with(0)

    def test_leader_output_drain_unregisters_closed_stream(self):
        stream = Mock()
        stream.read1.return_value = b""
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]

        cleanup_required, timed_out = _drain_available_output(
            selector, _BoundedCapture(1024), None
        )

        self.assertFalse(cleanup_required)
        self.assertFalse(timed_out)
        selector.unregister.assert_called_once_with(stream)

    def test_selector_timeout_marks_command_timed_out(self):
        class FakeSelector:
            def register(self, _stream, _event):
                pass

            def get_map(self):
                return {"stdout": object()}

            def select(self, _timeout):
                return []

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            stdout = FakeStream()
            returncode = 0

            def poll(self):
                return None

            def wait(self, timeout=None):
                return None

            def kill(self):
                pass

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=FakeSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=FakeProcess(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 2],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=False,
            ) as terminate,
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=1)

        self.assertEqual(result[1], 125)
        self.assertTrue(result[4])
        self.assertFalse(result.cleanup_confirmed)
        terminate.assert_called_once()

    def test_timeout_final_leader_kill_permission_denial_returns_bounded_status(self):
        class FakeSelector:
            def register(self, _stream, _event):
                pass

            def get_map(self):
                return {"stdout": object()}

            def select(self, _timeout):
                return []

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            stdout = FakeStream()
            returncode = 0

            def poll(self):
                return None

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("ignored", timeout)

            def kill(self):
                raise PermissionError("protected leader")

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=FakeSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 2],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=False,
            ),
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=1)

        self.assertEqual(result[1], 125)
        self.assertTrue(result[4])
        self.assertFalse(result.cleanup_confirmed)

    def test_delayed_leader_kill_permission_denial_fails_cleanup_closed(self):
        process = Mock(pid=42)
        process.wait.side_effect = subprocess.TimeoutExpired("command", 1)
        process.kill.side_effect = PermissionError("protected leader")
        with patch.object(
            capture_utils.os,
            "killpg",
            side_effect=[None, None],
        ) as killpg:
            self.assertFalse(_terminate_process_group(process))

        self.assertEqual(killpg.call_count, 2)
        process.kill.assert_called_once_with()

    def test_cancellation_during_selector_poll_terminates_the_command(self):
        stream = Mock()
        selector = Mock()
        selector.get_map.return_value = {"stdout": object()}
        selector.select.return_value = []
        cancellation_event = Mock()
        cancellation_event.is_set.side_effect = [False, True]
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        process.wait.return_value = 0

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ) as terminate,
        ):
            result = _run_command_bounded(
                "ignored",
                None,
                1024,
                None,
                cancellation_event=cancellation_event,
            )

        self.assertTrue(result.cancelled)
        self.assertFalse(result[4])
        self.assertEqual(result[1], 130)
        terminate.assert_called_once_with(process, 123)

    def test_cancellation_aware_selector_honors_expired_deadline(self):
        stream = Mock()
        selector = Mock()
        selector.get_map.return_value = {"stdout": object()}
        selector.select.return_value = []
        cancellation_event = Mock()
        cancellation_event.is_set.return_value = False
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        process.wait.return_value = 0

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 2],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ),
        ):
            result = _run_command_bounded(
                "ignored",
                None,
                1024,
                timeout_seconds=1,
                cancellation_event=cancellation_event,
            )

        self.assertTrue(result[4])
        self.assertFalse(result.cancelled)

    def test_post_eof_wait_honors_cancellation_and_timeout(self):
        stream = Mock()
        stream.read1.return_value = b""
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]
        selector.unregister.return_value = None
        cancellation_event = Mock()
        cancellation_event.is_set.side_effect = [False, False, True]
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        process.wait.side_effect = [
            subprocess.TimeoutExpired("ignored", 0.1),
            0,
        ]

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=123),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ) as terminate,
        ):
            cancelled = _run_command_bounded(
                "ignored",
                None,
                1024,
                None,
                cancellation_event=cancellation_event,
            )

        self.assertTrue(cancelled.cancelled)
        self.assertEqual(cancelled[1], 130)
        terminate.assert_called_once_with(process, 123)

        stream = Mock()
        stream.read1.return_value = b""
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]
        selector.unregister.return_value = None
        cancellation_event = Mock()
        cancellation_event.is_set.return_value = False
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        process.wait.side_effect = [
            subprocess.TimeoutExpired("ignored", 0.05),
            0,
            0,
        ]
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.time.monotonic", return_value=0),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ),
        ):
            completed = _run_command_bounded(
                "ignored",
                None,
                1024,
                timeout_seconds=0.05,
                cancellation_event=cancellation_event,
            )

        self.assertFalse(completed[4])
        self.assertFalse(completed.cancelled)

        stream = Mock()
        stream.read1.return_value = b""
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]
        selector.unregister.return_value = None
        cancellation_event = Mock()
        cancellation_event.is_set.return_value = False
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        process.wait.return_value = 0
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ),
        ):
            completed = _run_command_bounded(
                "ignored",
                None,
                1024,
                None,
                cancellation_event=cancellation_event,
            )
        self.assertFalse(completed[4])
        self.assertFalse(completed.cancelled)

        stream = Mock()
        stream.read1.return_value = b""
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]
        selector.unregister.return_value = None
        cancellation_event = Mock()
        cancellation_event.is_set.return_value = False
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        process.wait.return_value = 0
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=[0, 0, 1],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ),
        ):
            expired = _run_command_bounded(
                "ignored",
                None,
                1024,
                0.05,
                cancellation_event=cancellation_event,
            )
        self.assertTrue(expired[4])
        self.assertFalse(expired.cancelled)

    def test_post_eof_wait_checks_fresh_deadline_after_timeout(self):
        stream = Mock()
        stream.read1.return_value = b""
        selector = Mock()
        selector.get_map.side_effect = [{"stdout": object()}, {}]
        selector.select.return_value = [(type("Key", (), {"fileobj": stream})(), None)]
        selector.unregister.return_value = None
        cancellation_event = Mock()
        cancellation_event.is_set.return_value = False
        process = Mock(stdout=stream, returncode=0, pid=123)
        process.poll.return_value = None
        clock = [0.0]
        wait_calls = []

        def wait(timeout=None):
            wait_calls.append(timeout)
            if len(wait_calls) == 1:
                clock[0] = 0.05
                raise subprocess.TimeoutExpired("ignored", timeout)
            return 0

        process.wait.side_effect = wait
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=selector,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic",
                side_effect=lambda: clock[0],
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=True,
            ),
        ):
            timed_out = _run_command_bounded(
                "ignored",
                None,
                1024,
                timeout_seconds=0.05,
                cancellation_event=cancellation_event,
            )

        self.assertTrue(timed_out[4])
        self.assertEqual(timed_out[1], 124)
        self.assertEqual(len(wait_calls), 2)

    def test_keyboard_interrupt_terminates_the_process_group(self):
        class InterruptingSelector:
            def register(self, _stream, _event):
                pass

            def get_map(self):
                return {"stdout": object()}

            def select(self, _timeout):
                raise KeyboardInterrupt

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            pid = 42
            stdout = FakeStream()
            returncode = 130

            def poll(self):
                return None

            def wait(self, timeout=None):
                return None

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=InterruptingSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=42),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                return_value=False,
            ) as terminate,
        ):
            with self.assertRaises(KeyboardInterrupt) as raised:
                _run_command_bounded("ignored", None, 1024, timeout_seconds=None)
        terminate.assert_called_once_with(process, 42)
        self.assertFalse(raised.exception.cleanup_confirmed)

    def test_selector_construction_failure_terminates_the_process_group(self):
        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            pid = 42
            stdout = FakeStream()
            returncode = 130

            def poll(self):
                return None

            def wait(self, timeout=None):
                pass

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                side_effect=KeyboardInterrupt,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=42),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group"
            ) as terminate,
        ):
            with self.assertRaises(KeyboardInterrupt):
                _run_command_bounded("ignored", None, 1024, timeout_seconds=None)
        terminate.assert_called_once_with(process, 42)

    def test_cleanup_failure_is_attached_to_original_interrupt(self):
        class InterruptingSelector:
            def register(self, _stream, _event):
                raise KeyboardInterrupt

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            pid = 42
            stdout = FakeStream()
            returncode = 130

            def poll(self):
                return None

            def wait(self, timeout=None):
                pass

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=InterruptingSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=42),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                side_effect=RuntimeError("cleanup failed"),
            ) as terminate,
        ):
            with self.assertRaises(KeyboardInterrupt) as raised:
                _run_command_bounded("ignored", None, 1024, timeout_seconds=None)
        terminate.assert_called_once_with(process, 42)
        self.assertFalse(raised.exception.cleanup_confirmed)

    def test_process_start_cleanup_failure_is_attached_to_callback_error(self):
        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            pid = 42
            stdout = FakeStream()

            def poll(self):
                return None

        process = FakeProcess()

        def fail(*_identity):
            raise RuntimeError("checkpoint failed")

        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=42),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group",
                side_effect=RuntimeError("cleanup failed"),
            ) as terminate,
        ):
            with self.assertRaisesRegex(RuntimeError, "checkpoint failed") as raised:
                _run_command_bounded(
                    "ignored", None, 1024, timeout_seconds=None, process_started=fail
                )
        terminate.assert_called_once_with(process, 42)
        self.assertFalse(raised.exception.cleanup_confirmed)

    def test_selector_registration_failure_terminates_the_process_group(self):
        class FailingSelector:
            def register(self, _stream, _event):
                raise RuntimeError("selector unavailable")

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            pid = 42
            stdout = FakeStream()
            returncode = 1

            def poll(self):
                return None

            def wait(self, timeout=None):
                pass

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=FailingSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch("ephemeral_buffer_mcp.capture_utils.os.getpgid", return_value=42),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group"
            ) as terminate,
        ):
            with self.assertRaisesRegex(RuntimeError, "selector unavailable"):
                _run_command_bounded("ignored", None, 1024, timeout_seconds=None)
        terminate.assert_called_once_with(process, 42)

    def test_expired_deadline_and_wait_timeout_force_cleanup(self):
        class FakeSelector:
            def register(self, _stream, _event):
                pass

            def get_map(self):
                return {"stdout": object()}

            def select(self, _timeout):
                self.fail("expired deadline should not poll the selector")

            def close(self):
                pass

        class FakeStream:
            def close(self):
                pass

        class FakeProcess:
            stdout = FakeStream()
            returncode = 0

            def poll(self):
                return None

            def __init__(self):
                self.wait_calls = 0
                self.killed = False

            def wait(self, timeout=None):
                self.wait_calls += 1
                if timeout is not None:
                    raise subprocess.TimeoutExpired("ignored", timeout)

            def kill(self):
                self.killed = True

        process = FakeProcess()
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.selectors.DefaultSelector",
                return_value=FakeSelector(),
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.subprocess.Popen",
                return_value=process,
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils.time.monotonic", side_effect=[0, 2]
            ),
            patch(
                "ephemeral_buffer_mcp.capture_utils._terminate_process_group"
            ) as terminate,
        ):
            result = _run_command_bounded("ignored", None, 1024, timeout_seconds=1)

        self.assertEqual(result[1], 124)
        self.assertTrue(result[4])
        self.assertEqual(process.wait_calls, 2)
        self.assertTrue(process.killed)
        terminate.assert_called_once_with(process)

    def test_process_group_cleanup_falls_back_to_process_methods(self):
        class FakeProcess:
            pid = 42

            def __init__(self):
                self.terminated = False
                self.killed = False
                self.wait_calls = 0

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.killed = True

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.wait_calls == 1:
                    raise subprocess.TimeoutExpired("ignored", timeout)

        process = FakeProcess()
        with patch(
            "ephemeral_buffer_mcp.capture_utils.os.killpg",
            side_effect=OSError("unavailable"),
        ):
            _terminate_process_group(process)

        self.assertTrue(process.terminated)
        self.assertTrue(process.killed)

    def test_process_group_cleanup_uses_group_termination_when_available(self):
        process = type(
            "Process", (), {"pid": 42, "wait": lambda _self, timeout=None: None}
        )()

        with patch(
            "ephemeral_buffer_mcp.capture_utils.os.killpg",
            side_effect=[None, None, ProcessLookupError()],
        ) as killpg:
            self.assertTrue(_terminate_process_group(process))

        self.assertEqual(killpg.call_count, 3)
        self.assertEqual(killpg.call_args_list[0].args, (42, 15))

    def test_process_group_cleanup_accepts_missing_group_after_unreaped_wait(self):
        class UnreapedProcess:
            pid = 42

            def wait(self, timeout=None):
                raise subprocess.TimeoutExpired("ignored", timeout)

        process = UnreapedProcess()
        with patch(
            "ephemeral_buffer_mcp.capture_utils.os.killpg",
            side_effect=[None, ProcessLookupError()],
        ) as killpg:
            self.assertTrue(_terminate_process_group(process))
        self.assertEqual(killpg.call_count, 2)

    def test_process_group_cleanup_escalates_to_group_kill_after_wait_timeout(self):
        class SlowProcess:
            pid = 42

            def __init__(self):
                self.wait_calls = 0

            def wait(self, timeout=None):
                self.wait_calls += 1
                if self.wait_calls == 1:
                    raise subprocess.TimeoutExpired("ignored", timeout)

            def kill(self):
                self.killed = True

        process = SlowProcess()
        with patch(
            "ephemeral_buffer_mcp.capture_utils.os.killpg",
            side_effect=[None, None, ProcessLookupError()],
        ) as killpg:
            self.assertTrue(_terminate_process_group(process))

        self.assertEqual(killpg.call_count, 3)
        self.assertEqual(killpg.call_args_list[1].args, (42, 9))
        self.assertGreaterEqual(process.wait_calls, 2)

    def test_process_group_cleanup_retries_post_kill_probe(self):
        process = Mock(pid=42)
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.os.killpg",
                side_effect=[None, None, None, None, ProcessLookupError()],
            ) as killpg,
            patch("ephemeral_buffer_mcp.capture_utils.time.sleep") as sleep,
            patch.object(
                capture_utils,
                "_process_group_has_live_members",
                return_value=True,
            ),
        ):
            self.assertTrue(_terminate_process_group(process))

        self.assertEqual(killpg.call_count, 5)
        self.assertEqual(sleep.call_count, 2)

    def test_process_group_cleanup_treats_zombie_only_group_as_absent(self):
        process = Mock(pid=42)
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.os.killpg",
                return_value=None,
            ) as killpg,
            patch.object(
                capture_utils,
                "_process_group_has_live_members",
                return_value=False,
            ),
        ):
            self.assertTrue(_terminate_process_group(process))

        self.assertEqual(killpg.call_count, 3)

    def test_process_group_cleanup_reports_unconfirmed_after_probe_grace(self):
        process = Mock(pid=42)
        with (
            patch(
                "ephemeral_buffer_mcp.capture_utils.os.killpg", return_value=None
            ) as killpg,
            patch("ephemeral_buffer_mcp.capture_utils.time.sleep") as sleep,
            patch.object(
                capture_utils,
                "_process_group_has_live_members",
                return_value=True,
            ),
        ):
            self.assertFalse(_terminate_process_group(process))

        self.assertEqual(
            killpg.call_count, 2 + capture_utils._PROCESS_GROUP_PROBE_ATTEMPTS
        )
        self.assertEqual(
            sleep.call_count, capture_utils._PROCESS_GROUP_PROBE_ATTEMPTS - 1
        )

    def test_process_group_live_member_scan(self):
        class FakePath:
            def __init__(self, path):
                self.path = path

            def read_bytes(self):
                try:
                    value = stats[self.path]
                except KeyError:
                    raise FileNotFoundError from None
                if isinstance(value, Exception):
                    raise value
                return value.encode("utf-8")

        cases = [
            (OSError("proc unavailable"), [], {}, None),
            (None, ["not-a-pid"], {}, False),
            (None, ["43"], {}, False),
            (None, ["42"], {"42": "42 (python) R 1 42"}, True),
            (None, ["42"], {"42": "42 (python) Z 1 42"}, False),
            (None, ["42"], {"42": "42 (résumé) Z 1 42"}, False),
            (None, ["42"], {"42": OSError("stat unavailable")}, None),
            (None, ["42"], {"42": "42 (python) S"}, None),
            (None, ["42"], {"42": "42 (python) S 1 not-a-group"}, None),
            (None, ["42"], {"42": "42 (python) S 1 résumé"}, None),
            (
                None,
                ["43", "42"],
                {
                    "43": "43 (python) S 1 7",
                    "42": "42 (python) Z 1 42",
                },
                False,
            ),
        ]
        for list_error, process_ids, stat_values, expected in cases:
            with self.subTest(process_ids=process_ids, stat_values=stat_values):
                stats = {
                    f"/proc/{process_id}/stat": value
                    for process_id, value in stat_values.items()
                }

                def fake_listdir(*_args):
                    if list_error is not None:
                        raise list_error
                    return process_ids

                with (
                    patch.object(capture_utils.os, "listdir", side_effect=fake_listdir),
                    patch.object(capture_utils, "Path", FakePath),
                ):
                    self.assertEqual(
                        capture_utils._process_group_has_live_members(42),
                        expected,
                    )

    def test_process_group_cleanup_retries_kill_when_reap_stays_blocked(self):
        class UnkillableProcess:
            pid = 42

            def __init__(self):
                self.wait_calls = 0

            def wait(self, timeout=None):
                self.wait_calls += 1
                raise subprocess.TimeoutExpired("ignored", timeout)

            def kill(self):
                raise OSError("already gone")

        process = UnkillableProcess()
        with patch(
            "ephemeral_buffer_mcp.capture_utils.os.killpg",
            side_effect=[None, None, ProcessLookupError()],
        ) as killpg:
            self.assertTrue(_terminate_process_group(process))
        self.assertEqual(killpg.call_count, 3)
        self.assertEqual(process.wait_calls, 3)

    def test_invalid_output_limit_does_not_start_process(self):
        with patch("ephemeral_buffer_mcp.capture_utils.subprocess.Popen") as popen:
            with self.assertRaisesRegex(ValueError, "max_output_bytes"):
                run_command_bounded("echo should-not-run", None, 100)

        popen.assert_not_called()

    def test_stream_chunks_are_bounded(self):
        output, truncated, original_size = bound_chunks(
            [b"A" * 700, b"B" * 700],
            1024,
        )

        self.assertTrue(truncated)
        self.assertEqual(original_size, 1400)
        self.assertLessEqual(len(output.encode("utf-8")), 1024)
        self.assertIn("output truncated", output)

    def test_invalid_utf8_replacement_stays_within_output_budget(self):
        output, truncated, original_size = bound_chunks([b"\xff" * 600], 512)

        self.assertTrue(truncated)
        self.assertEqual(original_size, 600)
        self.assertLessEqual(len(output.encode("utf-8")), 512)
        self.assertIn("output truncated", output)
        head, remainder = output.split("\n\n[output truncated:", 1)
        marker, tail = remainder.split("]\n\n", 1)
        self.assertIn(
            f"retained first {len(head.encode('utf-8')):,} and last "
            f"{len(tail.encode('utf-8')):,} rendered UTF-8 bytes from 600 input bytes",
            marker,
        )

    def test_complete_invalid_utf8_that_expands_is_bounded(self):
        capture = _BoundedCapture(512)
        capture.add(b"\xff" * 200)

        output, truncated, original_size = capture.finish()
        head, remainder = output.split("\n\n[output truncated:", 1)
        marker, tail = remainder.split("]\n\n", 1)

        self.assertTrue(truncated)
        self.assertEqual(original_size, 200)
        self.assertLessEqual(len(output.encode("utf-8")), 512)
        self.assertEqual(tail, "")
        self.assertIn(
            f"retained first {len(head.encode('utf-8')):,} and last 0 rendered UTF-8 bytes "
            "from 200 input bytes",
            marker,
        )
        self.assertEqual(len(head.encode("utf-8")), output.count("\ufffd") * 3)

    def test_file_read_rejects_oversized_content(self):
        with tempfile.NamedTemporaryFile() as file_handle:
            file_handle.write(b"x" * 1024)
            file_handle.flush()
            with self.assertRaisesRegex(ValueError, "exceeds"):
                read_file_bounded(file_handle.name, 512)

    def test_file_read_returns_utf8_content(self):
        with tempfile.NamedTemporaryFile() as file_handle:
            file_handle.write("héllo".encode("utf-8"))
            file_handle.flush()
            self.assertEqual(read_file_bounded(file_handle.name, 512), "héllo")

    def test_file_read_rejects_fifo_without_blocking(self):
        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable")
        with tempfile.TemporaryDirectory() as directory:
            fifo_path = Path(directory) / "capture.pipe"
            os.mkfifo(fifo_path)
            with self.assertRaisesRegex(ValueError, "regular file"):
                read_file_bounded(str(fifo_path), 512)

    def test_file_read_rejects_non_positive_limit(self):
        with tempfile.NamedTemporaryFile() as file_handle:
            with self.assertRaisesRegex(ValueError, "at least 1"):
                read_file_bounded(file_handle.name, 0)

    def test_bound_chunks_rejects_non_positive_limit(self):
        with self.assertRaisesRegex(ValueError, "max_output_bytes"):
            bound_chunks([b"payload"], 100)


if __name__ == "__main__":
    unittest.main()
