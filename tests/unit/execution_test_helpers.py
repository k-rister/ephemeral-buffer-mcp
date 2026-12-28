"""Shared helpers for the split durable-execution test modules."""

import ctypes
import io
import os
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import ephemeral_buffer_mcp.process_control as process_control
from ephemeral_buffer_mcp.execution import (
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


class ExecutionTestCase(unittest.TestCase):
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
                        "output_generation": 1,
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
