"""Tests for release-benchmark command timeout handling."""

import io
import json
import math
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import scripts.run_with_timeout as timeout_runner
from tests.paths import REPOSITORY_ROOT


TIMEOUT_RUNNER = REPOSITORY_ROOT / "scripts" / "run_with_timeout.py"
RELEASE_BENCHMARK_SCRIPT = REPOSITORY_ROOT / "scripts" / "collect-release-benchmarks.sh"
CODEX_PROFILE_MODULE = REPOSITORY_ROOT / "benchmarks" / "codex_profile.py"


def _codex_profile_environment(root: Path, codex_home: Path) -> dict[str, str]:
    codex_home.mkdir(parents=True, exist_ok=True)
    (codex_home / "local-eval.config.toml").write_text(
        'model = "test-model"\nmodel_provider = "self_hosted"\n', encoding="utf-8"
    )
    (codex_home / "config.toml").write_text(
        "[model_providers.self_hosted]\n"
        'name = "Self-hosted"\n'
        'base_url = "https://models.example.invalid/v1"\n'
        'wire_api = "responses"\n'
        'env_key = "TEST_MODEL_API_KEY"\n',
        encoding="utf-8",
    )
    key_file = root / "api-key"
    key_file.write_text("test-model-key\n", encoding="utf-8")
    return {
        "AGENT_AB_CODEX_PROFILE": "local-eval",
        "AGENT_AB_CODEX_API_KEY_FILE": str(key_file),
        "AGENT_AB_CODEX_API_KEY_ENV": "TEST_MODEL_API_KEY",
    }


def _write_analyzer_stub(benchmarks: Path) -> None:
    (benchmarks / "analyze_agent_failures.py").write_text(
        "import json, os, pathlib, sys\n"
        "args = sys.argv[1:]\n"
        "with open(os.environ['RELEASE_TEST_ANALYZER_ARGS_LOG'], 'a', encoding='utf-8') as log:\n"
        "    log.write(json.dumps(args) + '\\n')\n"
        "pathlib.Path(args[args.index('--output') + 1]).write_text('{}', encoding='utf-8')\n"
        "pathlib.Path(args[args.index('--result') + 1]).write_text('{}', encoding='utf-8')\n",
        encoding="utf-8",
    )


def _git(repository: Path, *arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _process_state(pid: int) -> str | None:
    """Return a Linux process state, or None after the process is reaped."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    return stat.rsplit(")", 1)[1].strip().split(maxsplit=1)[0]


class TestReleaseBenchmarkTimeoutRunner(unittest.TestCase):
    def test_normal_completion_preserves_exit_code(self):
        result = subprocess.run(
            [
                sys.executable,
                str(TIMEOUT_RUNNER),
                "--timeout",
                "5",
                "--",
                sys.executable,
                "-c",
                "raise SystemExit(7)",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )

        self.assertEqual(result.returncode, 7)
        self.assertEqual(result.stderr, "")

    def test_timeout_must_be_finite_and_positive(self):
        for value in ("nan", "inf", "-inf", "0", "-1"):
            with self.subTest(value=value):
                result = subprocess.run(
                    [
                        sys.executable,
                        str(TIMEOUT_RUNNER),
                        f"--timeout={value}",
                        "--",
                        sys.executable,
                        "-c",
                        "pass",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )

                self.assertEqual(result.returncode, 2)
                self.assertIn(
                    "--timeout must be a finite positive number", result.stderr
                )

        for timeout in (math.nan, math.inf, -math.inf, 0, -1):
            with self.subTest(timeout=timeout):
                with self.assertRaisesRegex(
                    ValueError,
                    "timeout_seconds must be a finite positive number",
                ):
                    timeout_runner.run(["ignored"], timeout)

    def test_launch_race_cleanup_failure_returns_failure_status(self):
        process = Mock(pid=4321)

        def launch_then_signal(*_args, **_kwargs):
            os.kill(os.getpid(), signal.SIGTERM)
            return process

        with (
            patch.object(
                timeout_runner.subprocess, "Popen", side_effect=launch_then_signal
            ),
            patch.object(
                timeout_runner, "_terminate_process_group", return_value=False
            ) as terminate,
        ):
            result = timeout_runner.run(["ignored"], timeout_seconds=5)

        self.assertEqual(result, timeout_runner.CLEANUP_FAILURE_EXIT_CODE)
        terminate.assert_called_once_with(process, "runner received SIGTERM")

    def test_permission_denial_falls_back_to_leader_termination(self):
        process = Mock(pid=4321)
        with (
            patch.object(timeout_runner.signal, "pthread_sigmask", return_value=set()),
            patch.object(timeout_runner.signal, "signal"),
            patch.object(
                timeout_runner.os,
                "killpg",
                side_effect=PermissionError("simulated denial"),
            ),
        ):
            cleanup_confirmed = timeout_runner._terminate_process_group(
                process,
                "verification",
            )

        self.assertFalse(cleanup_confirmed)
        process.terminate.assert_called_once_with()
        process.wait.assert_called_once_with(
            timeout=timeout_runner.LEADER_REAP_TIMEOUT_SECONDS
        )

    def test_cleanup_failure_returns_bounded_status(self):
        process = Mock(pid=4321)
        process.wait.side_effect = subprocess.TimeoutExpired("ignored", 0.01)
        with (
            patch.object(timeout_runner.subprocess, "Popen", return_value=process),
            patch.object(timeout_runner.signal, "signal"),
            patch.object(
                timeout_runner,
                "_terminate_process_group",
                return_value=False,
            ),
        ):
            result = timeout_runner.run(["ignored"], 0.01)

        self.assertEqual(result, timeout_runner.CLEANUP_FAILURE_EXIT_CODE)

    def test_timeout_kills_child_that_ignores_sigterm(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            ready_file = Path(temporary_directory) / "child-ready"
            child_program = (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "open(sys.argv[1], 'w').close(); time.sleep(60)"
            )
            parent_program = (
                "import os, subprocess, sys, time\n"
                f"child = subprocess.Popen([sys.executable, '-c', {child_program!r}, {str(ready_file)!r}])\n"
                f"ready = {str(ready_file)!r}\n"
                "deadline = time.monotonic() + 5\n"
                "while not os.path.exists(ready) and time.monotonic() < deadline:\n"
                "    time.sleep(0.01)\n"
                "print(child.pid, flush=True)\n"
                "time.sleep(60)\n"
            )
            result = subprocess.run(
                [
                    sys.executable,
                    str(TIMEOUT_RUNNER),
                    "--timeout",
                    "1",
                    "--",
                    sys.executable,
                    "-c",
                    parent_program,
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=12,
            )

            self.assertEqual(result.returncode, 124, result.stderr)
            self.assertIn("command timed out after 1 seconds", result.stderr)
            self.assertIn("sending SIGKILL", result.stderr)
            child_pid = int(result.stdout.strip())
            deadline = time.monotonic() + 3
            state = _process_state(child_pid)
            while state not in (None, "Z") and time.monotonic() < deadline:
                time.sleep(0.05)
                state = _process_state(child_pid)
            self.assertIn(
                state, (None, "Z"), f"child process {child_pid} is still running"
            )

    def test_cancellation_signals_clean_up_the_benchmark_process_group(self):
        for requested_signal, expected_return_code in (
            (signal.SIGINT, 128 + signal.SIGINT),
            (signal.SIGTERM, 128 + signal.SIGTERM),
        ):
            with (
                self.subTest(signal=requested_signal),
                tempfile.TemporaryDirectory() as temporary_directory,
            ):
                root = Path(temporary_directory)
                ready_file = root / "child-ready"
                pid_file = root / "process-pids"
                child_program = (
                    "import signal, sys, time; "
                    "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                    "open(sys.argv[1], 'w').close(); time.sleep(60)"
                )
                parent_program = (
                    "import os, pathlib, subprocess, sys, time\n"
                    f"child = subprocess.Popen([sys.executable, '-c', {child_program!r}, sys.argv[1]])\n"
                    "while not pathlib.Path(sys.argv[1]).exists():\n"
                    "    time.sleep(0.01)\n"
                    "pathlib.Path(sys.argv[2]).write_text(f'{os.getpid()} {child.pid}', encoding='utf-8')\n"
                    "time.sleep(60)\n"
                )
                helper = subprocess.Popen(
                    [
                        sys.executable,
                        str(TIMEOUT_RUNNER),
                        "--timeout",
                        "60",
                        "--",
                        sys.executable,
                        "-c",
                        parent_program,
                        str(ready_file),
                        str(pid_file),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                process_ids: list[int] = []
                try:
                    deadline = time.monotonic() + 5
                    while (
                        not pid_file.exists()
                        and helper.poll() is None
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.02)
                    self.assertTrue(
                        pid_file.exists(), "benchmark did not report its process IDs"
                    )
                    process_ids = [
                        int(pid) for pid in pid_file.read_text(encoding="utf-8").split()
                    ]

                    os.kill(helper.pid, requested_signal)
                    _stdout, stderr = helper.communicate(timeout=12)

                    self.assertEqual(helper.returncode, expected_return_code, stderr)
                    signal_name = signal.Signals(requested_signal).name
                    self.assertIn(f"runner received {signal_name}", stderr)
                    self.assertIn("sending SIGKILL", stderr)
                    deadline = time.monotonic() + 3
                    states = [_process_state(pid) for pid in process_ids]
                    while (
                        any(state not in (None, "Z") for state in states)
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.05)
                        states = [_process_state(pid) for pid in process_ids]
                    self.assertTrue(
                        all(state in (None, "Z") for state in states),
                        f"benchmark process group is still running: {states}",
                    )
                finally:
                    if helper.poll() is None:
                        helper.kill()
                        helper.wait(timeout=3)
                    if process_ids:
                        try:
                            os.killpg(process_ids[0], signal.SIGKILL)
                        except ProcessLookupError:
                            pass

    def test_signal_during_process_launch_is_deferred_until_cleanup_can_reap(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            ready_file = root / "child-ready"
            pid_file = root / "process-pids"
            child_program = (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                "open(sys.argv[1], 'w').close(); time.sleep(60)"
            )
            parent_program = (
                "import os, pathlib, subprocess, sys, time\n"
                f"child = subprocess.Popen([sys.executable, '-c', {child_program!r}, sys.argv[1]])\n"
                "while not pathlib.Path(sys.argv[1]).exists():\n"
                "    time.sleep(0.01)\n"
                "pathlib.Path(sys.argv[2]).write_text(f'{os.getpid()} {child.pid}', encoding='utf-8')\n"
                "time.sleep(60)\n"
            )
            command = [
                sys.executable,
                "-c",
                parent_program,
                str(ready_file),
                str(pid_file),
            ]
            original_popen = subprocess.Popen
            launched_processes: list[subprocess.Popen[str]] = []

            def launch_then_signal(*args, **kwargs):
                process = original_popen(*args, **kwargs)
                launched_processes.append(process)
                deadline = time.monotonic() + 5
                while (
                    not pid_file.exists()
                    and process.poll() is None
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.02)
                if not pid_file.exists():
                    raise AssertionError(
                        "benchmark process IDs were not reported during launch"
                    )
                os.kill(os.getpid(), signal.SIGTERM)
                return process

            process_ids: list[int] = []
            try:
                with (
                    patch.object(
                        timeout_runner.subprocess,
                        "Popen",
                        side_effect=launch_then_signal,
                    ),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                ):
                    return_code = timeout_runner.run(command, timeout_seconds=60)

                self.assertEqual(return_code, 128 + signal.SIGTERM)
                self.assertIn("runner received SIGTERM", stderr.getvalue())
                self.assertIn("sending SIGKILL", stderr.getvalue())
                process_ids = [
                    int(pid) for pid in pid_file.read_text(encoding="utf-8").split()
                ]
                deadline = time.monotonic() + 3
                states = [_process_state(pid) for pid in process_ids]
                while (
                    any(state not in (None, "Z") for state in states)
                    and time.monotonic() < deadline
                ):
                    time.sleep(0.05)
                    states = [_process_state(pid) for pid in process_ids]
                self.assertTrue(
                    all(state in (None, "Z") for state in states),
                    f"benchmark process group is still running: {states}",
                )
                if launched_processes:
                    self.assertIsNotNone(launched_processes[0].returncode)
            finally:
                for process in launched_processes:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    if process.poll() is None:
                        process.wait(timeout=3)


class TestReleaseBenchmarkTimeoutCollection(unittest.TestCase):
    def test_powered_release_option_rejects_both_count_overrides_before_collection(
        self,
    ):
        for option in ("--repetitions", "--agent-ab-repetitions"):
            with self.subTest(option=option):
                result = subprocess.run(
                    [
                        "bash",
                        str(RELEASE_BENCHMARK_SCRIPT),
                        "--baseline-ref",
                        "unused-ref",
                        "--agent-ab-powered",
                        option,
                        "2",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=10,
                )
                self.assertEqual(result.returncode, 2)
                self.assertIn("cannot be combined", result.stderr)

    def test_release_profile_preflight_fails_before_creating_bundle_or_fixture(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            repository = root / "repository"
            scripts = repository / "scripts"
            benchmarks = repository / "benchmarks"
            scripts.mkdir(parents=True)
            benchmarks.mkdir(parents=True)
            shutil.copyfile(
                RELEASE_BENCHMARK_SCRIPT, scripts / RELEASE_BENCHMARK_SCRIPT.name
            )
            shutil.copyfile(CODEX_PROFILE_MODULE, benchmarks / "codex_profile.py")
            (benchmarks / "__init__.py").write_text("", encoding="utf-8")
            _git(repository, "init", "--quiet")
            _git(repository, "config", "user.name", "Release benchmark test")
            _git(repository, "config", "user.email", "release-test@example.invalid")
            _git(repository, "add", ".")
            _git(repository, "commit", "--quiet", "-m", "fixture")
            baseline_revision = _git(repository, "rev-parse", "HEAD")

            codex_home = root / "codex-home"
            codex_home.mkdir()
            binary_directory = root / "bin"
            binary_directory.mkdir()
            fake_codex = binary_directory / "codex"
            fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_codex.chmod(0o700)
            output_directory = root / "bundle"
            environment = os.environ.copy()
            environment.update(
                {
                    "PYTHON_BIN": sys.executable,
                    "CODEX_HOME": str(codex_home),
                    "PATH": str(binary_directory)
                    + os.pathsep
                    + environment.get("PATH", ""),
                }
            )
            result = subprocess.run(
                [
                    "bash",
                    str(scripts / RELEASE_BENCHMARK_SCRIPT.name),
                    "--baseline-ref",
                    baseline_revision,
                    "--output-dir",
                    str(output_directory),
                    "--agent-ab-only",
                ],
                cwd=repository,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )

            self.assertEqual(result.returncode, 2)
            self.assertIn("AGENT_AB_CODEX_PROFILE", result.stderr)
            self.assertFalse(output_directory.exists())

    def test_timeout_is_recorded_and_collection_continues_without_changing_agent_timeout(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            repository = root / "repository"
            scripts = repository / "scripts"
            benchmarks = repository / "benchmarks"
            data = benchmarks / "data"
            scripts.mkdir(parents=True)
            data.mkdir(parents=True)
            shutil.copyfile(
                RELEASE_BENCHMARK_SCRIPT, scripts / RELEASE_BENCHMARK_SCRIPT.name
            )
            shutil.copyfile(TIMEOUT_RUNNER, scripts / TIMEOUT_RUNNER.name)
            shutil.copyfile(CODEX_PROFILE_MODULE, benchmarks / "codex_profile.py")
            (benchmarks / "__init__.py").write_text("", encoding="utf-8")
            (benchmarks / "benchmark_agent_ab.py").write_text(
                "import json, os, sys\n"
                "if '--schedule-output' in sys.argv:\n"
                "    path = sys.argv[sys.argv.index('--schedule-output') + 1]\n"
                "    with open(os.environ['RELEASE_TEST_SCHEDULE_ARGS_LOG'], 'a', encoding='utf-8') as stream:\n"
                "        stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "    with open(path, 'w', encoding='utf-8') as stream:\n"
                "        json.dump({'repetitions': 1, 'stage_schedule': [{'percent': 100, 'repetitions': 1, 'alpha_spending': 0.05}]}, stream)\n"
                "elif '--records' in sys.argv:\n"
                "    path = sys.argv[sys.argv.index('--output') + 1]\n"
                "    with open(path, 'w', encoding='utf-8') as stream:\n"
                "        json.dump({'statistical_adequacy': {'continue': False}}, stream)\n",
                encoding="utf-8",
            )
            (benchmarks / "benchmark_concurrency.py").write_text(
                "import time\ntime.sleep(60)\n",
                encoding="utf-8",
            )
            (benchmarks / "benchmark_admission.py").write_text(
                "print('admission benchmark completed')\n",
                encoding="utf-8",
            )
            (benchmarks / "run_codex_agent_ab.py").write_text(
                "import json, os, sys\n"
                "with open(os.environ['RELEASE_TEST_AGENT_ARGS_LOG'], 'a', encoding='utf-8') as stream:\n"
                "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n",
                encoding="utf-8",
            )
            _write_analyzer_stub(benchmarks)
            (data / "benchmark_baseline.json").write_text("{}\n", encoding="utf-8")

            _git(repository, "init", "--quiet")
            _git(repository, "config", "user.name", "Release benchmark test")
            _git(repository, "config", "user.email", "release-test@example.invalid")
            _git(repository, "add", ".")
            _git(repository, "commit", "--quiet", "-m", "fixture")
            baseline_revision = _git(repository, "rev-parse", "HEAD")

            codex_home = root / "codex-home"
            binary_directory = root / "bin"
            codex_home.mkdir()
            binary_directory.mkdir()
            fake_codex = binary_directory / "codex"
            fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_codex.chmod(0o700)
            agent_args_log = root / "agent-args.jsonl"
            output_directory = root / "bundle"
            environment = os.environ.copy()
            environment.update(
                {
                    "PYTHON_BIN": sys.executable,
                    "CODEX_HOME": str(codex_home),
                    "PATH": str(binary_directory)
                    + os.pathsep
                    + environment.get("PATH", ""),
                    "RELEASE_TEST_AGENT_ARGS_LOG": str(agent_args_log),
                    "RELEASE_TEST_SCHEDULE_ARGS_LOG": str(root / "schedule-args.jsonl"),
                    "RELEASE_TEST_ANALYZER_ARGS_LOG": str(root / "analyzer-args.jsonl"),
                    **_codex_profile_environment(root, codex_home),
                }
            )

            result = subprocess.run(
                [
                    "bash",
                    str(scripts / RELEASE_BENCHMARK_SCRIPT.name),
                    "--baseline-ref",
                    baseline_revision,
                    "--output-dir",
                    str(output_directory),
                    "--samples",
                    "1",
                    "--semantic-samples",
                    "1",
                    "--repetitions",
                    "1",
                    "--agent-ab-repetitions",
                    "2",
                    "--agent-timeout",
                    "37",
                    "--benchmark-timeout",
                    "1",
                ],
                cwd=repository,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )

            self.assertEqual(result.returncode, 1, result.stderr)
            status_lines = (
                (output_directory / "STATUS.tsv")
                .read_text(encoding="utf-8")
                .splitlines()
            )
            statuses = {
                line.split("\t")[1]: line.split("\t") for line in status_lines[1:]
            }
            self.assertEqual(
                statuses["baseline-concurrency"][0:3],
                ["failed", "baseline-concurrency", "124"],
            )
            self.assertEqual(
                statuses["candidate-concurrency"][0:3],
                ["failed", "candidate-concurrency", "124"],
            )
            self.assertEqual(
                statuses["baseline-admission"][0:3],
                ["success", "baseline-admission", "0"],
            )
            self.assertEqual(
                statuses["candidate-admission"][0:3],
                ["success", "candidate-admission", "0"],
            )
            self.assertIn(
                "command timed out after 1 seconds",
                (output_directory / "logs" / "candidate-concurrency.log").read_text(
                    encoding="utf-8"
                ),
            )
            manifest = json.loads(
                (output_directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["configuration"]["benchmark_timeout_seconds"], 1)
            self.assertEqual(manifest["configuration"]["agent_timeout_seconds"], 37)
            report = (output_directory / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("agent-ab/<variant>/failure-traces", report)
            self.assertIn("privacy-review or remove those traces", report)
            schedule_calls = [
                json.loads(line)
                for line in (root / "schedule-args.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            for schedule_args in schedule_calls:
                repetition_index = schedule_args.index("--repetitions")
                self.assertEqual(schedule_args[repetition_index + 1], "2")

            agent_invocations = [
                json.loads(line)
                for line in agent_args_log.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(len(agent_invocations), 2)
            failure_artifact_paths = set()
            for invocation in agent_invocations:
                timeout_index = invocation.index("--timeout")
                self.assertEqual(invocation[timeout_index + 1], "37")
                failure_artifacts_index = invocation.index("--failure-artifacts-dir")
                failure_artifact_paths.add(invocation[failure_artifacts_index + 1])
            self.assertEqual(
                failure_artifact_paths,
                {
                    str(
                        output_directory.resolve()
                        / "agent-ab"
                        / "baseline"
                        / "failure-traces"
                    ),
                    str(
                        output_directory.resolve()
                        / "agent-ab"
                        / "candidate"
                        / "failure-traces"
                    ),
                },
            )

    def test_agent_ab_stages_continue_with_one_summary_and_stop_cleanly_without_summaries(
        self,
    ):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            repository = root / "repository"
            scripts = repository / "scripts"
            benchmarks = repository / "benchmarks"
            data = benchmarks / "data"
            scripts.mkdir(parents=True)
            data.mkdir(parents=True)
            shutil.copyfile(
                RELEASE_BENCHMARK_SCRIPT, scripts / RELEASE_BENCHMARK_SCRIPT.name
            )
            shutil.copyfile(TIMEOUT_RUNNER, scripts / TIMEOUT_RUNNER.name)
            shutil.copyfile(CODEX_PROFILE_MODULE, benchmarks / "codex_profile.py")
            shutil.copyfile(
                REPOSITORY_ROOT / "benchmarks" / "render_agent_ab_report.py",
                benchmarks / "render_agent_ab_report.py",
            )
            (benchmarks / "__init__.py").write_text("", encoding="utf-8")
            (benchmarks / "benchmark_agent_ab.py").write_text(
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "if '--schedule-output' in args:\n"
                "    path = pathlib.Path(args[args.index('--schedule-output') + 1])\n"
                "    if '--powered' in args:\n"
                "        schedule = {'repetitions': 3, 'stage_schedule': [\n"
                "            {'percent': 33, 'repetitions': 1, 'alpha_spending': 0.01, 'cumulative_alpha': 0.01},\n"
                "            {'percent': 67, 'repetitions': 2, 'alpha_spending': 0.01, 'cumulative_alpha': 0.02},\n"
                "            {'percent': 100, 'repetitions': 3, 'alpha_spending': 0.03, 'cumulative_alpha': 0.05}] }\n"
                "    else:\n"
                "        schedule = {'repetitions': 5, 'stage_schedule': [\n"
                "            {'percent': 100, 'repetitions': 5, 'alpha_spending': 0.05, 'cumulative_alpha': 0.05}]}\n"
                "    with open(__import__('os').environ['RELEASE_TEST_SCHEDULE_ARGS_LOG'], 'a', encoding='utf-8') as stream:\n"
                "        stream.write(json.dumps(args) + '\\n')\n"
                "    path.parent.mkdir(parents=True, exist_ok=True)\n"
                "    path.write_text(json.dumps(schedule), encoding='utf-8')\n"
                "else:\n"
                "    output = pathlib.Path(args[args.index('--output') + 1])\n"
                "    stage = int(output.name.split('stage-')[1].split('.')[0])\n"
                "    variant = next(value.split('=', 1)[1] for value in args if value.startswith('variant='))\n"
                "    if stage == 2:\n"
                "        if variant == 'baseline':\n"
                "            output.write_text('{invalid json', encoding='utf-8')\n"
                "            raise SystemExit(0)\n"
                "        raise SystemExit(1)\n"
                "    if variant == 'candidate':\n"
                "        output.write_text(json.dumps({'statistical_adequacy': {'continue': True}}), encoding='utf-8')\n",
                encoding="utf-8",
            )
            (benchmarks / "run_codex_agent_ab.py").write_text(
                "import json, os, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "variant = next(value.split('=', 1)[1] for value in args if value.startswith('variant='))\n"
                "count = int(args[args.index('--max-repetitions') + 1])\n"
                "with open(os.environ['RELEASE_TEST_AGENT_ARGS_LOG'], 'a', encoding='utf-8') as stream:\n"
                "    output = pathlib.Path(args[args.index('--output') + 1])\n"
                "    diagnostic_log_dir = pathlib.Path(args[args.index('--diagnostic-log-dir') + 1])\n"
                "    stream.write(json.dumps({'variant': variant, 'count': count, 'resume': '--resume' in args, 'output': str(output), 'diagnostic_log_dir': str(diagnostic_log_dir), 'profile': os.environ.get('AGENT_AB_CODEX_PROFILE'), 'key_env': os.environ.get('AGENT_AB_CODEX_API_KEY_ENV'), 'key_file_configured': bool(os.environ.get('AGENT_AB_CODEX_API_KEY_FILE'))}) + '\\n')\n"
                "if variant == 'baseline' and count == 1:\n"
                "    raise SystemExit(0)\n"
                "output = pathlib.Path(args[args.index('--output') + 1])\n"
                "output.parent.mkdir(parents=True, exist_ok=True)\n"
                "output.write_text('{}', encoding='utf-8')\n",
                encoding="utf-8",
            )
            _write_analyzer_stub(benchmarks)
            (data / "benchmark_baseline.json").write_text("{}\n", encoding="utf-8")

            _git(repository, "init", "--quiet")
            _git(repository, "config", "user.name", "Release benchmark test")
            _git(repository, "config", "user.email", "release-test@example.invalid")
            _git(repository, "add", ".")
            _git(repository, "commit", "--quiet", "-m", "fixture")
            baseline_revision = _git(repository, "rev-parse", "HEAD")

            codex_home = root / "codex-home"
            binary_directory = root / "bin"
            codex_home.mkdir()
            binary_directory.mkdir()
            fake_codex = binary_directory / "codex"
            fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_codex.chmod(0o700)
            agent_args_log = root / "agent-args.jsonl"
            output_directory = root / "bundle"
            environment = os.environ.copy()
            environment.update(
                {
                    "PYTHON_BIN": sys.executable,
                    "CODEX_HOME": str(codex_home),
                    "PATH": str(binary_directory)
                    + os.pathsep
                    + environment.get("PATH", ""),
                    "RELEASE_TEST_AGENT_ARGS_LOG": str(agent_args_log),
                    "RELEASE_TEST_SCHEDULE_ARGS_LOG": str(root / "schedule-args.jsonl"),
                    "RELEASE_TEST_ANALYZER_ARGS_LOG": str(root / "analyzer-args.jsonl"),
                    **_codex_profile_environment(root, codex_home),
                }
            )
            result = subprocess.run(
                [
                    "bash",
                    str(scripts / RELEASE_BENCHMARK_SCRIPT.name),
                    "--baseline-ref",
                    baseline_revision,
                    "--output-dir",
                    str(output_directory),
                    "--agent-ab-only",
                    "--agent-ab-powered",
                    "--agent-timeout",
                    "10",
                    "--benchmark-timeout",
                    "10",
                ],
                cwd=repository,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )

            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertNotIn("FileNotFoundError", result.stderr)
            analyzer_calls = [
                json.loads(line)
                for line in (root / "analyzer-args.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(len(analyzer_calls), 3)
            expected_records = {
                str(output_directory.resolve() / "agent-ab" / variant / "records.json")
                for variant in ("baseline", "candidate")
            }
            expected_lifecycle_dirs = {
                str(output_directory.resolve() / "agent-ab" / variant / "lifecycle")
                for variant in ("baseline", "candidate")
            }
            expected_trace_dirs = {
                str(
                    output_directory.resolve() / "agent-ab" / variant / "failure-traces"
                )
                for variant in ("baseline", "candidate")
            }
            self.assertTrue(
                all(
                    call[call.index("--records") + 1] in expected_records
                    and call[call.index("--lifecycle-dir") + 1]
                    in expected_lifecycle_dirs
                    and call[call.index("--failure-traces-dir") + 1]
                    in expected_trace_dirs
                    for call in analyzer_calls
                )
            )
            self.assertTrue(
                all(
                    (
                        output_directory
                        / "agent-ab"
                        / variant
                        / "failure-analysis.json"
                    ).is_file()
                    and (
                        output_directory
                        / "agent-ab"
                        / variant
                        / "failure-analysis.result.json"
                    ).is_file()
                    for variant in ("baseline", "candidate")
                )
            )
            invocations = [
                json.loads(line)
                for line in agent_args_log.read_text(encoding="utf-8").splitlines()
            ]
            powered_invocations = [
                item
                for item in invocations
                if str(output_directory.resolve()) in item["output"]
            ]
            self.assertEqual(len(powered_invocations), 4)
            self.assertTrue(
                all(item["profile"] == "local-eval" for item in powered_invocations)
            )
            self.assertTrue(
                all(
                    item["key_env"] == "TEST_MODEL_API_KEY"
                    for item in powered_invocations
                )
            )
            self.assertTrue(
                all(item["key_file_configured"] for item in powered_invocations)
            )
            self.assertTrue(
                all(
                    item["diagnostic_log_dir"]
                    == str(
                        output_directory.resolve()
                        / "agent-ab"
                        / item["variant"]
                        / "lifecycle"
                    )
                    for item in powered_invocations
                )
            )
            stage_two = [item for item in powered_invocations if item["count"] == 2]
            self.assertEqual(
                {item["variant"]: item["resume"] for item in stage_two},
                {"baseline": False, "candidate": True},
            )
            self.assertTrue(
                (output_directory / "agent-ab/candidate/summary.json").is_file()
            )
            self.assertFalse(
                (output_directory / "agent-ab/baseline/summary.stage-1.json").exists()
            )
            statuses = (output_directory / "STATUS.tsv").read_text(encoding="utf-8")
            self.assertIn("summarize-agent-ab-baseline-stage-2", statuses)
            self.assertIn("summarize-agent-ab-candidate-stage-2", statuses)
            self.assertIn("validate-agent-ab-baseline-stage-2", statuses)
            manifest = json.loads(
                (output_directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(manifest["configuration"]["agent_ab_powered"])

    def test_release_collector_defaults_to_five_exploratory_repetitions(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            repository = root / "repository"
            scripts = repository / "scripts"
            benchmarks = repository / "benchmarks"
            data = benchmarks / "data"
            scripts.mkdir(parents=True)
            data.mkdir(parents=True)
            shutil.copyfile(
                RELEASE_BENCHMARK_SCRIPT, scripts / RELEASE_BENCHMARK_SCRIPT.name
            )
            shutil.copyfile(TIMEOUT_RUNNER, scripts / TIMEOUT_RUNNER.name)
            shutil.copyfile(CODEX_PROFILE_MODULE, benchmarks / "codex_profile.py")
            (benchmarks / "__init__.py").write_text("", encoding="utf-8")
            (benchmarks / "benchmark_agent_ab.py").write_text(
                "import json, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "if '--schedule-output' in args:\n"
                "    schedule_path = pathlib.Path(args[args.index('--schedule-output') + 1])\n"
                "    with open(__import__('os').environ['RELEASE_TEST_SCHEDULE_ARGS_LOG'], 'a', encoding='utf-8') as log:\n"
                "        log.write(json.dumps(args) + '\\n')\n"
                "    schedule_path.write_text(json.dumps({'repetitions': 5, 'stage_schedule': [{'percent': 100, 'repetitions': 5}]}), encoding='utf-8')\n"
                "else:\n"
                "    output_path = pathlib.Path(args[args.index('--output') + 1])\n"
                "    output_path.write_text(json.dumps({'statistical_adequacy': {'continue': False}}), encoding='utf-8')\n"
                "    if '--result' in args:\n"
                "        pathlib.Path(args[args.index('--result') + 1]).write_text('{}', encoding='utf-8')\n",
                encoding="utf-8",
            )
            (benchmarks / "benchmark_agent_ab_fixtures.py").write_text(
                "import pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "pathlib.Path(args[args.index('--fixture-output') + 1]).mkdir(parents=True, exist_ok=True)\n"
                "pathlib.Path(args[args.index('--manifest-output') + 1]).write_text('{}', encoding='utf-8')\n",
                encoding="utf-8",
            )
            (benchmarks / "run_codex_agent_ab.py").write_text(
                "import json, os, pathlib, sys\n"
                "args = sys.argv[1:]\n"
                "count = int(args[args.index('--max-repetitions') + 1])\n"
                "with open(os.environ['RELEASE_TEST_AGENT_ARGS_LOG'], 'a', encoding='utf-8') as log:\n"
                "    log.write(json.dumps({'count': count, 'output': args[args.index('--output') + 1], 'profile': os.environ.get('AGENT_AB_CODEX_PROFILE'), 'key_env': os.environ.get('AGENT_AB_CODEX_API_KEY_ENV'), 'key_file_configured': bool(os.environ.get('AGENT_AB_CODEX_API_KEY_FILE'))}) + '\\n')\n"
                "output = pathlib.Path(args[args.index('--output') + 1])\n"
                "output.write_text('{}', encoding='utf-8')\n"
                "pathlib.Path(args[args.index('--result') + 1]).write_text('{}', encoding='utf-8')\n",
                encoding="utf-8",
            )
            _write_analyzer_stub(benchmarks)
            (benchmarks / "render_agent_ab_report.py").write_text(
                "import pathlib, sys\n"
                "output = pathlib.Path(sys.argv[3])\n"
                "output.write_text('stub report', encoding='utf-8')\n",
                encoding="utf-8",
            )
            (data / "benchmark_baseline.json").write_text("{}\n", encoding="utf-8")

            _git(repository, "init", "--quiet")
            _git(repository, "config", "user.name", "Release benchmark test")
            _git(repository, "config", "user.email", "release-test@example.invalid")
            _git(repository, "add", ".")
            _git(repository, "commit", "--quiet", "-m", "fixture")
            baseline_revision = _git(repository, "rev-parse", "HEAD")

            codex_home = root / "codex-home"
            binary_directory = root / "bin"
            codex_home.mkdir()
            binary_directory.mkdir()
            fake_codex = binary_directory / "codex"
            fake_codex.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_codex.chmod(0o700)
            schedule_log = root / "schedule-args.jsonl"
            agent_log = root / "agent-args.jsonl"
            output_directory = root / "bundle"
            environment = os.environ.copy()
            environment.update(
                {
                    "PYTHON_BIN": sys.executable,
                    "CODEX_HOME": str(codex_home),
                    "PATH": str(binary_directory)
                    + os.pathsep
                    + environment.get("PATH", ""),
                    "RELEASE_TEST_SCHEDULE_ARGS_LOG": str(schedule_log),
                    "RELEASE_TEST_AGENT_ARGS_LOG": str(agent_log),
                    "RELEASE_TEST_ANALYZER_ARGS_LOG": str(root / "analyzer-args.jsonl"),
                    **_codex_profile_environment(root, codex_home),
                }
            )
            result = subprocess.run(
                [
                    "bash",
                    str(scripts / RELEASE_BENCHMARK_SCRIPT.name),
                    "--baseline-ref",
                    baseline_revision,
                    "--output-dir",
                    str(output_directory),
                    "--agent-ab-only",
                    "--agent-timeout",
                    "10",
                    "--benchmark-timeout",
                    "10",
                ],
                cwd=repository,
                env=environment,
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            schedule_args = json.loads(
                schedule_log.read_text(encoding="utf-8").splitlines()[0]
            )
            self.assertNotIn("--powered", schedule_args)
            self.assertNotIn("--repetitions", schedule_args)
            profile_argument = schedule_args[
                schedule_args.index("--codex-profile-json") + 1
            ]
            self.assertEqual(json.loads(profile_argument)["name"], "local-eval")
            schedule = json.loads(
                (output_directory / "agent-ab" / "schedule.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(schedule["repetitions"], 5)
            self.assertEqual(
                schedule["stage_schedule"], [{"percent": 100, "repetitions": 5}]
            )
            invocations = [
                json.loads(line)
                for line in agent_log.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual([item["count"] for item in invocations], [5, 5])
            self.assertTrue(
                all(item["profile"] == "local-eval" for item in invocations)
            )
            self.assertTrue(
                all(item["key_env"] == "TEST_MODEL_API_KEY" for item in invocations)
            )
            self.assertTrue(all(item["key_file_configured"] for item in invocations))
            manifest = json.loads(
                (output_directory / "manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["configuration"]["agent_ab_repetitions"], 5)
            self.assertFalse(manifest["configuration"]["agent_ab_powered"])
            self.assertEqual(
                manifest["configuration"]["codex_profile"],
                {
                    "name": "local-eval",
                    "model_id": "test-model",
                    "provider_id": "self_hosted",
                    "config_sha256": json.loads(profile_argument)["config_sha256"],
                },
            )
            persisted = "".join(
                path.read_text(encoding="utf-8")
                for path in output_directory.rglob("*.*")
                if path.is_file()
            )
            self.assertNotIn(str(root / "api-key"), persisted)
            self.assertNotIn("test-model-key", persisted)


if __name__ == "__main__":
    unittest.main()
