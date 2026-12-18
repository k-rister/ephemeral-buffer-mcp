"""CLI configuration regression tests."""

import io
import json
import os
import runpy
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ephemeral_buffer_mcp.cli as cli
import ephemeral_buffer_mcp.socket_protocol as socket_protocol
from ephemeral_buffer_mcp.capture_utils import BoundedCommandResult
from ephemeral_buffer_mcp.config import load_settings
from ephemeral_buffer_mcp.socket_protocol import (
    FRAME_HEADER_SIZE,
    decode_header,
    encode_frame,
)
from tests.paths import REPOSITORY_ROOT

TEST_ENV_WRAPPER = REPOSITORY_ROOT / "scripts" / "with-test-env.sh"
SESSION_ENV_HELPER = REPOSITORY_ROOT / "ephemeral-session-env"
RUN_SH = REPOSITORY_ROOT / "run.sh"


class TestCliConfiguration(unittest.TestCase):
    def test_attach_cli_command_outcome_to_successful_socket_summary(self):
        response = {"status": "ok", "summary": {"status": "failed"}}

        result = cli._attach_cli_command_outcome(
            response,
            command_exit_code=4,
            timed_out=False,
            duration_ms=12.5,
            command_cancelled=False,
            cleanup_confirmed=True,
        )

        self.assertEqual(result["summary"]["status"], "failed")
        self.assertEqual(result["summary"]["command_status"], "completed")
        self.assertEqual(result["summary"]["capture_status"], "captured")
        self.assertEqual(result["summary"]["exit_code"], 4)
        self.assertTrue(result["summary"]["cleanup_confirmed"])

    def test_test_environment_wrapper_overrides_active_session_paths(self):
        probe = (
            "import ephemeral_buffer_mcp.cli as cli, json, os, "
            "ephemeral_buffer_mcp.server as server; "
            "from ephemeral_buffer_mcp.config import execution_state_dir, socket_path; "
            "print(json.dumps({"
            "'session_id': os.environ['EPHEMERAL_SESSION_ID'], "
            "'socket_path': socket_path(), 'cli_socket_path': cli.SOCKET_PATH, "
            "'server_socket_path': server.SOCKET_PATH, "
            "'execution_state_dir': execution_state_dir(), "
            "'server_execution_state_dir': str(server.execution_manager.store.state_dir), "
            "'metrics_file': os.environ['EPHEMERAL_METRICS_FILE'], "
            "'log_file': os.environ['EPHEMERAL_LOG_FILE'], "
            "'require_isolation': os.environ['EPHEMERAL_REQUIRE_ISOLATION']}))"
        )
        environment = {
            **os.environ,
            "EPHEMERAL_SESSION_ID": "active-session",
            "EPHEMERAL_SOCKET_PATH": "/tmp/active-session.sock",
            "EPHEMERAL_EXECUTION_STATE_DIR": "/tmp/active-session-executions",
            "EPHEMERAL_METRICS_FILE": "/tmp/active-session-metrics.json",
            "EPHEMERAL_LOG_FILE": "/tmp/active-session.jsonl",
            "EPHEMERAL_REQUIRE_ISOLATION": "0",
        }
        result = subprocess.run(
            [str(TEST_ENV_WRAPPER), sys.executable, "-c", probe],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        paths = json.loads(result.stdout)
        runtime_dir = Path(paths["socket_path"]).parent
        self.assertEqual(paths["socket_path"], paths["cli_socket_path"])
        self.assertEqual(paths["socket_path"], paths["server_socket_path"])
        self.assertTrue(runtime_dir.name.startswith("ephemeral-buffer-test."))
        self.assertTrue(paths["session_id"].startswith("test-"))
        self.assertEqual(Path(paths["execution_state_dir"]).parent, runtime_dir)
        self.assertEqual(Path(paths["server_execution_state_dir"]).parent, runtime_dir)
        self.assertEqual(Path(paths["metrics_file"]).parent, runtime_dir)
        self.assertEqual(Path(paths["log_file"]).parent, runtime_dir)
        self.assertEqual(paths["require_isolation"], "1")
        self.assertFalse(runtime_dir.exists())

    def test_session_helper_keeps_explicit_socket_identity_without_minting_session(
        self,
    ):
        environment = os.environ.copy()
        environment.pop("EPHEMERAL_SESSION_ID", None)
        environment.pop("EPHEMERAL_EXECUTION_STATE_DIR", None)
        environment.pop("EPHEMERAL_LOG_FILE", None)
        environment["EPHEMERAL_SOCKET_PATH"] = "relative/fixed-eb-socket.sock"
        expected_socket = os.path.abspath(environment["EPHEMERAL_SOCKET_PATH"])
        result = subprocess.run(
            [
                "bash",
                "-c",
                'source "$1"; printf "%s\\n%s\\n%s\\n" "${EPHEMERAL_SESSION_ID:-<unset>}" "$EPHEMERAL_SOCKET_PATH" "$EPHEMERAL_LOG_FILE"',
                "bash",
                str(SESSION_ENV_HELPER),
            ],
            env=environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        session_id, socket_path, log_file = result.stdout.splitlines()
        self.assertEqual(session_id, "<unset>")
        self.assertEqual(socket_path, expected_socket)
        self.assertEqual(log_file, f"{expected_socket.removesuffix('.sock')}.jsonl")

    def test_session_helper_rejects_memory_state_directory(self):
        environment = os.environ.copy()
        environment.pop("EPHEMERAL_SOCKET_PATH", None)
        environment.pop("EPHEMERAL_LOG_FILE", None)
        environment["EPHEMERAL_SESSION_ID"] = "invalid-memory-state"
        environment["EPHEMERAL_EXECUTION_STATE_DIR"] = ":memory:"
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source "$1" || exit $?; printf "%s\\n" "$EPHEMERAL_EXECUTION_STATE_DIR"',
                    "bash",
                    str(SESSION_ENV_HELPER),
                ],
                env=environment,
                cwd=directory,
                capture_output=True,
                text=True,
                timeout=30,
            )

            self.assertNotEqual(result.returncode, 0)
            self.assertIn("':memory:' is not supported", result.stderr)
            self.assertFalse((Path(directory) / ":memory:").exists())

    def test_session_helper_stops_when_socket_path_resolution_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / "ephemeral-session-env"
            helper.write_text(
                SESSION_ENV_HELPER.read_text(encoding="utf-8"), encoding="utf-8"
            )
            config = Path(directory) / "ephemeral-config"
            config.write_text("#!/usr/bin/env bash\nexit 9\n", encoding="utf-8")
            config.chmod(0o755)
            environment = os.environ.copy()
            for name in (
                "EPHEMERAL_SESSION_ID",
                "EPHEMERAL_SOCKET_PATH",
                "EPHEMERAL_EXECUTION_STATE_DIR",
                "EPHEMERAL_LOG_FILE",
            ):
                environment.pop(name, None)

            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source "$1"; source_status=$?; '
                    'printf "%s\\n%s\\n" "$source_status" "${EPHEMERAL_LOG_FILE:-<unset>}"',
                    "bash",
                    str(helper),
                ],
                env=environment,
                capture_output=True,
                text=True,
                timeout=30,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["1", "<unset>"])

    def test_recv_exact_rejects_truncated_response(self):
        class EmptySocket:
            def recv(self, _size):
                return b""

        with self.assertRaisesRegex(ValueError, "truncated socket response"):
            cli._recv_exact(EmptySocket(), 1)

    def test_socket_frame_round_trip_and_validation(self):
        payload = b"fragmented payload"
        frame = encode_frame(payload)
        self.assertEqual(decode_header(frame[:FRAME_HEADER_SIZE]), len(payload))
        with self.assertRaisesRegex(ValueError, "truncated frame header"):
            decode_header(frame[:2])
        with self.assertRaisesRegex(ValueError, "invalid frame magic"):
            decode_header(b"XXXX" + frame[4:FRAME_HEADER_SIZE])
        with self.assertRaisesRegex(ValueError, "unsupported frame version"):
            decode_header(frame[:4] + b"\x02" + frame[5:FRAME_HEADER_SIZE])

    def test_socket_frame_rejects_invalid_payloads(self):
        with self.assertRaises(TypeError):
            encode_frame("text")
        with patch.object(socket_protocol, "MAX_FRAME_LENGTH", 1):
            with self.assertRaisesRegex(ValueError, "too large"):
                encode_frame(b"12")

    def _launcher_fixture(self, environment_name):
        root = Path(tempfile.mkdtemp())
        launcher = root / "run.sh"
        shutil.copy(RUN_SH, launcher)
        launcher.chmod(0o755)
        interpreter = root / environment_name / "bin" / "python"
        interpreter.parent.mkdir(parents=True)
        interpreter.write_text("#!/bin/sh\nprintf '%s' \"$MARKER\"\n", encoding="utf-8")
        interpreter.chmod(0o755)
        return root, launcher

    def test_launcher_prefers_documented_dot_venv(self):
        root, launcher = self._launcher_fixture(".venv")
        legacy = root / "venv" / "bin" / "python"
        legacy.parent.mkdir(parents=True)
        shutil.copy(root / ".venv/bin/python", legacy)
        marker = root / "selected"
        try:
            result = subprocess.run(
                [str(launcher)],
                env={**os.environ, "MARKER": str(marker), "PYTHON": "/invalid/python"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, str(marker))
        finally:
            shutil.rmtree(root)

    def test_launcher_retains_legacy_venv_compatibility(self):
        root, launcher = self._launcher_fixture("venv")
        marker = root / "selected"
        try:
            result = subprocess.run(
                [str(launcher)],
                env={**os.environ, "MARKER": str(marker), "PYTHON": "/invalid/python"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, str(marker))
        finally:
            shutil.rmtree(root)

    def test_launcher_rejects_invalid_explicit_python(self):
        root = Path(tempfile.mkdtemp())
        launcher = root / "run.sh"
        shutil.copy(RUN_SH, launcher)
        launcher.chmod(0o755)
        try:
            result = subprocess.run(
                [str(launcher)],
                env={**os.environ, "PYTHON": "/invalid/python"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 127)
            self.assertIn("Configured PYTHON interpreter was not found", result.stderr)
        finally:
            shutil.rmtree(root)

    def test_launcher_resolves_symlinked_script_path(self):
        root, launcher = self._launcher_fixture(".venv")
        symlink_root = Path(tempfile.mkdtemp())
        symlink = symlink_root / "run.sh"
        symlink.symlink_to(launcher)
        marker = root / "selected"
        try:
            result = subprocess.run(
                [str(symlink)],
                env={**os.environ, "MARKER": str(marker), "PYTHON": "/invalid/python"},
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, str(marker))
        finally:
            shutil.rmtree(root)
            shutil.rmtree(symlink_root)

    def test_agent_launcher_resolves_symlinked_script_path(self):
        root = Path(tempfile.mkdtemp())
        symlink_root = Path(tempfile.mkdtemp())
        try:
            shutil.copy(REPOSITORY_ROOT / "ephemeral-agent", root / "ephemeral-agent")
            shutil.copy(SESSION_ENV_HELPER, root / "ephemeral-session-env")
            (root / "ephemeral-agent").chmod(0o755)
            symlink = symlink_root / "ephemeral-agent"
            symlink.symlink_to(root / "ephemeral-agent")
            log_file = root / "session.jsonl"
            environment = {
                **os.environ,
                "EPHEMERAL_LOG_FILE": str(log_file),
                "EPHEMERAL_SESSION_ID": "launcher-symlink-test",
                "EPHEMERAL_SOCKET_PATH": "",
                "EPHEMERAL_EXECUTION_STATE_DIR": "",
            }

            result = subprocess.run(
                [str(symlink), "--", "printf", "agent-ok"],
                env=environment,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "agent-ok")
        finally:
            shutil.rmtree(root)
            shutil.rmtree(symlink_root)

    def test_codex_launcher_resolves_symlinked_script_path(self):
        root = Path(tempfile.mkdtemp())
        symlink_root = Path(tempfile.mkdtemp())
        try:
            shutil.copy(REPOSITORY_ROOT / "codex-ephemeral", root / "codex-ephemeral")
            shutil.copy(SESSION_ENV_HELPER, root / "ephemeral-session-env")
            (root / "codex-ephemeral").chmod(0o755)
            config = root / "ephemeral-config"
            config.write_text(
                "#!/bin/sh\n"
                'case "$1" in\n'
                "  --normalize-explicit-paths)\n"
                '    printf \'%s\\n\' \'{"EPHEMERAL_SOCKET_PATH":"/tmp/socket",'
                '"EPHEMERAL_EXECUTION_STATE_DIR":"/tmp/state",'
                '"EPHEMERAL_LEGACY_STATE_DIR":""}\'\n'
                "    ;;\n"
                "  --codex-env-config)\n"
                '    printf "%s\\n" "--config placeholder"\n'
                "    ;;\n"
                "  *)\n"
                "    exit 2\n"
                "    ;;\n"
                "esac\n",
                encoding="utf-8",
            )
            config.chmod(0o755)
            bin_directory = root / "bin"
            bin_directory.mkdir()
            codex = bin_directory / "codex"
            codex.write_text('#!/bin/sh\nprintf "%s" "codex-ok"\n', encoding="utf-8")
            codex.chmod(0o755)
            symlink = symlink_root / "codex-ephemeral"
            symlink.symlink_to(root / "codex-ephemeral")
            environment = {
                **os.environ,
                "EPHEMERAL_LOG_FILE": str(root / "session.jsonl"),
                "EPHEMERAL_SESSION_ID": "codex-launcher-symlink-test",
                "PATH": f"{bin_directory}{os.pathsep}{os.environ['PATH']}",
            }

            result = subprocess.run(
                [str(symlink), "--", "placeholder"],
                env=environment,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "codex-ok")
        finally:
            shutil.rmtree(root)
            shutil.rmtree(symlink_root)

    def test_session_helper_resolves_symlinked_script_path(self):
        root = Path(tempfile.mkdtemp())
        symlink_root = Path(tempfile.mkdtemp())
        try:
            shutil.copy(SESSION_ENV_HELPER, root / "ephemeral-session-env")
            config = root / "ephemeral-config"
            config.write_text(
                "#!/bin/sh\n"
                'printf \'%s\\n\' \'{"EPHEMERAL_EXECUTION_STATE_DIR":"/tmp/state",'
                '"EPHEMERAL_LEGACY_STATE_DIR":""}\'\n',
                encoding="utf-8",
            )
            config.chmod(0o755)
            symlink = symlink_root / "ephemeral-session-env"
            symlink.symlink_to(root / "ephemeral-session-env")
            environment = {
                **os.environ,
                "EPHEMERAL_LOG_FILE": str(root / "session.jsonl"),
                "EPHEMERAL_EXECUTION_STATE_DIR": "/tmp/state",
            }

            result = subprocess.run(
                [
                    "bash",
                    "-c",
                    'source "$1"; printf "%s" "$EPHEMERAL_EXECUTION_STATE_DIR"',
                    "bash",
                    str(symlink),
                ],
                env=environment,
                capture_output=True,
                text=True,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, "/tmp/state")
        finally:
            shutil.rmtree(root)
            shutil.rmtree(symlink_root)

    def test_invalid_buffer_environment_does_not_break_cli(self):
        environment = os.environ.copy()
        environment["EPHEMERAL_MAX_BUFFER_BYTES"] = "not-an-integer"
        result = subprocess.run(
            [sys.executable, "-m", "ephemeral_buffer_mcp.cli", "--help"],
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

        self.assertEqual(result.returncode, 0)
        self.assertIn("--max-output-bytes", result.stdout)
        self.assertIn("Ignoring invalid EPHEMERAL_MAX_BUFFER_BYTES", result.stderr)

    def test_send_to_mcp_reports_missing_socket(self):
        with patch.object(cli, "SOCKET_PATH", "/tmp/does-not-exist.sock"):
            result = cli.send_to_mcp("output")

        self.assertEqual(result["status"], "error")
        self.assertIn("socket not found", result["message"])

    def test_send_to_mcp_rejects_unisolated_strict_mode(self):
        with (
            patch.object(
                cli, "SETTINGS", load_settings({"EPHEMERAL_REQUIRE_ISOLATION": "1"})
            ),
            patch.object(cli, "SOCKET_PATH", "/tmp/ephemeral.sock"),
        ):
            result = cli.send_to_mcp("output")

        self.assertEqual(result["status"], "error")
        self.assertIn("Socket isolation is required", result["message"])

    def test_send_to_mcp_serializes_payload_and_reads_response(self):
        class FakeSocket:
            def __init__(self):
                self.sent = None
                self.closed = False
                self.response = bytearray(
                    encode_frame(
                        b'{"status":"ok","capture_id":"cap_test","label":"build",'
                        b'"line_count":1,"byte_size":6}'
                    )
                )

            def settimeout(self, value):
                self.timeout = value

            def connect(self, path):
                self.path = path

            def sendall(self, payload):
                self.sent = payload

            def recv(self, size):
                chunk = bytes(self.response[:size])
                del self.response[:size]
                return chunk

            def close(self):
                self.closed = True

        fake_socket = FakeSocket()
        with (
            patch.object(cli, "SOCKET_PATH", "/tmp/ephemeral.sock"),
            patch.object(cli.os.path, "exists", return_value=True),
            patch.object(cli.socket, "socket", return_value=fake_socket),
        ):
            result = cli.send_to_mcp(
                "output",
                label="build",
                content_type="log",
                truncated=True,
                original_byte_size=100,
            )

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["capture_id"], "cap_test")
        self.assertEqual(fake_socket.path, "/tmp/ephemeral.sock")
        self.assertTrue(fake_socket.closed)
        sent_length = decode_header(fake_socket.sent[:FRAME_HEADER_SIZE])
        self.assertEqual(
            json.loads(
                fake_socket.sent[FRAME_HEADER_SIZE : FRAME_HEADER_SIZE + sent_length]
            ),
            {
                "label": "build",
                "text": "output",
                "content_type": "log",
                "truncated": True,
                "original_byte_size": 100,
                "command_exit_code": None,
                "timed_out": False,
                "duration_ms": None,
            },
        )

    def test_send_to_mcp_forwards_and_returns_command_outcome_on_capture_error(self):
        class FakeSocket:
            def __init__(self):
                self.sent = None
                self.response = bytearray(
                    encode_frame(
                        json.dumps(
                            {
                                "status": "error",
                                "code": "capture_failed",
                                "message": "output could not be retained",
                                "capture_error": "label exceeds the buffer limit",
                                "capture_status": "failed",
                                "command_status": "cancelled",
                                "exit_code": 9,
                                "timed_out": False,
                                "command_cancelled": True,
                                "duration_ms": 2.5,
                                "cleanup_confirmed": False,
                            }
                        ).encode()
                    )
                )

            def settimeout(self, _value):
                pass

            def connect(self, _path):
                pass

            def sendall(self, payload):
                self.sent = payload

            def recv(self, size):
                chunk = bytes(self.response[:size])
                del self.response[:size]
                return chunk

            def close(self):
                pass

        fake_socket = FakeSocket()
        with (
            patch.object(cli, "SOCKET_PATH", "/tmp/ephemeral.sock"),
            patch.object(cli.os.path, "exists", return_value=True),
            patch.object(cli.socket, "socket", return_value=fake_socket),
        ):
            result = cli.send_to_mcp(
                "output",
                command_exit_code=9,
                timed_out=False,
                duration_ms=2.5,
                command_cancelled=True,
                cleanup_confirmed=False,
            )

        sent_length = decode_header(fake_socket.sent[:FRAME_HEADER_SIZE])
        request = json.loads(
            fake_socket.sent[FRAME_HEADER_SIZE : FRAME_HEADER_SIZE + sent_length]
        )
        self.assertTrue(request["command_cancelled"])
        self.assertFalse(request["cleanup_confirmed"])
        self.assertEqual(result["capture_status"], "failed")
        self.assertEqual(result["command_status"], "cancelled")
        self.assertEqual(result["exit_code"], 9)
        self.assertFalse(result["cleanup_confirmed"])
        self.assertEqual(result["capture_error"], "label exceeds the buffer limit")

        transport_error = cli._attach_cli_command_outcome(
            {
                "status": "error",
                "code": "socket_read_timeout",
                "message": "reply timed out",
            },
            command_exit_code=9,
            timed_out=False,
            duration_ms=2.5,
            command_cancelled=False,
            cleanup_confirmed=False,
        )
        self.assertEqual(transport_error["exit_code"], 9)
        self.assertNotIn("capture_status", transport_error)
        self.assertNotIn("capture_error", transport_error)

    def test_large_socket_frame_stops_upload_when_busy_response_arrives_first(self):
        client_socket, server_socket = socket.socketpair()
        busy_frame = encode_frame(
            b'{"status":"error","code":"server_busy","message":"retry"}'
        )
        try:
            server_socket.sendall(busy_frame)

            class ConnectedSocket:
                def __init__(self, wrapped):
                    self.wrapped = wrapped
                    self.sent = 0

                def __getattr__(self, name):
                    return getattr(self.wrapped, name)

                def connect(self, _path):
                    return None

                def send(self, payload):
                    self.sent += len(payload)
                    return self.wrapped.send(payload)

            connected_socket = ConnectedSocket(client_socket)
            with (
                patch.object(cli, "SOCKET_PATH", "/tmp/ephemeral.sock"),
                patch.object(cli.os.path, "exists", return_value=True),
                patch.object(cli.socket, "socket", return_value=connected_socket),
            ):
                result = cli.send_to_mcp("x" * 4096)

            self.assertEqual(result["code"], "server_busy")
            self.assertEqual(connected_socket.sent, 0)
        finally:
            client_socket.close()
            server_socket.close()

    def test_large_frame_selector_handles_partial_io_and_blocking(self):
        class FakeSelector:
            def __init__(self):
                self.events = [
                    cli.selectors.EVENT_READ | cli.selectors.EVENT_WRITE,
                    cli.selectors.EVENT_WRITE,
                    cli.selectors.EVENT_READ,
                    cli.selectors.EVENT_READ,
                    cli.selectors.EVENT_READ,
                ]
                self.modified = []

            def __enter__(self):
                return self

            def __exit__(self, *_exc_info):
                return False

            def register(self, *_args):
                return None

            def modify(self, _fileobj, events):
                self.modified.append(events)

            def select(self, _timeout):
                mask = self.events.pop(0)
                return [(None, mask)]

        response_frame = encode_frame(
            b'{"status":"ok","capture_id":"cap_test","label":"build",'
            b'"line_count":1,"byte_size":6}'
        )

        class FakeSocket:
            def __init__(self):
                self.recv_chunks = [
                    BlockingIOError(),
                    response_frame[:3],
                    response_frame[3 : FRAME_HEADER_SIZE + 2],
                    response_frame[FRAME_HEADER_SIZE + 2 :],
                ]
                self.send_calls = 0
                self.sent = bytearray()

            def setblocking(self, _value):
                return None

            def recv(self, _size):
                chunk = self.recv_chunks.pop(0)
                if isinstance(chunk, Exception):
                    raise chunk
                return chunk

            def send(self, payload):
                self.send_calls += 1
                if self.send_calls == 1:
                    raise BlockingIOError
                self.sent.extend(payload)
                return len(payload)

        fake_selector = FakeSelector()
        fake_socket = FakeSocket()
        with patch.object(cli.selectors, "DefaultSelector", return_value=fake_selector):
            result = cli._send_large_frame_with_early_response(fake_socket, b"z" * 2048)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(fake_socket.sent, b"z" * 2048)
        self.assertEqual(fake_selector.modified, [cli.selectors.EVENT_READ])

    def test_recv_response_enforces_declared_payload_limit(self):
        response = {"status": "error", "code": "server_busy", "message": "retry"}
        payload = json.dumps(response, separators=(",", ":")).encode("utf-8")
        frame = encode_frame(payload)

        class FakeSocket:
            def __init__(self, chunks):
                self.chunks = list(chunks)
                self.read_sizes = []

            def recv(self, size):
                self.read_sizes.append(size)
                return self.chunks.pop(0)

        exact = FakeSocket([frame[:FRAME_HEADER_SIZE], frame[FRAME_HEADER_SIZE:]])
        self.assertEqual(
            cli._recv_response(exact, max_payload_bytes=len(payload)), response
        )
        self.assertEqual(exact.read_sizes, [FRAME_HEADER_SIZE, len(payload)])

        oversized_payload = payload + b"!"
        oversized = encode_frame(oversized_payload)
        over = FakeSocket([oversized[:FRAME_HEADER_SIZE]])
        with self.assertRaisesRegex(
            socket_protocol.SocketFrameLimitError,
            f"declared frame payload exceeds {len(payload)} bytes",
        ):
            cli._recv_response(over, max_payload_bytes=len(payload))
        self.assertEqual(over.read_sizes, [FRAME_HEADER_SIZE])

        max_advertised = (
            socket_protocol.FRAME_MAGIC
            + bytes((socket_protocol.FRAME_VERSION,))
            + b"\xff\xff\xff\xff"
        )
        max_wire = FakeSocket([max_advertised])
        with self.assertRaisesRegex(socket_protocol.SocketFrameLimitError, "exceeds"):
            cli._recv_response(max_wire, max_payload_bytes=len(payload))
        self.assertEqual(max_wire.read_sizes, [FRAME_HEADER_SIZE])

    def test_large_frame_early_response_enforces_payload_limit(self):
        class FakeSelector:
            def __enter__(self):
                return self

            def __exit__(self, *_exc_info):
                return False

            def register(self, *_args):
                return None

            def modify(self, *_args):
                return None

            def select(self, _timeout):
                return [(None, cli.selectors.EVENT_READ)]

        response = {"status": "error", "code": "server_busy", "message": "retry"}
        payload = json.dumps(response, separators=(",", ":")).encode("utf-8")
        frame = encode_frame(payload)

        class FakeSocket:
            def __init__(self, chunks):
                self.chunks = list(chunks)
                self.recv_calls = 0

            def setblocking(self, _value):
                return None

            def recv(self, _size):
                self.recv_calls += 1
                return self.chunks.pop(0)

            def send(self, _payload):
                return len(_payload)

        exact = FakeSocket([frame])
        with patch.object(
            cli.selectors, "DefaultSelector", return_value=FakeSelector()
        ):
            self.assertEqual(
                cli._send_large_frame_with_early_response(
                    exact, b"z" * 2048, max_payload_bytes=len(payload)
                ),
                response,
            )

        oversized = encode_frame(payload + b"!")
        rejected = FakeSocket([oversized])
        with (
            patch.object(cli.selectors, "DefaultSelector", return_value=FakeSelector()),
            self.assertRaisesRegex(
                socket_protocol.SocketFrameLimitError,
                f"declared frame payload exceeds {len(payload)} bytes",
            ),
        ):
            cli._send_large_frame_with_early_response(
                rejected, b"z" * 2048, max_payload_bytes=len(payload)
            )
        self.assertEqual(rejected.recv_calls, 1)

    def test_large_frame_selector_handles_early_response_eof_and_timeout(self):
        class FakeSelector:
            def __init__(self, events):
                self.events = events
                self.select_calls = 0

            def __enter__(self):
                return self

            def __exit__(self, *_exc_info):
                return False

            def register(self, *_args):
                return None

            def modify(self, *_args):
                return None

            def select(self, _timeout):
                self.select_calls += 1
                if not self.events:
                    return []
                return [(None, self.events.pop(0))]

        class FakeSocket:
            def __init__(self, chunks):
                self.chunks = list(chunks)
                self.sent = 0

            def setblocking(self, _value):
                return None

            def recv(self, _size):
                chunk = self.chunks.pop(0)
                if isinstance(chunk, Exception):
                    raise chunk
                return chunk

            def send(self, payload):
                self.sent += len(payload)
                return len(payload)

        busy_frame = encode_frame(
            b'{"status":"error","code":"server_busy","message":"retry"}'
        )
        selector = FakeSelector([cli.selectors.EVENT_READ | cli.selectors.EVENT_WRITE])
        early_socket = FakeSocket([busy_frame])
        with patch.object(cli.selectors, "DefaultSelector", return_value=selector):
            early = cli._send_large_frame_with_early_response(early_socket, b"z" * 2048)
        self.assertEqual(early["code"], "server_busy")
        self.assertEqual(early_socket.sent, 0)

        eof_selector = FakeSelector([cli.selectors.EVENT_READ])
        with patch.object(cli.selectors, "DefaultSelector", return_value=eof_selector):
            with self.assertRaisesRegex(ValueError, "truncated socket response"):
                cli._send_large_frame_with_early_response(
                    FakeSocket([b""]), b"z" * 2048
                )

        timeout_selector = FakeSelector([])
        with patch.object(
            cli.selectors, "DefaultSelector", return_value=timeout_selector
        ):
            with self.assertRaises(socket.timeout):
                cli._send_large_frame_with_early_response(FakeSocket([]), b"z" * 2048)

        expired_selector = FakeSelector([cli.selectors.EVENT_WRITE])
        with (
            patch.object(
                cli.selectors, "DefaultSelector", return_value=expired_selector
            ),
            patch.object(
                cli,
                "SETTINGS",
                load_settings({"EPHEMERAL_SOCKET_TIMEOUT_SECONDS": "1"}),
            ),
            patch.object(cli.time, "monotonic", side_effect=[10.0, 11.1]),
        ):
            with self.assertRaises(socket.timeout):
                cli._send_large_frame_with_early_response(FakeSocket([]), b"z" * 2048)
        self.assertEqual(expired_selector.select_calls, 0)

    def test_large_frame_send_error_surfaces_buffered_server_response(self):
        class FakeSelector:
            def __enter__(self):
                return self

            def __exit__(self, *_exc_info):
                return False

            def register(self, *_args):
                return None

            def select(self, _timeout):
                return [(None, cli.selectors.EVENT_WRITE)]

        response_frame = encode_frame(
            b'{"status":"error","code":"server_busy","message":"retry"}'
        )

        class FakeSocket:
            def setblocking(self, _value):
                return None

            def send(self, _payload):
                raise ConnectionResetError("peer closed during upload")

            def recv(self, _size):
                return response_frame

        with patch.object(
            cli.selectors, "DefaultSelector", return_value=FakeSelector()
        ):
            result = cli._send_large_frame_with_early_response(
                FakeSocket(), b"z" * 2048
            )

        self.assertEqual(result["code"], "server_busy")
        self.assertEqual(result["message"], "retry")

    def test_read_buffered_early_response_handles_incomplete_and_closed_peers(self):
        response = {"status": "error", "code": "server_busy", "message": "retry"}
        frame = encode_frame(json.dumps(response).encode("utf-8"))

        class FakeSocket:
            def __init__(self, outcome):
                self.outcome = outcome

            def recv(self, _size):
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                return self.outcome

        self.assertEqual(
            cli._read_buffered_early_response(FakeSocket(b""), bytearray(frame)),
            response,
        )
        self.assertIsNone(
            cli._read_buffered_early_response(FakeSocket(b""), bytearray())
        )
        self.assertIsNone(
            cli._read_buffered_early_response(
                FakeSocket(BlockingIOError()), bytearray()
            )
        )

    def test_read_buffered_early_response_enforces_payload_limit(self):
        response = {"status": "error", "code": "server_busy", "message": "retry"}
        payload = json.dumps(response, separators=(",", ":")).encode("utf-8")
        frame = encode_frame(payload)

        class FakeSocket:
            def __init__(self, outcome):
                self.chunks = [outcome, b""]
                self.recv_calls = 0

            def recv(self, _size):
                self.recv_calls += 1
                return self.chunks.pop(0)

        exact = FakeSocket(frame[FRAME_HEADER_SIZE:])
        self.assertEqual(
            cli._read_buffered_early_response(
                exact,
                bytearray(frame[:FRAME_HEADER_SIZE]),
                max_payload_bytes=len(payload),
            ),
            response,
        )

        oversized = encode_frame(payload + b"!")
        rejected = FakeSocket(b"")
        with self.assertRaisesRegex(
            socket_protocol.SocketFrameLimitError,
            f"declared frame payload exceeds {len(payload)} bytes",
        ):
            cli._read_buffered_early_response(
                rejected,
                bytearray(oversized[:FRAME_HEADER_SIZE]),
                max_payload_bytes=len(payload),
            )
        self.assertEqual(rejected.recv_calls, 0)

    def test_large_frame_send_error_is_preserved_without_complete_response(self):
        class FakeSelector:
            def __enter__(self):
                return self

            def __exit__(self, *_exc_info):
                return False

            def register(self, *_args):
                return None

            def select(self, _timeout):
                return [(None, cli.selectors.EVENT_WRITE)]

        class FakeSocket:
            def setblocking(self, _value):
                return None

            def send(self, _payload):
                raise BrokenPipeError("upload pipe closed")

            def recv(self, _size):
                return b""

        with patch.object(
            cli.selectors, "DefaultSelector", return_value=FakeSelector()
        ):
            with self.assertRaisesRegex(BrokenPipeError, "upload pipe closed"):
                cli._send_large_frame_with_early_response(FakeSocket(), b"z" * 2048)

    def test_large_frame_decoder_waits_for_header_and_complete_payload(self):
        frame = encode_frame(
            b'{"status":"ok","capture_id":"cap_test","label":"build",'
            b'"line_count":1,"byte_size":6}'
        )
        self.assertIsNone(cli._decode_available_response(bytearray(frame[:3])))
        self.assertIsNone(cli._decode_available_response(bytearray(frame[:-1])))
        self.assertEqual(
            cli._decode_available_response(bytearray(frame)),
            {
                "status": "ok",
                "capture_id": "cap_test",
                "label": "build",
                "line_count": 1,
                "byte_size": 6,
            },
        )

    def test_send_to_mcp_reports_transport_failure(self):
        with (
            patch.object(cli, "SOCKET_PATH", "/tmp/ephemeral.sock"),
            patch.object(cli.os.path, "exists", return_value=True),
            patch.object(
                cli.socket, "socket", side_effect=OSError("connection refused")
            ),
        ):
            result = cli.send_to_mcp("output")

        self.assertEqual(result["status"], "error")
        self.assertIn("connection refused", result["message"])

    def test_send_to_mcp_applies_socket_timeout_and_closes_on_timeout(self):
        class StalledSocket:
            def settimeout(self, value):
                self.timeout = value

            def connect(self, _path):
                pass

            def sendall(self, _payload):
                pass

            def shutdown(self, _mode):
                pass

            def recv(self, _size):
                raise socket.timeout()

            def close(self):
                self.closed = True

        stalled = StalledSocket()
        with (
            patch.object(
                cli,
                "SETTINGS",
                load_settings({"EPHEMERAL_SOCKET_TIMEOUT_SECONDS": "1.5"}),
            ),
            patch.object(cli, "SOCKET_PATH", "/tmp/ephemeral.sock"),
            patch.object(cli.os.path, "exists", return_value=True),
            patch.object(cli.socket, "socket", return_value=stalled),
        ):
            result = cli.send_to_mcp("output")

        self.assertEqual(result["status"], "error")
        self.assertIn("Timed out communicating", result["message"])
        self.assertEqual(stalled.timeout, 1.5)
        self.assertTrue(stalled.closed)

    def test_stdin_capture_forwards_truncation_metadata(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_test",
            "label": "Piped STDIN",
        }
        with (
            patch.object(cli, "send_to_mcp", return_value=response) as send,
            patch.object(sys, "argv", ["cli.py", "--max-output-bytes", "1024"]),
            patch.object(sys, "stdin", io.StringIO("x" * 2000)),
        ):
            cli.main()

        payload = send.call_args.args[0]
        kwargs = send.call_args.kwargs
        self.assertTrue(kwargs["truncated"])
        self.assertEqual(kwargs["original_byte_size"], 2000)
        self.assertLessEqual(len(payload.encode("utf-8")), 1024)

    def test_implicit_output_limit_is_clamped_to_cli_minimum(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_test",
            "label": "echo ok",
        }
        settings = SimpleNamespace(max_buffer_bytes=SimpleNamespace(value=128))
        with (
            patch.object(cli, "SETTINGS", settings),
            patch.object(
                cli, "run_command_bounded", return_value=("ok\n", 0, False, 3, False)
            ) as run,
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(sys, "argv", ["cli.py", "--", "echo", "ok"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 0)
        self.assertEqual(run.call_args.args[2], 512)

    def test_binary_stdin_capture_uses_buffer(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_binary",
            "label": "Piped STDIN",
        }
        stdin = SimpleNamespace(
            isatty=lambda: False, buffer=io.BytesIO(b"binary input")
        )
        with (
            patch.object(cli, "send_to_mcp", return_value=response) as send,
            patch.object(sys, "argv", ["cli.py"]),
            patch.object(sys, "stdin", stdin),
        ):
            cli.main()

        self.assertEqual(send.call_args.args[0], "binary input")

    def test_invalid_binary_stdin_is_bounded_after_decoding(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_binary",
            "label": "Piped STDIN",
        }
        stdin = SimpleNamespace(isatty=lambda: False, buffer=io.BytesIO(b"\xff" * 600))
        with (
            patch.object(cli, "send_to_mcp", return_value=response) as send,
            patch.object(sys, "argv", ["cli.py", "--max-output-bytes", "512"]),
            patch.object(sys, "stdin", stdin),
        ):
            cli.main()

        payload = send.call_args.args[0]
        self.assertLessEqual(len(payload.encode("utf-8")), 512)
        self.assertTrue(send.call_args.kwargs["truncated"])
        self.assertEqual(send.call_args.kwargs["original_byte_size"], 600)

    def test_wrapped_command_reports_timeout(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_timeout",
            "label": "sleep",
        }
        with (
            patch.object(
                cli,
                "run_command_bounded",
                return_value=("partial", 124, False, 7, True),
            ),
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(
                sys, "argv", ["cli.py", "--timeout-seconds", "0.5", "--", "sleep", "10"]
            ),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 124)
        self.assertIn("timed out after 0.5s", stderr.getvalue())

    def test_stdin_capture_reports_warning(self):
        response = {"status": "error", "message": "socket unavailable"}
        with (
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(sys, "argv", ["cli.py"]),
            patch.object(sys, "stdin", io.StringIO("input")),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 1)
        self.assertIn("socket unavailable", stderr.getvalue())

    def test_tty_without_command_prints_help(self):
        stdin = SimpleNamespace(isatty=lambda: True)
        with (
            patch.object(sys, "argv", ["cli.py"]),
            patch.object(sys, "stdin", stdin),
            patch.object(sys, "stdout", io.StringIO()) as stdout,
        ):
            cli.main()

        self.assertIn("Pipe output into Ephemeral Buffer", stdout.getvalue())

    def test_module_entrypoint_runs_main(self):
        stdout = io.StringIO()
        with (
            patch.object(sys, "argv", ["ephbuf"]),
            patch.object(sys, "stdin", SimpleNamespace(isatty=lambda: True)),
            patch.object(sys, "stdout", stdout),
        ):
            runpy.run_module("ephemeral_buffer_mcp.cli", run_name="__main__")

        self.assertIn("Pipe output into Ephemeral Buffer", stdout.getvalue())

    def test_wrapped_command_forwards_exit_code_and_label(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_test",
            "label": "build",
            "summary": {"schema_version": 1, "execution_status": "captured"},
        }
        with (
            patch.object(
                cli,
                "run_command_bounded",
                return_value=("command output", 3, False, 14, False),
            ) as run,
            patch.object(cli, "send_to_mcp", return_value=response) as send,
            patch.object(
                sys, "argv", ["cli.py", "--label", "build", "--", "echo", "ok"]
            ),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 3)
        run.assert_called_once_with(
            "echo ok", None, cli.SETTINGS.max_buffer_bytes.value, None
        )
        self.assertEqual(send.call_args.kwargs["label"], "build")
        self.assertIsInstance(send.call_args.kwargs["duration_ms"], float)
        self.assertIn('"schema_version":1', stderr.getvalue())

    def test_wrapped_command_normalizes_signal_exit_code(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_signal",
            "label": "signal",
        }
        with (
            patch.object(
                cli,
                "run_command_bounded",
                return_value=("command output", -15, False, 14, False),
            ),
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(sys, "argv", ["cli.py", "--label", "signal", "--", "true"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 143)

    def test_wrapped_command_forwards_execution_duration(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_test",
            "label": "build",
        }
        with (
            patch.object(
                cli, "run_command_bounded", return_value=("output", 0, False, 6, False)
            ),
            patch.object(cli.time, "perf_counter", side_effect=[10.0, 10.25]),
            patch.object(cli, "send_to_mcp", return_value=response) as send,
            patch.object(sys, "argv", ["cli.py", "--", "echo", "ok"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 0)
        self.assertEqual(send.call_args.kwargs["duration_ms"], 250.0)

    def test_wrapped_command_preserves_argument_boundaries(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_test",
            "label": "build",
        }
        command = [
            sys.executable,
            "-c",
            "import sys; print(repr(sys.argv[1:]));",
            "two words",
            "$(printf unsafe)",
        ]
        with (
            patch.object(
                cli,
                "run_command_bounded",
                return_value=(
                    "['two words', '$(printf unsafe)']\n",
                    0,
                    False,
                    37,
                    False,
                ),
            ) as run,
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(sys, "argv", ["cli.py", "--", *command]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 0)
        run.assert_called_once_with(
            shlex.join(command), None, cli.SETTINGS.max_buffer_bytes.value, None
        )

    def test_wrapped_command_does_not_reinterpret_literal_command_substitution(self):
        response = {
            "status": "ok",
            "line_count": 1,
            "capture_id": "cap_test",
            "label": "build",
        }
        command = [
            sys.executable,
            "-c",
            "import sys; print(sys.argv[1])",
            "$(printf unsafe)",
        ]
        with (
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(sys, "argv", ["cli.py", "--", *command]),
            patch.object(sys, "stdout", io.StringIO()) as stdout,
            patch.object(sys, "stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 0)
        self.assertIn("$(printf unsafe)", stdout.getvalue())

    def test_wrapped_command_reports_capture_warning(self):
        response = {"status": "error", "message": "socket unavailable"}
        with (
            patch.object(
                cli, "run_command_bounded", return_value=("output", 0, False, 6, False)
            ),
            patch.object(cli, "send_to_mcp", return_value=response),
            patch.object(sys, "argv", ["cli.py", "--", "echo", "ok"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 1)
        self.assertIn("socket unavailable", stderr.getvalue())

    def test_wrapped_command_capture_failure_preserves_command_exit_and_metadata(self):
        response = {
            "status": "error",
            "code": "capture_failed",
            "message": "output could not be retained",
        }
        command_result = BoundedCommandResult(
            "output",
            9,
            False,
            6,
            False,
            cleanup_confirmed=False,
            cancelled=True,
        )
        with (
            patch.object(cli, "run_command_bounded", return_value=command_result),
            patch.object(cli, "send_to_mcp", return_value=response) as send,
            patch.object(sys, "argv", ["cli.py", "--", "echo", "ok"]),
            patch.object(sys, "stdout", io.StringIO()),
            patch.object(sys, "stderr", io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 9)
        self.assertTrue(send.call_args.kwargs["command_cancelled"])
        self.assertFalse(send.call_args.kwargs["cleanup_confirmed"])

    def test_wrapped_command_reports_invalid_output_limit(self):
        with (
            patch.object(
                cli, "run_command_bounded", side_effect=ValueError("limit too small")
            ),
            patch.object(sys, "argv", ["cli.py", "--", "echo", "ok"]),
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 2)

    def test_stdin_reports_invalid_output_limit_without_traceback(self):
        with (
            patch.object(
                sys,
                "argv",
                ["cli.py", "--max-output-bytes", "511"],
            ),
            patch.object(sys, "stdin", io.StringIO("input")),
            patch.object(sys, "stderr", io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as exit_result:
                cli.main()

        self.assertEqual(exit_result.exception.code, 2)
        self.assertIn("must be at least 512", stderr.getvalue())
        self.assertNotIn("Traceback", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
