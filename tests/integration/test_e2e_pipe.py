"""
Test the end-to-end socket IPC and CLI piping against the running server.
"""

import os
import json
import select
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager
from pathlib import Path

from ephemeral_buffer_mcp.server import (
    SOCKET_JSON_MAX_EXPANSION,
    SOCKET_PAYLOAD_OVERHEAD,
)
from ephemeral_buffer_mcp.socket_protocol import (
    FRAME_HEADER_SIZE,
    decode_header,
    encode_frame,
)
from tests.paths import REPOSITORY_ROOT

PROJECT_ROOT = REPOSITORY_ROOT


def recv_exact(sock, size):
    chunks = []
    while sum(len(chunk) for chunk in chunks) < size:
        chunk = sock.recv(size - sum(len(part) for part in chunks))
        if not chunk:
            raise AssertionError("truncated framed response")
        chunks.append(chunk)
    return b"".join(chunks)


class TestEndToEndPipe(unittest.TestCase):
    @contextmanager
    def _isolated_server(self, socket_path=None, *, expected_socket_error=None):
        with tempfile.TemporaryDirectory(prefix="ephemeral-buffer-e2e-") as temp_dir:
            temp_root = Path(temp_dir)
            isolated_socket_path = (
                Path(socket_path)
                if socket_path is not None
                else temp_root / "ephemeral-buffer.sock"
            )
            execution_state_dir = temp_root / "executions"
            test_env = os.environ.copy()
            test_env.update(
                {
                    "PYTHONPATH": os.pathsep.join(
                        filter(
                            None,
                            [str(PROJECT_ROOT / "src"), test_env.get("PYTHONPATH", "")],
                        )
                    ),
                    "EPHEMERAL_SOCKET_PATH": str(isolated_socket_path),
                    "EPHEMERAL_EXECUTION_STATE_DIR": str(execution_state_dir),
                    "EPHEMERAL_DISABLE_SOCKET_SERVER": "0",
                    "EPHEMERAL_MAX_BUFFER_BYTES": "1024",
                }
            )

            proc = subprocess.Popen(
                [sys.executable, "-m", "ephemeral_buffer_mcp.server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=test_env,
            )
            try:
                if expected_socket_error is not None:
                    self._wait_for_socket_error(proc, expected_socket_error)
                else:
                    deadline = time.monotonic() + 30
                    while (
                        not isolated_socket_path.exists()
                        and time.monotonic() < deadline
                    ):
                        time.sleep(0.1)

                    self.assertTrue(
                        isolated_socket_path.exists(),
                        "Socket should be created by server before the deadline",
                    )
                yield str(isolated_socket_path), test_env
            finally:
                proc.terminate()
                try:
                    proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()

    def _wait_for_socket_error(self, proc, expected_error):
        deadline = time.monotonic() + 5
        expected_error_bytes = expected_error.encode("utf-8")
        captured = bytearray()
        while True:
            remaining = deadline - time.monotonic()
            self.assertGreater(
                remaining, 0, f"server did not report {expected_error!r}"
            )
            readable, _writable, _exceptional = select.select(
                [proc.stderr.fileno()], [], [], remaining
            )
            self.assertTrue(readable, f"server did not report {expected_error!r}")
            chunk = os.read(proc.stderr.fileno(), 4096)
            self.assertTrue(chunk, f"server exited before reporting {expected_error!r}")
            captured.extend(chunk)
            if expected_error_bytes in captured:
                return

    def test_stdio_short_request_gets_response_while_pipe_stays_open(self):
        with tempfile.TemporaryDirectory(
            prefix="ephemeral-buffer-stdio-pipe-"
        ) as temp_dir:
            test_env = os.environ.copy()
            test_env.update(
                {
                    "PYTHONPATH": os.pathsep.join(
                        filter(
                            None,
                            [
                                str(PROJECT_ROOT / "src"),
                                test_env.get("PYTHONPATH", ""),
                            ],
                        )
                    ),
                    "EPHEMERAL_SESSION_ID": "persistent-stdio-pipe-test",
                    "EPHEMERAL_EXECUTION_STATE_DIR": str(Path(temp_dir) / "executions"),
                    "EPHEMERAL_DISABLE_SOCKET_SERVER": "1",
                    "EPHEMERAL_ALLOW_STDIO_WITHOUT_SOCKET": "1",
                    "EPHEMERAL_MAX_BUFFER_BYTES": "1024",
                    "EPHEMERAL_MAX_MCP_REQUEST_BYTES": "4096",
                }
            )
            request = {
                "jsonrpc": "2.0",
                "id": "persistent-pipe",
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {
                        "name": "persistent-pipe-test",
                        "version": "1.0",
                    },
                },
            }
            proc = subprocess.Popen(
                [sys.executable, "-m", "ephemeral_buffer_mcp.server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                env=test_env,
            )
            try:
                proc.stdin.write(
                    json.dumps(request, separators=(",", ":")).encode("utf-8") + b"\n"
                )
                proc.stdin.flush()

                readable, _writable, _exceptional = select.select(
                    [proc.stdout], [], [], 10
                )
                self.assertTrue(
                    readable,
                    "server did not respond while stdin remained open",
                )
                response_line = proc.stdout.readline()
                response = json.loads(response_line)
                self.assertEqual(response["id"], "persistent-pipe")
                self.assertIn("result", response)
                self.assertNotIn("error", response)
                self.assertIsNone(proc.poll())
            finally:
                proc.terminate()
                try:
                    proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.communicate()

    def _exercise_pipe_to_socket(self):
        with self._isolated_server() as (isolated_socket_path, test_env):
            simulated_log = (
                "Running test suite: OrderService\n"
                "✓ test_create_order passed (12ms)\n"
                "✓ test_cancel_order passed (8ms)\n"
                "✗ test_refund_order failed:\n"
                "  Error: GatewayTimeout at PaymentProcessor.processRefund (payments.ts:89:15)\n"
                "  Caused by: upstream proxy 10.0.4.12 returned 504 Gateway Timeout\n"
                "Tests completed: 2 passed, 1 failed.\n"
            )

            pipe_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ephemeral_buffer_mcp.cli",
                    "--label",
                    "order-tests",
                ],
                input=simulated_log,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=test_env,
            )
            self.assertIn("Successfully captured", pipe_proc.stderr)
            self.assertIn("order-tests", pipe_proc.stderr)

            bounded_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ephemeral_buffer_mcp.cli",
                    "--label",
                    "bounded-pipe",
                    "--max-output-bytes",
                    "1024",
                ],
                input="HEAD" * 1000 + "TAIL",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=test_env,
            )
            self.assertEqual(bounded_proc.returncode, 0)
            self.assertIn("Successfully captured", bounded_proc.stderr)
            self.assertIn("bounded-pipe", bounded_proc.stderr)

            oversized_socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                oversized_socket.connect(isolated_socket_path)
                try:
                    oversized_socket.sendall(
                        encode_frame(
                            b"x"
                            * (
                                1024 * SOCKET_JSON_MAX_EXPANSION
                                + SOCKET_PAYLOAD_OVERHEAD
                                + 1
                            )
                        )
                    )
                except BrokenPipeError:
                    # The server may close as soon as it observes the bounded read.
                    pass
                header = recv_exact(oversized_socket, FRAME_HEADER_SIZE)
                response_length = decode_header(header)
                response = recv_exact(oversized_socket, response_length).decode("utf-8")
            finally:
                oversized_socket.close()
            self.assertIn('"status": "error"', response)
            self.assertIn("exceed", response)

    def test_pipe_to_socket_preserves_inherited_live_socket(self):
        with tempfile.TemporaryDirectory(
            prefix="ephemeral-buffer-inherited-"
        ) as temp_dir:
            inherited_socket_path = Path(temp_dir) / "inherited.sock"
            with socket.socket(
                socket.AF_UNIX, socket.SOCK_STREAM
            ) as inherited_listener:
                inherited_listener.bind(str(inherited_socket_path))
                inherited_listener.listen()
                with self._isolated_server(
                    socket_path=inherited_socket_path,
                    expected_socket_error=f"Socket already in use at {inherited_socket_path}",
                ):
                    pass

                probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    probe.connect(str(inherited_socket_path))
                finally:
                    probe.close()

    def test_second_server_on_same_socket_fails_promptly_with_conflict(self):
        with self._isolated_server() as (socket_path, _test_env):
            started_at = time.monotonic()
            with self._isolated_server(
                socket_path=Path(socket_path),
                expected_socket_error=f"Socket already in use at {socket_path}",
            ):
                pass

            self.assertLess(time.monotonic() - started_at, 2.0)

    def test_pipe_to_socket_preserves_inherited_regular_file(self):
        original_contents = b"leave this inherited file alone\n"
        with tempfile.TemporaryDirectory(
            prefix="ephemeral-buffer-inherited-"
        ) as temp_dir:
            inherited_file_path = Path(temp_dir) / "inherited.sock"
            inherited_file_path.write_bytes(original_contents)
            with self._isolated_server(
                socket_path=inherited_file_path,
                expected_socket_error=(
                    "Socket path exists but is not a Unix socket: "
                    f"{inherited_file_path}"
                ),
            ):
                pass

            self.assertEqual(inherited_file_path.read_bytes(), original_contents)

    def test_pipe_to_socket_captures_and_bounds_input(self):
        self._exercise_pipe_to_socket()


if __name__ == "__main__":
    unittest.main()
