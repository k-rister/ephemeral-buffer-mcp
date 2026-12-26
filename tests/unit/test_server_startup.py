"""Split server contract tests."""

import asyncio
import io
import logging
import os
import runpy
import select
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch


import ephemeral_buffer_mcp.config as config

from tests.unit.server_test_helpers import (
    FAKE_BOUND_SOCKET,
    FakeBoundSocket,
    FakeProbeSocket,
    mock_startup_server,
    settings_with_environment,
    successful_socket_probe_connector,
)

import ephemeral_buffer_mcp.mcp_transport as mcp_transport
import ephemeral_buffer_mcp.server as server
import ephemeral_buffer_mcp.socket_transport as socket_transport


class TestSocketServerStartup(unittest.TestCase):
    def test_new_socket_probe_uses_unix_stream_socket(self):
        probe = socket_transport._new_socket_probe()
        try:
            self.assertEqual(probe.family, socket.AF_UNIX)
            self.assertEqual(probe.type & socket.SOCK_STREAM, socket.SOCK_STREAM)
        finally:
            probe.close()

    def test_bind_socket_probe_falls_back_to_another_short_directory(self):
        class FallbackProbe(FakeProbeSocket):
            def __init__(self):
                super().__init__()
                self.attempted_addresses = []

            def bind(self, address):
                self.attempted_addresses.append(address)
                if address.startswith("/tmp/"):
                    raise OSError("probe path unavailable")
                super().bind(address)

        probe = FallbackProbe()
        with patch.object(socket_transport.tempfile, "gettempdir", return_value="/tmp"):
            address = socket_transport._bind_socket_probe(
                probe, "/tmp/socket_transport.sock"
            )

        self.assertEqual(address, probe.address)
        self.assertTrue(address.startswith("/var/tmp/"))
        self.assertEqual(len(probe.attempted_addresses), 2)

    def test_bind_socket_probe_raises_after_all_unique_directories_fail(self):
        class FailingProbe(FakeProbeSocket):
            def __init__(self):
                super().__init__()
                self.attempted_addresses = []

            def bind(self, address):
                self.attempted_addresses.append(address)
                raise OSError(f"cannot bind {address}")

        probe = FailingProbe()
        with patch.object(socket_transport.tempfile, "gettempdir", return_value="/tmp"):
            with self.assertRaisesRegex(OSError, "cannot bind"):
                socket_transport._bind_socket_probe(probe, "/tmp/socket_transport.sock")

        self.assertEqual(len(probe.attempted_addresses), 2)

    def test_startup_path_is_deterministic_and_never_longer_than_configured(self):
        with tempfile.TemporaryDirectory() as directory:
            configured_path = os.path.join(directory, "configured.socket")
            private_path = socket_transport._startup_socket_path(configured_path)

            self.assertEqual(
                private_path,
                socket_transport._startup_socket_path(configured_path),
            )
            self.assertTrue(os.path.basename(private_path).startswith("."))
            self.assertLessEqual(
                len(os.fsencode(private_path)), len(os.fsencode(configured_path))
            )

    def test_startup_path_rejects_tiny_and_digest_equal_names(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(
                socket_transport._startup_socket_path(os.path.join(directory, "s"))
            )

        digest = SimpleNamespace(hexdigest=lambda: "abc")
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(socket_transport.hashlib, "sha256", return_value=digest),
        ):
            self.assertIsNone(
                socket_transport._startup_socket_path(os.path.join(directory, ".abc"))
            )

    def test_reclaim_stale_startup_socket_recovers_dead_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            private_path = os.path.join(directory, ".stale")
            stale_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stale_listener.bind(private_path)
            except PermissionError as exc:
                stale_listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            stale_listener.close()

            self.assertTrue(
                socket_transport._reclaim_stale_startup_socket(private_path)
            )
            self.assertFalse(os.path.exists(private_path))

    def test_reclaim_startup_socket_handles_missing_and_inaccessible_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            private_path = os.path.join(directory, ".private")
            with (
                patch.object(socket_transport.os.path, "lexists", return_value=True),
                patch.object(
                    socket_transport,
                    "_socket_identity",
                    side_effect=FileNotFoundError(),
                ),
            ):
                self.assertTrue(
                    socket_transport._reclaim_stale_startup_socket(private_path)
                )

            with (
                patch.object(socket_transport.os.path, "lexists", return_value=True),
                patch.object(
                    socket_transport, "_socket_identity", side_effect=PermissionError()
                ),
                patch.object(socket_transport, "log_event") as log_event,
            ):
                self.assertFalse(
                    socket_transport._reclaim_stale_startup_socket(private_path)
                )

            self.assertIn(
                call(
                    socket_transport.LOGGER,
                    logging.WARNING,
                    "socket_cleanup_failed",
                    socket_path=private_path,
                    error_type="PermissionError",
                ),
                log_event.call_args_list,
            )

            probe = Mock()
            probe.connect.side_effect = FileNotFoundError()
            with (
                patch.object(socket_transport.os.path, "lexists", return_value=True),
                patch.object(socket_transport, "_socket_identity", return_value=(1, 2)),
                patch.object(socket_transport, "_new_socket_probe", return_value=probe),
            ):
                self.assertTrue(
                    socket_transport._reclaim_stale_startup_socket(private_path)
                )
            probe.close.assert_called_once_with()

    def test_reclaim_startup_socket_contains_cleanup_and_probe_errors(self):
        cases = (
            (ConnectionRefusedError(), FileNotFoundError(), True, False),
            (ConnectionRefusedError(), PermissionError(), False, True),
            (OSError("probe denied"), None, False, True),
        )
        for probe_error, cleanup_error, expected_result, expect_log in cases:
            with self.subTest(probe=type(probe_error).__name__):
                probe = Mock()
                probe.connect.side_effect = probe_error
                cleanup_kwargs = (
                    {"side_effect": cleanup_error}
                    if cleanup_error is not None
                    else {"return_value": False}
                )
                with (
                    patch.object(
                        socket_transport.os.path, "lexists", return_value=True
                    ),
                    patch.object(
                        socket_transport, "_socket_identity", return_value=(1, 2)
                    ),
                    patch.object(
                        socket_transport, "_new_socket_probe", return_value=probe
                    ),
                    patch.object(
                        socket_transport,
                        "_unlink_socket_if_identity_unlocked",
                        **cleanup_kwargs,
                    ) as cleanup,
                    patch.object(socket_transport, "log_event") as log_event,
                ):
                    self.assertEqual(
                        socket_transport._reclaim_stale_startup_socket("/tmp/private"),
                        expected_result,
                    )

                probe.close.assert_called_once_with()
                if isinstance(probe_error, ConnectionRefusedError):
                    cleanup.assert_called_once_with("/tmp/private", (1, 2))
                else:
                    cleanup.assert_not_called()
                self.assertEqual(
                    any(
                        call_args.args[2] == "socket_cleanup_failed"
                        for call_args in log_event.call_args_list
                    ),
                    expect_log,
                )

    def test_locked_cleanup_reuses_held_path_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "ephemeral.sock")
            with patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                return_value=True,
            ) as cleanup:
                with socket_transport._socket_path_lock(path):
                    self.assertTrue(
                        socket_transport._unlink_socket_if_identity(path, (1, 2))
                    )

            cleanup.assert_called_once_with(path, (1, 2))

    def test_reclaim_startup_socket_preserves_unusable_candidates(self):
        with tempfile.TemporaryDirectory() as directory:
            regular_path = os.path.join(directory, ".regular")
            Path(regular_path).write_text("occupied", encoding="utf-8")
            self.assertFalse(
                socket_transport._reclaim_stale_startup_socket(regular_path)
            )
            self.assertEqual(Path(regular_path).read_text(encoding="utf-8"), "occupied")

            live_path = os.path.join(directory, ".live")
            live_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                live_listener.bind(live_path)
            except PermissionError as exc:
                live_listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            live_listener.listen()
            try:
                self.assertFalse(
                    socket_transport._reclaim_stale_startup_socket(live_path)
                )
                self.assertTrue(os.path.exists(live_path))
            finally:
                live_listener.close()

    def test_reclaim_startup_socket_preserves_replacement_during_cleanup(self):
        with tempfile.TemporaryDirectory() as directory:
            private_path = os.path.join(directory, ".replaced")
            stale_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stale_listener.bind(private_path)
            except PermissionError as exc:
                stale_listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            stale_listener.close()

            def replace_candidate(path, _identity):
                os.unlink(path)
                Path(path).write_text("replacement", encoding="utf-8")
                return False

            with patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                side_effect=replace_candidate,
            ):
                self.assertFalse(
                    socket_transport._reclaim_stale_startup_socket(private_path)
                )

            self.assertEqual(
                Path(private_path).read_text(encoding="utf-8"), "replacement"
            )

    def test_private_cleanup_preserves_replacement_after_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            private_path = os.path.join(directory, ".private")
            public_path = os.path.join(directory, "ephemeral.sock")
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener.bind(private_path)
            except PermissionError as exc:
                listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")

            replacement_path = os.path.join(directory, "replacement")
            try:
                private_identity = os.lstat(private_path)
                expected_identity = (private_identity.st_dev, private_identity.st_ino)
                os.link(private_path, public_path)
                Path(replacement_path).write_text("replacement", encoding="utf-8")
                os.rename(replacement_path, private_path)

                self.assertFalse(
                    socket_transport._unlink_socket_if_identity_unlocked(
                        private_path, expected_identity
                    )
                )
                self.assertEqual(
                    Path(private_path).read_text(encoding="utf-8"), "replacement"
                )
                self.assertTrue(os.path.exists(public_path))
            finally:
                listener.close()
                try:
                    os.unlink(public_path)
                except FileNotFoundError:
                    pass

    def test_unusable_private_candidate_falls_back_to_direct_bind(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        scenarios = (
            ("tiny basename", "s", False),
            ("occupied private path", "ephemeral.sock", True),
        )
        for label, basename, occupy_private_path in scenarios:
            with self.subTest(label):
                with tempfile.TemporaryDirectory() as directory:
                    socket_path = os.path.join(directory, basename)
                    private_path = socket_transport._startup_socket_path(socket_path)
                    if occupy_private_path:
                        Path(private_path).write_text("occupied", encoding="utf-8")

                    socket_stat = os.stat_result(
                        (stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0)
                    )
                    identity = (socket_stat.st_dev, socket_stat.st_ino)
                    listener = Listener()
                    with (
                        patch.object(socket_transport, "SOCKET_PATH", socket_path),
                        patch.object(
                            socket_transport.asyncio,
                            "new_event_loop",
                            return_value=RunningLoop(),
                        ),
                        patch.object(socket_transport.asyncio, "set_event_loop"),
                        patch.object(
                            socket_transport.asyncio,
                            "start_unix_server",
                            new=mock_startup_server(listener),
                        ) as start,
                        patch.object(
                            socket_transport.os, "lstat", return_value=socket_stat
                        ),
                        patch.object(
                            socket_transport,
                            "_reclaim_stale_startup_socket",
                            return_value=False,
                        ) as reclaim,
                        patch.object(
                            socket_transport,
                            "_prove_bound_socket_path",
                            new=AsyncMock(return_value=identity),
                        ),
                        patch.object(
                            socket_transport,
                            "_verify_socket_path_identity",
                            return_value=identity,
                        ),
                        patch.object(socket_transport.os, "fchmod"),
                        patch.object(
                            socket_transport,
                            "_socket_path_lock",
                            return_value=nullcontext(),
                        ) as lock,
                        patch.object(
                            socket_transport,
                            "_unlink_socket_if_identity_unlocked",
                            return_value=True,
                        ) as cleanup,
                        patch("sys.stderr", new_callable=io.StringIO) as stderr,
                    ):
                        socket_transport.run_socket_server()

                    self.assertEqual(start.await_args.kwargs["path"], socket_path)
                    lock.assert_called_once_with(socket_path)
                    cleanup.assert_called_once_with(socket_path, identity)
                    self.assertIn("listener stopped", stderr.getvalue())
                    if occupy_private_path:
                        reclaim.assert_called_once_with(private_path)
                        self.assertEqual(
                            Path(private_path).read_text(encoding="utf-8"),
                            "occupied",
                        )

    def test_private_bind_failure_falls_back_to_direct_bind(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        listener = Listener()
        successful_server = mock_startup_server(listener)
        bind_attempts = []

        async def fallback_server(*args, **kwargs):
            bind_attempts.append(kwargs["path"])
            if len(bind_attempts) == 1:
                raise OSError("private bind failed")
            return await successful_server(*args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)
            socket_stat = os.stat_result(
                (stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0)
            )
            identity = (socket_stat.st_dev, socket_stat.st_ino)
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=fallback_server,
                ),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport,
                    "_prove_bound_socket_path",
                    new=AsyncMock(return_value=identity),
                ),
                patch.object(
                    socket_transport,
                    "_verify_socket_path_identity",
                    return_value=identity,
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(
                    socket_transport, "_socket_path_lock", return_value=nullcontext()
                ),
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    return_value=True,
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            self.assertEqual(bind_attempts, [private_path, socket_path])
            cleanup.assert_called_once_with(socket_path, identity)
            self.assertIn("listener stopped", stderr.getvalue())

    def test_direct_bind_failure_is_reported(self):
        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        async def failing_server(*_args, **_kwargs):
            raise OSError("direct bind failed")

        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=failing_server,
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(
                    socket_transport, "_startup_socket_path", return_value=None
                ),
                patch.object(
                    socket_transport, "_socket_path_lock", return_value=nullcontext()
                ),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

        self.assertIn("direct bind failed", stderr.getvalue())
        self.assertEqual(socket_transport._socket_lifecycle()[0], "failed")

    def test_private_cleanup_failure_after_publication_is_contained(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        listener = Listener()
        startup_server = mock_startup_server(listener)
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)
            socket_stat = os.stat_result(
                (stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0)
            )
            identity = (socket_stat.st_dev, socket_stat.st_ino)
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=startup_server,
                ),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    side_effect=[PermissionError("cleanup denied"), True],
                ) as cleanup,
                patch.object(
                    socket_transport,
                    "_prove_bound_socket_path",
                    new=AsyncMock(return_value=identity),
                ),
                patch.object(
                    socket_transport,
                    "_verify_socket_path_identity",
                    return_value=identity,
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(
                    socket_transport, "_socket_path_lock", return_value=nullcontext()
                ),
                patch.object(socket_transport, "log_event") as log_event,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            self.assertEqual(
                [call_args.args for call_args in cleanup.call_args_list],
                [(private_path, identity), (socket_path, identity)],
            )
            self.assertIn(
                call(
                    socket_transport.LOGGER,
                    logging.WARNING,
                    "socket_cleanup_failed",
                    socket_path=private_path,
                    error_type="PermissionError",
                ),
                log_event.call_args_list,
            )
            self.assertIn("listener stopped", stderr.getvalue())

    def test_bound_socket_verification_rejects_non_socket_descriptor(self):
        regular_stat = os.stat_result((stat.S_IFREG | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))
        with patch.object(socket_transport.os, "fstat", return_value=regular_stat):
            with self.assertRaisesRegex(RuntimeError, "descriptor is not a socket"):
                asyncio.run(
                    socket_transport._verify_bound_socket_path(
                        FAKE_BOUND_SOCKET,
                        socket_transport.SOCKET_PATH,
                        socket_transport.SOCKET_PATH,
                        (1, 2),
                    )
                )

    def test_bound_socket_verification_rejects_wrong_listener_address(self):
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        class WrongAddressSocket(FakeBoundSocket):
            def getsockname(self):
                return "/tmp/another.sock"

        with patch.object(socket_transport.os, "fstat", return_value=socket_stat):
            with self.assertRaisesRegex(RuntimeError, "address does not match path"):
                asyncio.run(
                    socket_transport._verify_bound_socket_path(
                        WrongAddressSocket(),
                        socket_transport.SOCKET_PATH,
                        socket_transport.SOCKET_PATH,
                        (1, 2),
                    )
                )

    def test_bound_socket_verification_rejects_non_socket_path(self):
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))
        regular_stat = os.stat_result((stat.S_IFREG | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))
        with (
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=regular_stat),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Socket path changed while publishing"
            ):
                asyncio.run(
                    socket_transport._verify_bound_socket_path(
                        FAKE_BOUND_SOCKET,
                        socket_transport.SOCKET_PATH,
                        socket_transport.SOCKET_PATH,
                        (socket_stat.st_dev, socket_stat.st_ino),
                    )
                )

    def test_bound_socket_verification_reports_probe_os_error(self):
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        with (
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=AsyncMock(side_effect=OSError("probe failed")),
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "Unable to verify bound socket path"
            ):
                asyncio.run(
                    socket_transport._verify_bound_socket_path(
                        FAKE_BOUND_SOCKET,
                        socket_transport.SOCKET_PATH,
                        socket_transport.SOCKET_PATH,
                        (socket_stat.st_dev, socket_stat.st_ino),
                    )
                )

    def test_bound_socket_verification_returns_revalidated_identity(self):
        socket_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 11, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        with tempfile.TemporaryDirectory() as directory:
            private_path = os.path.join(directory, "private.sock")
            socket_path = os.path.join(directory, "ephemeral.sock")

            class PrivateAddressSocket(FakeBoundSocket):
                def getsockname(self):
                    return private_path

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(socket_transport.os, "fstat", return_value=socket_stat),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
            ):
                identity = asyncio.run(
                    socket_transport._verify_bound_socket_path(
                        PrivateAddressSocket(),
                        private_path,
                        socket_path,
                        (socket_stat.st_dev, socket_stat.st_ino),
                    )
                )

        self.assertEqual(identity, (socket_stat.st_dev, socket_stat.st_ino))

    def test_connect_socket_probe_uses_running_loop_and_streams(self):
        probe = object()
        reader = object()
        writer = object()
        calls = []

        class Loop:
            async def sock_connect(self, actual_probe, path):
                calls.append(("connect", actual_probe, path))

        async def exercise():
            with (
                patch.object(
                    socket_transport.asyncio, "get_running_loop", return_value=Loop()
                ),
                patch.object(
                    socket_transport.asyncio,
                    "open_connection",
                    new=AsyncMock(return_value=(reader, writer)),
                ) as open_connection,
            ):
                result = await socket_transport._connect_socket_probe(
                    probe, "/tmp/test.sock"
                )
            self.assertEqual(result, (reader, writer))
            open_connection.assert_awaited_once_with(sock=probe)

        asyncio.run(exercise())
        self.assertEqual(calls, [("connect", probe, "/tmp/test.sock")])

    def test_socket_path_lock_closes_fd_when_lock_acquisition_fails(self):
        with (
            patch.object(socket_transport.os, "open", return_value=41),
            patch.object(
                socket_transport.fcntl, "flock", side_effect=OSError("lock failed")
            ),
            patch.object(socket_transport.os, "close") as close,
        ):
            with self.assertRaisesRegex(OSError, "lock failed"):
                with socket_transport._socket_path_lock(
                    "/tmp/ephemeral-buffer-test.sock"
                ):
                    pass
        close.assert_called_once_with(41)

    def test_socket_startup_holds_path_lock_through_binding(self):
        events = []

        class Lock:
            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, *_exc_info):
                events.append("exit")
                return False

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        async def record_bind():
            events.append("bind")

        listener = Listener()
        startup_server = mock_startup_server(listener, before=record_bind)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                socket_transport,
                "SOCKET_PATH",
                os.path.join(directory, "ephemeral.sock"),
            ),
            patch.object(
                socket_transport.asyncio, "new_event_loop", return_value=RunningLoop()
            ),
            patch.object(socket_transport.asyncio, "set_event_loop"),
            patch.object(socket_transport.os.path, "lexists", return_value=False),
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport.asyncio,
                "start_unix_server",
                new=startup_server,
            ) as start_listener,
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=successful_socket_probe_connector(),
            ),
            patch.object(socket_transport.os, "fchmod"),
            patch.object(socket_transport, "_socket_path_lock", return_value=Lock()),
            patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                return_value=True,
            ),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            socket_transport.run_socket_server()

        self.assertEqual(events[:2], ["enter", "bind"])
        self.assertEqual(events[-1], "exit")
        self.assertEqual(
            start_listener.await_args.kwargs["backlog"],
            socket_transport.MAX_ACTIVE_SOCKET_CLIENTS
            + socket_transport.MAX_QUEUED_SOCKET_CLIENTS,
        )

    def test_socket_server_normal_exit_marks_stopped_and_cleans_path(self):
        events = []

        class Lock:
            def __enter__(self):
                events.append("enter")
                return self

            def __exit__(self, *_exc_info):
                events.append("exit")
                return False

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                events.append("serve")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        client_tasks = set()

        async def tracked_client():
            events.append("client")

        async def record_bind_and_client():
            events.append("bind")
            client_task = asyncio.create_task(tracked_client())
            client_tasks.add(client_task)
            client_task.add_done_callback(client_tasks.discard)

        listener = Listener()
        startup_server = mock_startup_server(listener, before=record_bind_and_client)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                socket_transport,
                "SOCKET_PATH",
                os.path.join(directory, "ephemeral.sock"),
            ),
            patch.object(
                socket_transport.asyncio, "new_event_loop", return_value=RunningLoop()
            ),
            patch.object(socket_transport.asyncio, "set_event_loop"),
            patch.object(socket_transport.os.path, "lexists", return_value=False),
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport.asyncio,
                "start_unix_server",
                new=startup_server,
            ),
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=successful_socket_probe_connector(),
            ),
            patch.object(socket_transport.os, "fchmod"),
            patch.object(socket_transport, "_socket_path_lock", return_value=Lock()),
            patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                side_effect=lambda path, _identity: (
                    events.append(("unlink", path)) or True
                ),
            ),
            patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", client_tasks),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            socket_transport.run_socket_server()

        socket_path = os.path.join(directory, "ephemeral.sock")
        private_path = startup_server.await_args.kwargs["path"]
        self.assertEqual(events[0], "enter")
        self.assertEqual(events[1], "bind")
        self.assertIn("serve", events)
        self.assertIn("client", events)
        self.assertLess(events.index(("unlink", private_path)), events.index("serve"))
        self.assertLess(events.index("client"), events.index(("unlink", socket_path)))
        self.assertLess(events.index("serve"), events.index(("unlink", socket_path)))
        self.assertLess(events.index(("unlink", socket_path)), events.index("exit"))
        self.assertEqual(socket_transport._socket_lifecycle(), ("stopped", None))

    def test_disabled_socket_import_marks_startup_event_ready(self):
        disabled_settings = settings_with_environment(
            EPHEMERAL_DISABLE_SOCKET_SERVER="1"
        )
        with (
            patch.dict(os.environ, {"EPHEMERAL_DISABLE_SOCKET_SERVER": "1"}),
            patch.object(config, "_STARTUP_SETTINGS", None),
            patch.object(server, "SETTINGS", disabled_settings),
        ):
            namespace = runpy.run_module(
                "ephemeral_buffer_mcp.socket_transport",
                run_name="socket_disabled_import",
            )

        self.assertTrue(namespace["_SOCKET_STARTUP_EVENT"].is_set())

    def test_import_does_not_start_socket_listener(self):
        with (
            patch.dict(
                os.environ,
                {
                    "EPHEMERAL_DISABLE_SOCKET_SERVER": "0",
                    "EPHEMERAL_EMBEDDING_WARMUP": "0",
                },
            ),
            patch.object(config, "_STARTUP_SETTINGS", None),
            patch.object(socket_transport.threading, "Thread") as thread,
        ):
            runpy.run_module("ephemeral_buffer_mcp.server", run_name="server_import")

        thread.assert_not_called()

    def test_explicit_socket_startup_honors_disabled_mode(self):
        with patch.object(
            socket_transport,
            "SETTINGS",
            settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="1"),
        ):
            self.assertIsNone(socket_transport.start_socket_server())

        self.assertEqual(socket_transport._socket_lifecycle()[0], "disabled")

    def test_duplicate_socket_startup_is_rejected_before_mutation(self):
        with (
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "ready"),
            patch.object(socket_transport.threading, "Thread") as thread,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "socket server is already starting or ready"
            ):
                socket_transport.start_socket_server()

            thread.assert_not_called()
            self.assertEqual(socket_transport._socket_lifecycle()[0], "ready")

    def test_socket_startup_retry_clears_stale_startup_event(self):
        startup_event = threading.Event()
        startup_event.set()
        with (
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "failed"),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event),
            patch.object(socket_transport.threading, "Thread") as thread,
        ):
            socket_transport.start_socket_server()

            thread.assert_called_once()
            thread.return_value.start.assert_called_once()
            self.assertEqual(socket_transport._socket_lifecycle()[0], "starting")
            self.assertFalse(startup_event.is_set())

    def test_socket_startup_retry_clears_stale_failure(self):
        startup_event = threading.Event()
        startup_event.set()
        with (
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "failed"),
            patch.object(
                socket_transport,
                "_SOCKET_FAILURE",
                "RuntimeError: previous startup failed",
            ),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event),
            patch.object(socket_transport.threading, "Thread") as thread,
        ):
            socket_transport.start_socket_server()

            thread.assert_called_once()
            thread.return_value.start.assert_called_once()
            self.assertEqual(socket_transport._socket_lifecycle()[0], "starting")
            self.assertIsNone(socket_transport._socket_lifecycle()[1])
            self.assertFalse(startup_event.is_set())

    def test_socket_startup_thread_failure_allows_retry(self):
        startup_event = threading.Event()
        startup_event.set()
        with (
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "not-started"),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event),
            patch.object(socket_transport.threading, "Thread") as thread,
        ):
            thread.return_value.start.side_effect = RuntimeError("cannot create thread")
            with self.assertRaisesRegex(RuntimeError, "cannot create thread"):
                socket_transport.start_socket_server()

            self.assertEqual(socket_transport._socket_lifecycle()[0], "failed")
            self.assertEqual(
                socket_transport._socket_lifecycle()[1],
                "RuntimeError: cannot create thread",
            )
            self.assertTrue(startup_event.is_set())

            thread.side_effect = None
            thread.return_value.start.side_effect = None
            socket_transport.start_socket_server()

            self.assertEqual(thread.call_count, 2)
            self.assertEqual(thread.return_value.start.call_count, 2)
            self.assertEqual(socket_transport._socket_lifecycle()[0], "starting")
            self.assertIsNone(socket_transport._socket_lifecycle()[1])
            self.assertFalse(startup_event.is_set())

    def test_stop_socket_server_requests_stop_and_joins_thread(self):
        stop_callback = Mock()
        socket_thread = Mock()
        stop_state = socket_transport._SocketServerStopState()
        stop_state.callback = stop_callback
        socket_thread._socket_stop_state = stop_state

        socket_transport.stop_socket_server(socket_thread)

        stop_callback.assert_called_once_with()
        socket_thread.join.assert_called_once_with()
        self.assertTrue(stop_state.requested.is_set())

    def test_stop_socket_server_bounds_join_when_thread_remains_alive(self):
        stop_callback = Mock()
        socket_thread = Mock()
        stop_state = socket_transport._SocketServerStopState()
        stop_state.callback = stop_callback
        socket_thread.is_alive.return_value = True
        socket_thread._socket_stop_state = stop_state

        with (
            patch.object(socket_transport, "log_event") as log_event,
            patch.object(
                socket_transport.time, "monotonic", side_effect=[100.0, 100.0]
            ),
        ):
            socket_transport.stop_socket_server(
                socket_thread, join_timeout_seconds=0.25
            )

        stop_callback.assert_called_once_with()
        socket_thread.join.assert_called_once_with(0.25)
        socket_thread.is_alive.assert_called_once_with()
        log_event.assert_called_once()

    def test_stop_socket_server_rejects_both_deadline_forms(self):
        socket_thread = Mock()

        with self.assertRaisesRegex(
            ValueError, "pass either join_timeout_seconds or shutdown_deadline"
        ):
            socket_transport.stop_socket_server(
                socket_thread,
                join_timeout_seconds=1,
                shutdown_deadline=time.monotonic() + 1,
            )

        socket_thread.join.assert_not_called()

    def test_drain_socket_client_tasks_gathers_without_deadline(self):
        async def scenario():
            async def client():
                return "done"

            task = asyncio.create_task(client())
            with (
                patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", {task}),
                patch.object(socket_transport, "log_event") as log_event,
            ):
                await socket_transport._drain_socket_client_tasks(None)

            self.assertTrue(task.done())
            self.assertEqual(task.result(), "done")
            log_event.assert_not_called()

        asyncio.run(scenario())

    def test_drain_socket_client_tasks_gathers_finished_task_before_deadline(self):
        async def scenario():
            async def client():
                await asyncio.sleep(0.01)
                return "done"

            task = asyncio.create_task(client())
            with (
                patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", {task}),
                patch.object(socket_transport, "log_event") as log_event,
            ):
                await socket_transport._drain_socket_client_tasks(time.monotonic() + 1)

            self.assertTrue(task.done())
            self.assertEqual(task.result(), "done")
            log_event.assert_not_called()

        asyncio.run(scenario())

    def test_drain_socket_client_tasks_cancels_stalled_task_at_deadline(self):
        async def scenario(deadline):
            started = asyncio.Event()
            release = asyncio.Event()

            async def stalled_client():
                started.set()
                await release.wait()

            task = asyncio.create_task(stalled_client())
            await started.wait()
            with (
                patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", {task}),
                patch.object(socket_transport, "log_event") as log_event,
            ):
                await socket_transport._drain_socket_client_tasks(deadline)

            self.assertTrue(task.cancelled())
            self.assertEqual(log_event.call_args.args[2], "socket_client_drain_timeout")

        asyncio.run(scenario(time.monotonic() + 0.01))
        asyncio.run(scenario(time.monotonic() - 1))

    def test_drain_socket_client_tasks_awaits_cancelled_task_cleanup(self):
        async def scenario():
            started = asyncio.Event()
            cleanup_finished = asyncio.Event()

            async def stalled_client():
                started.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                    cleanup_finished.set()
                    raise

            task = asyncio.create_task(stalled_client())
            await started.wait()
            with (
                patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", {task}),
                patch.object(socket_transport, "log_event"),
            ):
                await socket_transport._drain_socket_client_tasks(time.monotonic() - 1)

            self.assertTrue(task.cancelled())
            self.assertTrue(cleanup_finished.is_set())

        asyncio.run(scenario())

    def test_stop_socket_server_handles_already_closed_listener_loop(self):
        stop_callback = Mock(side_effect=RuntimeError("Event loop is closed"))
        stop_state = socket_transport._SocketServerStopState()
        stop_state.callback = stop_callback

        with (
            patch.object(socket_transport, "_SOCKET_SERVER_STOP_STATE", stop_state),
            patch.object(socket_transport, "log_event") as log_event,
        ):
            socket_transport.stop_socket_server(None)

        stop_callback.assert_called_once_with()
        log_event.assert_called_once()

    def test_stop_socket_server_without_callback_or_thread_is_noop(self):
        with patch.object(socket_transport, "_SOCKET_SERVER_STOP_STATE", None):
            socket_transport.stop_socket_server(None)

    def test_stop_socket_server_without_thread_honors_delayed_startup(self):
        startup_event = threading.Event()
        startup_delay = threading.Event()

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            stopped = asyncio.Event()
            closed = False

            def close(self):
                self.closed = True
                self.stopped.set()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                await self.stopped.wait()

        listener = Listener()
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        async def delay_startup():
            while not startup_delay.is_set():
                await asyncio.sleep(0.01)

        startup_server = mock_startup_server(listener, before=delay_startup)
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "not-started"),
            patch.object(socket_transport, "_SOCKET_FAILURE", None),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event),
            patch.object(
                socket_transport,
                "SOCKET_PATH",
                os.path.join(directory, "ephemeral.sock"),
            ),
            patch.object(socket_transport.os.path, "lexists", return_value=False),
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport.asyncio,
                "start_unix_server",
                new=startup_server,
            ),
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=successful_socket_probe_connector(),
            ),
            patch.object(socket_transport.os, "fchmod"),
            patch.object(
                socket_transport, "_socket_path_lock", return_value=nullcontext()
            ),
            patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                return_value=True,
            ),
            patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", set()),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            socket_thread = socket_transport.start_socket_server()
            stop_state = socket_thread._socket_stop_state
            socket_transport.stop_socket_server(None)
            self.assertTrue(stop_state.requested.is_set())
            startup_delay.set()
            socket_thread.join(timeout=5)

            self.assertFalse(socket_thread.is_alive())
            self.assertTrue(listener.closed)
            self.assertEqual(socket_transport._socket_lifecycle(), ("stopped", None))

    def test_stop_socket_server_closes_active_listener(self):
        startup_event = threading.Event()

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            stopped = asyncio.Event()
            closed = False

            def close(self):
                self.closed = True
                self.stopped.set()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                while not self.stopped.is_set():
                    await asyncio.sleep(0.01)

        listener = Listener()
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        startup_server = mock_startup_server(listener)

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "not-started"),
            patch.object(socket_transport, "_SOCKET_FAILURE", None),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event),
            patch.object(
                socket_transport,
                "SOCKET_PATH",
                os.path.join(directory, "ephemeral.sock"),
            ),
            patch.object(socket_transport.os.path, "lexists", return_value=False),
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport.asyncio,
                "start_unix_server",
                new=startup_server,
            ),
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=successful_socket_probe_connector(),
            ),
            patch.object(socket_transport.os, "fchmod"),
            patch.object(
                socket_transport, "_socket_path_lock", return_value=nullcontext()
            ),
            patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                return_value=True,
            ),
            patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", set()),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            socket_thread = socket_transport.start_socket_server()
            self.assertTrue(startup_event.wait(timeout=5))

            socket_transport.stop_socket_server(socket_thread)
            self.assertEqual(socket_transport._socket_lifecycle(), ("stopped", None))

        self.assertFalse(socket_thread.is_alive())
        self.assertTrue(listener.closed)

    def test_stop_socket_server_honors_deadline_for_active_client(self):
        startup_event = threading.Event()
        active_started = threading.Event()
        unlink_calls = []

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            stopped = asyncio.Event()
            closed = False

            def close(self):
                self.closed = True
                self.stopped.set()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                await self.stopped.wait()

        listener = Listener()
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        async def active_client():
            active_started.set()
            await asyncio.Event().wait()

        async def start_active_client():
            task = asyncio.create_task(active_client())
            socket_transport._SOCKET_CLIENT_TASKS.add(task)
            task.add_done_callback(socket_transport._SOCKET_CLIENT_TASKS.discard)

        startup_server = mock_startup_server(listener, before=start_active_client)

        def record_unlink(path, _identity):
            unlink_calls.append(path)
            return True

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_STATE", "not-started"),
            patch.object(socket_transport, "_SOCKET_FAILURE", None),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event),
            patch.object(socket_transport, "_SOCKET_SERVER_STOP_STATE", None),
            patch.object(
                socket_transport,
                "SOCKET_PATH",
                os.path.join(directory, "ephemeral.sock"),
            ),
            patch.object(socket_transport.os.path, "lexists", return_value=False),
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport.asyncio,
                "start_unix_server",
                new=startup_server,
            ),
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=successful_socket_probe_connector(),
            ),
            patch.object(socket_transport.os, "fchmod"),
            patch.object(
                socket_transport, "_socket_path_lock", return_value=nullcontext()
            ),
            patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                side_effect=record_unlink,
            ),
            patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", set()),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            socket_thread = socket_transport.start_socket_server()
            self.assertTrue(active_started.wait(timeout=5))
            stop_state = socket_thread._socket_stop_state
            shutdown_deadline = time.monotonic() + 0.25

            stop_started = time.perf_counter()
            socket_transport.stop_socket_server(
                socket_thread, shutdown_deadline=shutdown_deadline
            )
            stop_elapsed = time.perf_counter() - stop_started
            socket_thread.join(timeout=2)

            self.assertEqual(stop_state.deadline, shutdown_deadline)
            self.assertFalse(socket_thread.is_alive())
            self.assertTrue(listener.closed)
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = startup_server.await_args.kwargs["path"]
            self.assertEqual(unlink_calls, [private_path, socket_path])
            self.assertLess(stop_elapsed, 2.0)

    def test_failed_generation_cleanup_preserves_replacement_ready_state_and_stop_request(
        self,
    ):
        old_reached_failed = threading.Event()
        allow_old_finally = threading.Event()
        replacement_started = threading.Event()
        allow_replacement_startup = threading.Event()
        replacement_serving = threading.Event()
        allow_replacement_exit = threading.Event()
        original_set_state = socket_transport._set_socket_state

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            stopped = asyncio.Event()
            closed = False

            def close(self):
                self.closed = True
                allow_replacement_exit.set()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                replacement_serving.set()
                while not self.stopped.is_set():
                    await asyncio.sleep(0.01)

        listener = Listener()
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        def block_old_cleanup(state, failure=None):
            original_set_state(state, failure)
            if state == "failed" and not old_reached_failed.is_set():
                old_reached_failed.set()
                if not allow_old_finally.wait(timeout=5):
                    self.fail("old socket generation remained blocked")

        async def wait_for_replacement_startup():
            replacement_started.set()
            if not allow_replacement_startup.wait(timeout=5):
                self.fail("replacement socket startup remained blocked")

        startup_server = mock_startup_server(
            listener, before=wait_for_replacement_startup
        )
        with ExitStack() as failure_stack:
            failure_stack.enter_context(
                patch.object(
                    socket_transport,
                    "SETTINGS",
                    settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
                )
            )
            failure_stack.enter_context(
                patch.object(socket_transport, "_SOCKET_STATE", "not-started")
            )
            failure_stack.enter_context(
                patch.object(socket_transport, "_SOCKET_FAILURE", None)
            )
            failure_stack.enter_context(
                patch.object(socket_transport, "_SOCKET_SERVER_STOP_STATE", None)
            )
            failure_stack.enter_context(
                patch.object(socket_transport, "_set_socket_state", block_old_cleanup)
            )
            failure_stack.enter_context(
                patch.object(
                    socket_transport, "socket_isolation_required", return_value=True
                )
            )
            failure_stack.enter_context(
                patch.object(
                    socket_transport, "socket_isolation_configured", return_value=False
                )
            )
            old_thread = socket_transport.start_socket_server()
            self.assertTrue(old_reached_failed.wait(timeout=5))

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(
                socket_transport,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
            ),
            patch.object(socket_transport, "_SOCKET_SERVER_STOP_STATE", None),
            patch.object(
                socket_transport,
                "SOCKET_PATH",
                os.path.join(directory, "ephemeral.sock"),
            ),
            patch.object(socket_transport.os.path, "lexists", return_value=False),
            patch.object(socket_transport.os, "fstat", return_value=socket_stat),
            patch.object(socket_transport.os, "lstat", return_value=socket_stat),
            patch.object(
                socket_transport.asyncio,
                "start_unix_server",
                new=startup_server,
            ),
            patch.object(
                socket_transport, "_new_socket_probe", return_value=FakeProbeSocket()
            ),
            patch.object(
                socket_transport,
                "_connect_socket_probe",
                new=successful_socket_probe_connector(),
            ),
            patch.object(socket_transport.os, "fchmod"),
            patch.object(
                socket_transport, "_socket_path_lock", return_value=nullcontext()
            ),
            patch.object(
                socket_transport,
                "_unlink_socket_if_identity_unlocked",
                return_value=True,
            ),
            patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", set()),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            replacement_thread = socket_transport.start_socket_server()
            self.assertTrue(replacement_started.wait(timeout=5))
            replacement_stop_state = replacement_thread._socket_stop_state
            shutdown_deadline = time.monotonic() + 5.0

            socket_transport.request_socket_server_stop(
                replacement_thread, shutdown_deadline=shutdown_deadline
            )
            self.assertTrue(replacement_stop_state.requested.is_set())

            allow_replacement_startup.set()
            self.assertTrue(replacement_serving.wait(timeout=5))

            self.assertTrue(replacement_thread.is_alive())
            self.assertEqual(socket_transport._socket_lifecycle(), ("ready", None))

            allow_old_finally.set()
            old_thread.join(timeout=5)
            self.assertFalse(old_thread.is_alive())
            self.assertTrue(replacement_stop_state.requested.is_set())
            self.assertEqual(replacement_stop_state.deadline, shutdown_deadline)
            self.assertEqual(socket_transport._socket_lifecycle(), ("ready", None))

            self.assertTrue(allow_replacement_exit.wait(timeout=5))
            self.assertTrue(listener.closed)
            listener.stopped.set()
            replacement_thread.join(timeout=5)
            self.assertFalse(replacement_thread.is_alive())
            self.assertTrue(listener.closed)
            self.assertFalse(replacement_stop_state.requested.is_set())

    def test_server_entrypoint_cancels_active_socket_work_before_waiting(self):
        startup_event = threading.Event()
        listener_closed = threading.Event()
        service_cancellation = threading.Event()
        events = []

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            stopped = asyncio.Event()
            closed = False

            def close(self):
                self.closed = True
                listener_closed.set()
                self.stopped.set()

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                await self.stopped.wait()

        listener = Listener()
        socket_stat = os.stat_result((stat.S_IFSOCK | 0o600, 1, 2, 1, 0, 0, 0, 0, 0, 0))

        async def active_client():
            events.append("active-start")
            while not service_cancellation.is_set():
                await asyncio.sleep(0.01)
            events.append("active-finish")

        async def start_active_client():
            task = asyncio.create_task(active_client())
            socket_transport._SOCKET_CLIENT_TASKS.add(task)
            task.add_done_callback(socket_transport._SOCKET_CLIENT_TASKS.discard)

        startup_server = mock_startup_server(listener, before=start_active_client)
        mcp_app = Mock()
        mcp_app.run.side_effect = lambda: events.append("run")
        mcp_module = SimpleNamespace(
            create_mcp_server=Mock(return_value=mcp_app),
            _refresh_mcp_instructions=Mock(),
        )
        DefaultServices = Mock()

        def close_services():
            self.assertTrue(listener_closed.wait(timeout=5))
            events.append("service-close")
            service_cancellation.set()
            return {}

        DefaultServices.close.side_effect = close_services

        started_threads = []

        def start_socket_server():
            thread = socket_transport.start_socket_server()
            started_threads.append(thread)
            return thread

        with ExitStack() as stack:
            enter_context = stack.enter_context
            temporary_directory = enter_context(tempfile.TemporaryDirectory())
            enter_context(
                patch.object(
                    server,
                    "SETTINGS",
                    settings_with_environment(
                        EPHEMERAL_DISABLE_SOCKET_SERVER="0",
                        EPHEMERAL_SHUTDOWN_GRACE_SECONDS="5",
                    ),
                )
            )
            enter_context(
                patch.object(
                    socket_transport,
                    "SETTINGS",
                    settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0"),
                )
            )
            enter_context(
                patch.object(server, "socket_isolation_required", return_value=False)
            )
            enter_context(
                patch.object(server, "socket_isolation_configured", return_value=True)
            )
            enter_context(
                patch.object(socket_transport, "_SOCKET_STATE", "not-started")
            )
            enter_context(patch.object(socket_transport, "_SOCKET_FAILURE", None))
            enter_context(
                patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", startup_event)
            )
            enter_context(
                patch.object(
                    socket_transport,
                    "SOCKET_PATH",
                    os.path.join(temporary_directory, "ephemeral.sock"),
                )
            )
            enter_context(
                patch.object(socket_transport.os.path, "lexists", return_value=False)
            )
            enter_context(
                patch.object(socket_transport.os, "fstat", return_value=socket_stat)
            )
            enter_context(
                patch.object(socket_transport.os, "lstat", return_value=socket_stat)
            )
            enter_context(
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=startup_server,
                )
            )
            enter_context(
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                )
            )
            enter_context(
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                )
            )
            enter_context(patch.object(socket_transport.os, "fchmod"))
            enter_context(
                patch.object(
                    socket_transport, "_socket_path_lock", return_value=nullcontext()
                )
            )
            enter_context(
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    return_value=True,
                )
            )
            enter_context(patch.object(socket_transport, "_SOCKET_CLIENT_TASKS", set()))
            enter_context(patch.object(server, "DEFAULT_SERVICES", DefaultServices))
            enter_context(
                patch.object(
                    server,
                    "import_module",
                    Mock(
                        side_effect=lambda name, _package=None: (
                            mcp_module if name == ".mcp_transport" else socket_transport
                        )
                    ),
                )
            )
            enter_context(patch("sys.stderr", new_callable=io.StringIO))
            enter_context(
                patch.object(server, "start_socket_server", start_socket_server)
            )
            server._run_server()
            socket_thread = started_threads[0]

            self.assertFalse(socket_thread.is_alive())
            self.assertFalse(socket_thread._socket_stop_state.requested.is_set())
            self.assertTrue(service_cancellation.is_set())
            self.assertTrue(listener.closed)
            self.assertEqual(socket_transport._socket_lifecycle(), ("stopped", None))
            self.assertEqual(
                set(events), {"active-start", "run", "service-close", "active-finish"}
            )

    def test_server_entrypoint_stops_socket_listener_and_closes_services(self):
        socket_thread = Mock()
        mcp_app = Mock()
        mcp_module = SimpleNamespace(
            create_mcp_server=Mock(return_value=mcp_app),
            _refresh_mcp_instructions=Mock(),
        )
        services = Mock()
        events = []
        clock = {"now": 1000.0}

        def successful_app_run():
            clock["now"] += 1000.0
            events.append("run")

        def failing_app_run():
            clock["now"] += 500.0
            events.append("run")
            raise RuntimeError("stdio transport stopped unexpectedly")

        mcp_app.run.side_effect = successful_app_run
        services.close.side_effect = lambda: events.append("close")
        settings = settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0")
        grace_seconds = settings.shutdown_grace_seconds.value

        with (
            patch.object(server, "SETTINGS", settings),
            patch.object(server, "socket_isolation_required", return_value=False),
            patch.object(server, "socket_isolation_configured", return_value=True),
            patch.object(
                server,
                "start_socket_server",
                Mock(return_value=socket_thread),
            ) as start_socket,
            patch.object(server.time, "monotonic", side_effect=lambda: clock["now"]),
            patch.object(server, "stop_socket_server") as stop_socket,
            patch.object(server, "_require_socket_ready"),
            patch.object(server, "DEFAULT_SERVICES", services),
            patch.object(
                server, "import_module", Mock(return_value=mcp_module)
            ) as import_module,
            patch.object(server, "request_socket_server_stop") as request_stop_socket,
        ):
            request_stop_socket.side_effect = lambda handled_thread, shutdown_deadline: (
                events.append(("request-stop", handled_thread, shutdown_deadline))
            )
            stop_socket.side_effect = lambda handled_thread, shutdown_deadline: (
                events.append(("stop", handled_thread, shutdown_deadline))
            )
            server._run_server()

            first_deadline = 2000.0 + grace_seconds

            self.assertEqual(
                events,
                [
                    "run",
                    ("request-stop", socket_thread, first_deadline),
                    "close",
                    ("stop", socket_thread, first_deadline),
                ],
            )

            events.clear()
            mcp_app.run.side_effect = failing_app_run
            with self.assertRaisesRegex(
                RuntimeError, "stdio transport stopped unexpectedly"
            ):
                server._run_server()

        self.assertEqual(
            events,
            [
                "run",
                ("request-stop", socket_thread, 2500.0 + grace_seconds),
                "close",
                ("stop", socket_thread, 2500.0 + grace_seconds),
            ],
        )
        self.assertEqual(start_socket.call_count, 2)
        self.assertEqual(stop_socket.call_count, 2)
        self.assertEqual(services.close.call_count, 2)
        self.assertEqual(import_module.call_count, 2)

    def test_server_entrypoint_stops_socket_when_service_close_fails(self):
        socket_thread = Mock()
        mcp_app = Mock()
        mcp_module = SimpleNamespace(
            create_mcp_server=Mock(return_value=mcp_app),
            _refresh_mcp_instructions=Mock(),
        )
        services = Mock()
        services.close.side_effect = RuntimeError("service cleanup failed")
        settings = settings_with_environment(EPHEMERAL_DISABLE_SOCKET_SERVER="0")
        shutdown_deadline = 123.0 + settings.shutdown_grace_seconds.value

        with (
            patch.object(server, "SETTINGS", settings),
            patch.object(server, "socket_isolation_required", return_value=False),
            patch.object(server, "socket_isolation_configured", return_value=True),
            patch.object(
                server,
                "start_socket_server",
                Mock(return_value=socket_thread),
            ),
            patch.object(server.time, "monotonic", return_value=123.0),
            patch.object(server, "stop_socket_server") as stop_socket,
            patch.object(server, "_require_socket_ready"),
            patch.object(server, "DEFAULT_SERVICES", services),
            patch.object(server, "import_module", Mock(return_value=mcp_module)),
            patch.object(server, "request_socket_server_stop") as request_stop_socket,
        ):
            with self.assertRaisesRegex(RuntimeError, "service cleanup failed"):
                server._run_server()

        request_stop_socket.assert_called_once_with(
            socket_thread, shutdown_deadline=shutdown_deadline
        )
        stop_socket.assert_called_once_with(
            socket_thread, shutdown_deadline=shutdown_deadline
        )

    def test_allow_stdio_without_socket_uses_startup_snapshot(self):
        with patch.object(
            socket_transport,
            "SETTINGS",
            settings_with_environment(EPHEMERAL_ALLOW_STDIO_WITHOUT_SOCKET="1"),
        ):
            self.assertTrue(socket_transport._allow_stdio_without_socket())

    def test_socket_startup_timeout_is_reported(self):
        event = SimpleNamespace(wait=lambda timeout: False)
        with (
            patch.object(
                socket_transport, "_allow_stdio_without_socket", return_value=False
            ),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", event),
            patch.object(socket_transport, "SOCKET_STARTUP_TIMEOUT_SECONDS", 3),
        ):
            with self.assertRaisesRegex(
                SystemExit, "did not become ready within 3 seconds"
            ):
                socket_transport._require_socket_ready()

    def test_socket_startup_timeout_can_continue_stdio_only(self):
        event = SimpleNamespace(wait=lambda timeout: False)
        with (
            patch.object(
                socket_transport, "_allow_stdio_without_socket", return_value=True
            ),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", event),
            patch.object(socket_transport, "SOCKET_STARTUP_TIMEOUT_SECONDS", 3),
            patch.object(socket_transport, "log_event") as log_event,
        ):
            socket_transport._require_socket_ready()

        log_event.assert_called_once_with(
            socket_transport.LOGGER,
            logging.WARNING,
            "socket_unavailable_stdio_continues",
            reason="startup timeout",
        )

    def test_socket_startup_failure_is_reported_to_entrypoint(self):
        event = SimpleNamespace(wait=lambda timeout: True)
        with (
            patch.object(
                socket_transport, "_allow_stdio_without_socket", return_value=False
            ),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", event),
            patch.object(
                socket_transport,
                "_socket_lifecycle",
                return_value=("failed", "RuntimeError: unavailable"),
            ),
        ):
            with self.assertRaisesRegex(
                SystemExit, "failed to start: RuntimeError: unavailable"
            ):
                socket_transport._require_socket_ready()

    def test_socket_startup_failure_can_continue_stdio_only(self):
        event = SimpleNamespace(wait=lambda timeout: True)
        with (
            patch.object(
                socket_transport, "_allow_stdio_without_socket", return_value=True
            ),
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", event),
            patch.object(
                socket_transport,
                "_socket_lifecycle",
                return_value=("failed", "PermissionError: denied"),
            ),
            patch.object(socket_transport, "log_event") as log_event,
        ):
            socket_transport._require_socket_ready()

        log_event.assert_called_once_with(
            socket_transport.LOGGER,
            logging.WARNING,
            "socket_unavailable_stdio_continues",
            reason="PermissionError: denied",
        )

    def test_strict_isolation_rejects_unconfigured_startup(self):
        class FailingLoop:
            def close(self):
                pass

        with (
            patch.object(
                socket_transport, "socket_isolation_required", return_value=True
            ),
            patch.object(
                socket_transport, "socket_isolation_configured", return_value=False
            ),
            patch.object(
                socket_transport.asyncio, "new_event_loop", return_value=FailingLoop()
            ),
            patch.object(socket_transport.asyncio, "set_event_loop"),
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            socket_transport.run_socket_server()

        self.assertIn("Socket isolation is required", stderr.getvalue())

    def test_strict_isolation_fails_before_acquiring_active_session_socket_lock(self):
        if socket_transport.fcntl is None:
            self.skipTest("requires fcntl file locks")

        class FailingLoop:
            def close(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            active_socket_path = os.path.join(directory, "active-session.sock")
            lock_holder_code = (
                "import fcntl, os, sys, time; "
                "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600); "
                "fcntl.flock(fd, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(30)"
            )
            lock_holder = subprocess.Popen(
                [sys.executable, "-c", lock_holder_code, active_socket_path + ".lock"],
                env={
                    **os.environ,
                    "EPHEMERAL_SESSION_ID": "active-listener-session",
                    "EPHEMERAL_SOCKET_PATH": active_socket_path,
                },
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            startup_finished = threading.Event()

            def start_unconfigured_server():
                try:
                    socket_transport.run_socket_server()
                finally:
                    startup_finished.set()

            startup_thread = threading.Thread(
                target=start_unconfigured_server, daemon=True
            )
            completed_while_lock_was_held = False
            diagnostic = ""

            def stop_lock_holder():
                if lock_holder.poll() is None:
                    lock_holder.terminate()
                    try:
                        lock_holder.communicate(timeout=30)
                    except subprocess.TimeoutExpired:
                        lock_holder.kill()
                        lock_holder.communicate(timeout=30)

            try:
                readable, _, _ = select.select([lock_holder.stdout], [], [], 10)
                if not readable or lock_holder.stdout.readline().strip() != "locked":
                    stop_lock_holder()
                    self.fail("could not acquire the active session socket lock")

                with (
                    patch.object(socket_transport, "SOCKET_PATH", active_socket_path),
                    patch.object(
                        socket_transport, "socket_isolation_required", return_value=True
                    ),
                    patch.object(
                        socket_transport,
                        "socket_isolation_configured",
                        return_value=False,
                    ),
                    patch.object(
                        socket_transport.asyncio,
                        "new_event_loop",
                        return_value=FailingLoop(),
                    ),
                    patch.object(socket_transport.asyncio, "set_event_loop"),
                    patch.object(socket_transport, "_set_socket_state"),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                ):
                    startup_thread.start()
                    completed_while_lock_was_held = startup_finished.wait(timeout=10)
                    stop_lock_holder()
                    startup_thread.join(timeout=30)
                    diagnostic = stderr.getvalue()
            finally:
                stop_lock_holder()
                if startup_thread.ident is not None:
                    startup_thread.join(timeout=30)

            self.assertTrue(
                completed_while_lock_was_held,
                "startup waited for the active session's socket lock",
            )
            self.assertFalse(startup_thread.is_alive())
            self.assertIn("Socket isolation is required", diagnostic)

    def test_socket_path_lock_contention_fails_promptly(self):
        if socket_transport.fcntl is None:
            self.skipTest("requires fcntl file locks")

        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "active.sock")
            lock_holder_code = (
                "import fcntl, os, sys, time; "
                "fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o600); "
                "fcntl.flock(fd, fcntl.LOCK_EX); print('locked', flush=True); time.sleep(30)"
            )
            lock_holder = subprocess.Popen(
                [sys.executable, "-c", lock_holder_code, socket_path + ".lock"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            def stop_lock_holder():
                if lock_holder.poll() is None:
                    lock_holder.terminate()
                    try:
                        lock_holder.communicate(timeout=5)
                    except subprocess.TimeoutExpired:
                        lock_holder.kill()
                        lock_holder.communicate(timeout=5)

            try:
                readable, _, _ = select.select([lock_holder.stdout], [], [], 5)
                if not readable or lock_holder.stdout.readline().strip() != "locked":
                    self.fail("could not acquire the socket path lock")

                class FailingLoop:
                    def close(self):
                        pass

                started_at = time.monotonic()
                with (
                    patch.object(socket_transport, "SOCKET_PATH", socket_path),
                    patch.object(
                        socket_transport.asyncio,
                        "new_event_loop",
                        return_value=FailingLoop(),
                    ),
                    patch.object(socket_transport.asyncio, "set_event_loop"),
                    patch.object(socket_transport, "_set_socket_state"),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                ):
                    socket_transport.run_socket_server()
                elapsed = time.monotonic() - started_at
                diagnostic = stderr.getvalue()
            finally:
                stop_lock_holder()

            self.assertLess(elapsed, 2.0)
            self.assertIn("Socket already in use", diagnostic)

    def _run_with_existing_socket(self, probe_error, unlink=None):
        class FailingLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                coroutine.close()
                raise RuntimeError("socket unavailable")

        class Probe:
            def connect(self, _path):
                if probe_error is not None:
                    raise probe_error

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "existing.sock")
            stale_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stale_listener.bind(socket_path)
            except PermissionError as exc:
                stale_listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            stale_listener.close()
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(socket_transport.socket, "socket", return_value=Probe()),
                patch.object(
                    socket_transport.os, "unlink", side_effect=unlink
                ) as unlink_mock,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()
        return stderr.getvalue(), unlink_mock

    def test_socket_probe_stale_cleanup_tolerates_missing_path(self):
        stderr, unlink = self._run_with_existing_socket(
            ConnectionRefusedError(),
            FileNotFoundError(),
        )

        unlink.assert_called_once()
        self.assertIn("Socket server error: socket unavailable", stderr)

    def test_socket_probe_file_disappears_during_probe(self):
        stderr, unlink = self._run_with_existing_socket(FileNotFoundError())

        unlink.assert_not_called()
        self.assertIn("Socket server error: socket unavailable", stderr)

    def test_socket_probe_reports_live_listener(self):
        stderr, unlink = self._run_with_existing_socket(None)

        unlink.assert_not_called()
        self.assertIn("Socket already in use", stderr)

    def test_non_socket_paths_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / "regular", root / "directory"]
            paths[0].write_text("preserve me", encoding="utf-8")
            paths[1].mkdir()
            symlink = root / "symlink"
            try:
                symlink.symlink_to(paths[0])
                paths.append(symlink)
            except OSError:
                pass

            class FailingLoop:
                def close(self):
                    pass

            for path in paths:
                with (
                    self.subTest(path=path),
                    patch.object(socket_transport, "SOCKET_PATH", str(path)),
                    patch.object(
                        socket_transport.asyncio,
                        "new_event_loop",
                        return_value=FailingLoop(),
                    ),
                    patch.object(socket_transport.asyncio, "set_event_loop"),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                ):
                    socket_transport.run_socket_server()

                self.assertTrue(os.path.lexists(path))
                self.assertIn("not a Unix socket", stderr.getvalue())

    def test_socket_replacement_during_probe_is_not_unlinked(self):
        with tempfile.TemporaryDirectory() as directory:
            socket_path = Path(directory) / "ephemeral.sock"
            replacement = Path(directory) / "replacement"
            replacement.write_text("preserve replacement", encoding="utf-8")
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener.bind(str(socket_path))
            except PermissionError as exc:
                listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            listener.close()

            initial_stat = os.lstat(socket_path)
            replacement_stat = os.lstat(replacement)

            class FailingLoop:
                def close(self):
                    pass

            class RefusingProbe:
                def connect(self, _path):
                    raise ConnectionRefusedError()

                def close(self):
                    pass

            with (
                patch.object(socket_transport, "SOCKET_PATH", str(socket_path)),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.os.path,
                    "lexists",
                    side_effect=lambda candidate: candidate == str(socket_path),
                ),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[initial_stat, replacement_stat],
                ),
                patch.object(
                    socket_transport.socket, "socket", return_value=RefusingProbe()
                ),
                patch.object(socket_transport.os, "unlink") as unlink,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            unlink.assert_not_called()
            self.assertTrue(socket_path.exists())
            self.assertIn("changed to a non-socket path", stderr.getvalue())

    def test_socket_disappearing_during_revalidation_is_tolerated(self):
        with tempfile.TemporaryDirectory() as directory:
            socket_path = Path(directory) / "ephemeral.sock"
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener.bind(str(socket_path))
            except PermissionError as exc:
                listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            listener.close()
            initial_stat = os.lstat(socket_path)

            class FailingLoop:
                def close(self):
                    pass

                def run_until_complete(self, coroutine):
                    coroutine.close()
                    raise RuntimeError("socket unavailable")

            class RefusingProbe:
                def connect(self, _path):
                    raise ConnectionRefusedError()

                def close(self):
                    pass

            with (
                patch.object(socket_transport, "SOCKET_PATH", str(socket_path)),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.os.path,
                    "lexists",
                    side_effect=lambda candidate: candidate == str(socket_path),
                ),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[initial_stat, FileNotFoundError()],
                ),
                patch.object(
                    socket_transport.socket, "socket", return_value=RefusingProbe()
                ),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            self.assertIn("socket unavailable", stderr.getvalue())

    def test_socket_identity_change_during_probe_is_not_unlinked(self):
        with tempfile.TemporaryDirectory() as directory:
            socket_path = Path(directory) / "ephemeral.sock"
            replacement_path = Path(directory) / "replacement.sock"
            listeners = []
            for path in (socket_path, replacement_path):
                listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    listener.bind(str(path))
                except PermissionError as exc:
                    for open_listener in listeners:
                        open_listener.close()
                    listener.close()
                    self.skipTest(f"Unix socket bind unavailable: {exc}")
                listener.close()
            initial_stat = os.lstat(socket_path)
            replacement_stat = os.lstat(replacement_path)

            class FailingLoop:
                def close(self):
                    pass

            class RefusingProbe:
                def connect(self, _path):
                    raise ConnectionRefusedError()

                def close(self):
                    pass

            with (
                patch.object(socket_transport, "SOCKET_PATH", str(socket_path)),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.os.path,
                    "lexists",
                    side_effect=lambda candidate: candidate == str(socket_path),
                ),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[initial_stat, replacement_stat],
                ),
                patch.object(
                    socket_transport.socket, "socket", return_value=RefusingProbe()
                ),
                patch.object(socket_transport.os, "unlink") as unlink,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            unlink.assert_not_called()
            self.assertIn("changed while probing", stderr.getvalue())

    def test_socket_probe_os_error_is_reported(self):
        stderr, unlink = self._run_with_existing_socket(OSError("probe failed"))

        unlink.assert_not_called()
        self.assertIn("Unable to verify existing socket", stderr)

    def test_live_socket_is_not_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                listener.bind(socket_path)
            except PermissionError as exc:
                listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            listener.listen()
            try:

                class FailingLoop:
                    def close(self):
                        pass

                    def run_until_complete(self, coroutine):
                        coroutine.close()
                        raise AssertionError(
                            "startup should stop before event loop execution"
                        )

                with (
                    patch.object(socket_transport, "SOCKET_PATH", socket_path),
                    patch.object(
                        socket_transport.asyncio,
                        "new_event_loop",
                        return_value=FailingLoop(),
                    ),
                    patch.object(socket_transport.asyncio, "set_event_loop"),
                    patch("sys.stderr", new_callable=io.StringIO) as stderr,
                ):
                    socket_transport.run_socket_server()
                self.assertIn("Socket already in use", stderr.getvalue())
            finally:
                listener.close()

            self.assertTrue(os.path.exists(socket_path))

    def test_stale_socket_is_removed_before_startup(self):
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            stale_listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                stale_listener.bind(socket_path)
            except PermissionError as exc:
                stale_listener.close()
                self.skipTest(f"Unix socket bind unavailable: {exc}")
            stale_listener.close()

            class FailingLoop:
                def close(self):
                    pass

                def run_until_complete(self, coroutine):
                    coroutine.close()
                    raise RuntimeError("socket unavailable")

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                socket_transport.run_socket_server()

            self.assertFalse(os.path.exists(socket_path))

    def test_startup_failure_is_reported(self):
        class FailingLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                coroutine.close()
                raise RuntimeError("socket unavailable")

        with tempfile.TemporaryDirectory() as directory:
            with (
                patch.object(
                    socket_transport,
                    "SOCKET_PATH",
                    os.path.join(directory, "ephemeral.sock"),
                ),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

        self.assertIn("Socket server error: socket unavailable", stderr.getvalue())
        self.assertEqual(socket_transport._socket_lifecycle()[0], "failed")
        self.assertIn(
            "RuntimeError: socket unavailable", socket_transport._socket_lifecycle()[1]
        )

    def test_successful_startup_runs_listener_until_shutdown(self):
        test_case = self

        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                test_case.assertEqual(socket_transport._socket_lifecycle()[0], "ready")
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            source_stat = os.stat(__file__)
            socket_stat = os.stat_result(
                (
                    stat.S_IFSOCK | 0o600,
                    source_stat.st_ino,
                    source_stat.st_dev,
                    1,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                )
            )
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(Listener()),
                ) as start,
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(
                    socket_transport.os, "fstat", return_value=socket_stat
                ) as fstat,
                patch.object(
                    socket_transport.os, "lstat", return_value=socket_stat
                ) as lstat,
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            startup_path = start.await_args.kwargs["path"]
            self.assertTrue(os.path.exists(socket_path + ".lock"))
            self.assertFalse(os.path.exists(startup_path + ".lock"))

        start.assert_awaited_once()
        start_args, start_kwargs = start.await_args
        self.assertEqual(start_args, (socket_transport.handle_socket_client,))
        self.assertEqual(
            start_kwargs["backlog"],
            socket_transport.MAX_ACTIVE_SOCKET_CLIENTS
            + socket_transport.MAX_QUEUED_SOCKET_CLIENTS,
        )
        self.assertEqual(os.path.dirname(start_kwargs["path"]), directory)
        self.assertEqual(
            start_kwargs["path"], socket_transport._startup_socket_path(socket_path)
        )
        self.assertLessEqual(
            len(os.fsencode(start_kwargs["path"])), len(os.fsencode(socket_path))
        )
        fstat.assert_any_call(41)
        fchmod.assert_called_once_with(41, 0o600)
        self.assertGreaterEqual(lstat.call_count, 6)
        self.assertIn("listener stopped", stderr.getvalue())

    def test_startup_fails_if_listener_has_no_bound_socket_descriptor(self):
        class Listener:
            sockets = ()

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError("listener must not serve without a descriptor")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

        self.assertTrue(listener.closed)
        fchmod.assert_not_called()
        cleanup.assert_not_called()
        self.assertIn(
            "Unix socket listener has no bound socket descriptor", stderr.getvalue()
        )

    def test_path_replacement_during_listener_verification_preserves_replacement(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError(
                    "listener must not serve after an identity mismatch"
                )

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        bound_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 11, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        replacement_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 12, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=bound_stat),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[
                        bound_stat,
                        bound_stat,
                        replacement_stat,
                        replacement_stat,
                        replacement_stat,
                    ],
                ),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()
            replacement_preserved = os.path.exists(socket_path)

        self.assertTrue(listener.closed)
        fchmod.assert_not_called()
        cleanup.assert_called_once_with(
            private_path, (bound_stat.st_dev, bound_stat.st_ino)
        )
        self.assertTrue(replacement_preserved)
        self.assertIn("Socket path changed while verifying", stderr.getvalue())

    def test_path_replacement_after_fchmod_prevents_ready_publication(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError(
                    "listener must not serve after a post-fchmod identity mismatch"
                )

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        bound_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 11, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        replacement_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 12, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            replacement_path = os.path.join(directory, "replacement")

            def replace_path_during_fchmod(_file_descriptor, _mode):
                Path(replacement_path).write_text("replacement", encoding="utf-8")
                os.replace(replacement_path, socket_path)

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=bound_stat),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[
                        bound_stat,
                        bound_stat,
                        bound_stat,
                        replacement_stat,
                        replacement_stat,
                    ],
                ),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(
                    socket_transport.os,
                    "fchmod",
                    side_effect=replace_path_during_fchmod,
                ) as fchmod,
                patch.object(socket_transport.os, "chmod") as chmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            replacement_preserved = os.path.exists(socket_path)
            replacement_contents = (
                Path(socket_path).read_text(encoding="utf-8")
                if replacement_preserved
                else ""
            )

        self.assertTrue(listener.closed)
        fchmod.assert_called_once_with(41, 0o600)
        chmod.assert_not_called()
        cleanup.assert_called_once_with(
            socket_transport._startup_socket_path(socket_path),
            (bound_stat.st_dev, bound_stat.st_ino),
        )
        self.assertTrue(replacement_preserved)
        self.assertEqual(replacement_contents, "replacement")
        self.assertEqual(socket_transport._socket_lifecycle()[0], "failed")
        self.assertIn("Socket path changed while verifying", stderr.getvalue())

    def test_non_socket_replacement_before_proof_preserves_replacement(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError("listener must not serve before path verification")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        socket_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 11, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        regular_stat = os.stat_result(
            (stat.S_IFREG | 0o600, 12, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=socket_stat),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[socket_stat, regular_stat, regular_stat],
                ),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            self.assertTrue(os.path.exists(socket_path))

        self.assertTrue(listener.closed)
        fchmod.assert_not_called()
        cleanup.assert_called_once_with(
            private_path, (socket_stat.st_dev, socket_stat.st_ino)
        )
        self.assertIn(
            "Socket path changed while publishing the bound listener",
            stderr.getvalue(),
        )

    def test_non_socket_private_bind_path_fails_before_publication(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)
            closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError("listener must not serve without a socket path")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        regular_stat = os.stat_result(
            (stat.S_IFREG | 0o600, 12, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "lstat", return_value=regular_stat),
                patch.object(socket_transport.os, "link") as link,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            public_path_published = os.path.exists(socket_path)

        self.assertTrue(listener.closed)
        self.assertFalse(public_path_published)
        link.assert_not_called()
        cleanup.assert_not_called()
        self.assertIn("Bound socket path is not a socket", stderr.getvalue())

    def test_startup_proof_failure_removes_bound_socket_path(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise AssertionError(
                    "listener must not serve after a verification failure"
                )

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport,
                    "_prove_bound_socket_path",
                    side_effect=RuntimeError("proof failed"),
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            self.assertFalse(os.path.exists(socket_path))

        self.assertIn("proof failed", stderr.getvalue())

    def test_existing_public_path_preserved_when_publication_fails(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError("listener must not serve without publication")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        existing_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino + 1,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            Path(socket_path).touch()
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ) as start,
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[socket_stat, existing_stat],
                ),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            public_path_preserved = os.path.exists(socket_path)
            startup_path = start.await_args.kwargs["path"]

        self.assertTrue(listener.closed)
        self.assertTrue(public_path_preserved)
        fchmod.assert_not_called()
        cleanup.assert_called_once_with(
            startup_path, (socket_stat.st_dev, socket_stat.st_ino)
        )
        self.assertIn("Socket path already exists", stderr.getvalue())

    def test_private_path_removed_during_publication_is_tolerated(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        real_link = socket_transport.os.link
        real_unlink = socket_transport.os.unlink

        def publish_then_remove_private_path(source, target):
            real_link(source, target)
            real_unlink(source)

        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ) as start,
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport.os,
                    "link",
                    side_effect=publish_then_remove_private_path,
                ) as link,
                patch.object(
                    socket_transport.os,
                    "unlink",
                    side_effect=FileNotFoundError(),
                ),
                patch.object(
                    socket_transport,
                    "_prove_bound_socket_path",
                    new=AsyncMock(
                        return_value=(socket_stat.st_dev, socket_stat.st_ino)
                    ),
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    return_value=True,
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            startup_path = start.await_args.kwargs["path"]
            private_path_removed = not os.path.exists(startup_path)

        self.assertTrue(listener.closed)
        self.assertTrue(private_path_removed)
        link.assert_called_once_with(startup_path, socket_path)
        cleanup.assert_has_calls(
            [
                call(startup_path, (socket_stat.st_dev, socket_stat.st_ino)),
                call(socket_path, (socket_stat.st_dev, socket_stat.st_ino)),
            ]
        )
        self.assertIn("listener stopped", stderr.getvalue())

    def _run_failed_publication_with_cleanup_error(self, cleanup_error):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError("listener must not serve without publication")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        regular_stat = os.stat_result(
            (
                stat.S_IFREG | 0o600,
                source_stat.st_ino + 1,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            Path(socket_path).touch()
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ) as start,
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[socket_stat, regular_stat],
                ),
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    side_effect=cleanup_error,
                ) as cleanup,
                patch.object(socket_transport, "log_event") as log_event,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            public_path_preserved = os.path.exists(socket_path)
            startup_path = start.await_args.kwargs["path"]

        return (
            listener.closed,
            public_path_preserved,
            startup_path,
            (socket_stat.st_dev, socket_stat.st_ino),
            cleanup,
            log_event,
            stderr,
        )

    def test_private_cleanup_failure_is_contained_after_failed_publication(self):
        (
            listener_closed,
            public_path_preserved,
            startup_path,
            identity,
            cleanup,
            log_event,
            stderr,
        ) = self._run_failed_publication_with_cleanup_error(
            PermissionError("cleanup denied")
        )

        self.assertTrue(listener_closed)
        self.assertTrue(public_path_preserved)
        cleanup.assert_called_once_with(startup_path, identity)
        self.assertIn("Socket path already exists", stderr.getvalue())
        self.assertIn(
            call(
                socket_transport.LOGGER,
                logging.WARNING,
                "socket_cleanup_failed",
                socket_path=startup_path,
                error_type="PermissionError",
            ),
            log_event.call_args_list,
        )

    def test_private_cleanup_missing_path_is_ignored_after_failed_publication(self):
        (
            listener_closed,
            public_path_preserved,
            startup_path,
            identity,
            cleanup,
            log_event,
            stderr,
        ) = self._run_failed_publication_with_cleanup_error(FileNotFoundError())

        self.assertTrue(listener_closed)
        self.assertTrue(public_path_preserved)
        cleanup.assert_called_once_with(startup_path, identity)
        self.assertIn("Socket path already exists", stderr.getvalue())
        self.assertFalse(
            any(
                call_args.args[2] == "socket_cleanup_failed"
                for call_args in log_event.call_args_list
            )
        )

    def test_startup_cleanup_failure_is_contained_after_failed_revalidation(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            def __init__(self):
                self.closed = False

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                self.closed = True
                return False

            async def serve_forever(self):
                raise AssertionError(
                    "listener must not serve after a verification failure"
                )

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")

            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[socket_stat, PermissionError("cleanup denied")],
                ),
                patch.object(
                    socket_transport,
                    "_prove_bound_socket_path",
                    new=AsyncMock(
                        return_value=(socket_stat.st_dev, socket_stat.st_ino)
                    ),
                ),
                patch.object(
                    socket_transport,
                    "_verify_socket_path_identity",
                    side_effect=RuntimeError("verification failed"),
                ),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch.object(socket_transport, "log_event") as log_event,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

            self.assertTrue(os.path.exists(socket_path))

        self.assertTrue(listener.closed)
        fchmod.assert_not_called()
        self.assertFalse(
            any(call.args == (socket_path,) for call in cleanup.call_args_list)
        )
        self.assertIn("verification failed", stderr.getvalue())
        self.assertIn(
            call(
                socket_transport.LOGGER,
                logging.WARNING,
                "socket_cleanup_failed",
                socket_path=socket_path,
                error_type="PermissionError",
            ),
            log_event.call_args_list,
        )

    def test_path_that_does_not_acknowledge_bound_listener_fails_startup(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise AssertionError(
                    "listener must not serve without a probe acknowledgement"
                )

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        socket_stat = os.stat_result(
            (stat.S_IFSOCK | 0o600, 11, 22, 1, 0, 0, 0, 0, 0, 0)
        )
        listener = Listener()
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(listener),
                ),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=socket_stat),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(b"wrong-token"),
                ),
                patch.object(socket_transport.os, "fchmod") as fchmod,
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

        fchmod.assert_not_called()
        cleanup.assert_has_calls(
            [
                call(private_path, (socket_stat.st_dev, socket_stat.st_ino)),
                call(socket_path, (socket_stat.st_dev, socket_stat.st_ino)),
            ]
        )
        self.assertIn(
            "Socket path did not acknowledge the bound listener", stderr.getvalue()
        )

    def test_shutdown_removes_socket_owned_by_listener(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        socket_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                socket_stat.st_ino,
                socket_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=socket_stat),
                patch.object(socket_transport.os, "lstat", return_value=socket_stat),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(Listener()),
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    return_value=True,
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                socket_transport.run_socket_server()

        cleanup.assert_has_calls(
            [
                call(private_path, (socket_stat.st_dev, socket_stat.st_ino)),
                call(socket_path, (socket_stat.st_dev, socket_stat.st_ino)),
            ]
        )

    def test_shutdown_tolerates_socket_already_removed(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=socket_stat),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[
                        socket_stat,
                        socket_stat,
                        socket_stat,
                        socket_stat,
                        socket_stat,
                    ],
                ),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(Listener()),
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(
                    socket_transport,
                    "_unlink_socket_if_identity_unlocked",
                    side_effect=FileNotFoundError(),
                ),
                patch.object(socket_transport.os, "unlink") as unlink,
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                socket_transport.run_socket_server()

        self.assertFalse(
            any(call.args == (socket_path,) for call in unlink.call_args_list)
        )

    def test_shutdown_tolerates_socket_removed_before_final_revalidation(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        source_stat = os.stat(__file__)
        socket_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                source_stat.st_ino,
                source_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            private_path = socket_transport._startup_socket_path(socket_path)
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=socket_stat),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[
                        socket_stat,
                        socket_stat,
                        FileNotFoundError(),
                        FileNotFoundError(),
                    ],
                ),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(Listener()),
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(
                    socket_transport, "_unlink_socket_if_identity_unlocked"
                ) as cleanup,
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                socket_transport.run_socket_server()

        cleanup.assert_called_once_with(
            private_path, (socket_stat.st_dev, socket_stat.st_ino)
        )

    def test_shutdown_does_not_remove_replacement_socket(self):
        class Listener:
            sockets = (FAKE_BOUND_SOCKET,)

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_exc_info):
                return False

            async def serve_forever(self):
                raise RuntimeError("listener stopped")

        class RunningLoop:
            def close(self):
                pass

            def run_until_complete(self, coroutine):
                return asyncio.run(coroutine)

        bound_stat = os.stat(__file__)
        bound_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                bound_stat.st_ino,
                bound_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        replacement_stat = os.stat_result(
            (
                stat.S_IFSOCK | 0o600,
                bound_stat.st_ino + 1,
                bound_stat.st_dev,
                1,
                0,
                0,
                0,
                0,
                0,
                0,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "ephemeral.sock")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=RunningLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(socket_transport.os.path, "lexists", return_value=False),
                patch.object(socket_transport.os, "fstat", return_value=bound_stat),
                patch.object(
                    socket_transport.os,
                    "lstat",
                    side_effect=[
                        bound_stat,
                        bound_stat,
                        bound_stat,
                        replacement_stat,
                        replacement_stat,
                    ],
                ),
                patch.object(
                    socket_transport,
                    "_new_socket_probe",
                    return_value=FakeProbeSocket(),
                ),
                patch.object(
                    socket_transport,
                    "_connect_socket_probe",
                    new=successful_socket_probe_connector(),
                ),
                patch.object(
                    socket_transport.asyncio,
                    "start_unix_server",
                    new=mock_startup_server(Listener()),
                ),
                patch.object(socket_transport.os, "fchmod"),
                patch.object(socket_transport.os, "unlink") as unlink,
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                socket_transport.run_socket_server()

        self.assertFalse(
            any(call.args == (socket_path,) for call in unlink.call_args_list)
        )

    def test_socket_probe_failure_is_reported(self):
        class FailingLoop:
            def close(self):
                pass

        class FailingProbe:
            def connect(self, _path):
                raise OSError("probe failed")

            def close(self):
                pass

        with tempfile.TemporaryDirectory() as directory:
            socket_path = os.path.join(directory, "not-a-socket")
            Path(socket_path).write_text("occupied", encoding="utf-8")
            with (
                patch.object(socket_transport, "SOCKET_PATH", socket_path),
                patch.object(
                    socket_transport.asyncio,
                    "new_event_loop",
                    return_value=FailingLoop(),
                ),
                patch.object(socket_transport.asyncio, "set_event_loop"),
                patch.object(
                    socket_transport.socket, "socket", return_value=FailingProbe()
                ),
                patch("sys.stderr", new_callable=io.StringIO) as stderr,
            ):
                socket_transport.run_socket_server()

        self.assertIn("not a Unix socket", stderr.getvalue())

    def test_module_entrypoint_starts_listener_and_runs_mcp(self):
        class ReadyEvent:
            def clear(self):
                pass

            def set(self):
                pass

            def wait(self, timeout=None):
                self.timeout = timeout
                return True

        class FakeThread:
            def __init__(self):
                self.alive = False
                self.join_calls = []

            def start(self):
                self.started = True
                self.alive = True

            def join(self, timeout=None):
                self.join_calls.append(timeout)
                self.alive = False

            def is_alive(self):
                return self.alive

        fake_thread = FakeThread()
        mcp_app = SimpleNamespace(run=Mock())
        created_contexts = []
        cleanup_events = []

        def create_mcp_app(context):
            created_contexts.append(context)
            return mcp_app

        runtime_settings = settings_with_environment(
            EPHEMERAL_DISABLE_SOCKET_SERVER="0"
        )
        with (
            patch.dict(os.environ, {"EPHEMERAL_DISABLE_SOCKET_SERVER": "0"}),
            patch.object(config, "_STARTUP_SETTINGS", None),
            patch.object(server, "SETTINGS", runtime_settings),
            patch.object(socket_transport, "SETTINGS", runtime_settings),
            patch.object(server.DEFAULT_SERVICES, "start"),
            patch.object(
                server.DEFAULT_SERVICES,
                "close",
                side_effect=lambda: cleanup_events.append("close"),
            ) as close_services,
            patch.object(socket_transport, "_SOCKET_STARTUP_EVENT", ReadyEvent()),
            patch.object(
                socket_transport.threading, "Thread", return_value=fake_thread
            ),
            patch.object(
                mcp_transport, "create_mcp_server", side_effect=create_mcp_app
            ),
            patch.object(
                mcp_transport, "_refresh_mcp_instructions"
            ) as refresh_instructions,
            patch.object(
                socket_transport,
                "request_socket_server_stop",
                side_effect=lambda thread, shutdown_deadline: cleanup_events.append(
                    ("request-stop", thread, shutdown_deadline)
                ),
            ),
            patch.object(
                socket_transport,
                "stop_socket_server",
                side_effect=lambda thread, **kwargs: (
                    cleanup_events.append(("stop", thread, kwargs)),
                    thread.join(),
                ),
            ),
        ):
            with self.assertRaises(SystemExit) as raised:
                runpy.run_module("ephemeral_buffer_mcp.server", run_name="__main__")

        self.assertTrue(fake_thread.started)
        self.assertFalse(fake_thread.alive)
        self.assertEqual(fake_thread.join_calls, [None])
        self.assertEqual(raised.exception.code, 0)
        self.assertEqual(len(created_contexts), 1)
        self.assertIs(created_contexts[0], server.DEFAULT_SERVICES)
        self.assertIs(socket_transport.DEFAULT_SERVICES, server.DEFAULT_SERVICES)
        refresh_instructions.assert_called_once_with(mcp_app, server.DEFAULT_SERVICES)
        mcp_app.run.assert_called_once_with()
        close_services.assert_called_once_with()
        self.assertEqual(len(cleanup_events), 3)
        self.assertEqual(cleanup_events[0][1], fake_thread)
        self.assertEqual(cleanup_events[1], "close")
        self.assertEqual(cleanup_events[2][1], fake_thread)

    def test_module_entrypoint_rejects_missing_required_isolation(self):
        with (
            patch.dict(
                os.environ,
                {"EPHEMERAL_REQUIRE_ISOLATION": "1"},
                clear=True,
            ),
            patch.object(config, "_STARTUP_SETTINGS", None),
            patch.object(
                server,
                "SETTINGS",
                settings_with_environment(EPHEMERAL_REQUIRE_ISOLATION="1"),
            ),
            self.assertRaisesRegex(SystemExit, "Socket isolation is required"),
        ):
            runpy.run_module("ephemeral_buffer_mcp.server", run_name="__main__")
