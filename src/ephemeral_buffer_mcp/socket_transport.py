"""Unix-domain socket transport lifecycle and framed request handling."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import os
import socket
import stat
import sys
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from collections.abc import Callable
from typing import Any, Optional

from .admission import (
    MAX_ACTIVE_SOCKET_CLIENTS,
    MAX_QUEUED_SOCKET_CLIENTS,
    admission_gate,
)
from .logging_utils import log_event
from .tools.request_context import RequestContext, request_context
from .server import (
    DEFAULT_SERVICES,
    LOGGER,
    METRICS,
    SETTINGS,
    SOCKET_JSON_MAX_EXPANSION,
    _run_admitted_thread,
    _run_admitted_tool_call,
    engine,
    socket_isolation_configured,
    socket_isolation_required,
)
from .socket_protocol import (
    FRAME_HEADER_SIZE,
    SocketRequestError,
    decode_header,
    decode_socket_request,
    encode_frame,
    encode_socket_response,
)
from .tools import load_tool_handlers
from .transport_bindings import get_socket_tool_binding

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no Unix socket backend.
    fcntl = None

load_tool_handlers()

_SOCKET_STATE_LOCK = threading.Lock()
_SOCKET_STATE = "disabled" if SETTINGS.disable_socket_server.value else "not-started"
_SOCKET_FAILURE = None
_SOCKET_STARTUP_EVENT = threading.Event()
_SOCKET_PATH_LOCKS = {}
_SOCKET_PATH_LOCKS_GUARD = threading.Lock()
_SOCKET_PATH_LOCK_DEPTH = threading.local()
SOCKET_PATH = SETTINGS.identity.socket_path
SOCKET_PAYLOAD_OVERHEAD = 64 * 1024
SOCKET_CLIENT_READ_TIMEOUT_SECONDS = SETTINGS.socket_timeout_seconds.value
_SOCKET_CLIENT_TASKS: set[asyncio.Task[Any]] = set()
_SOCKET_STARTUP_GATED = False
_SOCKET_STARTUP_PROBE_ADDRESS: Optional[str] = None
_SOCKET_STARTUP_PROBE_TOKEN: Optional[bytes] = None
SOCKET_STARTUP_TIMEOUT_SECONDS = SETTINGS.socket_startup_timeout_seconds.value


class _SocketServerStopState:
    def __init__(self):
        self.lock = threading.Lock()
        self.requested = threading.Event()
        self.callback: Callable[[], None] | None = None
        self.deadline: float | None = None

    def register_callback(self, callback):
        with self.lock:
            self.callback = callback
            return self.requested.is_set()

    def request_stop(self, shutdown_deadline):
        with self.lock:
            self.deadline = shutdown_deadline
            self.requested.set()
            return self.callback

    def snapshot_deadline(self):
        with self.lock:
            return self.deadline

    def clear_request(self):
        with self.lock:
            self.requested.clear()

    def clear_callback(self, callback):
        with self.lock:
            if self.callback is callback:
                self.callback = None


_SOCKET_SERVER_STOP_LOCK = threading.Lock()
_SOCKET_SERVER_STOP_STATE: _SocketServerStopState | None = None
_SOCKET_READY_STOP_STATE: _SocketServerStopState | None = None

if _SOCKET_STATE == "disabled":
    _SOCKET_STARTUP_EVENT.set()


def _set_socket_state(state, failure=None):
    """Publish socket lifecycle state for diagnostics and the module entrypoint."""
    global _SOCKET_STATE, _SOCKET_FAILURE
    with _SOCKET_STATE_LOCK:
        _SOCKET_STATE = state
        _SOCKET_FAILURE = failure
        if state == "starting":
            _SOCKET_STARTUP_EVENT.clear()
        if state in {"ready", "failed", "disabled", "stopped"}:
            _SOCKET_STARTUP_EVENT.set()


def _socket_lifecycle():
    with _SOCKET_STATE_LOCK:
        return _SOCKET_STATE, _SOCKET_FAILURE


def _set_socket_ready_state(stop_state):
    global _SOCKET_STATE, _SOCKET_FAILURE, _SOCKET_READY_STOP_STATE
    with _SOCKET_STATE_LOCK:
        _SOCKET_READY_STOP_STATE = stop_state
        _SOCKET_STATE = "ready"
        _SOCKET_FAILURE = None
        _SOCKET_STARTUP_EVENT.set()


def _set_socket_stopped_state(stop_state):
    global _SOCKET_STATE, _SOCKET_FAILURE, _SOCKET_READY_STOP_STATE
    with _SOCKET_STATE_LOCK:
        if _SOCKET_READY_STOP_STATE is not stop_state:
            return
        _SOCKET_READY_STOP_STATE = None
        if _SOCKET_STATE == "ready":
            _SOCKET_STATE = "stopped"
            _SOCKET_FAILURE = None
            _SOCKET_STARTUP_EVENT.set()


def _socket_identity(path):
    """Return a socket's filesystem identity without following symlinks."""
    path_stat = os.lstat(path)
    if not stat.S_ISSOCK(path_stat.st_mode):
        return None
    return path_stat.st_dev, path_stat.st_ino


def _new_socket_probe():
    """Create the short-lived client used to verify a Unix socket path."""
    return socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)


def _bind_socket_probe(probe, socket_path):
    """Bind a short-lived probe using a path that fits AF_UNIX limits."""
    directories = (
        "/tmp",
        "/var/tmp",
        tempfile.gettempdir(),
        os.path.dirname(socket_path) or ".",
    )
    seen_directories = set()
    last_error = OSError("No Unix socket probe address candidates are available")
    for directory in directories:
        if directory in seen_directories:
            continue
        seen_directories.add(directory)
        probe_address = os.path.join(directory, f"ebp-{uuid.uuid4().hex}")
        try:
            probe.bind(probe_address)
        except OSError as exc:
            last_error = exc
            continue
        return probe_address

    raise last_error


async def _connect_socket_probe(probe, path):
    """Connect a bound local probe socket and wrap it as asyncio streams."""
    loop = asyncio.get_running_loop()
    await loop.sock_connect(probe, path)
    return await asyncio.open_connection(sock=probe)


def _startup_socket_path(path):
    """Return a deterministic private path no longer than the public path."""
    parent = os.path.dirname(path) or "."
    basename = os.path.basename(path)
    basename_size = len(os.fsencode(basename))
    if basename_size < 2:
        return None

    digest = hashlib.sha256(os.fsencode(os.path.abspath(path))).hexdigest()
    candidate_size = min(basename_size, len(digest) + 1)
    candidate_basename = os.fsdecode((b"." + digest.encode("ascii"))[:candidate_size])
    candidate = os.path.join(parent, candidate_basename)
    if candidate == path or len(os.fsencode(candidate)) > len(os.fsencode(path)):
        return None
    return candidate


def _log_socket_cleanup_failure(path, exc):
    log_event(
        LOGGER,
        logging.WARNING,
        "socket_cleanup_failed",
        socket_path=path,
        error_type=type(exc).__name__,
    )


def _reclaim_stale_startup_socket(path):
    """Reclaim a dead deterministic startup socket without touching replacements."""
    if not os.path.lexists(path):
        return True

    try:
        identity = _socket_identity(path)
    except FileNotFoundError:
        return True
    except OSError as exc:
        _log_socket_cleanup_failure(path, exc)
        return False
    if identity is None:
        return False

    probe = _new_socket_probe()
    try:
        probe.connect(path)
    except ConnectionRefusedError:
        try:
            return _unlink_socket_if_identity_unlocked(path, identity)
        except FileNotFoundError:
            return True
        except OSError as exc:
            _log_socket_cleanup_failure(path, exc)
            return False
    except FileNotFoundError:
        return True
    except OSError as exc:
        _log_socket_cleanup_failure(path, exc)
        return False
    else:
        return False
    finally:
        probe.close()


async def _prove_bound_socket_path(
    bound_socket, bound_path, published_path, expected_identity
):
    """Prove that a published path reaches this listener."""
    global _SOCKET_STARTUP_PROBE_ADDRESS, _SOCKET_STARTUP_PROBE_TOKEN

    bound_fd_stat = os.fstat(bound_socket.fileno())
    if not stat.S_ISSOCK(bound_fd_stat.st_mode):
        raise RuntimeError("Bound Unix listener descriptor is not a socket")
    if bound_socket.getsockname() != bound_path:
        raise RuntimeError(
            f"Bound Unix listener address does not match path: {bound_path}"
        )

    published_identity = _socket_identity(published_path)
    if published_identity is None or published_identity != expected_identity:
        raise RuntimeError(
            f"Socket path changed while publishing the bound listener: {published_path}"
        )

    # On Linux, fstat(socket_fd) identifies the sockfs socket object while
    # lstat(path) identifies its filesystem node; those inode values differ.
    # Verify the path through asyncio's normal accept callback so startup
    # never consumes a queued client connection itself.
    probe = None
    writer = None
    probe_address = None
    probe_bound = False
    old_probe_address = _SOCKET_STARTUP_PROBE_ADDRESS
    old_probe_token = _SOCKET_STARTUP_PROBE_TOKEN
    probe_token = os.urandom(32)
    try:
        probe = _new_socket_probe()
        probe.setblocking(False)
        probe_address = _bind_socket_probe(probe, published_path)
        probe_bound = True
        _SOCKET_STARTUP_PROBE_ADDRESS = probe.getsockname()
        _SOCKET_STARTUP_PROBE_TOKEN = probe_token
        try:
            reader, writer = await asyncio.wait_for(
                _connect_socket_probe(probe, published_path), timeout=1.0
            )
            # The asyncio transport now owns the connected probe socket.
            probe = None
            header = await asyncio.wait_for(
                _read_exact(reader, FRAME_HEADER_SIZE), timeout=1.0
            )
            response_length = decode_header(header)
            response = await asyncio.wait_for(
                _read_exact(reader, response_length), timeout=1.0
            )
            if response != probe_token:
                raise RuntimeError(
                    "Socket path did not acknowledge the bound listener: "
                    f"{published_path}"
                )
        finally:
            if writer is not None:
                writer.close()
                await writer.wait_closed()
    except OSError as exc:
        raise RuntimeError(
            f"Unable to verify bound socket path {published_path}: {exc}"
        ) from exc
    finally:
        _SOCKET_STARTUP_PROBE_ADDRESS = old_probe_address
        _SOCKET_STARTUP_PROBE_TOKEN = old_probe_token
        if probe is not None:
            probe.close()
        if probe_bound:
            try:
                os.unlink(probe_address)
            except FileNotFoundError:
                pass

    return published_identity


def _verify_socket_path_identity(path, expected_identity):
    """Revalidate that a proven path identity still owns the pathname."""
    current_identity = _socket_identity(path)
    if current_identity is None or current_identity != expected_identity:
        raise RuntimeError(
            f"Socket path changed while verifying the bound listener: {path}"
        )
    return current_identity


async def _verify_bound_socket_path(
    bound_socket, bound_path, published_path, expected_identity
):
    """Prove and revalidate a published listener path, returning its identity."""
    proven_identity = await _prove_bound_socket_path(
        bound_socket, bound_path, published_path, expected_identity
    )
    return _verify_socket_path_identity(published_path, proven_identity)


@contextmanager
def _socket_path_lock(path):
    """Serialize socket probing and cleanup for one pathname."""
    key = os.path.abspath(path)
    with _SOCKET_PATH_LOCKS_GUARD:
        lock = _SOCKET_PATH_LOCKS.setdefault(key, threading.RLock())
    with lock:
        held_keys = getattr(_SOCKET_PATH_LOCK_DEPTH, "keys", set())
        if key in held_keys:
            yield
            return
        held_keys = set(held_keys)
        held_keys.add(key)
        _SOCKET_PATH_LOCK_DEPTH.keys = held_keys
        lock_fd = None
        try:
            if fcntl is not None:
                lock_path = f"{key}.lock"
                lock_fd = os.open(
                    lock_path,
                    os.O_RDWR | os.O_CREAT,
                    0o600,
                )
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno in {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK}:
                        os.close(lock_fd)
                        lock_fd = None
                        raise RuntimeError(f"Socket already in use at {key}") from exc
                    raise
            yield
        finally:
            try:
                if lock_fd is not None:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    finally:
                        os.close(lock_fd)
            finally:
                held_keys.remove(key)
                _SOCKET_PATH_LOCK_DEPTH.keys = held_keys


def _unlink_socket_if_identity(path, expected_identity):
    with _socket_path_lock(path):
        return _unlink_socket_if_identity_unlocked(path, expected_identity)


def _unlink_socket_if_identity_unlocked(path, expected_identity):
    """Remove only the socket inode that was atomically claimed.

    Unlinking a pathname after an identity check has a replacement race.  Move
    the name to a private quarantine name first; any replacement created at
    the original path is then independent of the object being removed.
    """
    parent = os.path.dirname(path) or "."
    quarantine = os.path.join(
        parent,
        f".{os.path.basename(path)}.cleanup-{os.getpid()}-"
        f"{threading.get_ident()}-{uuid.uuid4().hex}",
    )
    try:
        if _socket_identity(path) != expected_identity:
            return False
        os.rename(path, quarantine)
    except FileNotFoundError:
        return False
    try:
        if _socket_identity(quarantine) != expected_identity:
            # Leave the claimed inode quarantined.  Restoring it with rename
            # after checking the path would let a concurrent replacement be
            # overwritten between the check and the restore.
            return False
        try:
            os.unlink(quarantine)
        except FileNotFoundError:
            # Another cleanup actor removed the claimed inode.  The original
            # pathname is still independent, so cleanup is complete.
            return True
        return True
    except BaseException:
        # Do not restore the quarantined inode: a replacement may have
        # appeared at the original pathname since any earlier inspection.
        raise


def _allow_stdio_without_socket() -> bool:
    """Return whether MCP stdio may continue when the socket cannot start."""
    return SETTINGS.allow_stdio_without_socket.value


def _require_socket_ready():
    """Require socket readiness unless explicit stdio-only fallback is enabled."""
    if not _SOCKET_STARTUP_EVENT.wait(timeout=SOCKET_STARTUP_TIMEOUT_SECONDS):
        if _allow_stdio_without_socket():
            log_event(
                LOGGER,
                logging.WARNING,
                "socket_unavailable_stdio_continues",
                reason="startup timeout",
            )
            return
        raise SystemExit(
            f"Socket server did not become ready within {SOCKET_STARTUP_TIMEOUT_SECONDS} seconds"
        )
    socket_state, socket_failure = _socket_lifecycle()
    if socket_state == "failed":
        if _allow_stdio_without_socket():
            log_event(
                LOGGER,
                logging.WARNING,
                "socket_unavailable_stdio_continues",
                reason=socket_failure,
            )
            return
        raise SystemExit(f"Socket server failed to start: {socket_failure}")


async def _read_exact(
    reader: asyncio.StreamReader,
    size: int,
    byte_counter: Optional[str] = None,
) -> bytes:
    """Read exactly ``size`` bytes, tolerating fragmented stream reads."""
    chunks = []
    remaining = size
    while remaining:
        chunk = await reader.read(remaining)
        if not chunk:
            raise ValueError("truncated socket frame")
        if byte_counter is not None:
            METRICS.record_bytes(byte_counter, len(chunk))
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


async def _read_socket_payload(reader: asyncio.StreamReader, read_limit: int) -> bytes:
    """Read one versioned length-prefixed request within the payload limit."""
    header = await _read_exact(reader, FRAME_HEADER_SIZE, "socket_request_bytes")
    payload_length = decode_header(header)
    if payload_length > read_limit:
        log_event(
            LOGGER,
            logging.WARNING,
            "socket_payload_limit_rejected",
            payload_bytes=payload_length,
            max_payload_bytes=read_limit,
        )
        raise ValueError(
            f"CLI payload exceeds the {read_limit:,}-byte socket payload limit"
        )
    return await _read_exact(reader, payload_length, "socket_request_bytes")


async def _write_socket_error(
    writer: asyncio.StreamWriter,
    code: str,
    message: str,
) -> None:
    response_frame = encode_frame(
        encode_socket_response({"status": "error", "code": code, "message": message})
    )
    METRICS.record_bytes("socket_response_bytes", len(response_frame))
    writer.write(response_frame)
    await writer.drain()


def handle_socket_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
    """Handle one framed CLI request and keep its task alive until completion."""
    # Snapshot startup state when the connection callback runs. A queued
    # connection may not start its task until after verification has cleared
    # the globals, but it still arrived while ordinary requests were gated.
    startup_gated = _SOCKET_STARTUP_GATED
    startup_probe_address = _SOCKET_STARTUP_PROBE_ADDRESS
    startup_probe_token = _SOCKET_STARTUP_PROBE_TOKEN
    admission_deadline = (
        asyncio.get_running_loop().time() + SOCKET_CLIENT_READ_TIMEOUT_SECONDS
    )

    async def _handle():
        probe_address = startup_probe_address
        probe_token = startup_probe_token
        if probe_address is not None and probe_token is not None:
            try:
                peer_address = writer.get_extra_info("socket").getpeername()
            except (AttributeError, OSError):
                peer_address = None
            if peer_address == probe_address:
                response_frame = encode_frame(probe_token)
                METRICS.record_bytes("socket_response_bytes", len(response_frame))
                try:
                    writer.write(response_frame)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()
                return

        if startup_gated:
            try:
                await _write_socket_error(
                    writer,
                    "server_starting",
                    "The service is starting; retry this request shortly.",
                )
            except Exception:
                pass
            finally:
                writer.close()
                await writer.wait_closed()
            return

        binding = get_socket_tool_binding()
        request_adapter = binding.request_adapter
        response_adapter = binding.response_adapter
        assert request_adapter is not None and response_adapter is not None

        async def on_rejection(code, message, _call_id):
            try:
                await _write_socket_error(writer, code, message)
            except Exception:
                pass
            finally:
                writer.close()
                await writer.wait_closed()
            return None

        async def on_admission_error(admission_error):
            try:
                if isinstance(admission_error, Exception):
                    try:
                        await _write_socket_error(
                            writer,
                            "socket_admission_failed",
                            "Unable to admit this socket request; retry shortly.",
                        )
                    except Exception:
                        pass
            finally:
                try:
                    writer.close()
                except Exception:
                    pass
                try:
                    await writer.wait_closed()
                except Exception:
                    pass
            raise admission_error

        async def invoke(ticket, call_id):
            try:
                # Keep admission ahead of frame reads so saturated clients are
                # rejected without consuming their request payload.
                read_limit = (
                    engine.max_buffer_bytes * SOCKET_JSON_MAX_EXPANSION
                    + SOCKET_PAYLOAD_OVERHEAD
                )
                remaining = admission_deadline - asyncio.get_running_loop().time()
                try:
                    data = await asyncio.wait_for(
                        _read_socket_payload(reader, read_limit),
                        timeout=remaining,
                    )
                except asyncio.TimeoutError:
                    log_event(LOGGER, logging.WARNING, "socket_client_read_timeout")
                    try:
                        await _write_socket_error(
                            writer,
                            "socket_read_timeout",
                            "Socket request frame was not completed before the read timeout.",
                        )
                    except OSError:
                        pass
                    return None
                request = decode_socket_request(data, allow_legacy_missing_text=True)
                try:
                    args, kwargs = request_adapter(request)
                except (TypeError, ValueError) as exc:
                    if isinstance(exc, SocketRequestError):
                        raise
                    raise SocketRequestError(str(exc)) from exc

                with request_context(
                    RequestContext(transport="socket", call_id=call_id)
                ):
                    result = await _run_admitted_thread(
                        ticket,
                        binding.function,
                        *args,
                        _service_context=DEFAULT_SERVICES,
                        _call_id=call_id,
                        **kwargs,
                    )
                response = response_adapter(result)
                response_frame = encode_frame(encode_socket_response(response))
                METRICS.record_bytes("socket_response_bytes", len(response_frame))
                writer.write(response_frame)
                await writer.drain()
            except Exception as exc:
                log_event(
                    LOGGER,
                    logging.ERROR,
                    "socket_client_failed",
                    error_type=type(exc).__name__,
                )
                code = (
                    "invalid_socket_payload"
                    if isinstance(exc, SocketRequestError)
                    else "socket_request_failed"
                )
                err_resp = {"status": "error", "code": code, "message": str(exc)}
                response_frame = encode_frame(encode_socket_response(err_resp))
                METRICS.record_bytes("socket_response_bytes", len(response_frame))
                try:
                    writer.write(response_frame)
                    await writer.drain()
                except OSError:
                    pass
            finally:
                writer.close()
                try:
                    await writer.wait_closed()
                except OSError:
                    pass

        return await _run_admitted_tool_call(
            DEFAULT_SERVICES,
            binding.name,
            binding.admission_lane,
            invoke,
            admission_gate_factory=admission_gate,
            work_type=binding.admission_lane,
            on_rejection=on_rejection,
            on_admission_error=on_admission_error,
            shutdown_message="The service is shutting down; retry after it restarts.",
            busy_message="Socket work capacity is full; retry this request shortly.",
            admission_deadline=admission_deadline,
        )

    # StreamReaderProtocol ignores the connection callback's return value.
    # Retain the task explicitly until it completes so the loop cannot collect
    # an in-flight socket request.
    task = asyncio.create_task(_handle())
    _SOCKET_CLIENT_TASKS.add(task)
    task.add_done_callback(_SOCKET_CLIENT_TASKS.discard)
    return task


def run_socket_server(stop_state: _SocketServerStopState | None = None):
    """Runs a Unix domain socket server in a separate thread so CLI tools can pipe to it."""
    global _SOCKET_STARTUP_GATED, _SOCKET_SERVER_STOP_STATE
    if stop_state is None:
        stop_state = _SocketServerStopState()
    with _SOCKET_SERVER_STOP_LOCK:
        _SOCKET_SERVER_STOP_STATE = stop_state
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _set_socket_state("starting")
    bound_socket_identity = None
    startup_path = None
    startup_path_unlinked = False
    socket_path_lock = None
    lock_acquired = False

    try:
        if socket_isolation_required() and not socket_isolation_configured():
            raise RuntimeError(
                "Socket isolation is required; set EPHEMERAL_SESSION_ID or EPHEMERAL_SOCKET_PATH"
            )
        socket_path_lock = _socket_path_lock(SOCKET_PATH)
        socket_path_lock.__enter__()
        lock_acquired = True
        startup_path = _startup_socket_path(SOCKET_PATH)
        if startup_path is None or not _reclaim_stale_startup_socket(startup_path):
            startup_path = SOCKET_PATH
            startup_path_unlinked = True
        if os.path.lexists(SOCKET_PATH):
            initial_path_stat = os.lstat(SOCKET_PATH)
            if not stat.S_ISSOCK(initial_path_stat.st_mode):
                raise RuntimeError(
                    f"Socket path exists but is not a Unix socket: {SOCKET_PATH}"
                )
            initial_socket_identity = (
                initial_path_stat.st_dev,
                initial_path_stat.st_ino,
            )
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(SOCKET_PATH)
            except ConnectionRefusedError:
                try:
                    current_path_stat = os.lstat(SOCKET_PATH)
                except FileNotFoundError:
                    current_path_stat = None
                if current_path_stat is not None:
                    current_socket_identity = (
                        current_path_stat.st_dev,
                        current_path_stat.st_ino,
                    )
                    if not stat.S_ISSOCK(current_path_stat.st_mode):
                        raise RuntimeError(
                            f"Socket path changed to a non-socket path: {SOCKET_PATH}"
                        )
                    if current_socket_identity != initial_socket_identity:
                        raise RuntimeError(
                            f"Socket path changed while probing: {SOCKET_PATH}"
                        )
                    # No listener accepted the connection, so this is a stale
                    # socket. Claim it before removal so a replacement cannot
                    # be deleted by a pathname-only unlink.
                    if not _unlink_socket_if_identity_unlocked(
                        SOCKET_PATH, current_socket_identity
                    ) and os.path.lexists(SOCKET_PATH):
                        raise RuntimeError(
                            f"Socket path changed while cleaning stale socket: {SOCKET_PATH}"
                        )
            except FileNotFoundError:
                pass
            except OSError as exc:
                log_event(
                    LOGGER,
                    logging.ERROR,
                    "socket_probe_failed",
                    socket_path=SOCKET_PATH,
                    error_type=type(exc).__name__,
                )
                raise RuntimeError(
                    f"Unable to verify existing socket {SOCKET_PATH}: {exc}"
                ) from exc
            else:
                log_event(
                    LOGGER, logging.ERROR, "socket_conflict", socket_path=SOCKET_PATH
                )
                raise RuntimeError(f"Socket already in use at {SOCKET_PATH}")
            finally:
                probe.close()

        async def _main():
            nonlocal bound_socket_identity
            nonlocal startup_path
            nonlocal startup_path_unlinked
            global _SOCKET_STARTUP_GATED
            socket_backlog = MAX_ACTIVE_SOCKET_CLIENTS + MAX_QUEUED_SOCKET_CLIENTS
            _SOCKET_STARTUP_GATED = True
            try:
                server = await asyncio.start_unix_server(
                    handle_socket_client,
                    path=startup_path,
                    backlog=socket_backlog,
                )
            except OSError:
                if startup_path == SOCKET_PATH:
                    raise
                startup_path = SOCKET_PATH
                startup_path_unlinked = True
                server = await asyncio.start_unix_server(
                    handle_socket_client,
                    path=startup_path,
                    backlog=socket_backlog,
                )
            async with server:
                bound_sockets = server.sockets or ()
                if not bound_sockets:
                    raise RuntimeError(
                        "Unix socket listener has no bound socket descriptor"
                    )
                bound_socket_identity = _socket_identity(startup_path)
                if bound_socket_identity is None:
                    raise RuntimeError(
                        f"Bound socket path is not a socket: {startup_path}"
                    )
                if startup_path != SOCKET_PATH:
                    try:
                        os.link(startup_path, SOCKET_PATH)
                    except FileExistsError as exc:
                        raise RuntimeError(
                            f"Socket path already exists: {SOCKET_PATH}"
                        ) from exc
                    try:
                        _unlink_socket_if_identity_unlocked(
                            startup_path, bound_socket_identity
                        )
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        _log_socket_cleanup_failure(startup_path, exc)
                    startup_path_unlinked = True
                bound_socket_identity = await _prove_bound_socket_path(
                    bound_sockets[0], startup_path, SOCKET_PATH, bound_socket_identity
                )
                _verify_socket_path_identity(SOCKET_PATH, bound_socket_identity)
                os.fchmod(bound_sockets[0].fileno(), 0o600)
                _verify_socket_path_identity(SOCKET_PATH, bound_socket_identity)
                event_loop = asyncio.get_running_loop()

                def request_stop():
                    event_loop.call_soon_threadsafe(server.close)

                stop_requested = stop_state.register_callback(request_stop)
                if stop_requested:
                    request_stop()
                try:
                    _set_socket_ready_state(stop_state)
                    _SOCKET_STARTUP_GATED = False
                    await server.serve_forever()
                    await _drain_socket_client_tasks(stop_state.snapshot_deadline())
                finally:
                    stop_state.clear_callback(request_stop)

        loop.run_until_complete(_main())
    except Exception as e:
        failure = f"{type(e).__name__}: {e}"
        _set_socket_state("failed", failure)
        log_event(
            LOGGER, logging.ERROR, "socket_server_failed", error_type=type(e).__name__
        )
        LOGGER.exception("socket_server_exception")
        # Preserve the established stderr diagnostic for callers and tests
        # that capture the server's direct error stream.
        print(f"Socket server error: {e}", file=sys.stderr)
    finally:
        _SOCKET_STARTUP_GATED = False
        if (
            startup_path is not None
            and startup_path != SOCKET_PATH
            and bound_socket_identity is not None
            and not startup_path_unlinked
        ):
            try:
                _unlink_socket_if_identity_unlocked(startup_path, bound_socket_identity)
            except FileNotFoundError:
                pass
            except OSError as exc:
                _log_socket_cleanup_failure(startup_path, exc)
        try:
            if bound_socket_identity is not None:
                try:
                    current_path_stat = os.lstat(SOCKET_PATH)
                except FileNotFoundError:
                    pass
                else:
                    current_socket_identity = (
                        current_path_stat.st_dev,
                        current_path_stat.st_ino,
                    )
                    if (
                        stat.S_ISSOCK(current_path_stat.st_mode)
                        and current_socket_identity == bound_socket_identity
                    ):
                        try:
                            _unlink_socket_if_identity_unlocked(
                                SOCKET_PATH, bound_socket_identity
                            )
                        except FileNotFoundError:
                            pass
        except OSError as exc:
            log_event(
                LOGGER,
                logging.WARNING,
                "socket_cleanup_failed",
                socket_path=SOCKET_PATH,
                error_type=type(exc).__name__,
            )
        finally:
            if lock_acquired and socket_path_lock is not None:
                socket_path_lock.__exit__(None, None, None)
            loop.close()
            with _SOCKET_SERVER_STOP_LOCK:
                if _SOCKET_SERVER_STOP_STATE is stop_state:
                    _SOCKET_SERVER_STOP_STATE = None
            stop_state.clear_request()
            _set_socket_stopped_state(stop_state)


async def _drain_socket_client_tasks(deadline: float | None):
    tasks = [task for task in _SOCKET_CLIENT_TASKS if not task.done()]
    if not tasks:
        return
    if deadline is None:
        await asyncio.gather(*tasks, return_exceptions=True)
        return

    pending = tasks
    remaining_seconds = deadline - time.monotonic()
    if remaining_seconds > 0:
        done, pending = await asyncio.wait(tasks, timeout=remaining_seconds)
        if done:
            await asyncio.gather(*done, return_exceptions=True)
    if not pending:
        return

    log_event(
        LOGGER,
        logging.WARNING,
        "socket_client_drain_timeout",
        deadline_seconds=remaining_seconds,
    )
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)


def start_socket_server():
    """Start the IPC listener explicitly and return its background thread."""
    global _SOCKET_STATE, _SOCKET_FAILURE, _SOCKET_SERVER_STOP_STATE
    if SETTINGS.disable_socket_server.value:
        _set_socket_state("disabled")
        return None
    with _SOCKET_STATE_LOCK:
        if _SOCKET_STATE in {"starting", "ready"}:
            raise RuntimeError("socket server is already starting or ready")
        _SOCKET_STATE = "starting"
        _SOCKET_FAILURE = None
        _SOCKET_STARTUP_EVENT.clear()
    stop_state = _SocketServerStopState()
    try:
        socket_thread = threading.Thread(
            target=run_socket_server, args=(stop_state,), daemon=True
        )
        socket_thread._socket_stop_state = stop_state
        with _SOCKET_SERVER_STOP_LOCK:
            _SOCKET_SERVER_STOP_STATE = stop_state
        socket_thread.start()
    except BaseException as exc:
        with _SOCKET_SERVER_STOP_LOCK:
            if _SOCKET_SERVER_STOP_STATE is stop_state:
                _SOCKET_SERVER_STOP_STATE = None
        _set_socket_state("failed", f"{type(exc).__name__}: {exc}")
        raise
    return socket_thread


def stop_socket_server(
    socket_thread: threading.Thread | None = None,
    join_timeout_seconds: float | None = None,
    shutdown_deadline: float | None = None,
):
    """Request listener shutdown and wait for its cleanup to finish."""
    if join_timeout_seconds is not None and shutdown_deadline is not None:
        raise ValueError(
            "pass either join_timeout_seconds or shutdown_deadline, not both"
        )
    if shutdown_deadline is None and join_timeout_seconds is not None:
        shutdown_deadline = time.monotonic() + max(0.0, join_timeout_seconds)
    request_socket_server_stop(socket_thread, shutdown_deadline=shutdown_deadline)
    if socket_thread is not None and socket_thread is not threading.current_thread():
        if shutdown_deadline is None:
            socket_thread.join()
        else:
            remaining_seconds = max(0.0, shutdown_deadline - time.monotonic())
            socket_thread.join(remaining_seconds)
            if socket_thread.is_alive():
                log_event(
                    LOGGER,
                    logging.WARNING,
                    "socket_server_stop_timeout",
                    grace_seconds=remaining_seconds,
                )


def request_socket_server_stop(
    socket_thread: threading.Thread | None = None,
    shutdown_deadline: float | None = None,
):
    """Request listener shutdown without waiting for cleanup to finish."""
    thread_stop_state = (
        getattr(socket_thread, "_socket_stop_state", None)
        if socket_thread is not None
        else None
    )
    if not isinstance(thread_stop_state, _SocketServerStopState):
        with _SOCKET_SERVER_STOP_LOCK:
            thread_stop_state = _SOCKET_SERVER_STOP_STATE
    if thread_stop_state is None:
        return

    stop_callback = thread_stop_state.request_stop(shutdown_deadline)
    if stop_callback is not None:
        try:
            stop_callback()
        except RuntimeError as exc:
            log_event(
                LOGGER,
                logging.WARNING,
                "socket_stop_request_failed",
                error_type=type(exc).__name__,
            )
