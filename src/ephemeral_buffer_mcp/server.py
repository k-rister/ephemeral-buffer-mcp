"""
MCP Server for Ephemeral Command Output Hybrid Search.
Supports stdio MCP protocol and Unix Domain Socket IPC for CLI piping.
"""

import asyncio
import atexit
import dataclasses
import json
import logging
import os
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Any, Dict, Optional

from .config import (
    DEFAULT_SHUTDOWN_GRACE_SECONDS,
    cleanup_execution_state_dir,
    load_settings,
    new_default_execution_state_dir,
    resolve_execution_state_directory,
    startup_settings,
)

if __name__ == "__main__":
    # ``python -m`` executes this file as ``__main__``. Delegate immediately
    # so transports and service lifecycle use the canonical package module.
    import_module(".server", __package__)._run_server()
    raise SystemExit(0)

SETTINGS = startup_settings()
from .admission import (
    ADMISSION_METRICS,
    MAX_ACTIVE_DIAGNOSTIC_WORK,
    MAX_ACTIVE_SOCKET_CLIENTS,
    MAX_ACTIVE_TOOL_WORK,
    AdmissionBusyError,
)
from .engine import (
    MAX_CAPTURE_EVICTION_DETAILS as MAX_CAPTURE_EVICTION_DETAILS,
)
from .engine import (
    EphemeralEngine,
)
from .execution import (
    PhaseExecutionManager,
)
from .logging_utils import get_logger, log_event
from .response_limits import (
    MCP_JSONRPC_ENVELOPE_RESERVE_BYTES as MCP_JSONRPC_ENVELOPE_RESERVE_BYTES,
)
from .response_limits import (
    MCP_TOOL_RESPONSE_MAX_BYTES as MCP_TOOL_RESPONSE_MAX_BYTES,
)
from .response_limits import (
    SEARCH_QUERY_MAX_BYTES as SEARCH_QUERY_MAX_BYTES,
)
from .response_limits import (
    SEARCH_RESPONSE_MAX_BYTES as SEARCH_RESPONSE_MAX_BYTES,
)
from .response_limits import (
    SUMMARY_COMMAND_MAX_BYTES as SUMMARY_COMMAND_MAX_BYTES,
)
from .response_limits import (
    SUMMARY_COMMAND_TRUNCATION_MARKER as SUMMARY_COMMAND_TRUNCATION_MARKER,
)
from .response_limits import (
    SUMMARY_LABEL_MAX_BYTES as SUMMARY_LABEL_MAX_BYTES,
)
from .response_limits import (
    SUMMARY_LABEL_TRUNCATION_MARKER as SUMMARY_LABEL_TRUNCATION_MARKER,
)
from .tool_response import (
    ToolErrorEnvelope as ToolErrorEnvelope,
)
from .tool_response import (
    ToolResponseEnvelope as ToolResponseEnvelope,
)
from .tool_response import (
    call_tool_result_bytes,
)
from .metrics import LocalMetrics

_call_tool_result_bytes = call_tool_result_bytes

SOCKET_PATH = SETTINGS.identity.socket_path
SOCKET_PAYLOAD_OVERHEAD = 64 * 1024
SOCKET_CLIENT_READ_TIMEOUT_SECONDS = SETTINGS.socket_timeout_seconds.value


def socket_isolation_required() -> bool:
    """Return the startup-snapshotted isolation policy."""
    return SETTINGS.socket_require_isolation.value


def socket_isolation_configured() -> bool:
    """Return whether the startup descriptor has an isolated identity."""
    return SETTINGS.identity.isolation_configured


# JSON string escaping can expand a UTF-8 capture by at most six bytes per
# source byte (for example, a control character encoded as ``\u0000``).
SOCKET_JSON_MAX_EXPANSION = 6

# The MCP and socket gates together bound submissions to this process-owned
# executor, so EB work does not accumulate in asyncio's default executor queue.
_WORK_EXECUTOR = ThreadPoolExecutor(
    max_workers=(
        MAX_ACTIVE_TOOL_WORK + MAX_ACTIVE_SOCKET_CLIENTS + MAX_ACTIVE_DIAGNOSTIC_WORK
    ),
    thread_name_prefix="ephemeral-work",
)


async def to_thread(function, /, *args, **kwargs):
    """Run sync work on EB's bounded worker pool with context propagation."""
    loop = asyncio.get_running_loop()
    context = copy_context()
    call = partial(function, *args, **kwargs)
    return await loop.run_in_executor(_WORK_EXECUTOR, context.run, call)


async def _run_admitted_thread(
    ticket,
    function,
    /,
    *args,
    _service_context=None,
    _call_id=None,
    **kwargs,
):
    """Keep admission reserved until worker work finishes, including cancellation."""
    task = asyncio.create_task(to_thread(function, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancellation_event = _REQUEST_CANCEL_EVENT.get()
        if cancellation_event is not None:
            cancellation_event.set()
        ticket.defer_release_until(task)
        if _service_context is not None and _call_id is not None:
            _service_context.defer_tool_call_until(_call_id, task)
        raise


async def _run_admitted_tool_call(
    service_context,
    tool_name: str,
    lane: str,
    operation,
    *,
    admission_gate_factory,
    work_type: str,
    on_rejection,
    on_admission_error,
    shutdown_message: str,
    busy_message: str,
    admission_deadline: Optional[float] = None,
):
    """Share service tracking, admission, cancellation scope, and cleanup."""
    registered_call = service_context.register_tool_call(tool_name)
    if registered_call is None:
        call_id = uuid.uuid4().hex
        log_event(
            LOGGER,
            logging.WARNING,
            "tool_call_rejected_shutdown",
            call_id=call_id,
            tool=tool_name,
            lane=lane,
        )
        return await on_rejection("server_shutting_down", shutdown_message, call_id)

    call_id, cancellation_event = registered_call
    try:
        if admission_deadline is None:
            ticket = await admission_gate_factory(lane).acquire(work_type)
        else:
            remaining = admission_deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                service_context.finish_tool_call(call_id)
                log_event(
                    LOGGER,
                    logging.WARNING,
                    "tool_call_rejected_admission_timeout",
                    call_id=call_id,
                    tool=tool_name,
                    lane=lane,
                )
                return await on_rejection(
                    "socket_admission_timeout",
                    "Socket request was not admitted before the client timeout.",
                    call_id,
                )
            try:
                ticket = await asyncio.wait_for(
                    admission_gate_factory(lane).acquire(work_type),
                    timeout=remaining,
                )
            except asyncio.TimeoutError:
                service_context.finish_tool_call(call_id)
                log_event(
                    LOGGER,
                    logging.WARNING,
                    "tool_call_rejected_admission_timeout",
                    call_id=call_id,
                    tool=tool_name,
                    lane=lane,
                )
                return await on_rejection(
                    "socket_admission_timeout",
                    "Socket request was not admitted before the client timeout.",
                    call_id,
                )
    except AdmissionBusyError:
        service_context.finish_tool_call(call_id)
        log_event(
            LOGGER,
            logging.WARNING,
            "tool_call_rejected_busy",
            call_id=call_id,
            tool=tool_name,
            lane=lane,
        )
        return await on_rejection("server_busy", busy_message, call_id)
    except BaseException as exc:
        service_context.finish_tool_call(call_id)
        return await on_admission_error(exc)

    if service_context.closing:
        try:
            ticket.release()
        finally:
            service_context.finish_tool_call(call_id)
        log_event(
            LOGGER,
            logging.WARNING,
            "tool_call_rejected_shutdown",
            call_id=call_id,
            tool=tool_name,
            lane=lane,
        )
        return await on_rejection("server_shutting_down", shutdown_message, call_id)

    cancel_token = (
        _REQUEST_CANCEL_EVENT.set(cancellation_event)
        if cancellation_event is not None
        else None
    )
    try:
        return await operation(ticket, call_id)
    finally:
        if cancel_token is not None:
            _REQUEST_CANCEL_EVENT.reset(cancel_token)
        try:
            ticket.release()
        finally:
            service_context.finish_tool_call(call_id)


_REQUEST_CANCEL_EVENT: ContextVar[threading.Event | None] = ContextVar(
    "ephemeral_request_cancel_event", default=None
)
SOCKET_STARTUP_TIMEOUT_SECONDS = SETTINGS.socket_startup_timeout_seconds.value
SERVER_STARTED_AT = time.time()
LOGGER = get_logger("server")
METRICS = LocalMetrics(enabled=SETTINGS.metrics_enabled.value)

_UNSET = object()


# Map the engine's diagnostic field names to their context setting and
# constructor option names. Only these scalar configuration fields are
# reported; arbitrary engine_options values are never retained for diagnostics.
_ENGINE_SETTING_ORIGIN_FIELDS = (
    ("max_captures", "max_captures", "max_captures", False),
    ("max_buffer_bytes", "max_buffer_bytes", "max_buffer_bytes", False),
    ("max_indexed_chunks", "max_indexed_chunks", "max_indexed_chunks", False),
    ("embedding_model", "embedding_model_name", "embedding_model_name", True),
    ("embedding_cache_dir", "embedding_cache_dir", "embedding_cache_path", True),
    ("embedding_threads", "embedding_threads", "embedding_threads", False),
    ("embedding_batch_size", "embedding_batch_size", "embedding_batch_size", False),
    (
        "embedding_max_batch_tokens",
        "embedding_max_batch_tokens",
        "embedding_max_batch_tokens",
        False,
    ),
    (
        "embedding_cpu_mem_arena_enabled",
        "embedding_cpu_mem_arena_enabled",
        "embedding_cpu_mem_arena_enabled",
        False,
    ),
    ("embedding_warmup_enabled", "embedding_warmup_enabled", "embedding_warmup", False),
    (
        "semantic_max_index_input_bytes",
        "semantic_max_index_input_bytes",
        "semantic_max_index_input_bytes",
        False,
    ),
    (
        "semantic_prefetch_enabled",
        "semantic_prefetch_enabled",
        "semantic_prefetch",
        False,
    ),
    (
        "semantic_prefetch_workers",
        "semantic_prefetch_workers",
        "semantic_prefetch_workers",
        False,
    ),
    ("semantic_chunk_lines", "semantic_chunk_lines", "semantic_chunk_lines", False),
    ("semantic_chunk_bytes", "semantic_chunk_bytes", "semantic_chunk_bytes", False),
    (
        "semantic_chunk_overlap",
        "semantic_chunk_overlap",
        "semantic_chunk_overlap",
        False,
    ),
    ("semantic_wait_seconds", "semantic_wait_seconds", "semantic_wait_seconds", False),
)


def _engine_setting_origins(settings, engine_options, supplied_engine):
    """Return safe provenance metadata for effective engine settings."""
    origins = {}
    options = engine_options or {}
    for field, setting_name, option_name, truthy_only in _ENGINE_SETTING_ORIGIN_FIELDS:
        setting = getattr(settings, setting_name)
        if supplied_engine:
            origin = {"kind": "unknown", "reason": "engine supplied directly"}
        elif (
            option_name in options
            and options[option_name] is not None
            and (not truthy_only or bool(options[option_name]))
        ):
            origin = {"kind": "engine_options", "option": option_name}
        else:
            origin = {
                "kind": "context setting",
                "setting": setting.name,
                "source": setting.source,
                "status": setting.status,
            }
        origins[field] = origin
    return origins


class ServiceContext:
    """Own the mutable resources for one embedded or server service instance."""

    def __init__(
        self,
        settings,
        *,
        metrics: LocalMetrics | None = None,
        engine: EphemeralEngine | None = None,
        engine_options: dict[str, Any] | None = None,
        metrics_file: str | None | object = _UNSET,
    ) -> None:
        if metrics_file is _UNSET:
            self.metrics_file = settings.metrics_file.value
        else:
            self.metrics_file = metrics_file
            metrics_file_setting = dataclasses.replace(
                settings.metrics_file,
                value=metrics_file,
                source="context",
                status="accepted" if metrics_file else "disabled",
                invalid_value_behavior="not applicable",
            )
            settings = dataclasses.replace(settings, metrics_file=metrics_file_setting)
        self.settings = settings
        self.metrics = metrics or LocalMetrics(enabled=settings.metrics_enabled.value)
        supplied_engine = engine is not None
        self.engine = (
            engine
            if supplied_engine
            else EphemeralEngine(
                settings=settings,
                metrics=self.metrics,
                **(engine_options or {}),
            )
        )
        self._engine_setting_origins = _engine_setting_origins(
            settings, engine_options, supplied_engine
        )
        self._execution_manager: PhaseExecutionManager | None = None
        self._execution_manager_lock = threading.Lock()
        self._metrics_snapshot_lock = threading.Lock()
        self._closed = False
        self._close_lock = threading.Lock()
        self._close_complete = threading.Event()
        self._close_error: BaseException | None = None
        self._lifecycle_lock = threading.Lock()
        self._lifecycle_condition = threading.Condition(self._lifecycle_lock)
        self._closing = False
        self._active_tool_calls: Dict[str, tuple[str, threading.Event | None]] = {}
        self._deferred_tool_calls: set[str] = set()
        self.last_shutdown_report: Dict[str, Any] = {}
        self.engine.set_metrics_snapshot_callback(lambda: _write_metrics_snapshot(self))

    @property
    def execution_manager(self) -> PhaseExecutionManager:
        """Construct durable execution storage machinery only when requested."""
        with self._execution_manager_lock:
            with self._lifecycle_lock:
                if self._closing:
                    raise RuntimeError("service is shutting down")
            if self._execution_manager is None:
                self._execution_manager = PhaseExecutionManager(
                    self.settings.identity.state_dir,
                    max_output_bytes=max(512, self.engine.max_buffer_bytes),
                    quota_bytes=self.settings.execution_state_quota_bytes.value,
                    checkpoint_reserve_bytes=(
                        self.settings.execution_checkpoint_reserve_bytes.value
                    ),
                )
        return self._execution_manager

    def start(self) -> None:
        """Start optional background engine work owned by this context."""
        self.engine.start_embedding_warmup()

    def register_tool_call(
        self, name: str
    ) -> tuple[str, threading.Event | None] | None:
        """Track admitted work and provide a request cancellation signal for commands."""
        with self._lifecycle_lock:
            if self._closing:
                return None
            call_id = uuid.uuid4().hex
            cancellation_event = (
                threading.Event() if name == "execute_and_capture" else None
            )
            self._active_tool_calls[call_id] = (name, cancellation_event)
            return call_id, cancellation_event

    def finish_tool_call(self, call_id: str) -> None:
        with self._lifecycle_condition:
            if call_id in self._deferred_tool_calls:
                return
            self._active_tool_calls.pop(call_id, None)
            self._lifecycle_condition.notify_all()

    def defer_tool_call_until(
        self,
        call_id: str,
        task: asyncio.Future[Any],
    ) -> None:
        """Keep context work active until detached worker work completes."""
        with self._lifecycle_condition:
            if call_id not in self._active_tool_calls:
                return
            self._deferred_tool_calls.add(call_id)

        def finish_deferred(_task: asyncio.Future[Any]) -> None:
            with self._lifecycle_condition:
                self._deferred_tool_calls.discard(call_id)
                self._active_tool_calls.pop(call_id, None)
                self._lifecycle_condition.notify_all()

        task.add_done_callback(finish_deferred)

    def wait_for_tool_calls(self, timeout: float) -> bool:
        """Wait only for work registered to this service context."""
        deadline = time.monotonic() + max(0.0, timeout)
        with self._lifecycle_condition:
            while self._active_tool_calls:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._lifecycle_condition.wait(remaining)
            return True

    @property
    def closing(self) -> bool:
        with self._lifecycle_lock:
            return self._closing

    def close(self) -> Dict[str, Any]:
        """Stop admission, cancel owned work, and report anything beyond the grace period."""
        with self._close_lock:
            if self._closed:
                should_wait = True
            else:
                should_wait = False
                self._closed = True
                with self._lifecycle_lock:
                    self._closing = True
                    for _name, cancellation_event in self._active_tool_calls.values():
                        if cancellation_event is not None:
                            cancellation_event.set()
        if should_wait:
            self._close_complete.wait()
            if self._close_error is not None:
                raise self._close_error
            return dict(self.last_shutdown_report)
        try:
            return self._close_resources()
        except BaseException as exc:
            self._close_error = exc
            raise
        finally:
            self._close_complete.set()

    def _close_resources(self) -> Dict[str, Any]:
        grace_setting = getattr(self.settings, "shutdown_grace_seconds", None)
        grace_seconds = (
            grace_setting.value
            if grace_setting is not None
            else DEFAULT_SHUTDOWN_GRACE_SECONDS
        )
        deadline = time.monotonic() + grace_seconds
        execution_shutdown = {
            "unfinished_execution_ids": [],
            "unfinished_execution_count": 0,
        }
        execution_grace = grace_seconds / 2
        engine_grace = grace_seconds / 4
        with self._execution_manager_lock:
            execution_manager = self._execution_manager
        if execution_manager is not None:
            execution_shutdown = execution_manager.shutdown(execution_grace)
        admission_wait = max(
            0.0,
            deadline - time.monotonic() - engine_grace,
        )
        admission_drained = self.wait_for_tool_calls(admission_wait)
        engine_shutdown = self.engine.shutdown(
            timeout_seconds=max(0.0, deadline - time.monotonic())
        )
        admission_shutdown = ADMISSION_METRICS.snapshot()
        try:
            _write_metrics_snapshot(self)
        finally:
            with self._lifecycle_lock:
                active_names = [
                    name for name, _event in self._active_tool_calls.values()
                ]
            is_private_state_dir = (
                self.settings.identity.state_source
                == "process:private temporary directory"
            )
            state_dir_cleanup_skipped = is_private_state_dir and (
                not admission_drained
                or bool(active_names)
                or execution_shutdown.get("unfinished_execution_count", 0) > 0
            )
            self.last_shutdown_report = {
                "admission_drained": admission_drained,
                "active_tool_calls": len(active_names),
                "active_tool_types": sorted(set(active_names)),
                "admission_active": admission_shutdown["admission_active"],
                "admission_queued": admission_shutdown["admission_queued"],
                "admission_active_by_type": admission_shutdown[
                    "admission_active_by_type"
                ],
                "admission_queued_by_type": admission_shutdown[
                    "admission_queued_by_type"
                ],
                "execution_state_dir_cleanup_skipped": state_dir_cleanup_skipped,
                **execution_shutdown,
                **engine_shutdown,
            }
            log_event(
                LOGGER,
                logging.WARNING
                if (
                    not admission_drained
                    or bool(active_names)
                    or self.last_shutdown_report.get("unfinished_execution_count", 0)
                    or self.last_shutdown_report.get("unfinished_engine_work")
                )
                else logging.INFO,
                "service_shutdown_complete",
                grace_seconds=grace_seconds,
                admission_drained=admission_drained,
                active_tool_calls=len(active_names),
                active_tool_types=sorted(set(active_names)),
                admission_active=admission_shutdown["admission_active"],
                admission_queued=admission_shutdown["admission_queued"],
                admission_active_by_type=admission_shutdown["admission_active_by_type"],
                admission_queued_by_type=admission_shutdown["admission_queued_by_type"],
                execution_state_dir_cleanup_skipped=state_dir_cleanup_skipped,
                unfinished_execution_count=execution_shutdown.get(
                    "unfinished_execution_count", 0
                ),
                unfinished_engine_work=engine_shutdown.get("unfinished_work", []),
            )
        if is_private_state_dir and not state_dir_cleanup_skipped:
            cleanup_execution_state_dir(self.settings.identity.state_dir)
        return dict(self.last_shutdown_report)


_SERVICE_CONTEXT_OVERRIDE: ContextVar[ServiceContext | None] = ContextVar(
    "ephemeral_server_service_context", default=None
)


@contextmanager
def _activate_service_context(context: ServiceContext) -> Any:
    token = _SERVICE_CONTEXT_OVERRIDE.set(context)
    try:
        yield context
    finally:
        _SERVICE_CONTEXT_OVERRIDE.reset(token)


def create_service_context(
    settings=None,
    *,
    metrics_file: str | None = None,
    state_dir: str | None = None,
    engine_options: dict[str, Any] | None = None,
) -> ServiceContext:
    """Create an independently owned service context for embedding or benchmarks.

    When settings are resolved here, the process-private default state path is
    unique to this context and is only created by the first durable execution.
    Pass ``metrics_file=None`` to keep metrics in memory without persistence.
    A ``state_dir`` must resolve to an absolute filesystem path; tilde-prefixed
    paths are expanded, while relative and ``:memory:`` values are rejected.
    """
    resolved_state_dir = (
        resolve_execution_state_directory(
            state_dir,
            setting_name="state_dir",
        )
        if state_dir is not None
        else None
    )
    if settings is None:
        settings = load_settings(
            default_state_dir=resolved_state_dir or new_default_execution_state_dir()
        )
    elif (
        state_dir is None
        and settings.identity.state_source == "process:private temporary directory"
    ):
        identity = dataclasses.replace(
            settings.identity,
            state_dir=new_default_execution_state_dir(),
        )
        settings = dataclasses.replace(settings, identity=identity)
    if resolved_state_dir is not None:
        identity = dataclasses.replace(settings.identity, state_dir=resolved_state_dir)
        identity = dataclasses.replace(
            identity,
            state_source="context:state_dir",
            durability="on-disk; retained across normal shutdowns until explicitly retired",
            legacy_state_dir=None,
        )
        settings = dataclasses.replace(settings, identity=identity)
    return ServiceContext(
        settings,
        metrics_file=metrics_file,
        engine_options=engine_options,
    )


DEFAULT_SERVICES = ServiceContext(SETTINGS, metrics=METRICS)
engine = DEFAULT_SERVICES.engine


class _LazyExecutionManagerProxy:
    """Keep the module-level compatibility API lazy until execution is used."""

    def __getattr__(self, name):
        return getattr(DEFAULT_SERVICES.execution_manager, name)


execution_manager = _LazyExecutionManagerProxy()
_ENGINE_OVERRIDE: ContextVar[Optional[EphemeralEngine]] = ContextVar(
    "ephemeral_server_engine_override",
    default=None,
)


def _active_service_context() -> ServiceContext:
    return _SERVICE_CONTEXT_OVERRIDE.get() or DEFAULT_SERVICES


def _request_cancel_event() -> threading.Event | None:
    """Return the cancellation event bound to the current request, if any."""
    return _REQUEST_CANCEL_EVENT.get()


def _server_started_at() -> float:
    """Return the startup timestamp shared by runtime diagnostics."""
    return SERVER_STARTED_AT


def _active_settings():
    context = _SERVICE_CONTEXT_OVERRIDE.get()
    return (
        SETTINGS if context is None or context is DEFAULT_SERVICES else context.settings
    )


def _active_metrics() -> LocalMetrics:
    context = _SERVICE_CONTEXT_OVERRIDE.get()
    return (
        METRICS if context is None or context is DEFAULT_SERVICES else context.metrics
    )


def _active_engine() -> EphemeralEngine:
    """Return the active context engine or the process engine."""
    override = _ENGINE_OVERRIDE.get()
    if override is not None:
        return override
    context = _SERVICE_CONTEXT_OVERRIDE.get()
    return engine if context is None or context is DEFAULT_SERVICES else context.engine


def _active_execution_manager():
    context = _SERVICE_CONTEXT_OVERRIDE.get()
    return (
        execution_manager
        if context is None or context is DEFAULT_SERVICES
        else context.execution_manager
    )


def _metrics_snapshot(
    *,
    service_context: ServiceContext | None = None,
    since_snapshot: Optional[str] = None,
    include_snapshot_token: bool = False,
    scope_key: str | None = None,
) -> Dict[str, Any]:
    """Return metrics using the live EB MCP registration inventory."""
    metrics = _active_metrics() if service_context is None else service_context.metrics
    from .tools import load_tool_handlers
    from .tools.registry import get_tool_categories, get_tool_names

    load_tool_handlers()
    return metrics.snapshot(
        available_tools=get_tool_names(),
        tool_categories=get_tool_categories(),
        since_snapshot=since_snapshot,
        include_snapshot_token=include_snapshot_token,
        scope_key=scope_key,
    )


def _write_metrics_snapshot(service_context: ServiceContext | None = None) -> None:
    """Persist an opt-in, content-free metrics snapshot for benchmark runners."""
    context = (
        service_context if service_context is not None else _active_service_context()
    )
    if service_context is None and context is DEFAULT_SERVICES:
        path = _active_settings().metrics_file.value
        metrics = _active_metrics()
    else:
        path = context.metrics_file
        metrics = context.metrics
    if not path or not metrics.enabled:
        return
    with context._metrics_snapshot_lock:
        temporary_path = None
        try:
            destination = Path(path)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(
                    json.dumps(
                        _metrics_snapshot(
                            service_context=service_context, scope_key="process"
                        ),
                        sort_keys=True,
                    )
                )
                temporary.flush()
                os.fsync(temporary.fileno())
            os.replace(temporary_path, destination)
            temporary_path = None
        except Exception as exc:
            log_event(
                LOGGER,
                logging.WARNING,
                "metrics_snapshot_write_failed",
                error_type=type(exc).__name__,
            )
        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink()
                except OSError:
                    pass


atexit.register(DEFAULT_SERVICES.close)


# --- MCP Tools ---


def create_mcp_server(context: "ServiceContext | None" = None):
    """Build the MCP transport lazily around the shared service context."""
    module = import_module(".mcp_transport", __package__)
    return module.create_mcp_server(context)


def start_socket_server():
    """Start the Unix socket transport without importing MCP SDK modules."""
    module = import_module(".socket_transport", __package__)
    return module.start_socket_server()


def request_socket_server_stop(socket_thread, shutdown_deadline=None):
    """Request transport shutdown without waiting for its cleanup."""
    module = import_module(".socket_transport", __package__)
    return module.request_socket_server_stop(
        socket_thread, shutdown_deadline=shutdown_deadline
    )


def stop_socket_server(
    socket_thread, join_timeout_seconds=None, shutdown_deadline=None
):
    """Stop and join the Unix socket transport."""
    module = import_module(".socket_transport", __package__)
    return module.stop_socket_server(
        socket_thread,
        join_timeout_seconds=join_timeout_seconds,
        shutdown_deadline=shutdown_deadline,
    )


def run_socket_server():
    """Run the Unix socket transport in the current worker thread."""
    module = import_module(".socket_transport", __package__)
    return module.run_socket_server()


def _require_socket_ready():
    module = import_module(".socket_transport", __package__)
    return module._require_socket_ready()


_LEGACY_MODULE_ALIASES = {
    "mcp": ".mcp_transport",
    "MCP_TOOL_LIST_CACHE_HINTS": ".mcp_transport",
    "MCP_TOOL_LIST_CACHE_TTL_MS": ".mcp_transport",
    "handle_socket_client": ".socket_transport",
    "ExecutionPhaseInput": ".tools.execution",
    "cancel_execution": ".tools.execution",
    "get_execution": ".tools.execution",
    "get_execution_capacity": ".tools.execution",
    "get_execution_output": ".tools.execution",
    "list_executions": ".tools.execution",
    "preflight_command": ".tools.execution",
    "resume_execution": ".tools.execution",
    "retire_executions": ".tools.execution",
    "start_execution": ".tools.execution",
    "subprocess": ".tools.execution",
    "_consolidated_jsonl": ".tools.capture",
    "capture_file": ".tools.capture",
    "capture_text": ".tools.capture",
    "consolidate_captures": ".tools.capture",
    "execute_and_capture": ".tools.capture",
    "search_capture": ".tools.search",
    "search_capture_result": ".tools.search",
    "clear_captures": ".tools.retrieval",
    "get_capture_slice": ".tools.retrieval",
    "get_capture_slice_result": ".tools.retrieval",
    "get_capture_summary": ".tools.retrieval",
    "list_captures": ".tools.retrieval",
    "get_buffer_stats": ".tools.diagnostics",
    "get_runtime_diagnostics": ".tools.diagnostics",
    "get_usage_metrics": ".tools.diagnostics",
    "set_semantic_index_budget": ".tools.configuration",
}


def __getattr__(name: str):
    """Resolve only the legacy aliases still used within the repository."""
    if name in {
        "_MCP_TOOL_REGISTRATIONS",
        "_REGISTERED_MCP_TOOL_NAMES",
        "_REGISTERED_MCP_TOOL_CATEGORIES",
        "MCP_TOOL_CATEGORY_NAMES",
    }:
        module = import_module(".tools", __package__)
        registrations = module.load_tool_handlers()
        if name == "_MCP_TOOL_REGISTRATIONS":
            return [
                (
                    item.function,
                    item.name,
                    item.category,
                    item.structured_result_factory,
                )
                for item in registrations
            ]
        if name == "_REGISTERED_MCP_TOOL_NAMES":
            return [item.name for item in registrations]
        if name == "_REGISTERED_MCP_TOOL_CATEGORIES":
            return {item.name: item.category for item in registrations}
        return tuple(module.TOOL_CATEGORIES)
    module_name = _LEGACY_MODULE_ALIASES.get(name)
    if module_name is not None:
        # Keep tool registration order stable even when a legacy domain alias
        # is requested before either transport has loaded the handlers.
        from .tools import load_tool_handlers

        load_tool_handlers()
        module = import_module(module_name, __package__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["create_mcp_server", "create_service_context"]


def _run_server():
    if socket_isolation_required() and not socket_isolation_configured():
        raise SystemExit(
            "Socket isolation is required; set EPHEMERAL_SESSION_ID or EPHEMERAL_SOCKET_PATH"
        )
    socket_thread = None
    if not SETTINGS.disable_socket_server.value:
        socket_thread = start_socket_server()
        _require_socket_ready()
    try:
        DEFAULT_SERVICES.start()
        mcp_module = import_module(".mcp_transport", __package__)
        mcp_app = mcp_module.create_mcp_server(DEFAULT_SERVICES)
        mcp_module._refresh_mcp_instructions(mcp_app, DEFAULT_SERVICES)
        mcp_app.run()
    finally:
        if socket_thread is not None:
            shutdown_deadline = time.monotonic() + SETTINGS.shutdown_grace_seconds.value
            request_socket_server_stop(
                socket_thread, shutdown_deadline=shutdown_deadline
            )
        try:
            DEFAULT_SERVICES.close()
        finally:
            if socket_thread is not None:
                stop_socket_server(
                    socket_thread,
                    shutdown_deadline=shutdown_deadline,
                )
