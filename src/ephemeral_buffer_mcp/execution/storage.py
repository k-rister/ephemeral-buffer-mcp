"""Atomic execution persistence, quotas, leases, and retirement."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import math
import os
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .. import process_control
from ..config import (
    MAX_EXECUTION_STATE_BYTES,
    execution_checkpoint_reserve_bytes,
    execution_state_quota_bytes,
    resolve_execution_state_directory,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - durable execution requires Linux.
    fcntl = None

from .records import (
    ARCHIVE_DIGEST_PATTERN,
    ExecutionBusyError,
    ExecutionDiskSpaceError,
    ExecutionListDiagnostic,
    ExecutionQuotaError,
    ExecutionRecordError,
    MAX_ARCHIVE_PATH_BYTES,
    MAX_EXECUTION_ID_BYTES,
    MAX_EXECUTION_RECORDS,
    MAX_EXECUTION_RECORD_PREVIEW_BYTES,
    MAX_EXECUTION_RETIRE_BATCH,
    MAX_PHASE_ATTEMPTS,
    PHASE_STATUSES,
    _bounded_error,
    _prepare_execution_record_for_save,
    _now,
    _phase_event,
    _validate_archive_path_text,
    _validate_execution_record,
    _validate_text,
    refresh_overall_status,
)


class _DigestingReader:
    """Hash the exact bytes copied from a file into a tar member."""

    def __init__(self, source: Any):
        self.source = source
        self.digest = hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        """Read bytes from the source and hash the exact returned chunk."""
        chunk = self.source.read(size)
        self.digest.update(chunk)
        return chunk

    def hexdigest(self) -> str:
        """Return the SHA-256 digest of all bytes read so far."""
        return self.digest.hexdigest()


class ExecutionStore:
    """Atomic JSON-file storage for resumable execution records."""

    def __init__(
        self,
        state_dir: str | os.PathLike[str],
        *,
        quota_bytes: Optional[int] = None,
        checkpoint_reserve_bytes: Optional[int] = None,
    ):
        self.state_dir = Path(resolve_execution_state_directory(state_dir))
        self.quota_bytes = (
            execution_state_quota_bytes() if quota_bytes is None else quota_bytes
        )
        self.checkpoint_reserve_bytes = (
            execution_checkpoint_reserve_bytes()
            if checkpoint_reserve_bytes is None
            else checkpoint_reserve_bytes
        )
        if (
            isinstance(self.quota_bytes, bool)
            or not isinstance(self.quota_bytes, int)
            or self.quota_bytes < 1
        ):
            raise ValueError("execution state quota must be a positive integer")
        if (
            isinstance(self.checkpoint_reserve_bytes, bool)
            or not isinstance(self.checkpoint_reserve_bytes, int)
            or self.checkpoint_reserve_bytes < MAX_EXECUTION_STATE_BYTES
        ):
            raise ValueError(
                "execution checkpoint reserve must be at least "
                f"{MAX_EXECUTION_STATE_BYTES:,} bytes"
            )
        if self.checkpoint_reserve_bytes >= self.quota_bytes:
            raise ValueError(
                "execution checkpoint reserve must be smaller than the quota"
            )
        self._lock = threading.RLock()

    @staticmethod
    def _filename(execution_id: str) -> str:
        digest = hashlib.sha256(execution_id.encode("utf-8")).hexdigest()
        return f"{digest}.json"

    @staticmethod
    def _is_record_digest(value: str) -> bool:
        return len(value) == 64 and all(char in "0123456789abcdef" for char in value)

    @classmethod
    def _matches_record_filename(cls, execution_id: str, filename: str) -> bool:
        try:
            return cls._filename(execution_id) == filename
        except UnicodeEncodeError:
            return False

    def _path(self, execution_id: str) -> Path:
        return self.state_dir / self._filename(execution_id)

    def _lock_path(self, execution_id: str) -> Path:
        return self.state_dir / f".{self._filename(execution_id)}.lock"

    def _summary_path(self, execution_id: str) -> Path:
        return self.state_dir / f"{self._filename(execution_id)[:-5]}.summary.json"

    def compact_record(self, execution_id: str) -> Optional[Dict[str, Any]]:
        """Return a compact current record from its summary, or None if unavailable."""
        summary_path = self._summary_path(execution_id)
        descriptor: Optional[int] = None
        try:
            descriptor = os.open(
                summary_path,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
            )
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                return None
            if metadata.st_size > MAX_EXECUTION_STATE_BYTES:
                return None

            chunks = []
            remaining = MAX_EXECUTION_STATE_BYTES + 1
            while remaining:
                chunk = os.read(descriptor, min(remaining, 65536))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            raw_summary = b"".join(chunks)
            if len(raw_summary) > MAX_EXECUTION_STATE_BYTES:
                return None
            summary = json.loads(raw_summary.decode("utf-8"))
            if (
                not isinstance(summary, dict)
                or summary.get("execution_id") != execution_id
            ):
                return None
            phases = summary.get("phases")
            if not isinstance(phases, list) or not all(
                isinstance(phase, dict) for phase in phases
            ):
                return None
            return self._compact_listing_record(summary)
        except (
            FileNotFoundError,
            OSError,
            ValueError,
            UnicodeError,
            RecursionError,
        ):
            return None
        finally:
            if descriptor is not None:
                os.close(descriptor)

    @staticmethod
    def _compact_listing_record(record: Dict[str, Any]) -> Dict[str, Any]:
        """Keep only fields needed to build a compact public list entry."""
        compact = {
            key: record.get(key)
            for key in (
                "schema_version",
                "execution_id",
                "creation_id",
                "output_epoch",
                "worker_owner",
                "worker_scheduled",
                "label",
                "created_at",
                "updated_at",
                "execution_status",
                "partial",
                "resume_policy",
            )
        }
        if record.get("background_error") is not None:
            compact["background_error"] = record["background_error"]
        if record.get("background_error_code") is not None:
            compact["background_error_code"] = record["background_error_code"]
        if record.get("background_error_code_binding") is not None:
            compact["background_error_code_binding"] = record[
                "background_error_code_binding"
            ]
        compact["phases"] = [
            {
                key: phase.get(key)
                for key in (
                    "name",
                    "status",
                    "side_effects",
                    "unsafe_side_effects",
                    "attempts",
                    "output_generation",
                    "error",
                    "process_fence_pending",
                    "blocked_reason_code",
                )
            }
            for phase in record.get("phases", [])
        ]
        return compact

    @staticmethod
    def _listing_file_diagnostic(
        path: Path,
        *,
        execution_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Describe an unreadable record without returning any stored contents."""
        try:
            info = path.stat(follow_symlinks=False)
            record_bytes = info.st_size if stat.S_ISREG(info.st_mode) else 0
        except OSError:
            record_bytes = 0
        return {
            "status": "invalid_record",
            "execution_id": execution_id,
            "record_file_id": path.name.removesuffix(".json"),
            "schema_version": None,
            "read_only": True,
            "reason_code": "MALFORMED_RECORD",
            "message": "Execution record file is unreadable or malformed",
            "record_bytes": record_bytes,
            "record_preview": "[preview omitted because it could not be safely sanitized]",
            "record_preview_sanitized": True,
            "record_preview_redacted": False,
            "record_preview_truncated": True,
        }

    @staticmethod
    def _listing_file_sort_time(path: Path) -> str:
        try:
            return time.strftime(
                "%Y-%m-%dT%H:%M:%SZ",
                time.gmtime(path.stat(follow_symlinks=False).st_mtime),
            )
        except OSError:
            return ""

    def _reservation_path(self, execution_id: str) -> Path:
        digest = self._filename(execution_id)[:-5]
        return self.state_dir / f".checkpoint-{digest}.json"

    def _remove_checkpoint_reservation(self, execution_id: str) -> None:
        reservation = self._reservation_path(execution_id)
        self._reject_symlink(reservation, "checkpoint reservation")
        try:
            reservation.unlink()
        except FileNotFoundError:
            pass

    def _retirement_journal_path(self, execution_id: str) -> Path:
        digest = self._filename(execution_id)[:-5]
        return self.state_dir / f".retirement-{digest}.json"

    def _read_retirement_journal(self, execution_id: str) -> Optional[Dict[str, Any]]:
        if not self._validate_state_dir(require_exists=False):
            return None
        path = self._retirement_journal_path(execution_id)
        descriptor = -1
        try:
            self._reject_symlink(path, "retirement journal")
            path_info = path.stat(follow_symlinks=False)
            if not stat.S_ISREG(path_info.st_mode):
                raise ValueError("retirement journal is not a regular file")
            if path_info.st_size > MAX_EXECUTION_STATE_BYTES:
                raise ValueError("retirement journal exceeds the size limit")

            open_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            open_flags |= getattr(os, "O_NONBLOCK", 0)
            descriptor = os.open(path, open_flags)
            descriptor_info = os.fstat(descriptor)
            if not stat.S_ISREG(descriptor_info.st_mode):
                raise ValueError("retirement journal is not a regular file")
            if descriptor_info.st_size > MAX_EXECUTION_STATE_BYTES:
                raise ValueError("retirement journal exceeds the size limit")

            with os.fdopen(descriptor, "rb") as stream:
                descriptor = -1
                raw = stream.read(MAX_EXECUTION_STATE_BYTES + 1)
            if len(raw) > MAX_EXECUTION_STATE_BYTES:
                raise ValueError("retirement journal exceeds the size limit")
            journal = json.loads(raw.decode("utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeError, ValueError, RecursionError) as exc:
            raise ValueError(
                f"Execution '{execution_id}' has an invalid retirement journal"
            ) from exc
        finally:
            if descriptor >= 0:
                os.close(descriptor)
        if (
            not isinstance(journal, dict)
            or journal.get("execution_id") != execution_id
            or not isinstance(journal.get("archive_path"), str)
        ):
            raise ValueError(
                f"Execution '{execution_id}' has an invalid retirement journal"
            )
        try:
            journal["archive_path"] = _validate_archive_path_text(
                journal["archive_path"]
            )
        except ValueError as exc:
            raise ValueError(
                f"Execution '{execution_id}' has an invalid retirement journal"
            ) from exc
        for size_key in ("record_bytes", "summary_bytes"):
            if size_key not in journal:
                continue
            size = journal[size_key]
            if not isinstance(size, int) or isinstance(size, bool) or size < 0:
                raise ValueError(
                    f"Execution '{execution_id}' has an invalid retirement journal"
                )
        if "archive" in journal:
            try:
                journal["archive"] = self._validate_archive_metadata(journal["archive"])
            except ValueError as exc:
                raise ValueError(
                    f"Execution '{execution_id}' has an invalid retirement journal"
                ) from exc
        journal["path"] = path
        return journal

    def _write_retirement_journal(
        self,
        execution_id: str,
        archive_path: Path,
        record_bytes: Optional[int] = None,
        summary_bytes: Optional[int] = None,
        archive_metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        path = self._retirement_journal_path(execution_id)
        self._reject_symlink(path, "retirement journal")
        if path.exists():
            raise ValueError(
                f"Execution '{execution_id}' already has a retirement journal"
            )
        journal = {
            "archive_path": str(archive_path),
            "execution_id": execution_id,
        }
        if record_bytes is not None:
            journal["record_bytes"] = record_bytes
        if summary_bytes is not None:
            journal["summary_bytes"] = summary_bytes
        if archive_metadata is not None:
            journal["archive"] = self._validate_archive_metadata(archive_metadata)
        encoded = json.dumps(journal, sort_keys=True).encode("utf-8")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.state_dir,
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            self._fsync_directory(self.state_dir)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
        return path

    def _managed_file_sizes(self) -> Tuple[int, int, int, int]:
        """Return record, summary, record-count, and atomic-temp byte totals."""
        record_bytes = 0
        summary_bytes = 0
        record_count = 0
        temporary_bytes = 0
        if not self._validate_state_dir(require_exists=False):
            return record_bytes, summary_bytes, record_count, temporary_bytes
        for path in self.state_dir.iterdir():
            if path.name.startswith("."):
                continue
            is_summary = path.name.endswith(".summary.json")
            is_record = path.name.endswith(".json") and not is_summary
            is_temporary = path.name.startswith("tmp")
            if not (is_record or is_summary or is_temporary):
                continue
            if not is_temporary:
                self._reject_symlink(path, "state file")
            try:
                info = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if is_temporary:
                # Temporary entries that cannot safely be removed (for example
                # symlinks and directories) still consume their lstat size in
                # quota accounting. Never follow them.
                temporary_bytes += info.st_size
                continue
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"execution state file is not a regular file: {path}")
            if is_summary:
                summary_bytes += info.st_size
            else:
                record_bytes += info.st_size
                record_count += 1
        return record_bytes, summary_bytes, record_count, temporary_bytes

    def _cleanup_temporary_files_locked(self) -> None:
        """Remove regular atomic-write leftovers while holding the shared lock."""
        if not self._validate_state_dir(require_exists=False):
            return
        removed_any = False
        for path in self.state_dir.iterdir():
            if not path.name.startswith("tmp"):
                continue
            try:
                info = path.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode):
                continue
            try:
                path.unlink()
            except FileNotFoundError:
                continue
            except OSError:
                # Preserve entries that cannot be removed. The quota scan below
                # will continue to account for their lstat size.
                continue
            removed_any = True
        if removed_any:
            self._fsync_directory(self.state_dir)

    def _reservation_entries(self) -> List[Dict[str, Any]]:
        entries = []
        if not self._validate_state_dir(require_exists=False):
            return entries
        for path in self.state_dir.glob(".checkpoint-*.json"):
            try:
                path_info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(path_info.st_mode):
                    raise ValueError("checkpoint reservation is not a regular file")
                open_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0)
                open_flags |= getattr(os, "O_NOFOLLOW", 0)
                descriptor = os.open(path, open_flags)
                try:
                    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                        raise ValueError("checkpoint reservation is not a regular file")
                    stream = os.fdopen(descriptor, "r", encoding="utf-8")
                    descriptor = -1
                    with stream:
                        reservation = json.load(stream)
                finally:
                    if descriptor >= 0:
                        os.close(descriptor)
                execution_id = reservation.get("execution_id")
                reserved_bytes = reservation.get("reserved_bytes")
                if (
                    not isinstance(reservation, dict)
                    or not isinstance(execution_id, str)
                    or self._reservation_path(execution_id).name != path.name
                    or isinstance(reserved_bytes, bool)
                    or not isinstance(reserved_bytes, int)
                    or reserved_bytes < 0
                ):
                    raise ValueError("invalid checkpoint reservation")
            except (
                OSError,
                json.JSONDecodeError,
                UnicodeError,
                AttributeError,
                ValueError,
            ):
                entries.append(
                    {
                        "path": path,
                        "execution_id": None,
                        "reserved_bytes": 0,
                        "invalid": True,
                    }
                )
                continue
            entries.append(
                {
                    "path": path,
                    "execution_id": execution_id,
                    "reserved_bytes": reserved_bytes,
                    "invalid": False,
                }
            )
        return entries

    def _reserved_checkpoint_bytes_locked(
        self,
        *,
        exclude_execution_id: Optional[str] = None,
        clean_stale: bool = False,
    ) -> int:
        reserved_bytes = 0
        for entry in self._reservation_entries():
            execution_id = entry["execution_id"]
            if entry["invalid"] or execution_id is None:
                raise ValueError(
                    "execution checkpoint reservation is unreadable; inspect the state directory"
                )
            if clean_stale and not self.is_locked(execution_id):
                try:
                    entry["path"].unlink()
                except FileNotFoundError:
                    pass
                continue
            if execution_id != exclude_execution_id:
                reserved_bytes += entry["reserved_bytes"]
        return reserved_bytes

    def _write_reservation_locked(self, execution_id: str, reserved_bytes: int) -> None:
        path = self._reservation_path(execution_id)
        self._reject_symlink(path, "checkpoint reservation")
        encoded = json.dumps(
            {"execution_id": execution_id, "reserved_bytes": reserved_bytes},
            sort_keys=True,
        ).encode("utf-8")
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", dir=self.state_dir, delete=False
            ) as stream:
                temporary = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            self._fsync_directory(self.state_dir)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()

    def reserve_checkpoint(self, execution_id: str, reserved_bytes: int) -> None:
        """Reserve bounded record growth before starting a durable phase."""
        if (
            isinstance(reserved_bytes, bool)
            or not isinstance(reserved_bytes, int)
            or reserved_bytes < 0
        ):
            raise ValueError("checkpoint reservation must be a non-negative integer")
        with self._lock:
            with self._record_lease():
                self._ensure_state_dir()
                if not self.is_locked(execution_id):
                    raise RuntimeError(
                        "checkpoint reservations require the execution lease"
                    )
                self._cleanup_temporary_files_locked()
                record_bytes, summary_bytes, _, temporary_bytes = (
                    self._managed_file_sizes()
                )
                other_reserved = self._reserved_checkpoint_bytes_locked(
                    exclude_execution_id=execution_id,
                    clean_stale=True,
                )
                if (
                    record_bytes
                    + summary_bytes
                    + temporary_bytes
                    + other_reserved
                    + reserved_bytes
                    > self.quota_bytes - self.checkpoint_reserve_bytes
                ):
                    raise ExecutionQuotaError(
                        "execution state quota has insufficient checkpoint headroom; "
                        "retire durable records or increase EPHEMERAL_EXECUTION_STATE_QUOTA_BYTES"
                    )
                required_free_bytes = (
                    other_reserved + reserved_bytes + self.checkpoint_reserve_bytes
                )
                if shutil.disk_usage(self.state_dir).free < required_free_bytes:
                    raise ExecutionDiskSpaceError(
                        "filesystem has insufficient free space for the next checkpoint"
                    )
                self._write_reservation_locked(execution_id, reserved_bytes)

    def release_checkpoint(self, execution_id: str) -> None:
        """Release a phase reservation after save, rollback, or pre-start cancel."""
        with self._lock:
            with self._record_lease():
                path = self._reservation_path(execution_id)
                self._reject_symlink(path, "checkpoint reservation")
                try:
                    path.unlink()
                except FileNotFoundError:
                    return
                self._fsync_directory(self.state_dir)

    def _ensure_state_dir(self) -> None:
        """Create the state directory with owner-only permissions."""
        self.state_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._validate_state_dir(require_private_mode=False)
        os.chmod(self.state_dir, 0o700)

    def _validate_state_dir(
        self,
        *,
        require_exists: bool = True,
        require_private_mode: bool = True,
    ) -> bool:
        """Validate state-directory identity, ownership, and permissions."""
        self._reject_symlink_components(self.state_dir)
        self._reject_symlink(self.state_dir, "state directory")
        if not self.state_dir.exists():
            if require_exists:
                raise ValueError(
                    f"execution state directory does not exist: {self.state_dir}"
                )
            return False
        if not self.state_dir.is_dir():
            raise ValueError(
                f"execution state directory is not a private directory: {self.state_dir}"
            )
        state_stat = self.state_dir.stat()
        current_uid = getattr(os, "getuid", lambda: None)()
        if current_uid is not None and state_stat.st_uid != current_uid:
            raise ValueError(
                f"execution state directory is not owned by the current user: {self.state_dir}"
            )
        if require_private_mode and stat.S_IMODE(state_stat.st_mode) & 0o077:
            raise ValueError(
                f"execution state directory is not private: {self.state_dir}"
            )
        return True

    @staticmethod
    def _reject_symlink(path: Path, description: str) -> None:
        if path.is_symlink():
            raise ValueError(f"execution {description} must not be a symlink: {path}")

    @staticmethod
    def _reject_symlink_components(path: Path) -> None:
        """Reject symlinked directory components before opening state paths."""
        absolute = Path(os.path.abspath(os.fspath(path)))
        current = Path(absolute.anchor)
        for component in absolute.parts[:-1]:
            if component == absolute.anchor:
                continue
            current /= component
            if current.is_symlink():
                raise ValueError(
                    f"execution state path component must not be a symlink: {current}"
                )

    @contextmanager
    def _record_lease(self):
        """Serialize record-count checks across processes sharing this directory."""
        if fcntl is None:
            yield
            return
        self._ensure_state_dir()
        lock_path = self.state_dir / ".records.lock"
        self._reject_symlink(lock_path, "record-count lock file")
        lock_stream = lock_path.open("a+", encoding="ascii")
        try:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            yield
        finally:
            try:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
            finally:
                lock_stream.close()

    @contextmanager
    def lease(self, execution_id: str):
        """Hold an inter-process lease while one execution runs a phase."""
        if not sys.platform.startswith("linux"):
            raise RuntimeError("durable execution leases require a Linux platform")
        if fcntl is None:
            raise RuntimeError(
                "durable execution leases require Linux file-locking support"
            )
        self._ensure_state_dir()
        lock_path = self._lock_path(execution_id)
        self._reject_symlink(lock_path, "lock file")
        lock_stream = lock_path.open("a+", encoding="ascii")
        try:
            try:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                if isinstance(exc, BlockingIOError) or getattr(exc, "errno", None) in {
                    errno.EACCES,
                    errno.EAGAIN,
                }:
                    raise ExecutionBusyError(
                        f"Execution '{execution_id}' is already running"
                    ) from exc
                raise
            yield
        finally:
            try:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
            finally:
                lock_stream.close()

    def is_locked(self, execution_id: str) -> bool:
        """Return whether another process currently owns an execution lease."""
        if fcntl is None:
            return False
        if not self._validate_state_dir(require_exists=False):
            return False
        lock_path = self._lock_path(execution_id)
        if not lock_path.exists():
            return False
        self._reject_symlink(lock_path, "lock file")
        lock_stream = lock_path.open("a+", encoding="ascii")
        try:
            try:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except (BlockingIOError, OSError) as exc:
                if isinstance(exc, BlockingIOError) or getattr(exc, "errno", None) in {
                    errno.EACCES,
                    errno.EAGAIN,
                }:
                    return True
                raise
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)
            return False
        finally:
            lock_stream.close()

    def save(
        self,
        record: Dict[str, Any],
        *,
        consume_checkpoint_reservation: bool = False,
    ) -> None:
        """Persist one record with a replace, so readers never see a half-file."""
        with self._lock:
            with self._record_lease():
                record = _prepare_execution_record_for_save(record)
                self._ensure_state_dir()
                path = self._path(record["execution_id"])
                summary_path = self._summary_path(record["execution_id"])
                self._reject_symlink(path, "record file")
                self._reject_symlink(summary_path, "summary file")
                encoded = json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                    allow_nan=False,
                ).encode("utf-8")
                if len(encoded) > MAX_EXECUTION_STATE_BYTES:
                    raise ValueError(
                        f"execution state exceeds the {MAX_EXECUTION_STATE_BYTES:,}-byte limit"
                    )
                self._cleanup_temporary_files_locked()
                record_bytes, summary_bytes, record_count, temporary_bytes = (
                    self._managed_file_sizes()
                )
                if not path.exists() and record_count >= MAX_EXECUTION_RECORDS:
                    raise ValueError(
                        f"execution state contains the maximum of {MAX_EXECUTION_RECORDS:,} records"
                    )
                summary_record = json.loads(encoded.decode("utf-8"))
                summary_record["phases"] = [
                    {
                        key: phase.get(key)
                        for key in (
                            "name",
                            "status",
                            "side_effects",
                            "unsafe_side_effects",
                            "attempts",
                            "output_generation",
                            "error",
                            "process_fence_pending",
                            "blocked_reason_code",
                        )
                    }
                    for phase in summary_record.get("phases", [])
                ]
                summary_encoded = json.dumps(
                    summary_record, ensure_ascii=False, sort_keys=True
                ).encode("utf-8")
                previous_record_bytes = path.stat().st_size if path.exists() else 0
                previous_summary_bytes = (
                    summary_path.stat().st_size if summary_path.exists() else 0
                )
                current_accounted_bytes = record_bytes + summary_bytes + temporary_bytes
                projected_accounted_bytes = (
                    current_accounted_bytes
                    - previous_record_bytes
                    - previous_summary_bytes
                    + len(encoded)
                    + len(summary_encoded)
                )
                reservation_entries = self._reservation_entries()
                own_reservation = sum(
                    entry["reserved_bytes"]
                    for entry in reservation_entries
                    if not entry["invalid"]
                    and entry["execution_id"] == record["execution_id"]
                )
                if own_reservation and not self.is_locked(record["execution_id"]):
                    own_reservation = 0
                other_reserved = self._reserved_checkpoint_bytes_locked(
                    exclude_execution_id=record["execution_id"],
                    clean_stale=True,
                )
                committed_growth = max(
                    0, projected_accounted_bytes - current_accounted_bytes
                )
                if own_reservation and committed_growth > own_reservation:
                    raise ValueError(
                        "execution checkpoint exceeded its reserved growth; "
                        "the command result was not committed"
                    )
                if (
                    projected_accounted_bytes
                    + other_reserved
                    + (0 if consume_checkpoint_reservation else own_reservation)
                    > self.quota_bytes - self.checkpoint_reserve_bytes
                ):
                    raise ExecutionQuotaError(
                        "execution state aggregate quota would be exceeded; "
                        "retire durable records or increase EPHEMERAL_EXECUTION_STATE_QUOTA_BYTES"
                    )
                for destination, payload in (
                    (path, encoded),
                    (summary_path, summary_encoded),
                ):
                    temporary = None
                    try:
                        with tempfile.NamedTemporaryFile(
                            mode="wb", dir=self.state_dir, delete=False
                        ) as stream:
                            temporary = Path(stream.name)
                            stream.write(payload)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temporary, destination)
                    except OSError:
                        if destination == summary_path:
                            # The record is already current. Remove the previous
                            # summary so listing and retirement cannot mistake it
                            # for a matching pair after a failed replacement.
                            self._reject_symlink(summary_path, "summary file")
                            try:
                                summary_path.unlink()
                            except FileNotFoundError:
                                pass
                            else:
                                self._fsync_directory(self.state_dir)
                        raise
                    finally:
                        if temporary is not None and temporary.exists():
                            temporary.unlink()
                if consume_checkpoint_reservation and own_reservation:
                    reservation_path = self._reservation_path(record["execution_id"])
                    self._reject_symlink(reservation_path, "checkpoint reservation")
                    try:
                        reservation_path.unlink()
                    except FileNotFoundError:
                        pass
                directory_fd = os.open(
                    self.state_dir,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
                )
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)

    def capacity(self) -> Dict[str, Any]:
        """Return read-only capacity and recovery-state diagnostics."""
        with self._lock:
            exists = self._validate_state_dir(require_exists=False)
            record_paths: Dict[str, Path] = {}
            summary_paths: Dict[str, Path] = {}
            record_bytes = 0
            summary_bytes = 0
            temporary_file_bytes = 0
            other_file_bytes = 0
            other_file_count = 0
            symlink_count = 0
            invalid_record_count = 0
            active_record_count = 0
            fence_pending_record_count = 0
            uncertain_lock_count = 0
            if exists:
                for path in self.state_dir.iterdir():
                    try:
                        info = path.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue
                    if stat.S_ISLNK(info.st_mode):
                        symlink_count += 1
                        if path.name.startswith("tmp"):
                            temporary_file_bytes += info.st_size
                        continue
                    if not stat.S_ISREG(info.st_mode):
                        if path.name.startswith("tmp"):
                            temporary_file_bytes += info.st_size
                        continue
                    if path.name.startswith("."):
                        if path.name in {".records.lock"} or path.name.endswith(
                            ".lock"
                        ):
                            continue
                        if path.name.startswith(".checkpoint-"):
                            continue
                        other_file_count += 1
                        other_file_bytes += info.st_size
                        continue
                    if path.name.startswith("tmp"):
                        temporary_file_bytes += info.st_size
                        continue
                    if path.name.endswith(".summary.json"):
                        summary_paths[
                            path.name.removesuffix(".summary.json") + ".json"
                        ] = path
                        summary_bytes += info.st_size
                    elif path.name.endswith(".json"):
                        record_paths[path.name] = path
                        record_bytes += info.st_size
                    else:
                        other_file_count += 1
                        other_file_bytes += info.st_size

            for name, path in record_paths.items():
                try:
                    with path.open("r", encoding="utf-8") as stream:
                        record = json.load(stream)
                    execution_id = (
                        record.get("execution_id") if isinstance(record, dict) else None
                    )
                    if (
                        not isinstance(execution_id, str)
                        or self._filename(execution_id) != name
                        or not isinstance(record.get("phases"), list)
                        or not all(
                            isinstance(phase, dict) for phase in record["phases"]
                        )
                    ):
                        invalid_record_count += 1
                        continue
                    try:
                        if self.is_locked(execution_id):
                            active_record_count += 1
                    except (OSError, ValueError):
                        uncertain_lock_count += 1
                    phases = record["phases"]
                    if record.get("execution_status") == "running" or any(
                        isinstance(phase, dict)
                        and (
                            phase.get("status") == "started"
                            or phase.get("process_fence_pending") is True
                        )
                        for phase in phases
                    ):
                        fence_pending_record_count += 1
                except (OSError, json.JSONDecodeError, UnicodeError, AttributeError):
                    invalid_record_count += 1

            reservations = self._reservation_entries() if exists else []
            active_reserved_bytes = 0
            stale_reserved_bytes = 0
            invalid_reservation_count = 0
            for entry in reservations:
                if entry["invalid"]:
                    invalid_reservation_count += 1
                    continue
                try:
                    active = self.is_locked(entry["execution_id"])
                except (OSError, ValueError):
                    active = None
                    uncertain_lock_count += 1
                if active is True:
                    active_reserved_bytes += entry["reserved_bytes"]
                elif active is False:
                    stale_reserved_bytes += entry["reserved_bytes"]

            main_names = set(record_paths)
            summary_names = set(summary_paths)
            paired_count = len(main_names & summary_names)
            try:
                filesystem_path = self.state_dir
                while (
                    not filesystem_path.exists()
                    and filesystem_path != filesystem_path.parent
                ):
                    filesystem_path = filesystem_path.parent
                disk = shutil.disk_usage(filesystem_path)
                filesystem = {
                    "total_bytes": disk.total,
                    "free_bytes": disk.free,
                }
            except OSError:
                filesystem = {"total_bytes": None, "free_bytes": None}

            record_storage_limit = self.quota_bytes - self.checkpoint_reserve_bytes
            capacity_confident = (
                invalid_reservation_count == 0 and uncertain_lock_count == 0
            )
            available = (
                max(
                    0,
                    record_storage_limit
                    - record_bytes
                    - summary_bytes
                    - temporary_file_bytes
                    - active_reserved_bytes,
                )
                if capacity_confident
                else 0
            )
            return {
                "status": "ok",
                "state_directory": str(self.state_dir),
                "state_directory_exists": exists,
                "quota_bytes": self.quota_bytes,
                "checkpoint_reserve_bytes": self.checkpoint_reserve_bytes,
                "record_storage_limit_bytes": record_storage_limit,
                "record_count": len(record_paths),
                "summary_count": len(summary_paths),
                "paired_record_count": paired_count,
                "unpaired_record_count": len(main_names - summary_names),
                "unpaired_summary_count": len(summary_names - main_names),
                "record_bytes": record_bytes,
                "summary_bytes": summary_bytes,
                "committed_bytes": record_bytes + summary_bytes,
                "temporary_file_bytes": temporary_file_bytes,
                "accounted_bytes": record_bytes + summary_bytes + temporary_file_bytes,
                "active_reserved_bytes": active_reserved_bytes,
                "stale_reserved_bytes": stale_reserved_bytes,
                "available_bytes": available,
                "capacity_confident": capacity_confident,
                "active_record_count": active_record_count,
                "fence_pending_record_count": fence_pending_record_count,
                "invalid_record_count": invalid_record_count,
                "invalid_reservation_count": invalid_reservation_count,
                "uncertain_lock_count": uncertain_lock_count,
                "other_file_count": other_file_count,
                "other_file_bytes": other_file_bytes,
                "symlink_count": symlink_count,
                "filesystem": filesystem,
            }

    def _retirement_snapshot(
        self,
        execution_id: str,
        *,
        ignore_active_lease: bool = False,
    ) -> Tuple[
        Dict[str, Any], Optional[Dict[str, Any]], Optional[Path], Optional[Path]
    ]:
        record_path = self._path(execution_id)
        summary_path = self._summary_path(execution_id)
        item: Dict[str, Any] = {
            "execution_id": execution_id,
            "eligible": False,
            "record_bytes": 0,
            "summary_bytes": 0,
            "projected_reclaimed_bytes": 0,
        }
        journal = self._read_retirement_journal(execution_id)
        if journal is not None:
            archive_path = Path(journal["archive_path"])
            try:
                remaining_record_bytes = self._pending_retirement_file_size(record_path)
                remaining_summary_bytes = self._pending_retirement_file_size(
                    summary_path
                )
            except (OSError, ValueError) as exc:
                item.update(
                    {
                        "archive_path": str(archive_path),
                        "pending_retirement": True,
                        "eligible": False,
                        "reason": (
                            "pending retirement state is unreadable: "
                            f"{type(exc).__name__}"
                        ),
                    }
                )
                return item, None, record_path, summary_path
            journal_record_bytes = journal.get("record_bytes")
            journal_summary_bytes = journal.get("summary_bytes")
            if journal_record_bytes is None:
                journal_record_bytes = remaining_record_bytes
            if journal_summary_bytes is None:
                journal_summary_bytes = remaining_summary_bytes
            item.update(
                {
                    "archive_path": str(archive_path),
                    "pending_retirement": True,
                    "record_bytes": journal_record_bytes,
                    "summary_bytes": journal_summary_bytes,
                    "projected_reclaimed_bytes": (
                        journal_record_bytes + journal_summary_bytes
                    ),
                }
            )
            archive_reason = self._retirement_archive_reason(journal, archive_path)
            if archive_reason is not None:
                item.update(
                    {
                        "eligible": False,
                        "reason": archive_reason,
                    }
                )
            else:
                item.update(
                    {
                        "eligible": True,
                        "reason": "retirement is pending completion",
                    }
                )
            return item, None, record_path, summary_path

        try:
            self._reject_symlink(record_path, "record file")
            self._reject_symlink(summary_path, "summary file")
            record = self._read_record(execution_id)
            with summary_path.open("r", encoding="utf-8") as stream:
                summary = json.load(stream)
            if (
                not isinstance(summary, dict)
                or summary.get("execution_id") != execution_id
                or not isinstance(summary.get("phases"), list)
                or not all(isinstance(phase, dict) for phase in summary["phases"])
            ):
                raise ValueError(f"Execution '{execution_id}' has an invalid summary")
            record_size = record_path.stat(follow_symlinks=False).st_size
            summary_size = summary_path.stat(follow_symlinks=False).st_size
        except (FileNotFoundError, KeyError):
            item["reason"] = "record or matching summary is missing"
            return item, None, None, None
        except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            error_type = (
                "ValueError" if isinstance(exc, ValueError) else type(exc).__name__
            )
            item["reason"] = f"record pair is unreadable: {error_type}"
            return item, None, None, None

        status = record["execution_status"]
        label = record["label"]
        updated_at = record["updated_at"]
        record_metadata = {
            "execution_id": execution_id,
            "label": label,
            "execution_status": status,
            "updated_at": updated_at,
        }
        item.update(
            {
                "label": label,
                "execution_status": status,
                "updated_at": updated_at,
                "pending_retirement": False,
                "record_bytes": record_size,
                "summary_bytes": summary_size,
                "projected_reclaimed_bytes": record_size + summary_size,
            }
        )
        if not ignore_active_lease:
            try:
                if self.is_locked(execution_id):
                    item["reason"] = "execution has an active lease"
                    return item, record_metadata, record_path, summary_path
            except (OSError, ValueError) as exc:
                item["reason"] = (
                    f"execution lease state is uncertain: {type(exc).__name__}"
                )
                return item, record_metadata, record_path, summary_path
        if (
            record.get("execution_status") == "running"
            or record.get("worker_scheduled") is True
            or record.get("worker_owner") is not None
            or any(
                phase.get("status") == "started"
                or phase.get("process_fence_pending") is True
                for phase in record["phases"]
            )
        ):
            item["reason"] = "execution is started or fence-pending"
            return item, record_metadata, record_path, summary_path
        item["eligible"] = True
        return item, record_metadata, record_path, summary_path

    def _retirement_archive_reason(
        self,
        journal: Dict[str, Any],
        archive_path: Path,
    ) -> Optional[str]:
        metadata = journal.get("archive")
        if metadata is None:
            return "retirement journal lacks archive integrity metadata"
        try:
            actual = self._archive_metadata(archive_path)
        except FileNotFoundError:
            return "retirement archive is missing"
        except (OSError, ValueError, tarfile.TarError) as exc:
            return f"retirement archive is unreadable: {type(exc).__name__}"
        if actual["digest"] != metadata["digest"]:
            return "retirement archive digest does not match"
        if actual["size"] != metadata["size"]:
            return "retirement archive size does not match"
        if set(actual["members"]) != set(metadata["members"]):
            return "retirement archive members do not match"
        for name, expected in metadata["members"].items():
            actual_member = actual["members"].get(name)
            if (
                actual_member is None
                or actual_member["digest"] != expected["digest"]
                or actual_member["size"] != expected["size"]
            ):
                return "retirement archive member does not match"
        return None

    def _pending_retirement_file_size(self, path: Path) -> int:
        self._reject_symlink(path, "pending retirement state file")
        try:
            info = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return 0
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("pending retirement state file is not a regular file")
        return info.st_size

    def _validate_archive_path(self, archive_path: str) -> Path:
        archive_path = _validate_archive_path_text(archive_path)
        target = Path(os.path.abspath(os.path.expanduser(archive_path)))
        parent = target.parent
        self._reject_symlink_components(parent)
        self._reject_symlink(parent, "archive directory")
        if not parent.is_dir():
            raise ValueError("archive_path parent directory must already exist")
        parent_stat = parent.stat()
        current_uid = getattr(os, "getuid", lambda: None)()
        if current_uid is not None and parent_stat.st_uid != current_uid:
            raise ValueError(
                "archive_path parent directory must be owned by the current user"
            )
        if stat.S_IMODE(parent_stat.st_mode) & 0o022:
            raise ValueError(
                "archive_path parent directory must not be group/world writable"
            )
        self._reject_symlink(target, "archive file")
        try:
            target.relative_to(self.state_dir)
        except ValueError:
            pass
        else:
            raise ValueError(
                "archive_path must be outside the execution state directory"
            )
        if target.exists():
            raise ValueError("archive_path already exists")
        if not os.access(parent, os.W_OK):
            raise ValueError("archive_path parent directory is not writable")
        return target

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        directory_fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    @staticmethod
    def _file_digest(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _validate_archive_metadata(metadata: Any) -> Dict[str, Any]:
        if not isinstance(metadata, dict):
            raise ValueError("archive metadata must be an object")
        digest = metadata.get("digest")
        size = metadata.get("size")
        members = metadata.get("members")
        if (
            not isinstance(digest, str)
            or ARCHIVE_DIGEST_PATTERN.fullmatch(digest) is None
            or not isinstance(size, int)
            or isinstance(size, bool)
            or size < 0
            or not isinstance(members, dict)
            or not members
        ):
            raise ValueError("archive metadata is invalid")
        for name, member in members.items():
            if (
                not isinstance(name, str)
                or not name
                or len(name.encode("utf-8")) > MAX_ARCHIVE_PATH_BYTES
                or not isinstance(member, dict)
                or not isinstance(member.get("digest"), str)
                or ARCHIVE_DIGEST_PATTERN.fullmatch(member["digest"]) is None
                or not isinstance(member.get("size"), int)
                or isinstance(member["size"], bool)
                or member["size"] < 0
            ):
                raise ValueError("archive member metadata is invalid")
        return metadata

    def _archive_metadata(self, archive_path: Path) -> Dict[str, Any]:
        self._reject_symlink(archive_path, "retirement archive")
        path_info = archive_path.stat(follow_symlinks=False)
        if not stat.S_ISREG(path_info.st_mode):
            raise ValueError("retirement archive is not a regular file")
        descriptor = -1
        try:
            descriptor = os.open(
                archive_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
            )
            descriptor_info = os.fstat(descriptor)
            if not stat.S_ISREG(descriptor_info.st_mode):
                raise ValueError("retirement archive is not a regular file")
            if descriptor_info.st_size != path_info.st_size:
                raise ValueError("retirement archive changed while being read")
            with os.fdopen(descriptor, "rb") as stream:
                descriptor = -1
                digest = hashlib.sha256()
                size = 0
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    digest.update(chunk)
                    size += len(chunk)
                if size != descriptor_info.st_size:
                    raise ValueError("retirement archive changed while being read")
                stream.seek(0)
                members: Dict[str, Dict[str, Any]] = {}
                with tarfile.open(fileobj=stream, mode="r:") as archive:
                    for member in archive.getmembers():
                        if not member.isfile():
                            raise ValueError("retirement archive member is not a file")
                        if member.name in members:
                            raise ValueError("retirement archive member is duplicated")
                        member_stream = archive.extractfile(member)
                        if member_stream is None:
                            raise ValueError("retirement archive member is unreadable")
                        member_digest = hashlib.sha256()
                        member_size = 0
                        while True:
                            chunk = member_stream.read(1024 * 1024)
                            if not chunk:
                                break
                            member_digest.update(chunk)
                            member_size += len(chunk)
                        if member_size != member.size:
                            raise ValueError("retirement archive member is truncated")
                        members[member.name] = {
                            "digest": member_digest.hexdigest(),
                            "size": member.size,
                        }
                metadata = {
                    "digest": digest.hexdigest(),
                    "size": size,
                    "members": members,
                }
                return self._validate_archive_metadata(metadata)
        finally:
            if descriptor >= 0:
                os.close(descriptor)

    def _write_archive_temp(
        self,
        archive_path: Path,
        snapshots: List[Tuple[Dict[str, Any], Dict[str, Any], Path, Path]],
        *,
        source_digests: Optional[Dict[str, str]] = None,
    ) -> Path:
        source_digests = source_digests if source_digests is not None else {}
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+b",
                dir=archive_path.parent,
                prefix=".ephemeral-executions-archive-",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                manifest = []
                with tarfile.open(fileobj=stream, mode="w") as archive:
                    for item, record_metadata, record_path, summary_path in snapshots:
                        digest = self._filename(record_metadata["execution_id"])
                        for member_name, source_path, size_key in (
                            (f"records/{digest}", record_path, "record_bytes"),
                            (
                                f"records/{digest[:-5]}.summary.json",
                                summary_path,
                                "summary_bytes",
                            ),
                        ):
                            size = item[size_key]
                            info = tarfile.TarInfo(member_name)
                            info.size = size
                            info.mode = 0o600
                            info.mtime = 0
                            with source_path.open("rb") as source:
                                digesting_source = _DigestingReader(source)
                                archive.addfile(info, digesting_source)
                                source_digests[member_name] = (
                                    digesting_source.hexdigest()
                                )
                        manifest.append(
                            {
                                "execution_id": record_metadata["execution_id"],
                                "label": record_metadata.get("label", ""),
                                "execution_status": record_metadata.get(
                                    "execution_status", "unknown"
                                ),
                                "record": f"records/{digest}",
                                "summary": f"records/{digest[:-5]}.summary.json",
                                "source_bytes": item["projected_reclaimed_bytes"],
                            }
                        )
                    manifest_bytes = json.dumps(
                        {"schema_version": 1, "executions": manifest},
                        ensure_ascii=False,
                        sort_keys=True,
                    ).encode("utf-8")
                    info = tarfile.TarInfo("manifest.json")
                    info.size = len(manifest_bytes)
                    info.mode = 0o600
                    info.mtime = 0
                    archive.addfile(info, io.BytesIO(manifest_bytes))
                stream.flush()
                os.fsync(stream.fileno())
            return temporary
        except BaseException:
            if temporary is not None:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
            raise

    def retire(
        self,
        execution_ids: List[str],
        *,
        archive_path: Optional[str] = None,
        dry_run: bool = True,
    ) -> Dict[str, Any]:
        """Preview or archive and retire explicit, inactive execution records."""
        if not isinstance(execution_ids, list) or not execution_ids:
            raise ValueError("execution_ids must be a non-empty list")
        if len(execution_ids) > MAX_EXECUTION_RETIRE_BATCH:
            raise ValueError(
                f"execution_ids may contain at most {MAX_EXECUTION_RETIRE_BATCH} items"
            )
        normalized_ids = []
        for execution_id in execution_ids:
            normalized_ids.append(
                _validate_text(execution_id, "execution_id", MAX_EXECUTION_ID_BYTES)
            )
        if len(normalized_ids) != len(set(normalized_ids)):
            raise ValueError("execution_ids must not contain duplicates")
        if not isinstance(dry_run, bool):
            raise ValueError("dry_run must be a boolean")

        initial = [
            self._retirement_snapshot(execution_id) for execution_id in normalized_ids
        ]
        initial_items = [entry[0] for entry in initial]
        projected = sum(
            item["projected_reclaimed_bytes"]
            for item in initial_items
            if item["eligible"]
        )
        if dry_run:
            return {
                "status": "ok",
                "dry_run": True,
                "archive_required_for_retirement": True,
                "items": initial_items,
                "eligible_count": sum(item["eligible"] for item in initial_items),
                "blocked_count": sum(not item["eligible"] for item in initial_items),
                "projected_reclaimed_bytes": projected,
            }
        if archive_path is None:
            raise ValueError("archive_path is required when dry_run is false")
        pending_initial = [
            entry for entry in initial if entry[0].get("pending_retirement") is True
        ]
        normal_initial = [
            entry for entry in initial if entry[0].get("pending_retirement") is not True
        ]
        if pending_initial and not normal_initial:
            archive_target = Path(pending_initial[0][0]["archive_path"])
        else:
            archive_target = self._validate_archive_path(archive_path)
        if any(not item["eligible"] for item in initial_items):
            return {
                "status": "refused",
                "dry_run": False,
                "reason": "one or more selected executions are not eligible",
                "items": initial_items,
                "projected_reclaimed_bytes": projected,
            }

        snapshots: List[Tuple[Dict[str, Any], Dict[str, Any], Path, Path]] = []
        temporary_archive = None
        with ExitStack() as leases:
            try:
                for execution_id in sorted(normalized_ids):
                    leases.enter_context(self.lease(execution_id))
            except ExecutionBusyError:
                leases.close()
                refreshed = [self._retirement_snapshot(item) for item in normalized_ids]
                return {
                    "status": "refused",
                    "dry_run": False,
                    "reason": "one or more selected executions became active",
                    "items": [entry[0] for entry in refreshed],
                    "projected_reclaimed_bytes": sum(
                        entry[0]["projected_reclaimed_bytes"]
                        for entry in refreshed
                        if entry[0]["eligible"]
                    ),
                }
            try:
                refreshed = [
                    self._retirement_snapshot(execution_id, ignore_active_lease=True)
                    for execution_id in normalized_ids
                ]
                blocked_items = [
                    entry[0] for entry in refreshed if not entry[0]["eligible"]
                ]
                if blocked_items:
                    return {
                        "status": "refused",
                        "dry_run": False,
                        "reason": "one or more selected executions are no longer eligible",
                        "items": [entry[0] for entry in refreshed],
                        "projected_reclaimed_bytes": sum(
                            entry[0]["projected_reclaimed_bytes"]
                            for entry in refreshed
                            if entry[0]["eligible"]
                        ),
                    }

                pending_refreshed = [
                    entry
                    for entry in refreshed
                    if entry[0].get("pending_retirement") is True
                ]
                normal_refreshed = [
                    entry
                    for entry in refreshed
                    if entry[0].get("pending_retirement") is not True
                ]
                retired = []
                removal_errors = []

                archive_target_used = archive_target
                if normal_refreshed:
                    snapshots = [
                        (item, record, record_path, summary_path)
                        for item, record, record_path, summary_path in normal_refreshed
                    ]
                    archive_digests: Dict[str, str] = {}
                    temporary_archive = self._write_archive_temp(
                        archive_target,
                        snapshots,
                        source_digests=archive_digests,
                    )
                    with self._record_lease():
                        # The per-record leases keep these pairs stable. Confirm
                        # their contents under the writer lock without reacquiring the
                        # store's thread lock in the opposite order from save().
                        for item, _, record_path, summary_path in snapshots:
                            self._reject_symlink(record_path, "record file")
                            self._reject_symlink(summary_path, "summary file")
                            record_member = f"records/{record_path.name}"
                            summary_member = f"records/{summary_path.name}"
                            if (
                                record_path.stat(follow_symlinks=False).st_size
                                != item["record_bytes"]
                                or summary_path.stat(follow_symlinks=False).st_size
                                != item["summary_bytes"]
                                or archive_digests.get(record_member)
                                != self._file_digest(record_path)
                                or archive_digests.get(summary_member)
                                != self._file_digest(summary_path)
                            ):
                                raise ValueError(
                                    "selected execution state changed during retirement"
                                )
                            reservation = self._reservation_path(item["execution_id"])
                            self._reject_symlink(reservation, "checkpoint reservation")
                            try:
                                reservation_info = reservation.stat(
                                    follow_symlinks=False
                                )
                            except FileNotFoundError:
                                pass
                            else:
                                if not stat.S_ISREG(reservation_info.st_mode):
                                    raise ValueError(
                                        "checkpoint reservation is not a regular file"
                                    )
                        os.link(temporary_archive, archive_target)
                        temporary_archive.unlink()
                        temporary_archive = None
                        self._fsync_directory(archive_target.parent)
                        archive_metadata = self._archive_metadata(archive_target)
                        for item, _, record_path, summary_path in snapshots:
                            self._write_retirement_journal(
                                item["execution_id"],
                                archive_target,
                                record_bytes=item["record_bytes"],
                                summary_bytes=item["summary_bytes"],
                                archive_metadata=archive_metadata,
                            )
                        for item, _, record_path, summary_path in snapshots:
                            try:
                                summary_path.unlink()
                                record_path.unlink()
                            except (OSError, ValueError) as exc:
                                removal_errors.append(
                                    {
                                        "execution_id": item["execution_id"],
                                        "error": type(exc).__name__,
                                    }
                                )
                                continue
                            item["archive_path"] = str(archive_target)
                            item["pending_retirement"] = False
                            retired.append(item)
                            try:
                                self._remove_checkpoint_reservation(
                                    item["execution_id"]
                                )
                            except (OSError, ValueError) as exc:
                                removal_errors.append(
                                    {
                                        "execution_id": item["execution_id"],
                                        "error": type(exc).__name__,
                                    }
                                )
                                continue
                            journal_path = self._retirement_journal_path(
                                item["execution_id"]
                            )
                            try:
                                journal_path.unlink()
                            except FileNotFoundError:
                                pass
                            except OSError as exc:
                                removal_errors.append(
                                    {
                                        "execution_id": item["execution_id"],
                                        "error": type(exc).__name__,
                                    }
                                )
                elif pending_refreshed:
                    archive_target_used = Path(pending_refreshed[0][0]["archive_path"])

                for item, _, record_path, summary_path in pending_refreshed:
                    try:
                        for path in (record_path, summary_path):
                            try:
                                path.unlink()
                            except FileNotFoundError:
                                pass
                    except OSError as exc:
                        removal_errors.append(
                            {
                                "execution_id": item["execution_id"],
                                "error": type(exc).__name__,
                            }
                        )
                        continue
                    retired.append(item)
                    try:
                        self._remove_checkpoint_reservation(item["execution_id"])
                    except (OSError, ValueError) as exc:
                        removal_errors.append(
                            {
                                "execution_id": item["execution_id"],
                                "error": type(exc).__name__,
                            }
                        )
                        continue
                    journal_path = self._retirement_journal_path(item["execution_id"])
                    try:
                        journal_path.unlink()
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        removal_errors.append(
                            {
                                "execution_id": item["execution_id"],
                                "error": type(exc).__name__,
                            }
                        )
                        continue

                try:
                    self._fsync_directory(self.state_dir)
                except OSError as exc:
                    removal_errors.append(
                        {"execution_id": None, "error": type(exc).__name__}
                    )
                return {
                    "status": "partial" if removal_errors else "ok",
                    "dry_run": False,
                    "archive_path": str(archive_target_used),
                    "archive_bytes": archive_target_used.stat().st_size,
                    "retired_count": len(retired),
                    "retired": retired,
                    "removal_errors": removal_errors,
                    "archive_is_durable": True,
                    "projected_reclaimed_bytes": sum(
                        item["projected_reclaimed_bytes"] for item in retired
                    ),
                }
            finally:
                if temporary_archive is not None:
                    try:
                        temporary_archive.unlink()
                    except FileNotFoundError:
                        pass

    def _read_record(self, execution_id: str) -> Dict[str, Any]:
        with self._lock:
            self._validate_state_dir(require_exists=False)
            path = self._path(execution_id)
            self._reject_symlink(path, "record file")
            try:
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    raise ExecutionRecordError(
                        f"Execution '{execution_id}' has invalid state: record is not a regular file"
                    )
                if info.st_size > MAX_EXECUTION_STATE_BYTES:
                    raise ExecutionRecordError(
                        f"Execution '{execution_id}' has invalid state: record exceeds the size limit"
                    )
                with path.open("rb") as stream:
                    raw = stream.read(MAX_EXECUTION_STATE_BYTES + 1)
                if len(raw) > MAX_EXECUTION_STATE_BYTES:
                    raise ExecutionRecordError(
                        f"Execution '{execution_id}' has invalid state: record exceeds the size limit"
                    )
                record = json.loads(raw.decode("utf-8"))
            except FileNotFoundError as exc:
                raise KeyError(f"Execution '{execution_id}' was not found") from exc
            except ExecutionRecordError:
                raise
            except (OSError, UnicodeError, ValueError, RecursionError) as exc:
                raise ExecutionRecordError(
                    f"Execution '{execution_id}' has unreadable state",
                    reason_code="MALFORMED_RECORD",
                ) from exc
            return _validate_execution_record(record, execution_id)

    def inspect_record(
        self,
        execution_id: str,
        error: ExecutionRecordError,
    ) -> Dict[str, Any]:
        """Return a bounded sanitized preview without recovery or writes."""
        with self._lock:
            self._validate_state_dir(require_exists=False)
            path = self._path(execution_id)
            self._reject_symlink(path, "record file")
            try:
                info = path.stat(follow_symlinks=False)
                if not stat.S_ISREG(info.st_mode):
                    raise ValueError("record is not a regular file")
                with path.open("rb") as stream:
                    raw_preview = stream.read(MAX_EXECUTION_RECORD_PREVIEW_BYTES + 1)
            except FileNotFoundError as exc:
                raise KeyError(f"Execution '{execution_id}' was not found") from exc
            except OSError as exc:
                raise ValueError(
                    f"Execution '{execution_id}' has unreadable state"
                ) from exc
            truncated = len(raw_preview) > MAX_EXECUTION_RECORD_PREVIEW_BYTES
            raw_preview = raw_preview[:MAX_EXECUTION_RECORD_PREVIEW_BYTES]
            preview_text = "[preview omitted because it could not be safely sanitized]"
            preview_redacted = False
            preview_omitted = True
            if not truncated and info.st_size == len(raw_preview):
                try:
                    parsed_preview = json.loads(raw_preview.decode("utf-8"))

                    def allowlisted_phase(value: Any) -> Optional[Dict[str, Any]]:
                        nonlocal preview_redacted
                        if not isinstance(value, dict):
                            preview_redacted = True
                            return None
                        safe_phase: Dict[str, Any] = {}
                        status = value.get("status")
                        if status in PHASE_STATUSES:
                            safe_phase["status"] = status
                        elif "status" in value:
                            preview_redacted = True
                        attempts = value.get("attempts")
                        if (
                            not isinstance(attempts, bool)
                            and isinstance(attempts, int)
                            and 0 <= attempts <= MAX_PHASE_ATTEMPTS
                        ):
                            safe_phase["attempts"] = attempts
                        elif "attempts" in value:
                            preview_redacted = True
                        side_effects = value.get("side_effects")
                        if side_effects in ("none", "unsafe"):
                            safe_phase["side_effects"] = side_effects
                        elif "side_effects" in value:
                            preview_redacted = True
                        for key in (
                            "unsafe_side_effects",
                            "process_fence_pending",
                        ):
                            if isinstance(value.get(key), bool):
                                safe_phase[key] = value[key]
                            elif key in value:
                                preview_redacted = True
                        if set(value) - {
                            "status",
                            "attempts",
                            "side_effects",
                            "unsafe_side_effects",
                            "process_fence_pending",
                        }:
                            preview_redacted = True
                        return safe_phase

                    safe_preview: Dict[str, Any] = {}
                    if isinstance(parsed_preview, dict):
                        version = parsed_preview.get("schema_version")
                        if type(version) is int:
                            safe_preview["schema_version"] = version
                        elif "schema_version" in parsed_preview:
                            preview_redacted = True
                        status = parsed_preview.get("execution_status")
                        if status in (
                            "pending",
                            "running",
                            "completed",
                            "partial",
                            "interrupted",
                        ):
                            safe_preview["execution_status"] = status
                        elif "execution_status" in parsed_preview:
                            preview_redacted = True
                        partial = parsed_preview.get("partial")
                        if isinstance(partial, bool):
                            safe_preview["partial"] = partial
                        elif "partial" in parsed_preview:
                            preview_redacted = True
                        phases = parsed_preview.get("phases")
                        if isinstance(phases, list):
                            safe_preview["phases"] = [
                                phase_preview
                                for phase in phases
                                if (phase_preview := allowlisted_phase(phase))
                                is not None
                            ]
                        elif "phases" in parsed_preview:
                            preview_redacted = True
                        if set(parsed_preview) - {
                            "schema_version",
                            "execution_status",
                            "partial",
                            "phases",
                        }:
                            preview_redacted = True
                    else:
                        preview_redacted = True

                    if safe_preview:
                        sanitized = json.dumps(
                            safe_preview,
                            ensure_ascii=False,
                            allow_nan=False,
                        ).encode("utf-8")
                        if len(sanitized) <= MAX_EXECUTION_RECORD_PREVIEW_BYTES:
                            preview_text = sanitized.decode("utf-8")
                            preview_omitted = False
                except (UnicodeError, ValueError, RecursionError):
                    pass
            schema_version = error.schema_version
            if (
                not isinstance(schema_version, (str, int, float, bool))
                or isinstance(schema_version, float)
                and not math.isfinite(schema_version)
            ):
                schema_version = None
            if isinstance(schema_version, str):
                schema_version = schema_version.encode("utf-8", errors="replace")[
                    :64
                ].decode("utf-8", errors="ignore")
            return {
                "status": (
                    "unsupported_record"
                    if error.reason_code == "UNSUPPORTED_SCHEMA_VERSION"
                    else "invalid_record"
                ),
                "execution_id": execution_id,
                "schema_version": schema_version,
                "read_only": True,
                "reason_code": error.reason_code,
                "message": _bounded_error(error),
                "record_bytes": info.st_size,
                "record_preview": preview_text,
                "record_preview_sanitized": True,
                "record_preview_redacted": preview_redacted,
                "record_preview_truncated": (
                    truncated or info.st_size > len(raw_preview) or preview_omitted
                ),
            }

    def load(self, execution_id: str, recover: bool = True) -> Dict[str, Any]:
        """Load and validate a record, optionally recovering a started phase."""
        record = self._read_record(execution_id)
        if not recover or not any(
            phase.get("status") == "started"
            or phase.get("process_fence_pending") is True
            for phase in record.get("phases", [])
        ):
            return record
        try:
            with self.lease(execution_id):
                record = self._read_record(execution_id)
                if self._recover_started(record):
                    record["updated_at"] = _now()
                    self.save(record)
                return record
        except ExecutionBusyError:
            return self._read_record(execution_id)

    @staticmethod
    def _recover_started(record: Dict[str, Any]) -> bool:
        changed = False
        recovery_candidate = False
        for phase in record.get("phases", []):
            status = phase.get("status")
            if status != "started" and not phase.get("process_fence_pending"):
                continue
            recovery_candidate = True
            prior_state = (
                phase.get("status"),
                phase.get("error"),
                phase.get("process_fence_pending"),
                phase.get("blocked_reason_code"),
            )
            already_pending = (
                status == "interrupted" and phase.get("process_fence_pending") is True
            )
            previous_reason_code = phase.get("blocked_reason_code")
            outcome = process_control._terminate_stale_process_outcome(phase)
            blocked_reason_code = outcome.blocked_reason_code
            if not outcome.confirmed and previous_reason_code in {
                "CLEANUP_HOOK_UNAVAILABLE",
                "CLEANUP_HOOK_FAILED",
            }:
                # The runner's cleanup hook is the actionable blocker for an
                # injected runner; generic process inspection cannot replace it.
                blocked_reason_code = previous_reason_code
            phase["process_fence_pending"] = not outcome.confirmed
            phase["blocked_reason_code"] = blocked_reason_code
            if status == "started" or status == "interrupted":
                phase["status"] = "interrupted"
                phase["error"] = (
                    "process termination is pending before the phase can resume"
                    if not outcome.confirmed
                    else "process terminated before the phase completed"
                )
                if not already_pending or previous_reason_code != blocked_reason_code:
                    _phase_event(
                        phase,
                        "interrupted",
                        reason="process restart recovery",
                        blocked_reason_code=blocked_reason_code,
                    )
                    changed = True
            elif previous_reason_code != blocked_reason_code:
                if not outcome.confirmed and not phase.get("error"):
                    phase["error"] = (
                        "process termination is pending before the phase can resume"
                    )
                elif outcome.confirmed and phase.get("error") == (
                    "process termination is pending before the phase can resume"
                ):
                    phase["error"] = None
                _phase_event(
                    phase,
                    "blocked" if not outcome.confirmed else "recovered",
                    reason="process restart recovery",
                    blocked_reason_code=blocked_reason_code,
                )
                changed = True
            current_state = (
                phase.get("status"),
                phase.get("error"),
                phase.get("process_fence_pending"),
                phase.get("blocked_reason_code"),
            )
            changed = changed or current_state != prior_state
        if recovery_candidate:
            previous_overall_state = (
                record.get("execution_status"),
                record.get("partial"),
            )
            refresh_overall_status(record)
            current_overall_state = (
                record.get("execution_status"),
                record.get("partial"),
            )
            changed = changed or current_overall_state != previous_overall_state
        return changed

    def list(
        self,
        *,
        limit: Optional[int] = None,
        offset: int = 0,
        recover: bool = True,
    ) -> List[Any]:
        """List compact records, tolerating files removed during discovery."""
        with self._lock:
            if not self._validate_state_dir(require_exists=False):
                return []
            sort_by_name_only = False

            def is_not_symlink(path: Path) -> bool:
                nonlocal sort_by_name_only
                try:
                    return not path.is_symlink()
                except OSError:
                    sort_by_name_only = True
                    return False

            main_paths = {
                path.name: path
                for path in self.state_dir.glob("*.json")
                if (
                    not path.name.endswith(".summary.json")
                    and self._is_record_digest(path.name.removesuffix(".json"))
                    and is_not_symlink(path)
                )
            }
            summary_paths = {
                path.name.removesuffix(".summary.json") + ".json": path
                for path in self.state_dir.glob("*.summary.json")
                if (
                    self._is_record_digest(path.name.removesuffix(".summary.json"))
                    and is_not_symlink(path)
                )
            }
            entries: List[Tuple[str, str, Any]] = []
            for name in sorted(set(main_paths) | set(summary_paths)):
                main_path = main_paths.get(name)
                summary_path = summary_paths.get(name)
                if summary_path is None:
                    assert main_path is not None
                    candidates = [main_path]
                elif main_path is None:
                    candidates = [summary_path]
                else:
                    try:
                        summary_is_newer = (
                            summary_path.stat().st_mtime_ns
                            >= main_path.stat().st_mtime_ns
                        )
                    except OSError:
                        # The full record is authoritative when file metadata
                        # disappears during discovery. Name order is stable if
                        # timestamps cannot reliably order the discovered set.
                        sort_by_name_only = True
                        summary_is_newer = False
                    candidates = (
                        [summary_path, main_path]
                        if summary_is_newer
                        else [main_path, summary_path]
                    )

                discovered = None
                for candidate in candidates:
                    try:
                        with candidate.open("r", encoding="utf-8") as stream:
                            parsed = json.load(stream)
                    except (OSError, UnicodeError, ValueError, RecursionError):
                        continue
                    if (
                        isinstance(parsed, dict)
                        and isinstance(parsed.get("execution_id"), str)
                        and self._matches_record_filename(parsed["execution_id"], name)
                    ):
                        discovered = parsed
                        break

                if discovered is not None:
                    execution_id = discovered["execution_id"]
                    updated_at = discovered.get("updated_at")
                    entries.append(
                        (
                            updated_at
                            if isinstance(updated_at, str)
                            else self._listing_file_sort_time(
                                main_path or summary_path
                            ),
                            name,
                            {"execution_id": execution_id},
                        )
                    )
                    continue

                # The full record is the authoritative source. If it cannot be
                # parsed, use a matching summary only to recover its ID for the
                # sanitized read-only diagnostic.
                if main_path is None:
                    continue
                execution_id = None
                updated_at = self._listing_file_sort_time(main_path)
                if summary_path is not None:
                    try:
                        with summary_path.open("r", encoding="utf-8") as stream:
                            summary = json.load(stream)
                        candidate_id = (
                            summary.get("execution_id")
                            if isinstance(summary, dict)
                            else None
                        )
                        if isinstance(
                            candidate_id, str
                        ) and self._matches_record_filename(candidate_id, name):
                            execution_id = candidate_id
                            candidate_updated_at = summary.get("updated_at")
                            if isinstance(candidate_updated_at, str):
                                updated_at = candidate_updated_at
                    except (OSError, UnicodeError, ValueError, RecursionError):
                        pass
                if execution_id is not None:
                    error = ExecutionRecordError(
                        f"Execution '{execution_id}' has unreadable state"
                    )
                    try:
                        diagnostic = self.inspect_record(execution_id, error)
                    except (KeyError, ValueError, OSError, json.JSONDecodeError):
                        diagnostic = self._listing_file_diagnostic(
                            main_path,
                            execution_id=execution_id,
                        )
                else:
                    diagnostic = self._listing_file_diagnostic(main_path)
                entries.append((updated_at, name, ExecutionListDiagnostic(diagnostic)))

            if sort_by_name_only:
                entries.sort(key=lambda item: item[1])
            else:
                entries.sort(key=lambda item: (item[0], item[1]), reverse=True)
            if limit is not None:
                entries = entries[offset : offset + limit]
            elif offset:
                entries = entries[offset:]
            selected = []
            for _updated_at, _name, summary in entries:
                if isinstance(summary, ExecutionListDiagnostic):
                    selected.append(summary)
                    continue
                try:
                    execution_id = summary["execution_id"]
                    record = self._read_record(execution_id)
                    if recover and any(
                        phase.get("status") == "started"
                        or phase.get("process_fence_pending") is True
                        for phase in record.get("phases", [])
                    ):
                        record = self.load(execution_id)
                    selected.append(self._compact_listing_record(record))
                except ExecutionRecordError as exc:
                    try:
                        selected.append(
                            ExecutionListDiagnostic(
                                self.inspect_record(execution_id, exc)
                            )
                        )
                    except (KeyError, ValueError, OSError, json.JSONDecodeError):
                        continue
                except (KeyError, ValueError, OSError, json.JSONDecodeError):
                    continue
            return selected
