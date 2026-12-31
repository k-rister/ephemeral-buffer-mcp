"""Split durable-execution contract tests."""

import io
import json
import os
import stat
import tarfile
import tempfile
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import ephemeral_buffer_mcp.execution as execution
from ephemeral_buffer_mcp.execution import (
    MAX_PHASE_ATTEMPTS,
    MAX_PHASE_NAME_BYTES,
    ExecutionBusyError,
    ExecutionStore,
    PhaseExecutionManager,
)
from ephemeral_buffer_mcp.execution.records import _background_error_code_binding
from ephemeral_buffer_mcp.execution.records import _background_failure_worker_generation

from tests.unit.execution_test_helpers import ExecutionTestCase, Runner


class TestExecutionStorage(ExecutionTestCase):
    def test_lease_and_store_defensive_limits(self):
        manager = self.manager()
        with patch.object(execution.sys, "platform", "darwin"):
            with self.assertRaisesRegex(RuntimeError, "Linux platform"):
                with manager.store.lease("unsupported-platform"):
                    pass
        with patch.object(execution.storage, "fcntl", None):
            with self.assertRaisesRegex(RuntimeError, "Linux file-locking"):
                with manager.store.lease("unsupported"):
                    pass
            self.assertFalse(manager.store.is_locked("unsupported"))
            manager.store.save({"execution_id": "unsupported-save"})

        with patch.object(
            execution.fcntl, "flock", side_effect=OSError(1, "not permitted")
        ):
            with self.assertRaisesRegex(OSError, "not permitted"):
                with manager.store.lease("lease-error"):
                    pass
        lock_path = manager.store._lock_path("probe-error")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_path.touch()
        with patch.object(
            execution.fcntl, "flock", side_effect=OSError(1, "not permitted")
        ):
            with self.assertRaisesRegex(OSError, "not permitted"):
                manager.store.is_locked("probe-error")
        self.assertFalse(manager.store.is_locked("missing-lock"))
        with patch.object(execution.fcntl, "flock", side_effect=BlockingIOError()):
            self.assertTrue(manager.store.is_locked("probe-error"))
        with patch.object(execution.fcntl, "flock", return_value=None):
            self.assertFalse(manager.store.is_locked("probe-error"))

        with patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1):
            with self.assertRaisesRegex(ValueError, "state exceeds"):
                manager.store.save({"execution_id": "too-large"})
        manager.store.save({"execution_id": "record-one"})
        with patch.object(execution.storage, "MAX_EXECUTION_RECORDS", 3):
            manager.store.save({"execution_id": "record-two"})
        with patch.object(execution.storage, "MAX_EXECUTION_RECORDS", 3):
            with self.assertRaisesRegex(ValueError, "maximum"):
                manager.store.save({"execution_id": "record-three"})

        manager.create([self.phase("limited", "limited")], execution_id="attempt-limit")
        limited = manager.get("attempt-limit")
        limited["phases"][0]["status"] = "failed"
        limited["phases"][0]["attempts"] = MAX_PHASE_ATTEMPTS
        limited["phases"][0]["output_generation"] = MAX_PHASE_ATTEMPTS
        manager._refresh_overall_status(limited)
        manager.store.save(limited)
        result = manager.resume("attempt-limit", retry_failed=True)
        self.assertIn("attempt limit", result["phases"][0]["error"])
        record_lock = manager.store.state_dir / ".records.lock"
        record_lock.unlink()
        lock_target = manager.store.state_dir.parent / "external-record-lock"
        lock_target.touch()
        record_lock.symlink_to(lock_target)
        with self.assertRaisesRegex(ValueError, "record-count lock file"):
            manager.store.save({"execution_id": "lock-symlink"})

    def test_recovering_load_returns_current_record_when_lease_is_busy(self):
        manager = self.manager()
        execution_id = "recovering-load-lease-busy"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["phases"][0]["status"] = "started"
        manager._refresh_overall_status(record)
        manager.store.save(record)

        with manager.store.lease(execution_id):
            loaded = manager.store.load(execution_id)

        self.assertEqual(loaded["phases"][0]["status"], "started")

    def test_compact_record_rejects_summary_with_mismatched_execution(self):
        manager = self.manager()
        execution_id = "compact-summary-mismatched-execution"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        summary_path = manager.store._summary_path(execution_id)
        summary_path.write_text(
            json.dumps({"execution_id": "other-execution"}),
            encoding="utf-8",
        )

        self.assertIsNone(manager.store.compact_record(execution_id))

    def test_compact_record_returns_none_for_unavailable_summary(self):
        manager = self.manager()
        execution_id = "compact-summary-unavailable"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        manager.store._summary_path(execution_id).unlink()

        self.assertIsNone(manager.store.compact_record(execution_id))

    def test_compact_record_returns_none_for_malformed_summary_phases(self):
        manager = self.manager()
        execution_id = "compact-summary-malformed-phases"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        summary_path = manager.store._summary_path(execution_id)

        for phases in (None, [1]):
            with self.subTest(phases=phases):
                summary_path.write_text(
                    json.dumps({"execution_id": execution_id, "phases": phases}),
                    encoding="utf-8",
                )
                self.assertIsNone(manager.store.compact_record(execution_id))

    def test_compact_record_rejects_unsafe_or_oversized_summaries(self):
        manager = self.manager()
        execution_id = "compact-summary-unsafe"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        summary_path = manager.store._summary_path(execution_id)

        summary_path.unlink()
        os.mkfifo(summary_path)
        self.assertIsNone(manager.store.compact_record(execution_id))
        summary_path.unlink()

        valid_prefix = json.dumps({"execution_id": execution_id, "phases": []}).encode(
            "utf-8"
        )
        with summary_path.open("wb") as stream:
            stream.write(valid_prefix)
            stream.truncate(execution.storage.MAX_EXECUTION_STATE_BYTES + 1)
        self.assertIsNone(manager.store.compact_record(execution_id))
        summary_path.unlink()

        summary_path.write_bytes(b"x" * 17)
        with (
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16),
            patch.object(
                execution.storage.os,
                "fstat",
                return_value=SimpleNamespace(st_mode=stat.S_IFREG, st_size=0),
            ),
        ):
            self.assertIsNone(manager.store.compact_record(execution_id))
        summary_path.unlink()

        symlink_target = manager.store.state_dir / "compact-summary-target"
        symlink_target.write_text("{}", encoding="utf-8")
        summary_path.symlink_to(symlink_target)
        self.assertIsNone(manager.store.compact_record(execution_id))

    def test_validation_and_duplicate_boundaries(self):
        with self.assertRaisesRegex(ValueError, "at least 512"):
            self.manager(max_output_bytes=511)
        manager = self.manager(max_output_bytes=1024)
        cases = [
            ([], "non-empty list"),
            (["phase"], "must be an object"),
            ([{}], "name must be"),
            ([{"name": "x"}], "command must be"),
            ([self.phase("x", "x", cwd=1)], "cwd must be"),
            ([self.phase("x", "x", timeout_seconds=0)], "positive number"),
            ([self.phase("x", "x", timeout_seconds=True)], "positive number"),
            ([self.phase("x", "x", max_output_bytes=511)], "at least 512"),
            ([self.phase("x", "x", max_output_bytes=2048)], "cannot exceed"),
            ([self.phase("x", "x", side_effects="maybe")], "side_effects"),
            ([self.phase("x", "x", idempotency_key=1)], "idempotency_key"),
            ([self.phase("x", "x", structured_metrics=[])], "structured_metrics"),
        ]
        cases.append(
            ([self.phase("x", "x", structured_metrics=object())], "JSON-compatible")
        )
        for index, (phases, message) in enumerate(cases):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                manager.create(phases, execution_id=f"invalid-{index}")
        with self.assertRaisesRegex(ValueError, "unique"):
            manager.create(
                [self.phase("same", "one"), self.phase("same", "two")],
                execution_id="duplicate",
            )
        with self.assertRaisesRegex(ValueError, "resume_policy"):
            manager.create(
                [self.phase("x", "x")],
                execution_id="bad-policy",
                resume_policy="always",
            )
        with self.assertRaisesRegex(ValueError, "label"):
            manager.create(
                [self.phase("x", "x")], execution_id="label", label="x" * 1025
            )
        with self.assertRaisesRegex(ValueError, "execution_id"):
            manager.create([self.phase("x", "x")], execution_id="x" * 257)
        generated = manager.create([self.phase("generated", "generated")])
        self.assertTrue(generated["execution_id"].startswith("exec_"))
        manager.create([self.phase("x", "x")], execution_id="duplicate-id")
        with self.assertRaisesRegex(ValueError, "already exists"):
            manager.create([self.phase("x", "x")], execution_id="duplicate-id")

    def test_bounded_error_encodes_surrogates_and_stays_bounded(self):
        self.assertEqual(
            execution._bounded_error("short " + chr(0xD800) + " error"),
            "short " + chr(92) + "ud800 error",
        )
        value = "long error message \ud800 after surrogate"
        with patch.object(execution.records, "MAX_ERROR_BYTES", 8):
            bounded = execution._bounded_error(value)
        self.assertLessEqual(len(bounded.encode("utf-8")), 8)

    def test_phase_cwd_is_validated_after_expansion(self):
        manager = self.manager()
        home = "/" + "h" * 2000
        cwd = "~/" + "x" * 2500
        with patch.dict(os.environ, {"HOME": home}):
            with self.assertRaisesRegex(ValueError, "cwd exceeds"):
                manager.create([self.phase("path", "path", cwd=cwd)])

    def test_store_missing_corrupt_and_list_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            with self.assertRaisesRegex(KeyError, "not found"):
                store.load("missing")
            self.assertEqual(store.list(), [])
            with tempfile.TemporaryDirectory() as missing_directory:
                self.assertEqual(
                    ExecutionStore(Path(missing_directory) / "missing").list(), []
                )
            corrupt = Path(directory) / "corrupt.json"
            corrupt.write_text("not json", encoding="utf-8")
            valid = Path(directory) / "valid.json"
            valid.write_text("[]", encoding="utf-8")
            self.assertEqual(store.list(), [])
            manager = PhaseExecutionManager(directory, command_runner=Runner())
            manager.create([self.phase("x", "x")], execution_id="listed")
            self.assertEqual(store.list()[0]["execution_id"], "listed")
            self.assertEqual(store.state_dir.stat().st_mode & 0o777, 0o700)
            summary_path = next(store.state_dir.glob("*.summary.json"))
            self.assertNotIn('"output"', summary_path.read_text(encoding="utf-8"))
            reconciled = manager.get("listed")
            reconciled["label"] = "reconciled"
            replace_calls = 0
            original_replace = execution.os.replace

            def replace_main_only(source, destination):
                nonlocal replace_calls
                replace_calls += 1
                if replace_calls == 2:
                    raise OSError("summary replace failed")
                return original_replace(source, destination)

            with patch(
                "ephemeral_buffer_mcp.execution.os.replace",
                side_effect=replace_main_only,
            ):
                with self.assertRaisesRegex(OSError, "summary replace failed"):
                    store.save(reconciled)
            self.assertFalse(summary_path.exists())
            listed_after_partial_save = {
                item["execution_id"]: item for item in store.list()
            }
            self.assertEqual(listed_after_partial_save["listed"]["label"], "reconciled")
            retirement_preview = store.retire(["listed"], dry_run=True)
            self.assertEqual(retirement_preview["blocked_count"], 1)
            self.assertIn(
                "summary is missing", retirement_preview["items"][0]["reason"]
            )
            invalid_state = store._path("invalid-state")
            invalid_state.write_text(
                json.dumps({"execution_id": "other"}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "invalid state"):
                store.load("invalid-state")
            unreadable = store._path("unreadable")
            unreadable.write_text("not json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unreadable state"):
                store.load("unreadable")
            started = manager.get("listed")
            started["phases"][0]["status"] = "started"
            started["phases"][0]["attempts"] = 1
            started["phases"][0]["output_generation"] = 1
            manager._refresh_overall_status(started)
            store.save(started)
            listed_records = {item["execution_id"]: item for item in store.list()}
            self.assertEqual(
                listed_records["listed"]["execution_status"], "interrupted"
            )
            self.assertEqual(store.list(offset=100), [])
            orphan_summary = store._summary_path("orphan")
            orphan_summary.write_text(
                json.dumps(
                    {
                        "execution_id": "orphan",
                        "updated_at": "9999-01-01T00:00:00Z",
                        "phases": [{"status": "started"}],
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(store.list(limit=1), [])
            with patch(
                "ephemeral_buffer_mcp.execution.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    store.save({"execution_id": "replace-failure"})
            with tempfile.TemporaryDirectory() as outside_directory:
                outside = Path(outside_directory) / "outside-record.json"
                outside.write_text(
                    json.dumps({"execution_id": "outside"}), encoding="utf-8"
                )
                record_path = store._path("listed")
                record_path.unlink()
                record_path.symlink_to(outside)
                with self.assertRaisesRegex(ValueError, "record file"):
                    store.load("listed")
            self.assertFalse(store._path("replace-failure").exists())

    def test_save_rejects_non_finite_values_without_replacing_record_pair(self):
        manager = self.manager()
        manager.create([self.phase("phase", "phase")], execution_id="non-finite-save")
        record_path = manager.store._path("non-finite-save")
        summary_path = manager.store._summary_path("non-finite-save")
        original_record = record_path.read_bytes()
        original_summary = summary_path.read_bytes()
        record = manager.store.load("non-finite-save", recover=False)
        record["phases"][0]["result"] = {"metric": float("nan")}

        with self.assertRaises(ValueError):
            manager.store.save(record)

        self.assertEqual(record_path.read_bytes(), original_record)
        self.assertEqual(summary_path.read_bytes(), original_summary)
        self.assertEqual(
            manager.store.load("non-finite-save", recover=False)["phases"][0]["result"],
            None,
        )

    def test_summary_write_failure_without_old_summary_keeps_pair_incomplete(self):
        manager = self.manager()
        manager.create(
            [self.phase("phase", "phase")], execution_id="missing-old-summary"
        )
        record = manager.store.load("missing-old-summary", recover=False)
        record["label"] = "new record"
        summary_path = manager.store._summary_path("missing-old-summary")
        summary_path.unlink()
        replace_calls = 0
        original_replace = execution.os.replace

        def fail_summary_replace(source, destination):
            nonlocal replace_calls
            replace_calls += 1
            if replace_calls == 2:
                raise OSError("summary replace failed")
            return original_replace(source, destination)

        with patch(
            "ephemeral_buffer_mcp.execution.os.replace",
            side_effect=fail_summary_replace,
        ):
            with self.assertRaisesRegex(OSError, "summary replace failed"):
                manager.store.save(record)

        self.assertFalse(summary_path.exists())
        self.assertEqual(manager.store.list()[0]["label"], "new record")
        retirement_preview = manager.store.retire(["missing-old-summary"], dry_run=True)
        self.assertEqual(retirement_preview["blocked_count"], 1)

    def test_public_resume_and_output_errors(self):
        manager = self.manager()
        with self.assertRaisesRegex(KeyError, "not found"):
            manager.public("missing")
        with self.assertRaisesRegex(KeyError, "not found"):
            manager.resume("missing")
        with self.assertRaisesRegex(KeyError, "not found"):
            manager.resume_background("missing")
        self.assertFalse(manager.store._lock_path("missing").exists())
        manager.create([self.phase("x", "x")], execution_id="lookup")
        self.assertEqual(
            manager.public("lookup", include_output=True)["phases"][0]["output"], ""
        )
        pending = manager.get("lookup")
        pending["phases"][0]["output"] = "x" * 1024
        manager.store.save(pending)
        paged = manager.output("lookup", max_bytes=512)
        self.assertEqual(len(paged["phases"][0]["output"]), 512)
        pending = manager.get("lookup")
        pending["phases"][0]["output"] = None
        manager.store.save(pending)
        self.assertEqual(manager.public("lookup")["phases"][0]["output_bytes"], 0)
        self.assertEqual(manager.output("lookup")["phases"][0]["output"], "")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            manager.output("lookup", offset=-1)
        with self.assertRaisesRegex(ValueError, "integer"):
            manager.output("lookup", max_bytes="512")
        with self.assertRaisesRegex(ValueError, "between"):
            manager.output("lookup", max_bytes=511)
        with self.assertRaisesRegex(ValueError, "requires phase_name"):
            manager.output("lookup", offset=1)
        with self.assertRaisesRegex(KeyError, "Phase"):
            manager.output("lookup", "missing-phase")
        with self.assertRaisesRegex(ValueError, "phase_name"):
            manager.output("lookup", "x" * (MAX_PHASE_NAME_BYTES + 1))
        listed = manager.list_public()[0]
        self.assertEqual(listed["execution_id"], "lookup")
        self.assertNotIn("events", listed["phases"][0])

    def test_compact_listing_retains_output_epoch_for_overlay_matching(self):
        manager = self.manager()
        manager.create([self.phase("phase", "phase")], execution_id="epoch-listing")
        record = manager.get("epoch-listing")
        record["worker_owner"] = "a" * 32
        record["worker_scheduled"] = True
        record["background_error"] = "background failed"
        record["background_error_code"] = "execution_failed"
        record["background_error_code_binding"] = _background_error_code_binding(
            record["background_error"], record["background_error_code"]
        )
        record["execution_status"] = "partial"
        manager.store.save(record)
        listed = manager.store.list()[0]
        self.assertEqual(listed["output_epoch"], record["output_epoch"])
        self.assertEqual(listed["worker_owner"], "a" * 32)
        self.assertTrue(listed["worker_scheduled"])
        self.assertEqual(
            listed["phases"][0]["output_generation"],
            record["phases"][0]["output_generation"],
        )
        self.assertEqual(
            _background_failure_worker_generation(listed),
            _background_failure_worker_generation(record),
        )
        self.assertEqual(
            listed["background_error_code_binding"],
            record["background_error_code_binding"],
        )

    def test_phase_output_can_be_paged_by_name_after_all_phase_budget(self):
        manager = self.manager()
        manager.create(
            [self.phase("first", "first"), self.phase("second", "second")],
            execution_id="output-pagination",
        )
        record = manager.store.load("output-pagination", recover=False)
        record["phases"][0]["output"] = "a" * 700
        record["phases"][1]["output"] = "b" * 700
        manager.store.save(record)

        all_phases = manager.output("output-pagination", max_bytes=512)
        second_page = manager.output(
            "output-pagination", "second", offset=512, max_bytes=512
        )

        self.assertEqual(len(all_phases["phases"][0]["output"]), 512)
        self.assertEqual(all_phases["phases"][1]["output"], "")
        self.assertEqual(second_page["phases"][0]["offset"], 512)
        self.assertEqual(second_page["phases"][0]["output"], "b" * 188)

    def test_phase_output_paging_uses_utf8_byte_offsets(self):
        manager = self.manager()
        manager.create(
            [self.phase("unicode", "unicode")], execution_id="unicode-output"
        )
        record = manager.store.load("unicode-output", recover=False)
        original = "a" * 511 + "é🙂" + "b" * 700
        record["phases"][0]["output"] = original
        manager.store.save(record)

        pages = []
        offset = 0
        while True:
            phase = manager.output(
                "unicode-output", "unicode", offset=offset, max_bytes=512
            )["phases"][0]
            pages.append(phase)
            self.assertLessEqual(len(phase["output"].encode("utf-8")), 512)
            self.assertEqual(
                phase["next_offset"],
                phase["offset"] + len(phase["output"].encode("utf-8")),
            )
            self.assertEqual(phase["output_byte_size"], len(original.encode("utf-8")))
            if not phase["truncated"]:
                break
            offset = phase["next_offset"]

        self.assertEqual(pages[0]["output"], "a" * 511)
        self.assertEqual(pages[0]["next_offset"], 511)
        self.assertEqual("".join(page["output"] for page in pages), original)
        self.assertEqual(pages[-1]["next_offset"], len(original.encode("utf-8")))

    def test_phase_output_byte_offset_advances_to_utf8_boundary(self):
        manager = self.manager()
        manager.create(
            [self.phase("unicode", "unicode")], execution_id="unicode-offset"
        )
        record = manager.store.load("unicode-offset", recover=False)
        original = "é🙂tail"
        record["phases"][0]["output"] = original
        manager.store.save(record)

        middle_of_character = manager.output("unicode-offset", "unicode", offset=1)[
            "phases"
        ][0]
        self.assertEqual(middle_of_character["offset"], 2)
        self.assertEqual(middle_of_character["output"], "🙂tail")
        self.assertEqual(
            middle_of_character["next_offset"], len(original.encode("utf-8"))
        )

        beyond_end = manager.output(
            "unicode-offset", "unicode", offset=len(original.encode("utf-8")) + 10
        )["phases"][0]
        self.assertEqual(beyond_end["offset"], len(original.encode("utf-8")))
        self.assertEqual(beyond_end["output"], "")
        self.assertEqual(beyond_end["next_offset"], len(original.encode("utf-8")))
        self.assertFalse(beyond_end["truncated"])

    def test_state_directory_rejects_symlink_redirection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "target"
            target.mkdir()
            link = root / "state"
            try:
                link.symlink_to(target, target_is_directory=True)
            except OSError:
                self.skipTest("symlinks are unavailable on this platform")
            manager = PhaseExecutionManager(link, command_runner=Runner())
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.create([self.phase("x", "x")], execution_id="symlink-state")
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.store.list()
            with self.assertRaisesRegex(ValueError, "state directory"):
                manager.store.is_locked("symlink-state")
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.resume("symlink-state")
            with self.assertRaisesRegex(ValueError, "symlink"):
                manager.retire(["symlink-state"])

            real_parent = root / "real-parent"
            real_parent.mkdir()
            parent_link = root / "parent-link"
            parent_link.symlink_to(real_parent, target_is_directory=True)
            parent_manager = PhaseExecutionManager(
                parent_link / "state", command_runner=Runner()
            )
            with self.assertRaisesRegex(ValueError, "path component"):
                parent_manager.create(
                    [self.phase("x", "x")], execution_id="parent-link"
                )

    def test_state_directory_rejects_non_directory_after_creation(self):
        manager = self.manager()
        with patch.object(Path, "is_dir", return_value=False):
            with self.assertRaisesRegex(ValueError, "not a private directory"):
                manager.store._validate_state_dir()

    def test_state_directory_rejects_foreign_owner(self):
        manager = self.manager()
        manager.create([self.phase("owned", "owned")], execution_id="owned-state")
        current_uid = os.getuid()
        with patch.object(os, "getuid", return_value=current_uid + 1):
            with self.assertRaisesRegex(ValueError, "not owned"):
                manager.store._ensure_state_dir()
            with self.assertRaisesRegex(ValueError, "not owned"):
                manager.public("owned-state")
            with self.assertRaisesRegex(ValueError, "not owned"):
                manager.store.list()

    def test_state_directory_security_rejects_missing_and_non_private_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ExecutionStore(Path(directory) / "missing")
            with self.assertRaisesRegex(ValueError, "does not exist"):
                missing._validate_state_dir()
            os.chmod(manager_path := Path(directory), 0o755)
            try:
                with self.assertRaisesRegex(ValueError, "not private"):
                    ExecutionStore(manager_path)._validate_state_dir()
            finally:
                os.chmod(manager_path, 0o700)

        with tempfile.TemporaryDirectory() as directory:
            absent = ExecutionStore(Path(directory) / "absent")
            self.assertFalse(absent.is_locked("missing"))
            self.assertIsNone(absent._read_retirement_journal("missing"))

    def test_store_rejects_memory_and_relative_state_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            previous_directory = os.getcwd()
            try:
                os.chdir(directory)
                for value in (":memory:", "relative-state", "./relative-state"):
                    with self.subTest(value=value):
                        with self.assertRaisesRegex(
                            ValueError,
                            "absolute filesystem path",
                        ):
                            ExecutionStore(value)
                        self.assertFalse((Path(directory) / value).exists())
                with self.assertRaisesRegex(TypeError, "string path"):
                    ExecutionStore(b"relative-state")
            finally:
                os.chdir(previous_directory)

    def test_capacity_reports_pairs_and_does_not_run_recovery(self):
        manager = self.manager()
        manager.create(
            [self.phase("inspect", "inspect")], execution_id="capacity-record"
        )
        record = manager.get("capacity-record")
        record["phases"][0]["status"] = "started"
        record["phases"][0]["process_fence_pending"] = True
        manager._refresh_overall_status(record)
        manager.store.save(record)
        extra = manager.store.state_dir / "unmanaged.bin"
        extra.write_bytes(b"other")

        with patch(
            "ephemeral_buffer_mcp.process_control._terminate_stale_process",
            side_effect=AssertionError("capacity must not recover"),
        ):
            capacity = manager.capacity()

        self.assertEqual(capacity["record_count"], 1)
        self.assertEqual(capacity["summary_count"], 1)
        self.assertEqual(capacity["paired_record_count"], 1)
        self.assertEqual(capacity["fence_pending_record_count"], 1)
        self.assertEqual(capacity["other_file_bytes"], 5)
        self.assertEqual(
            capacity["committed_bytes"],
            capacity["record_bytes"] + capacity["summary_bytes"],
        )
        self.assertTrue(capacity["capacity_confident"])

    def test_capacity_reports_missing_paths_and_uncertain_filesystem_or_leases(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ExecutionStore(Path(directory) / "missing")
            capacity = missing.capacity()
            self.assertFalse(capacity["state_directory_exists"])
            self.assertEqual(capacity["record_count"], 0)

        manager = self.manager()
        manager.create(
            [self.phase("capacity", "capacity")], execution_id="capacity-lock"
        )
        with (
            patch(
                "ephemeral_buffer_mcp.execution.shutil.disk_usage",
                side_effect=OSError("no statvfs"),
            ),
            patch.object(manager.store, "is_locked", side_effect=OSError("lock error")),
        ):
            capacity = manager.capacity()
        self.assertIsNone(capacity["filesystem"]["free_bytes"])
        self.assertGreater(capacity["uncertain_lock_count"], 0)
        self.assertFalse(capacity["capacity_confident"])
        self.assertEqual(capacity["available_bytes"], 0)

    def test_invalid_checkpoint_reservation_fails_capacity_closed(self):
        manager = self.manager()
        (manager.store.state_dir / ".checkpoint-invalid.json").write_text(
            "not json", encoding="utf-8"
        )
        capacity = manager.capacity()
        self.assertEqual(capacity["invalid_reservation_count"], 1)
        self.assertFalse(capacity["capacity_confident"])
        self.assertEqual(capacity["available_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "reservation is unreadable"):
            manager.store.save({"execution_id": "quota-fail-closed", "phases": []})

    def test_capacity_reports_symlink_checkpoint_reservation(self):
        manager = self.manager()
        target = manager.store.state_dir / "reservation-target"
        target.write_text("{}", encoding="utf-8")
        reservation = manager.store.state_dir / ".checkpoint-symlink.json"
        try:
            reservation.symlink_to(target)
        except OSError:
            self.skipTest("symlinks are unavailable on this platform")

        capacity = manager.capacity()
        self.assertEqual(capacity["symlink_count"], 1)
        self.assertEqual(capacity["invalid_reservation_count"], 1)
        self.assertFalse(capacity["capacity_confident"])
        self.assertEqual(capacity["available_bytes"], 0)

    def test_aggregate_quota_and_checkpoint_reservation_are_accounted(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 4096),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=10 * 1024,
                checkpoint_reserve_bytes=4096,
            )
            store.save({"execution_id": "quota-a", "payload": "a" * 1100})
            store.save({"execution_id": "quota-b", "payload": "b" * 1100})
            with self.assertRaisesRegex(
                execution.ExecutionQuotaError, "aggregate quota"
            ):
                store.save({"execution_id": "quota-c", "payload": "c" * 1100})

        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=4096,
                checkpoint_reserve_bytes=1024,
            )
            store.save({"execution_id": "reserved", "phases": []})
            with store.lease("reserved"):
                store.reserve_checkpoint("reserved", 512)
                capacity = store.capacity()
                self.assertEqual(capacity["active_reserved_bytes"], 512)
                with self.assertRaisesRegex(ValueError, "exceeded its reserved growth"):
                    store.save(
                        {
                            "execution_id": "reserved",
                            "phases": [],
                            "large": "x" * 800,
                        }
                    )
                store.save({"execution_id": "reserved", "phases": [], "updated": True})
                store.release_checkpoint("reserved")
                store.reserve_checkpoint("reserved", 512)
                store.save(
                    {
                        "execution_id": "reserved",
                        "phases": [],
                        "updated": True,
                        "result": "done",
                    },
                    consume_checkpoint_reservation=True,
                )
                store.release_checkpoint("reserved")
            self.assertEqual(store.capacity()["active_reserved_bytes"], 0)

            with store.lease("reserved"):
                store.reserve_checkpoint("reserved", 512)
            self.assertEqual(store.capacity()["stale_reserved_bytes"], 512)
            store.save({"execution_id": "after-stale", "phases": []})
            self.assertEqual(store.capacity()["stale_reserved_bytes"], 0)

            with store.lease("reserved"):
                with self.assertRaisesRegex(
                    execution.ExecutionQuotaError, "insufficient checkpoint headroom"
                ):
                    store.reserve_checkpoint("reserved", 3000)

            with (
                store.lease("reserved"),
                patch(
                    "ephemeral_buffer_mcp.execution.shutil.disk_usage",
                    return_value=SimpleNamespace(total=4096, used=4096, free=0),
                ),
            ):
                with self.assertRaisesRegex(
                    execution.ExecutionDiskSpaceError,
                    "filesystem has insufficient free space",
                ):
                    store.reserve_checkpoint("reserved", 512)

    def test_storage_limits_and_checkpoint_reservation_validate_inputs(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            with self.assertRaisesRegex(ValueError, "quota must be a positive integer"):
                ExecutionStore(directory, quota_bytes=0, checkpoint_reserve_bytes=1024)
            with self.assertRaisesRegex(ValueError, "at least 1,024 bytes"):
                ExecutionStore(
                    directory, quota_bytes=4096, checkpoint_reserve_bytes=512
                )
            with self.assertRaisesRegex(ValueError, "smaller than the quota"):
                ExecutionStore(
                    directory, quota_bytes=1024, checkpoint_reserve_bytes=1024
                )

            store = ExecutionStore(
                directory,
                quota_bytes=4096,
                checkpoint_reserve_bytes=1024,
            )
            with self.assertRaisesRegex(RuntimeError, "require the execution lease"):
                store.reserve_checkpoint("no-lease", 100)
            with store.lease("no-lease"):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    store.reserve_checkpoint("no-lease", True)
            store.release_checkpoint("no-reservation")

    def test_retirement_dry_run_and_archive_preserve_record_pair(self):
        manager = self.manager()
        manager.create(
            [self.phase("archive", "archive")],
            execution_id="archive-me",
            label="archive label",
        )
        record_path = manager.store._path("archive-me")
        summary_path = manager.store._summary_path("archive-me")
        expected_bytes = record_path.stat().st_size + summary_path.stat().st_size

        preview = manager.retire(["archive-me"])
        self.assertTrue(preview["dry_run"])
        self.assertEqual(preview["eligible_count"], 1)
        self.assertEqual(preview["projected_reclaimed_bytes"], expected_bytes)
        self.assertTrue(record_path.exists())
        self.assertTrue(summary_path.exists())

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "execution-records.tar"
            result = manager.retire(
                ["archive-me"],
                archive_path=str(archive_path),
                dry_run=False,
            )
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["projected_reclaimed_bytes"], expected_bytes)
            self.assertFalse(record_path.exists())
            self.assertFalse(summary_path.exists())
            self.assertEqual(archive_path.stat().st_mode & 0o777, 0o600)
            with tarfile.open(archive_path, "r") as archive:
                manifest = json.load(archive.extractfile("manifest.json"))
                names = set(archive.getnames())
            self.assertEqual(manifest["executions"][0]["execution_id"], "archive-me")
            self.assertIn(f"records/{manager.store._filename('archive-me')}", names)
            self.assertIn(
                f"records/{manager.store._filename('archive-me')[:-5]}.summary.json",
                names,
            )

    def test_retirement_refuses_active_fence_pending_and_in_directory_archives(self):
        manager = self.manager()
        manager.create([self.phase("protected", "protected")], execution_id="protected")
        with manager.store.lease("protected"):
            preview = manager.retire(["protected"])
            self.assertFalse(preview["items"][0]["eligible"])
            self.assertIn("active lease", preview["items"][0]["reason"])

        record = manager.get("protected")
        record["phases"][0]["process_fence_pending"] = True
        manager.store.save(record)
        preview = manager.retire(["protected"])
        self.assertFalse(preview["items"][0]["eligible"])
        self.assertIn("fence-pending", preview["items"][0]["reason"])

        with self.assertRaisesRegex(ValueError, "outside"):
            manager.retire(
                ["protected"],
                archive_path=str(manager.store.state_dir / "archive.tar"),
                dry_run=False,
            )

    def test_retirement_validates_ids_and_archive_destination(self):
        manager = self.manager()
        manager.create(
            [self.phase("archive", "archive")], execution_id="archive-validation"
        )
        with self.assertRaisesRegex(ValueError, "non-empty list"):
            manager.retire([])
        with self.assertRaisesRegex(ValueError, "at most"):
            manager.retire(
                [
                    f"retire-{index}"
                    for index in range(execution.MAX_EXECUTION_RETIRE_BATCH + 1)
                ]
            )
        with self.assertRaisesRegex(ValueError, "duplicates"):
            manager.retire(["archive-validation", "archive-validation"])
        with self.assertRaisesRegex(ValueError, "execution_id"):
            manager.retire([""])
        with self.assertRaisesRegex(ValueError, "boolean"):
            manager.retire(["archive-validation"], dry_run=1)
        with self.assertRaisesRegex(ValueError, "archive_path is required"):
            manager.retire(["archive-validation"], dry_run=False)

        with tempfile.TemporaryDirectory() as archive_directory:
            with self.assertRaisesRegex(ValueError, "non-empty"):
                manager.retire(["archive-validation"], archive_path="", dry_run=False)
            with self.assertRaisesRegex(ValueError, "too long"):
                manager.retire(
                    ["archive-validation"], archive_path="x" * 4097, dry_run=False
                )
            with self.assertRaisesRegex(ValueError, "already exist"):
                manager.retire(
                    ["archive-validation"],
                    archive_path=str(
                        Path(archive_directory) / "missing" / "archive.tar"
                    ),
                    dry_run=False,
                )
            existing = Path(archive_directory) / "existing.tar"
            existing.touch()
            with self.assertRaisesRegex(ValueError, "already exists"):
                manager.retire(
                    ["archive-validation"], archive_path=str(existing), dry_run=False
                )
            symlink = Path(archive_directory) / "archive-link.tar"
            try:
                symlink.symlink_to(existing)
            except OSError:
                pass
            else:
                with self.assertRaisesRegex(ValueError, "symlink"):
                    manager.retire(
                        ["archive-validation"], archive_path=str(symlink), dry_run=False
                    )
                real_parent = Path(archive_directory) / "real-parent"
                real_parent.mkdir()
                parent_link = Path(archive_directory) / "parent-link"
                parent_link.symlink_to(real_parent, target_is_directory=True)
                with self.assertRaisesRegex(ValueError, "symlink"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(parent_link / "archive.tar"),
                        dry_run=False,
                    )

            with patch("ephemeral_buffer_mcp.execution.os.access", return_value=False):
                with self.assertRaisesRegex(ValueError, "not writable"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(Path(archive_directory) / "unwritable.tar"),
                        dry_run=False,
                    )

            parent_mode = os.stat(archive_directory).st_mode & 0o777
            try:
                os.chmod(archive_directory, 0o777)
                with self.assertRaisesRegex(ValueError, "group/world writable"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(Path(archive_directory) / "unsafe.tar"),
                        dry_run=False,
                    )
            finally:
                os.chmod(archive_directory, parent_mode)

            foreign_uid = os.stat(archive_directory).st_uid + 1
            with (
                patch.object(manager.store, "_validate_state_dir", return_value=True),
                patch(
                    "ephemeral_buffer_mcp.execution.os.getuid",
                    return_value=foreign_uid,
                ),
            ):
                with self.assertRaisesRegex(ValueError, "owned by the current user"):
                    manager.retire(
                        ["archive-validation"],
                        archive_path=str(Path(archive_directory) / "foreign.tar"),
                        dry_run=False,
                    )

    def test_retirement_preview_reports_missing_and_unpaired_records(self):
        manager = self.manager()
        missing = manager.retire(["missing-record"])
        self.assertFalse(missing["items"][0]["eligible"])
        self.assertIn("missing", missing["items"][0]["reason"])

        manager.create(
            [self.phase("unpaired", "unpaired")], execution_id="unpaired-record"
        )
        manager.store._summary_path("unpaired-record").unlink()
        unpaired = manager.retire(["unpaired-record"])
        self.assertFalse(unpaired["items"][0]["eligible"])
        self.assertEqual(unpaired["projected_reclaimed_bytes"], 0)
        capacity = manager.capacity()
        self.assertEqual(capacity["unpaired_record_count"], 1)
        (manager.store.state_dir / "invalid.json").write_text(
            "not json", encoding="utf-8"
        )
        self.assertEqual(manager.capacity()["invalid_record_count"], 1)

        manager.create([self.phase("corrupt", "corrupt")], execution_id="corrupt-pair")
        manager.store._summary_path("corrupt-pair").write_text(
            "not json", encoding="utf-8"
        )
        corrupt = manager.retire(["corrupt-pair"])
        self.assertFalse(corrupt["items"][0]["eligible"])
        self.assertIn("unreadable", corrupt["items"][0]["reason"])

    def test_retirement_revalidates_races_and_leaves_sources_on_archive_failure(self):
        manager = self.manager()
        manager.create([self.phase("race", "race")], execution_id="retire-race")
        store = manager.store
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "raced.tar"
            original_writer = store._write_archive_temp

            def change_record_after_archiving(
                target, snapshots, *, source_digests=None
            ):
                temporary = original_writer(
                    target,
                    snapshots,
                    source_digests=source_digests,
                )
                record_path = snapshots[0][2]
                record_path.write_bytes(
                    record_path.read_bytes().replace(b"race", b"racy", 1)
                )
                return temporary

            with patch.object(
                store, "_write_archive_temp", side_effect=change_record_after_archiving
            ):
                with self.assertRaisesRegex(ValueError, "state changed"):
                    manager.retire(
                        ["retire-race"],
                        archive_path=str(archive_path),
                        dry_run=False,
                    )
            self.assertTrue(store._path("retire-race").exists())
            self.assertFalse(archive_path.exists())

        manager.create([self.phase("busy", "busy")], execution_id="retire-busy")
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "busy.tar"
            with patch.object(store, "lease", side_effect=ExecutionBusyError("busy")):
                refused = manager.retire(
                    ["retire-busy"],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            self.assertEqual(refused["status"], "refused")
            self.assertIn("became active", refused["reason"])
            self.assertFalse(archive_path.exists())

        manager.create(
            [self.phase("archive-failure", "archive-failure")],
            execution_id="archive-failure",
        )
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "failed.tar"
            with patch.object(
                store, "_write_archive_temp", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    manager.retire(
                        ["archive-failure"],
                        archive_path=str(archive_path),
                        dry_run=False,
                    )
            self.assertTrue(store._path("archive-failure").exists())
            self.assertFalse(archive_path.exists())

    def test_archive_temp_cleanup_when_a_source_disappears(self):
        manager = self.manager()
        manager.create(
            [self.phase("archive-temp", "archive-temp")], execution_id="archive-temp"
        )
        item, record, record_path, summary_path = manager.store._retirement_snapshot(
            "archive-temp"
        )
        record_path.unlink()
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "temporary.tar"
            with self.assertRaises(FileNotFoundError):
                manager.store._write_archive_temp(
                    archive_path,
                    [(item, record, record_path, summary_path)],
                )
            self.assertEqual(
                list(Path(archive_directory).glob(".ephemeral-executions-archive-*")),
                [],
            )

    def test_managed_file_inventory_handles_disappearing_and_unmanaged_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = ExecutionStore(Path(directory) / "missing")
            self.assertEqual(missing._managed_file_sizes(), (0, 0, 0, 0))
            missing._cleanup_temporary_files_locked()

            missing.state_dir.mkdir(mode=0o700)
            state_dir = missing.state_dir
            (state_dir / "record.json").write_bytes(b"rec")
            (state_dir / "record.summary.json").write_bytes(b"sum!")
            (state_dir / "tmp-crash-leftover").write_bytes(b"temp")
            (state_dir / "readme.txt").write_bytes(b"ignored")
            vanished = state_dir / "vanished.json"
            vanished.write_bytes(b"gone")
            original_stat = Path.stat
            vanished_stat_calls = 0

            def stat_with_disappearing_file(path, *args, **kwargs):
                nonlocal vanished_stat_calls
                if path == vanished:
                    vanished_stat_calls += 1
                    if vanished_stat_calls > 1:
                        raise FileNotFoundError(path)
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", stat_with_disappearing_file):
                self.assertEqual(missing._managed_file_sizes(), (3, 4, 1, 4))

            (state_dir / "not-a-record.json").mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                missing._managed_file_sizes()

    def test_save_and_checkpoint_reservation_clean_temporary_files_before_quota_checks(
        self,
    ):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=8192,
                checkpoint_reserve_bytes=1024,
            )
            store._ensure_state_dir()
            save_leftover = store.state_dir / "tmp-save-leftover"
            save_leftover.write_bytes(b"x" * 10000)

            store.save({"execution_id": "cleanup-before-save", "phases": []})
            self.assertFalse(save_leftover.exists())
            self.assertEqual(store.capacity()["temporary_file_bytes"], 0)

            reserve_leftover = store.state_dir / "tmp-reservation-leftover"
            reserve_leftover.write_bytes(b"y" * 10000)
            with store.lease("cleanup-before-save"):
                store.reserve_checkpoint("cleanup-before-save", 64)
                self.assertFalse(reserve_leftover.exists())
                self.assertEqual(store.capacity()["active_reserved_bytes"], 64)
                store.release_checkpoint("cleanup-before-save")

    def test_temporary_cleanup_preserves_and_accounts_symlinks_and_directories(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            store._ensure_state_dir()
            state_dir = store.state_dir
            temporary = state_dir / "tmp-regular"
            temporary.write_bytes(b"remove me")
            temporary_directory = state_dir / "tmp-directory"
            temporary_directory.mkdir()
            directory_bytes = temporary_directory.stat(follow_symlinks=False).st_size
            target = state_dir / "ordinary-target"
            target.write_bytes(b"target")
            temporary_symlink = state_dir / "tmp-symlink"
            try:
                temporary_symlink.symlink_to(target)
            except OSError:
                self.skipTest("symlinks are unavailable on this platform")
            symlink_bytes = temporary_symlink.stat(follow_symlinks=False).st_size
            ordinary_entry = state_dir / "notes.txt"
            ordinary_entry.write_bytes(b"keep")

            with store._record_lease():
                store._cleanup_temporary_files_locked()

            self.assertFalse(temporary.exists())
            self.assertTrue(temporary_directory.is_dir())
            self.assertTrue(temporary_symlink.is_symlink())
            self.assertTrue(target.exists())
            self.assertTrue(ordinary_entry.exists())
            expected_temporary_bytes = directory_bytes + symlink_bytes
            self.assertEqual(store._managed_file_sizes()[3], expected_temporary_bytes)
            capacity = store.capacity()
            self.assertEqual(capacity["temporary_file_bytes"], expected_temporary_bytes)
            self.assertEqual(capacity["symlink_count"], 1)

    def test_temporary_cleanup_failure_remains_in_quota_accounting(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 1024),
        ):
            store = ExecutionStore(
                directory,
                quota_bytes=4096,
                checkpoint_reserve_bytes=1024,
            )
            store._ensure_state_dir()
            leftover = store.state_dir / "tmp-unremovable"
            leftover.write_bytes(b"x" * 3500)
            original_unlink = Path.unlink

            def fail_temporary_unlink(path, *args, **kwargs):
                if path == leftover:
                    raise PermissionError("temporary cleanup denied")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_temporary_unlink):
                with self.assertRaisesRegex(
                    execution.ExecutionQuotaError, "aggregate quota"
                ):
                    store.save({"execution_id": "cleanup-failed", "phases": []})

            self.assertTrue(leftover.exists())
            self.assertEqual(store._managed_file_sizes()[3], 3500)
            self.assertEqual(store.capacity()["temporary_file_bytes"], 3500)

    def test_temporary_cleanup_handles_entries_disappearing_during_scan(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            store._ensure_state_dir()
            stat_leftover = store.state_dir / "tmp-stat-race"
            stat_leftover.write_bytes(b"remains after stat race")
            original_stat = Path.stat

            def disappear_during_stat(path, *args, **kwargs):
                if path == stat_leftover:
                    raise FileNotFoundError(path)
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", disappear_during_stat):
                with store._record_lease():
                    store._cleanup_temporary_files_locked()
            self.assertTrue(stat_leftover.exists())

            unlink_leftover = store.state_dir / "tmp-unlink-race"
            unlink_leftover.write_bytes(b"removed by another writer")
            original_unlink = Path.unlink

            def disappear_during_unlink(path, *args, **kwargs):
                if path == unlink_leftover:
                    original_unlink(path, *args, **kwargs)
                    raise FileNotFoundError(path)
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", disappear_during_unlink):
                with store._record_lease():
                    store._cleanup_temporary_files_locked()
            self.assertFalse(unlink_leftover.exists())

    def test_temporary_cleanup_waits_for_shared_record_lock(self):
        if execution.fcntl is None:
            self.skipTest("shared record locking is unavailable on this platform")
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            store._ensure_state_dir()
            leftover = store.state_dir / "tmp-locked-writer"
            leftover.write_bytes(b"preserve until writer lock is available")
            cleanup_entered = threading.Event()
            writer_lock_attempted = threading.Event()
            writer_done = threading.Event()
            writer_errors = []
            original_cleanup = store._cleanup_temporary_files_locked
            original_flock = execution.fcntl.flock
            writer = None

            def track_cleanup():
                cleanup_entered.set()
                original_cleanup()

            def write_record():
                try:
                    store.save({"execution_id": "lock-cleanup", "phases": []})
                except BaseException as exc:
                    writer_errors.append(exc)
                finally:
                    writer_done.set()

            def observe_writer_lock_attempt(fd, operation):
                if (
                    writer is not None
                    and threading.current_thread() is writer
                    and operation == execution.fcntl.LOCK_EX
                ):
                    writer_lock_attempted.set()
                return original_flock(fd, operation)

            with (
                patch.object(
                    execution.fcntl, "flock", side_effect=observe_writer_lock_attempt
                ),
                patch.object(
                    store,
                    "_cleanup_temporary_files_locked",
                    side_effect=track_cleanup,
                ),
            ):
                with store._record_lease():
                    writer = threading.Thread(target=write_record, daemon=True)
                    writer.start()
                    attempted_lock = writer_lock_attempted.wait(30)
                    cleanup_ran_while_locked = cleanup_entered.is_set()
                    leftover_remained_while_locked = leftover.exists()

                writer.join(timeout=30)

            self.assertTrue(
                attempted_lock, "writer did not attempt the exclusive record lock"
            )
            self.assertFalse(cleanup_ran_while_locked)
            self.assertTrue(leftover_remained_while_locked)
            self.assertFalse(writer.is_alive())
            self.assertTrue(writer_done.is_set())
            self.assertTrue(cleanup_entered.is_set())
            self.assertFalse(leftover.exists())
            self.assertEqual(writer_errors, [])

    def test_reservation_scans_and_checkpoint_cleanup_handle_races(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(Path(directory) / "state")
            self.assertEqual(store._reservation_entries(), [])
            store.state_dir.mkdir(mode=0o700)

            fifo = store.state_dir / ".checkpoint-fifo.json"
            try:
                os.mkfifo(fifo)
            except (AttributeError, OSError):
                self.skipTest("FIFO creation is unavailable on this platform")
            fifo_entries = store._reservation_entries()
            self.assertEqual(len(fifo_entries), 1)
            self.assertTrue(fifo_entries[0]["invalid"])
            fifo.unlink()

            execution_id = "reservation-scan"
            reservation = store._reservation_path(execution_id)
            reservation.write_text(
                json.dumps({"execution_id": execution_id, "reserved_bytes": 9}),
                encoding="utf-8",
            )
            with patch(
                "ephemeral_buffer_mcp.execution.stat.S_ISREG", side_effect=[True, False]
            ):
                scanned = store._reservation_entries()
            self.assertTrue(scanned[0]["invalid"])
            reservation.write_text(
                json.dumps({"execution_id": "different-id", "reserved_bytes": 9}),
                encoding="utf-8",
            )
            self.assertTrue(store._reservation_entries()[0]["invalid"])
            reservation.unlink()

            store._write_reservation_locked("stale-reservation", 11)
            stale_path = store._reservation_path("stale-reservation")
            original_unlink = Path.unlink

            def stale_reservation_disappears(path, *args, **kwargs):
                if path == stale_path:
                    raise FileNotFoundError(path)
                return original_unlink(path, *args, **kwargs)

            with (
                patch.object(store, "is_locked", return_value=False),
                patch.object(Path, "unlink", stale_reservation_disappears),
            ):
                self.assertEqual(
                    store._reserved_checkpoint_bytes_locked(clean_stale=True), 0
                )

            store._write_reservation_locked("counted-reservation", 37)
            self.assertEqual(
                store._reserved_checkpoint_bytes_locked(
                    exclude_execution_id="stale-reservation"
                ),
                37,
            )

            store._write_reservation_locked("own-stale-reservation", 17)
            store.save({"execution_id": "own-stale-reservation", "phases": []})
            self.assertFalse(store._reservation_path("own-stale-reservation").exists())

            replacement_failure = store._reservation_path("replace-failure")
            with patch(
                "ephemeral_buffer_mcp.execution.os.replace",
                side_effect=OSError("replace failed"),
            ):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    store._write_reservation_locked("replace-failure", 1)
            self.assertFalse(replacement_failure.exists())
            self.assertEqual(list(store.state_dir.glob("tmp*")), [])

    def test_consumed_reservation_disappearing_during_unlink_is_ignored(self):
        with tempfile.TemporaryDirectory() as directory:
            store = ExecutionStore(directory)
            execution_id = "consume-race"
            store.save({"execution_id": execution_id, "phases": []})
            with store.lease(execution_id):
                store.reserve_checkpoint(execution_id, 256)
                reservation = store._reservation_path(execution_id)
                original_unlink = Path.unlink

                def consume_reservation_race(path, *args, **kwargs):
                    if path == reservation:
                        original_unlink(path, *args, **kwargs)
                        raise FileNotFoundError(path)
                    return original_unlink(path, *args, **kwargs)

                with patch.object(Path, "unlink", consume_reservation_race):
                    store.save(
                        {"execution_id": execution_id, "phases": [], "saved": True},
                        consume_checkpoint_reservation=True,
                    )
            self.assertFalse(reservation.exists())

    def test_capacity_skips_vanished_nonregular_and_temporary_entries(self):
        manager = self.manager()
        manager.create(
            [self.phase("capacity-race", "capacity-race")], execution_id="capacity-race"
        )
        state_dir = manager.store.state_dir
        (state_dir / "not-a-file").mkdir()
        (state_dir / ".diagnostic-note").write_bytes(b"hidden")
        (state_dir / "tmp-orphan").write_bytes(b"orphan")
        (state_dir / "mismatched.json").write_text(
            json.dumps({"execution_id": "wrong-id", "phases": []}), encoding="utf-8"
        )
        vanished = state_dir / "vanished-during-scan.json"
        vanished.write_text("{}", encoding="utf-8")
        manager.store._write_reservation_locked("uncertain-reservation", 73)
        original_stat = Path.stat

        def stat_with_disappearing_file(path, *args, **kwargs):
            if path == vanished:
                raise FileNotFoundError(path)
            return original_stat(path, *args, **kwargs)

        with (
            patch.object(Path, "stat", stat_with_disappearing_file),
            patch.object(
                manager.store,
                "is_locked",
                side_effect=OSError("lease state unavailable"),
            ),
        ):
            capacity = manager.capacity()

        self.assertEqual(capacity["temporary_file_bytes"], len(b"orphan"))
        self.assertTrue((state_dir / "tmp-orphan").exists())
        self.assertEqual(capacity["other_file_bytes"], len(b"hidden"))
        self.assertGreaterEqual(capacity["invalid_record_count"], 1)
        self.assertGreaterEqual(capacity["uncertain_lock_count"], 1)
        self.assertFalse(capacity["capacity_confident"])

    def test_retirement_snapshot_normalizes_metadata_and_rejects_bad_state(self):
        manager = self.manager()
        store = manager.store
        store._ensure_state_dir()

        invalid_phases_id = "retirement-invalid-phases"
        phases_path = store._path(invalid_phases_id)
        phases_path.write_text(
            json.dumps({"execution_id": invalid_phases_id, "phases": None}),
            encoding="utf-8",
        )
        store._summary_path(invalid_phases_id).write_text("{}", encoding="utf-8")
        invalid_phases = store._retirement_snapshot(invalid_phases_id)[0]
        self.assertIn("ValueError", invalid_phases["reason"])

        invalid_summary_id = "retirement-invalid-summary"
        manager.create(
            [self.phase("summary", "summary")], execution_id=invalid_summary_id
        )
        store._summary_path(invalid_summary_id).write_text("[]", encoding="utf-8")
        invalid_summary = store._retirement_snapshot(invalid_summary_id)[0]
        self.assertIn("unreadable", invalid_summary["reason"])

        metadata_id = "retirement-metadata"
        manager.create([self.phase("metadata", "metadata")], execution_id=metadata_id)
        metadata, *_ = store._retirement_snapshot(metadata_id)
        self.assertEqual(metadata["execution_status"], "pending")
        self.assertEqual(metadata["label"], metadata_id)
        self.assertIsInstance(metadata["updated_at"], str)

        with patch.object(store, "is_locked", side_effect=OSError("uncertain lease")):
            uncertain = store._retirement_snapshot(metadata_id)[0]
        self.assertIn("lease state is uncertain", uncertain["reason"])

    def test_retirement_refusal_revalidation_and_removal_failures(self):
        manager = self.manager()
        store = manager.store
        with tempfile.TemporaryDirectory() as archive_directory:
            archive_root = Path(archive_directory)

            manager.create(
                [self.phase("fenced", "fenced")], execution_id="retire-fenced"
            )
            fenced = manager.get("retire-fenced")
            fenced["phases"][0]["process_fence_pending"] = True
            store.save(fenced)
            refused = manager.retire(
                ["retire-fenced"],
                archive_path=str(archive_root / "fenced.tar"),
                dry_run=False,
            )
            self.assertEqual(refused["status"], "refused")

            refresh_id = "retire-refresh"
            manager.create([self.phase("refresh", "refresh")], execution_id=refresh_id)
            original_snapshot = store._retirement_snapshot
            snapshot_calls = 0

            def become_fence_pending(execution_id, *, ignore_active_lease=False):
                nonlocal snapshot_calls
                snapshot_calls += 1
                if snapshot_calls == 2:
                    record = store._read_record(execution_id)
                    record["phases"][0]["process_fence_pending"] = True
                    store.save(record)
                return original_snapshot(
                    execution_id, ignore_active_lease=ignore_active_lease
                )

            with patch.object(
                store, "_retirement_snapshot", side_effect=become_fence_pending
            ):
                changed = manager.retire(
                    [refresh_id],
                    archive_path=str(archive_root / "refresh.tar"),
                    dry_run=False,
                )
            self.assertEqual(changed["status"], "refused")
            self.assertIn("no longer eligible", changed["reason"])

            nonregular_id = "retire-nonregular-reservation"
            manager.create(
                [self.phase("reservation", "reservation")], execution_id=nonregular_id
            )
            store._reservation_path(nonregular_id).mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                manager.retire(
                    [nonregular_id],
                    archive_path=str(archive_root / "nonregular.tar"),
                    dry_run=False,
                )
            self.assertTrue(store._path(nonregular_id).exists())
            store._reservation_path(nonregular_id).rmdir()

            unlink_id = "retire-record-unlink-failure"
            manager.create([self.phase("unlink", "unlink")], execution_id=unlink_id)
            record_path = store._path(unlink_id)
            original_unlink = Path.unlink

            def fail_record_unlink(path, *args, **kwargs):
                if path == record_path:
                    raise PermissionError("record removal denied")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_record_unlink):
                removal = manager.retire(
                    [unlink_id],
                    archive_path=str(archive_root / "unlink.tar"),
                    dry_run=False,
                )
            self.assertEqual(removal["status"], "partial")
            self.assertEqual(removal["retired_count"], 0)
            self.assertTrue(record_path.exists())

            reservation_id = "retire-reservation-unlink-failure"
            manager.create(
                [self.phase("reservation-remove", "reservation-remove")],
                execution_id=reservation_id,
            )
            reservation_path = store._reservation_path(reservation_id)
            store._write_reservation_locked(reservation_id, 32)

            def fail_reservation_unlink(path, *args, **kwargs):
                if path == reservation_path:
                    raise PermissionError("reservation removal denied")
                return original_unlink(path, *args, **kwargs)

            with patch.object(Path, "unlink", fail_reservation_unlink):
                reservation_removal = manager.retire(
                    [reservation_id],
                    archive_path=str(archive_root / "reservation.tar"),
                    dry_run=False,
                )
            self.assertEqual(reservation_removal["status"], "partial")
            self.assertEqual(reservation_removal["retired_count"], 1)
            self.assertTrue(reservation_path.exists())

            fsync_id = "retire-directory-fsync-failure"
            manager.create([self.phase("fsync", "fsync")], execution_id=fsync_id)
            original_fsync_directory = store._fsync_directory

            def fail_state_directory_fsync(path):
                if path == store.state_dir:
                    raise OSError("state directory fsync failed")
                return original_fsync_directory(path)

            with patch.object(
                store, "_fsync_directory", side_effect=fail_state_directory_fsync
            ):
                with self.assertRaisesRegex(OSError, "state directory fsync failed"):
                    manager.retire(
                        [fsync_id],
                        archive_path=str(archive_root / "fsync.tar"),
                        dry_run=False,
                    )
            self.assertTrue(store._path(fsync_id).exists())
            self.assertTrue(store._retirement_journal_path(fsync_id).exists())

    def test_manual_recovery_archive_and_capacity_after_removing_fenced_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state_dir = root / "state"
            protected_dir = root / "protected"
            protected_dir.mkdir(mode=0o700)
            store = ExecutionStore(state_dir)
            manager = PhaseExecutionManager(state_dir, command_runner=Runner())
            execution_id = "manual-fenced-recovery"
            manager.create([self.phase("fenced", "fenced")], execution_id=execution_id)
            record = store._read_record(execution_id)
            record["phases"][0]["status"] = "started"
            record["phases"][0]["attempts"] = 1
            record["phases"][0]["output_generation"] = 1
            record["phases"][0]["process_fence_pending"] = True
            manager._refresh_overall_status(record)
            store.save(record)
            unreadable_reservation = state_dir / ".checkpoint-unreadable.json"
            unreadable_reservation.write_text("not json", encoding="utf-8")

            before = store.capacity()
            self.assertEqual(before["fence_pending_record_count"], 1)
            self.assertEqual(before["invalid_reservation_count"], 1)
            with tempfile.TemporaryDirectory() as archive_parent:
                refused = manager.retire(
                    [execution_id],
                    archive_path=str(Path(archive_parent) / "refused.tar"),
                    dry_run=False,
                )
            self.assertEqual(refused["status"], "refused")

            archive_path = protected_dir / "execution-state.tar"
            with tarfile.open(archive_path, "w") as archive:
                archive.add(state_dir, arcname="state")
            archive_path.chmod(0o600)
            with tarfile.open(archive_path, "r") as archive:
                archived_names = set(archive.getnames())
            self.assertIn(f"state/{store._path(execution_id).name}", archived_names)
            self.assertIn(
                f"state/{store._summary_path(execution_id).name}", archived_names
            )
            self.assertIn(f"state/{unreadable_reservation.name}", archived_names)
            self.assertNotEqual(archive_path.parent, state_dir)
            self.assertEqual(archive_path.stat().st_mode & 0o777, 0o600)

            store._summary_path(execution_id).unlink()
            store._path(execution_id).unlink()
            unreadable_reservation.unlink()

            restarted = ExecutionStore(state_dir)
            after = restarted.capacity()
            self.assertEqual(after["invalid_reservation_count"], 0)
            self.assertEqual(after["invalid_record_count"], 0)
            self.assertEqual(after["unpaired_record_count"], 0)
            self.assertEqual(after["unpaired_summary_count"], 0)
            self.assertGreater(after["available_bytes"], before["available_bytes"])

    def test_retirement_archive_temp_cleanup_tolerates_missing_temp_files(self):
        manager = self.manager()
        store = manager.store
        manager.create(
            [self.phase("archive-temp-race", "archive-temp-race")],
            execution_id="archive-temp-race",
        )
        item, metadata, record_path, summary_path = store._retirement_snapshot(
            "archive-temp-race"
        )
        record_path.unlink()
        original_unlink = Path.unlink

        def archive_temp_disappears(path, *args, **kwargs):
            if path.name.startswith(".ephemeral-executions-archive-"):
                original_unlink(path, *args, **kwargs)
                raise FileNotFoundError(path)
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            with patch.object(Path, "unlink", archive_temp_disappears):
                with self.assertRaises(FileNotFoundError):
                    store._write_archive_temp(
                        Path(archive_directory) / "missing-source.tar",
                        [(item, metadata, record_path, summary_path)],
                    )

            manager.create(
                [self.phase("retire-temp-race", "retire-temp-race")],
                execution_id="retire-temp-race",
            )
            original_writer = store._write_archive_temp
            temporary_archives = []

            def remember_archive_temp(*args, **kwargs):
                temporary = original_writer(*args, **kwargs)
                temporary_archives.append(temporary)
                return temporary

            def final_archive_temp_disappears(path, *args, **kwargs):
                if temporary_archives and path == temporary_archives[0]:
                    original_unlink(path, *args, **kwargs)
                    raise FileNotFoundError(path)
                return original_unlink(path, *args, **kwargs)

            with (
                patch.object(
                    store, "_write_archive_temp", side_effect=remember_archive_temp
                ),
                patch.object(
                    store, "_file_digest", side_effect=OSError("digest failed")
                ),
                patch.object(Path, "unlink", final_archive_temp_disappears),
            ):
                with self.assertRaisesRegex(OSError, "digest failed"):
                    manager.retire(
                        ["retire-temp-race"],
                        archive_path=str(Path(archive_directory) / "retire-temp.tar"),
                        dry_run=False,
                    )

    def test_retirement_journal_allows_cleanup_retry_after_partial_removal(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-retry"
        manager.create([self.phase("retry", "retry")], execution_id=execution_id)
        record_path = store._path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "retirement-journal.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["retired_count"], 0)
            self.assertTrue(archive_path.is_file())
            self.assertTrue(record_path.exists())
            self.assertTrue(journal_path.exists())

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        self.assertEqual(retried["status"], "ok")
        self.assertEqual(retried["retired_count"], 1)
        self.assertFalse(record_path.exists())
        self.assertFalse(store._summary_path(execution_id).exists())
        self.assertFalse(journal_path.exists())

    def test_pending_retirement_retry_rejects_digest_mismatch(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-digest-mismatch"
        manager.create([self.phase("digest", "digest")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "digest-mismatch.tar"
            partial = self.partial_retirement(manager, execution_id, archive_path)
            self.assertEqual(partial["status"], "partial")

            journal_path = store._retirement_journal_path(execution_id)
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            journal["archive"]["digest"] = "0" * 64
            journal_path.write_text(json.dumps(journal), encoding="utf-8")

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        item = retried["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive digest does not match")
        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_pending_retirement_retry_rejects_truncated_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-truncated-archive"
        manager.create([self.phase("truncate", "truncate")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "truncated.tar"
            partial = self.partial_retirement(manager, execution_id, archive_path)
            self.assertEqual(partial["status"], "partial")

            original_bytes = archive_path.read_bytes()
            archive_path.write_bytes(original_bytes[: max(1, len(original_bytes) // 2)])

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        item = retried["items"][0]
        self.assertFalse(item["eligible"])
        self.assertIn(
            item["reason"],
            (
                "retirement archive digest does not match",
                "retirement archive size does not match",
                "retirement archive is unreadable: ReadError",
            ),
        )
        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_pending_retirement_retry_rejects_wrong_expected_members(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-wrong-members"
        manager.create([self.phase("members", "members")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "wrong-members.tar"
            partial = self.partial_retirement(manager, execution_id, archive_path)
            self.assertEqual(partial["status"], "partial")

            journal_path = store._retirement_journal_path(execution_id)
            journal = json.loads(journal_path.read_text(encoding="utf-8"))
            journal["archive"]["members"] = {
                "unexpected.txt": next(iter(journal["archive"]["members"].values()))
            }
            journal_path.write_text(json.dumps(journal), encoding="utf-8")

            retried = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

        item = retried["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive members do not match")
        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_pending_retirement_retry_rejects_size_and_member_mismatches(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-member-metadata"
        manager.create(
            [self.phase("member-metadata", "member-metadata")],
            execution_id=execution_id,
        )

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "member-metadata.tar"
            self.partial_retirement(manager, execution_id, archive_path)
            journal_path = store._retirement_journal_path(execution_id)

            for field, expected_reason in (
                ("size", "retirement archive size does not match"),
                ("digest", "retirement archive member does not match"),
            ):
                with self.subTest(field=field):
                    journal = json.loads(journal_path.read_text(encoding="utf-8"))
                    journal["archive"]["size"] = store._archive_metadata(archive_path)[
                        "size"
                    ]
                    if field == "size":
                        journal["archive"]["size"] += 1
                    else:
                        member = next(iter(journal["archive"]["members"].values()))
                        member["digest"] = "0" * 64
                    journal_path.write_text(json.dumps(journal), encoding="utf-8")

                    retried = manager.retire(
                        [execution_id],
                        archive_path=str(archive_path),
                        dry_run=False,
                    )

                    item = retried["items"][0]
                    self.assertFalse(item["eligible"])
                    self.assertEqual(item["reason"], expected_reason)

        self.assertTrue(store._path(execution_id).exists())
        self.assertTrue(store._retirement_journal_path(execution_id).exists())

    def test_retirement_journal_rejects_invalid_archive_metadata(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-invalid-archive-metadata"
        manager.create(
            [self.phase("invalid-metadata", "invalid-metadata")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)
        journal_path.write_text(
            json.dumps(
                {
                    "archive_path": "/tmp/archive.tar",
                    "execution_id": execution_id,
                    "archive": None,
                }
            ),
            encoding="utf-8",
        )

        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])

    def test_archive_metadata_validation_rejects_invalid_shapes(self):
        with self.assertRaisesRegex(ValueError, "archive metadata is invalid"):
            ExecutionStore._validate_archive_metadata(
                {"digest": "0" * 64, "size": 0, "members": {}}
            )
        with self.assertRaisesRegex(ValueError, "archive member metadata is invalid"):
            ExecutionStore._validate_archive_metadata(
                {
                    "digest": "0" * 64,
                    "size": 1,
                    "members": {
                        "member": {"digest": "invalid", "size": 1},
                    },
                }
            )

    def test_archive_metadata_rejects_nonregular_and_racing_descriptors(self):
        manager = self.manager()
        store = manager.store

        with tempfile.TemporaryDirectory() as archive_directory:
            directory = Path(archive_directory) / "directory"
            directory.mkdir()
            archive_path = self.pending_archive(Path(archive_directory) / "archive.tar")

            with self.assertRaisesRegex(ValueError, "not a regular file"):
                store._archive_metadata(directory)

            directory_descriptor = os.open(directory, os.O_RDONLY)
            with patch.object(execution.os, "open", return_value=directory_descriptor):
                with self.assertRaisesRegex(ValueError, "not a regular file"):
                    store._archive_metadata(archive_path)

            changed_descriptor = SimpleNamespace(
                st_mode=execution.stat.S_IFREG,
                st_size=archive_path.stat().st_size + 1,
            )
            with patch.object(execution.os, "fstat", return_value=changed_descriptor):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive changed while being read"
                ):
                    store._archive_metadata(archive_path)

    def test_archive_metadata_rejects_invalid_members(self):
        manager = self.manager()
        store = manager.store

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "archive.tar"
            directory_archive = Path(archive_directory) / "directory.tar"
            duplicate_archive = Path(archive_directory) / "duplicate.tar"

            self.pending_archive(archive_path)
            with tarfile.open(directory_archive, "w") as archive:
                info = tarfile.TarInfo("directory")
                info.type = tarfile.DIRTYPE
                archive.addfile(info)
            with tarfile.open(duplicate_archive, "w") as archive:
                for _ in range(2):
                    info = tarfile.TarInfo("member.txt")
                    info.size = 1
                    archive.addfile(info, io.BytesIO(b"x"))

            with self.assertRaisesRegex(
                ValueError, "retirement archive member is not a file"
            ):
                store._archive_metadata(directory_archive)
            with self.assertRaisesRegex(
                ValueError, "retirement archive member is duplicated"
            ):
                store._archive_metadata(duplicate_archive)
            with patch.object(tarfile.TarFile, "extractfile", return_value=None):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive member is unreadable"
                ):
                    store._archive_metadata(archive_path)
            with patch.object(
                tarfile.TarFile, "extractfile", return_value=io.BytesIO(b"")
            ):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive member is truncated"
                ):
                    store._archive_metadata(archive_path)

            opened_descriptors = []

            def short_stream(descriptor, *args, **kwargs):
                opened_descriptors.append(descriptor)
                return io.BytesIO(b"short")

            with patch.object(execution.os, "fdopen", side_effect=short_stream):
                with self.assertRaisesRegex(
                    ValueError, "retirement archive changed while being read"
                ):
                    store._archive_metadata(archive_path)
            for descriptor in opened_descriptors:
                os.close(descriptor)

    def test_pending_retirement_snapshot_rejects_legacy_journal_without_metadata(self):
        manager = self.manager()
        store = manager.store
        execution_id = "legacy-pending-retirement-without-metadata"
        manager.create([self.phase("legacy", "legacy")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "legacy.tar"
            archive_path.touch()
            store._write_retirement_journal(execution_id, archive_path)

            preview = manager.retire([execution_id])

        item = preview["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(
            item["reason"], "retirement journal lacks archive integrity metadata"
        )

    def test_resume_is_refused_while_retirement_is_pending(self):
        manager = self.manager()
        store = manager.store
        execution_id = "resume-pending-retirement"
        manager.create([self.phase("pending", "pending")], execution_id=execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "pending-retirement.tar"
            archive_path.touch()
            store._write_retirement_journal(execution_id, archive_path)

            with self.assertRaisesRegex(ValueError, "pending retirement"):
                manager.resume(execution_id)
            with self.assertRaisesRegex(ValueError, "pending retirement"):
                manager.resume_background(execution_id)

    def test_mixed_retirement_preserves_pending_cleanup_on_archive_failure(self):
        manager = self.manager()
        store = manager.store
        pending_id = "mixed-retirement-pending"
        normal_id = "mixed-retirement-normal"
        manager.create([self.phase("pending", "pending")], execution_id=pending_id)
        manager.create([self.phase("normal", "normal")], execution_id=normal_id)
        with store.lease(pending_id):
            store.reserve_checkpoint(pending_id, 1024)
        pending_record = store._path(pending_id)
        pending_summary = store._summary_path(pending_id)
        pending_reservation = store._reservation_path(pending_id)
        pending_journal = store._retirement_journal_path(pending_id)
        normal_record = store._path(normal_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            pending_archive = Path(archive_directory) / "pending.tar"
            self.pending_archive(pending_archive)
            normal_archive = Path(archive_directory) / "normal.tar"
            store._write_retirement_journal(
                pending_id,
                pending_archive,
                archive_metadata=store._archive_metadata(pending_archive),
            )

            with patch.object(
                store, "_write_archive_temp", side_effect=OSError("disk full")
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    manager.retire(
                        [pending_id, normal_id],
                        archive_path=str(normal_archive),
                        dry_run=False,
                    )

            self.assertTrue(pending_record.exists())
            self.assertTrue(pending_summary.exists())
            self.assertTrue(pending_reservation.exists())
            self.assertTrue(pending_journal.exists())
            self.assertTrue(normal_record.exists())
            self.assertFalse(normal_archive.exists())

            completed = manager.retire(
                [pending_id, normal_id],
                archive_path=str(normal_archive),
                dry_run=False,
            )
            self.assertTrue(normal_archive.exists())

        self.assertEqual(completed["status"], "ok")
        self.assertEqual(completed["retired_count"], 2)
        retired = {item["execution_id"]: item for item in completed["retired"]}
        self.assertEqual(retired[pending_id]["archive_path"], str(pending_archive))
        self.assertIs(retired[pending_id]["pending_retirement"], True)
        self.assertEqual(retired[normal_id]["archive_path"], str(normal_archive))
        self.assertIs(retired[normal_id]["pending_retirement"], False)
        self.assertEqual(completed["archive_path"], str(normal_archive))
        self.assertFalse(pending_record.exists())
        self.assertFalse(pending_summary.exists())
        self.assertFalse(pending_reservation.exists())
        self.assertFalse(pending_journal.exists())
        self.assertFalse(normal_record.exists())

    def test_pending_retirement_reports_each_archive(self):
        manager = self.manager()
        store = manager.store
        first_id = "pending-retirement-first-archive"
        second_id = "pending-retirement-second-archive"
        manager.create([self.phase("first", "first")], execution_id=first_id)
        manager.create([self.phase("second", "second")], execution_id=second_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            first_archive = Path(archive_directory) / "first.tar"
            second_archive = Path(archive_directory) / "second.tar"
            requested_archive = Path(archive_directory) / "requested.tar"
            self.pending_archive(first_archive)
            self.pending_archive(second_archive)
            store._write_retirement_journal(
                first_id,
                first_archive,
                archive_metadata=store._archive_metadata(first_archive),
            )
            store._write_retirement_journal(
                second_id,
                second_archive,
                archive_metadata=store._archive_metadata(second_archive),
            )

            completed = manager.retire(
                [first_id, second_id],
                archive_path=str(requested_archive),
                dry_run=False,
            )

        retired = {item["execution_id"]: item for item in completed["retired"]}
        self.assertEqual(completed["status"], "ok")
        self.assertEqual(completed["retired_count"], 2)
        self.assertEqual(retired[first_id]["archive_path"], str(first_archive))
        self.assertIs(retired[first_id]["pending_retirement"], True)
        self.assertEqual(retired[second_id]["archive_path"], str(second_archive))
        self.assertIs(retired[second_id]["pending_retirement"], True)
        self.assertEqual(completed["archive_path"], str(first_archive))

    def test_pending_retirement_blocks_execution_id_reuse_until_retry_completes(self):
        manager = self.manager()
        store = manager.store
        execution_id = "pending-retirement-id-reuse"
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "pending-id-reuse.tar"
            self.pending_archive(archive_path)
            store._write_retirement_journal(
                execution_id,
                archive_path,
                archive_metadata=store._archive_metadata(archive_path),
            )

            with self.assertRaisesRegex(
                ValueError, "pending retirement and cannot be recreated"
            ):
                manager.create(
                    [self.phase("recreated", "recreated")],
                    execution_id=execution_id,
                )

            self.assertFalse(record_path.exists())
            self.assertFalse(summary_path.exists())

            retry = manager.retire(
                [execution_id],
                archive_path=str(archive_path),
                dry_run=False,
            )

            self.assertEqual(retry["status"], "ok")
            self.assertEqual(retry["retired_count"], 1)
            self.assertFalse(store._retirement_journal_path(execution_id).exists())

        recreated = manager.create(
            [self.phase("recreated", "recreated")],
            execution_id=execution_id,
        )
        self.assertEqual(recreated["execution_id"], execution_id)
        self.assertTrue(record_path.exists())
        self.assertTrue(summary_path.exists())

    def test_pending_retirement_snapshot_handles_legacy_journals_and_invalid_state(
        self,
    ):
        manager = self.manager()
        store = manager.store
        execution_id = "legacy-pending-retirement"
        manager.create(
            [self.phase("legacy-pending", "legacy-pending")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "legacy-pending.tar"
            archive_path.touch()
            store._write_retirement_journal(execution_id, archive_path)

            preview = manager.retire([execution_id])
            item = preview["items"][0]
            self.assertFalse(item["eligible"])
            self.assertEqual(
                item["reason"], "retirement journal lacks archive integrity metadata"
            )
            self.assertEqual(item["record_bytes"], record_path.stat().st_size)
            self.assertEqual(item["summary_bytes"], summary_path.stat().st_size)

            summary_path.unlink()
            summary_path.mkdir()
            refused = manager.retire([execution_id])

        item = refused["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(
            item["reason"], "pending retirement state is unreadable: ValueError"
        )

    def test_retirement_retry_cleans_reservation_and_reports_original_bytes(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-reservation-retry"
        manager.create(
            [self.phase("reservation-retry", "reservation-retry")],
            execution_id=execution_id,
        )
        with store.lease(execution_id):
            store.reserve_checkpoint(execution_id, 1024)
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)
        reservation = store._reservation_path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_record_bytes = record_path.stat().st_size
        original_summary_bytes = summary_path.stat().st_size
        original_remove_reservation = store._remove_checkpoint_reservation
        reservation_removals = 0

        def fail_reservation_removal(active_id):
            nonlocal reservation_removals
            reservation_removals += 1
            if reservation_removals <= 2:
                raise PermissionError("reservation removal denied")
            return original_remove_reservation(active_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "reservation-retry.tar"
            with patch.object(
                store,
                "_remove_checkpoint_reservation",
                side_effect=fail_reservation_removal,
            ):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

                self.assertEqual(partial["status"], "partial")
                self.assertEqual(partial["retired_count"], 1)
                self.assertEqual(
                    partial["projected_reclaimed_bytes"],
                    original_record_bytes + original_summary_bytes,
                )
                self.assertEqual(
                    partial["retired"][0]["record_bytes"], original_record_bytes
                )
                self.assertEqual(
                    partial["retired"][0]["summary_bytes"], original_summary_bytes
                )
                self.assertFalse(record_path.exists())
                self.assertFalse(summary_path.exists())
                self.assertTrue(reservation.exists())
                self.assertTrue(journal_path.exists())
                self.assertEqual(reservation_removals, 1)

                retry_partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
                self.assertEqual(retry_partial["status"], "partial")
                self.assertEqual(retry_partial["retired_count"], 1)
                self.assertEqual(
                    retry_partial["projected_reclaimed_bytes"],
                    original_record_bytes + original_summary_bytes,
                )
                self.assertEqual(
                    retry_partial["retired"][0]["record_bytes"], original_record_bytes
                )
                self.assertEqual(
                    retry_partial["retired"][0]["summary_bytes"], original_summary_bytes
                )

                retried = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(retried["status"], "ok")
        self.assertEqual(retried["retired_count"], 1)
        self.assertEqual(
            retried["projected_reclaimed_bytes"],
            original_record_bytes + original_summary_bytes,
        )
        self.assertEqual(retried["retired"][0]["record_bytes"], original_record_bytes)
        self.assertEqual(retried["retired"][0]["summary_bytes"], original_summary_bytes)
        self.assertFalse(reservation.exists())
        self.assertFalse(journal_path.exists())

    def test_retirement_journal_rejects_invalid_and_duplicate_records(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-validation"
        manager.create([self.phase("validate", "validate")], execution_id=execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        journal_path.write_text(
            json.dumps({"execution_id": execution_id}), encoding="utf-8"
        )

        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])

    def test_retirement_journal_rejects_invalid_archive_paths(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-archive-path-validation"
        manager.create(
            [self.phase("validate-archive-path", "validate-archive-path")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)

        for archive_path in ("x" * 4097, "\ud800"):
            with self.subTest(archive_path=archive_path):
                journal_path.write_text(
                    json.dumps(
                        {
                            "archive_path": archive_path,
                            "execution_id": execution_id,
                        },
                        ensure_ascii=True,
                    ),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                    manager.retire([execution_id])

        journal_path.write_text(
            json.dumps(
                {"archive_path": "/tmp/archive.tar", "execution_id": execution_id}
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "already has a retirement journal"):
            store._write_retirement_journal(execution_id, Path("/tmp/archive.tar"))

        journal_path.write_text(
            json.dumps(
                {
                    "archive_path": "/tmp/archive.tar",
                    "execution_id": execution_id,
                    "record_bytes": -1,
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])

    def test_retirement_journal_rejects_nonregular_and_oversized_files(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-file-validation"
        manager.create(
            [self.phase("validate-file", "validate-file")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)

        if not hasattr(os, "mkfifo"):
            self.skipTest("FIFO creation is unavailable on this platform")
        os.mkfifo(journal_path)
        with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
            manager.retire([execution_id])
        journal_path.unlink()

        journal_path.write_text("x" * 32, encoding="utf-8")
        with patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

    def test_retirement_journal_rechecks_open_descriptor_and_read_size(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-open-race"
        manager.create(
            [self.phase("validate-open-race", "validate-open-race")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)
        journal_path.write_text("{}", encoding="utf-8")

        fifo_descriptor = SimpleNamespace(st_mode=execution.stat.S_IFIFO, st_size=0)
        with patch.object(execution.os, "fstat", return_value=fifo_descriptor):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

        oversized_descriptor = SimpleNamespace(
            st_mode=execution.stat.S_IFREG,
            st_size=execution.MAX_EXECUTION_STATE_BYTES + 1,
        )
        with patch.object(execution.os, "fstat", return_value=oversized_descriptor):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

        class OversizedStream:
            def __init__(self, descriptor, mode="rb"):
                self.descriptor = descriptor

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                os.close(self.descriptor)

            def read(self, limit):
                return b"x" * (limit + 1)

        journal_path.write_text("x" * 16, encoding="utf-8")
        with (
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16),
            patch.object(execution.os, "fdopen", OversizedStream),
        ):
            with self.assertRaisesRegex(ValueError, "invalid retirement journal"):
                manager.retire([execution_id])

    def test_retirement_journal_temp_file_is_cleaned_after_replace_failure(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-temp-cleanup"
        manager.create(
            [self.phase("temp-cleanup", "temp-cleanup")],
            execution_id=execution_id,
        )
        before = {path.name for path in store.state_dir.iterdir()}

        with patch(
            "ephemeral_buffer_mcp.execution.os.replace",
            side_effect=OSError("replace failed"),
        ):
            with self.assertRaisesRegex(OSError, "replace failed"):
                store._write_retirement_journal(execution_id, Path("/tmp/archive.tar"))

        after = {path.name for path in store.state_dir.iterdir()}
        self.assertEqual(after, before)

    def test_retirement_reports_missing_pending_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-missing-archive"
        manager.create(
            [self.phase("missing-archive", "missing-archive")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "missing-archive.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            self.assertEqual(partial["status"], "partial")
            archive_path.unlink()

            preview = manager.retire([execution_id])

        item = preview["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive is missing")
        self.assertTrue(item["pending_retirement"])

    def test_retirement_reports_unreadable_pending_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-unreadable-archive"
        manager.create(
            [self.phase("unreadable-archive", "unreadable-archive")],
            execution_id=execution_id,
        )
        original_stat = Path.stat

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "unreadable-archive.tar"
            self.pending_archive(archive_path)
            store._write_retirement_journal(
                execution_id,
                archive_path,
                archive_metadata=store._archive_metadata(archive_path),
            )

            def fail_archive_stat(path, *args, **kwargs):
                if path == archive_path:
                    raise OSError("archive stat failed")
                return original_stat(path, *args, **kwargs)

            with patch.object(Path, "stat", fail_archive_stat):
                preview = manager.retire([execution_id])

        item = preview["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive is unreadable: OSError")
        self.assertTrue(item["pending_retirement"])

    def test_retirement_rejects_symlinked_pending_archive(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-symlinked-archive"
        manager.create(
            [self.phase("symlinked-archive", "symlinked-archive")],
            execution_id=execution_id,
        )
        with store.lease(execution_id):
            store.reserve_checkpoint(execution_id, 1024)
        record_path = store._path(execution_id)
        summary_path = store._summary_path(execution_id)
        reservation_path = store._reservation_path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_summary_unlink(path, *args, **kwargs):
            if path == summary_path:
                raise PermissionError("summary removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "symlinked-archive.tar"
            replacement_archive = Path(archive_directory) / "replacement.tar"
            replacement_archive.touch()
            with patch.object(Path, "unlink", fail_summary_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            self.assertEqual(partial["status"], "partial")

            archive_path.unlink()
            archive_path.symlink_to(replacement_archive)
            refused = manager.retire(
                [execution_id], archive_path=str(archive_path), dry_run=False
            )

        self.assertEqual(refused["status"], "refused")
        item = refused["items"][0]
        self.assertFalse(item["eligible"])
        self.assertEqual(item["reason"], "retirement archive is unreadable: ValueError")
        self.assertTrue(item["pending_retirement"])
        self.assertTrue(record_path.exists())
        self.assertTrue(summary_path.exists())
        self.assertTrue(reservation_path.exists())
        self.assertTrue(journal_path.exists())

    def test_retirement_pending_journal_unlink_failures_are_handled(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-pending-journal-unlink"
        manager.create(
            [self.phase("pending-journal", "pending-journal")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        def missing_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise FileNotFoundError("journal already removed")
            return original_unlink(path, *args, **kwargs)

        def denied_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise PermissionError("journal removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "pending-journal-unlink.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            with patch.object(Path, "unlink", missing_journal_unlink):
                missing = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
            with patch.object(Path, "unlink", denied_journal_unlink):
                denied = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(partial["status"], "partial")
        self.assertEqual(missing["status"], "ok")
        self.assertEqual(denied["status"], "partial")
        self.assertTrue(journal_path.exists())

    def test_retirement_normal_journal_unlink_failures_are_handled(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-normal-journal-unlink"
        manager.create(
            [self.phase("normal-journal", "normal-journal")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def missing_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise FileNotFoundError("journal already removed")
            return original_unlink(path, *args, **kwargs)

        def denied_journal_unlink(path, *args, **kwargs):
            if path == journal_path:
                raise PermissionError("journal removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "normal-journal-unlink.tar"
            with patch.object(Path, "unlink", missing_journal_unlink):
                missing = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(missing["status"], "ok")
        self.assertTrue(journal_path.exists())

        manager = self.manager()
        store = manager.store
        execution_id = "retirement-normal-journal-denied"
        manager.create(
            [self.phase("normal-journal-denied", "normal-journal-denied")],
            execution_id=execution_id,
        )
        journal_path = store._retirement_journal_path(execution_id)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "normal-journal-denied.tar"
            with patch.object(Path, "unlink", denied_journal_unlink):
                denied = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(denied["status"], "partial")
        self.assertTrue(journal_path.exists())

    def test_retirement_journal_retry_failure_is_reported(self):
        manager = self.manager()
        store = manager.store
        execution_id = "retirement-journal-retry-failure"
        manager.create(
            [self.phase("retry-failure", "retry-failure")],
            execution_id=execution_id,
        )
        record_path = store._path(execution_id)
        journal_path = store._retirement_journal_path(execution_id)
        original_unlink = Path.unlink

        def fail_record_unlink(path, *args, **kwargs):
            if path == record_path:
                raise PermissionError("record removal denied")
            return original_unlink(path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as archive_directory:
            archive_path = Path(archive_directory) / "retry-failure.tar"
            with patch.object(Path, "unlink", fail_record_unlink):
                partial = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )
                retry = manager.retire(
                    [execution_id],
                    archive_path=str(archive_path),
                    dry_run=False,
                )

        self.assertEqual(partial["status"], "partial")
        self.assertEqual(retry["status"], "partial")
        self.assertEqual(retry["retired_count"], 0)
        self.assertTrue(record_path.exists())
        self.assertTrue(journal_path.exists())

    def test_retirement_reports_state_directory_fsync_failure(self):
        manager = self.manager()
        execution_id = "retirement-fsync-failure"
        manager.create(
            [self.phase("fsync-failure", "fsync-failure")],
            execution_id=execution_id,
        )
        original_fsync = manager.store._fsync_directory
        state_directory_fsync_calls = 0

        def fail_final_state_directory_fsync(path):
            nonlocal state_directory_fsync_calls
            if path == manager.store.state_dir:
                state_directory_fsync_calls += 1
                if state_directory_fsync_calls == 2:
                    raise OSError("fsync failed")
            return original_fsync(path)

        with tempfile.TemporaryDirectory() as archive_directory:
            with patch.object(
                manager.store,
                "_fsync_directory",
                side_effect=fail_final_state_directory_fsync,
            ):
                result = manager.retire(
                    [execution_id],
                    archive_path=str(Path(archive_directory) / "fsync-failure.tar"),
                    dry_run=False,
                )

        self.assertEqual(result["status"], "partial")
        self.assertIn(
            {"execution_id": None, "error": "OSError"}, result["removal_errors"]
        )

    def test_retirement_refuses_while_worker_handoff_is_pending(self):
        manager = self.manager()
        execution_id = "retirement-worker-scheduled"
        manager.create([self.phase("pending", "pending")], execution_id=execution_id)
        record = manager.get(execution_id)
        record["worker_scheduled"] = True
        record["worker_owner"] = "a" * 32
        manager.store.save(record)

        with tempfile.TemporaryDirectory() as archive_directory:
            refused = manager.retire(
                [execution_id],
                archive_path=str(Path(archive_directory) / "worker-scheduled.tar"),
                dry_run=False,
            )

        self.assertEqual(refused["status"], "refused")
        self.assertIn("started or fence-pending", refused["items"][0]["reason"])
        self.assertTrue(manager.store._path(execution_id).exists())
