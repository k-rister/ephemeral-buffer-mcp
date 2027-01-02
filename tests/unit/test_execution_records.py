"""Split durable-execution contract tests."""

import io
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import ephemeral_buffer_mcp.execution as execution
import ephemeral_buffer_mcp.process_control as process_control
from ephemeral_buffer_mcp.execution.records import _background_error_code_binding

from tests.unit.execution_test_helpers import ExecutionTestCase, Runner


class TestExecutionRecords(ExecutionTestCase):
    def test_v1_records_normalize_in_memory_without_rewriting_the_record(self):
        manager = self.manager()
        manager.create([self.phase("legacy", "legacy")], execution_id="schema-v1")
        path = manager.store._path("schema-v1")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = execution.LEGACY_EXECUTION_SCHEMA_VERSION
        raw["future_record_field"] = {"preserved": True}
        raw["phases"][0].pop("blocked_reason_code")
        raw["phases"][0]["future_phase_field"] = "preserved"
        raw["phases"][0].pop("process_fence_pending")
        raw["phases"][0].pop("events")
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load("schema-v1", recover=False)

        self.assertEqual(
            normalized["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertIsNone(normalized["phases"][0]["blocked_reason_code"])
        self.assertFalse(normalized["phases"][0]["process_fence_pending"])
        self.assertEqual(normalized["phases"][0]["events"], [])
        self.assertEqual(normalized["future_record_field"], {"preserved": True})
        self.assertEqual(normalized["phases"][0]["future_phase_field"], "preserved")
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"], 1
        )
        listed = manager.list_public()
        self.assertEqual(
            listed[0]["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertIsNone(listed[0]["phases"][0]["blocked_reason_code"])

        malformed_legacy = json.loads(path.read_text(encoding="utf-8"))
        malformed_legacy["phases"] = [None]
        path.write_text(json.dumps(malformed_legacy), encoding="utf-8")
        with self.assertRaisesRegex(
            execution.ExecutionRecordError,
            r"phases\[0\] must be an object",
        ):
            manager.store.load("schema-v1", recover=False)

        malformed_legacy["phases"] = None
        path.write_text(json.dumps(malformed_legacy), encoding="utf-8")
        with self.assertRaisesRegex(
            execution.ExecutionRecordError,
            r"phases must be a non-empty bounded list",
        ):
            manager.store.load("schema-v1", recover=False)

    def test_v2_background_cleanup_crash_state_normalizes_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        execution_id = "schema-v2-background-cleanup-crash"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load(execution_id, recover=False)

        self.assertEqual(
            normalized["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertNotIn("background_error_code", normalized)
        self.assertEqual(normalized["execution_status"], "pending")
        self.assertTrue(normalized["partial"])
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"], 2
        )

        resumed = manager.resume(execution_id)

        self.assertEqual(resumed["execution_status"], "completed")
        self.assertFalse(resumed["partial"])
        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(
            persisted["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertEqual(persisted["execution_status"], "completed")

    def test_background_error_code_is_optional_and_persisted(self):
        manager = self.manager()
        execution_id = "background-error-code"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        background_error = "ExecutionQuotaError: second reservation failed"
        raw["background_error"] = background_error
        raw["background_error_code"] = "quota_exceeded"
        raw["background_error_code_binding"] = _background_error_code_binding(
            background_error, "quota_exceeded"
        )
        raw["execution_status"] = "partial"
        path.write_text(json.dumps(raw), encoding="utf-8")

        loaded = manager.store.load(execution_id, recover=False)

        self.assertEqual(
            loaded["background_error"], "ExecutionQuotaError: second reservation failed"
        )
        self.assertEqual(loaded["background_error_code"], "quota_exceeded")
        self.assertEqual(
            loaded["background_error_code_binding"],
            _background_error_code_binding(background_error, "quota_exceeded"),
        )
        inspected = manager.public(execution_id)
        self.assertEqual(inspected["background_error_code"], "quota_exceeded")
        listed = manager.list_public()[0]
        self.assertEqual(listed["background_error_code"], "quota_exceeded")

    def test_orphaned_background_error_code_normalizes_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        execution_id = "orphaned-background-error-code"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["background_error_code"] = "quota_exceeded"
        raw["execution_status"] = "pending"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        loaded = manager.store.load(execution_id, recover=False)

        self.assertNotIn("background_error", loaded)
        self.assertNotIn("background_error_code", loaded)
        resumed = manager.resume(execution_id)
        self.assertEqual(resumed["execution_status"], "completed")
        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(persisted["execution_status"], "completed")
        self.assertNotIn("background_error_code", persisted)

    def test_background_error_code_binding_prevents_rollback_message_mismatch(self):
        manager = self.manager()
        execution_id = "background-error-code-binding"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        first_message = "ExecutionQuotaError: first reservation failed"
        raw["background_error"] = first_message
        raw["background_error_code"] = "quota_exceeded"
        raw["background_error_code_binding"] = _background_error_code_binding(
            first_message, "quota_exceeded"
        )
        raw["execution_status"] = "partial"
        path.write_text(json.dumps(raw), encoding="utf-8")

        trusted = manager.store.load(execution_id, recover=False)
        self.assertEqual(trusted["background_error_code"], "quota_exceeded")

        raw["background_error"] = "RuntimeError: second failure"
        path.write_text(json.dumps(raw), encoding="utf-8")
        rebound = manager.store.load(execution_id, recover=False)
        self.assertEqual(rebound["background_error"], "RuntimeError: second failure")
        self.assertNotIn("background_error_code", rebound)
        self.assertNotIn("background_error_code_binding", rebound)

    def test_background_error_code_binding_requires_current_failure(self):
        manager = self.manager()
        execution_id = "background-error-code-binding-current"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["background_error"] = "RuntimeError: worker failed"
        raw["background_error_code"] = "execution_failed"
        raw["background_error_code_binding"] = _background_error_code_binding(
            "RuntimeError: old worker failed", "execution_failed"
        )
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        loaded = manager.store.load(execution_id, recover=False)

        self.assertEqual(loaded["background_error"], "RuntimeError: worker failed")
        self.assertNotIn("background_error_code", loaded)
        self.assertNotIn("background_error_code_binding", loaded)

        raw.pop("background_error_code_binding")
        path.write_text(json.dumps(raw), encoding="utf-8")
        unbound = manager.store.load(execution_id, recover=False)
        self.assertNotIn("background_error_code", unbound)
        self.assertNotIn("background_error_code_binding", unbound)

        raw.pop("background_error_code")
        raw["background_error_code_binding"] = "0" * 64
        path.write_text(json.dumps(raw), encoding="utf-8")
        orphaned_binding = manager.store.load(execution_id, recover=False)
        self.assertNotIn("background_error_code_binding", orphaned_binding)

    def test_v2_mixed_phase_cleanup_state_normalizes_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        execution_id = "schema-v2-mixed-phase-cleanup"
        manager.create(
            [
                self.phase("first", "first"),
                self.phase("second", "second"),
            ],
            execution_id=execution_id,
        )
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw.pop("output_epoch")
        raw["execution_status"] = "partial"
        raw["partial"] = True
        raw["phases"][0]["status"] = "completed"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0].pop("output_generation")
        raw["phases"][0]["result"] = {}
        raw["phases"][1].pop("output_generation")
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load(execution_id, recover=False)

        self.assertEqual(
            normalized["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertEqual(normalized["execution_status"], "pending")
        self.assertTrue(normalized["partial"])
        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"], 2
        )

        resumed = manager.resume(execution_id)

        self.assertEqual(resumed["execution_status"], "completed")
        self.assertEqual(resumed["phases"][0]["status"], "completed")
        self.assertEqual(resumed["phases"][1]["status"], "completed")
        persisted = manager.store.load(execution_id, recover=False)
        self.assertEqual(
            persisted["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertEqual(persisted["execution_status"], "completed")

    def test_v2_mixed_phase_running_cleanup_state_normalizes(self):
        manager = self.manager()
        execution_id = "schema-v2-mixed-phase-running"
        manager.create(
            [
                self.phase("first", "first"),
                self.phase("second", "second"),
            ],
            execution_id=execution_id,
        )
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw.pop("output_epoch")
        raw["execution_status"] = "partial"
        raw["partial"] = True
        raw["phases"][0]["status"] = "completed"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0].pop("output_generation")
        raw["phases"][0]["result"] = {}
        raw["phases"][1]["status"] = "started"
        raw["phases"][1]["attempts"] = 1
        raw["phases"][1].pop("output_generation")
        path.write_text(json.dumps(raw), encoding="utf-8")

        normalized = manager.store.load(execution_id, recover=False)

        self.assertEqual(
            normalized["schema_version"], execution.EXECUTION_SCHEMA_VERSION
        )
        self.assertEqual(normalized["execution_status"], "running")
        self.assertTrue(normalized["partial"])

    def test_v2_background_error_remains_readable_and_resumes(self):
        runner = Runner()
        manager = self.manager(runner)
        self.addCleanup(manager.shutdown, 1)
        execution_id = "schema-v2-background-error"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 2
        raw["background_error"] = "old worker failure"
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        loaded = manager.store.load(execution_id, recover=False)

        self.assertEqual(loaded["schema_version"], execution.EXECUTION_SCHEMA_VERSION)
        self.assertEqual(loaded["execution_status"], "partial")
        self.assertEqual(loaded["background_error"], "old worker failure")

        started = manager.resume_background(execution_id)
        self.assertEqual(started["execution_id"], execution_id)
        deadline = time.monotonic() + 30
        while (
            execution_id in manager._background_futures and time.monotonic() < deadline
        ):
            time.sleep(0.01)
        self.assertNotIn(execution_id, manager._background_futures)
        completed = manager.public(execution_id)
        self.assertEqual(completed["execution_status"], "completed")
        self.assertNotIn("background_error", completed)

    def test_v3_status_invariant_is_enforced(self):
        manager = self.manager()
        execution_id = "schema-v3-status-mismatch"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["execution_status"] = "partial"
        raw["partial"] = True
        path.write_text(json.dumps(raw), encoding="utf-8")

        with self.assertRaisesRegex(
            execution.ExecutionRecordError,
            "execution_status disagrees with the phase statuses",
        ):
            manager.store.load(execution_id, recover=False)

    def test_v3_output_generation_metadata_backfills_on_next_save(self):
        manager = self.manager()
        execution_id = "schema-v3-output-generation"
        manager.create([self.phase("phase", "phase")], execution_id=execution_id)
        path = manager.store._path(execution_id)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 3
        raw["output_epoch"] = None
        raw["phases"][0]["output"] = "legacy output"
        raw["phases"][0]["output_generation"] = None
        path.write_text(json.dumps(raw), encoding="utf-8")

        loaded = manager.store.load(execution_id, recover=False)
        legacy_page = manager.output(execution_id, "phase")

        self.assertEqual(loaded["schema_version"], execution.EXECUTION_SCHEMA_VERSION)
        self.assertIsNone(loaded["output_epoch"])
        self.assertIsNone(loaded["phases"][0]["output_generation"])
        self.assertIsNone(legacy_page["phases"][0]["output_generation"])

        manager.store.save(loaded)
        first_epoch = loaded["output_epoch"]
        first_generation = loaded["phases"][0]["output_generation"]
        first_page = manager.output(
            execution_id,
            "phase",
        )
        first_token = first_page["phases"][0]["output_generation"]
        self.assertTrue(first_token.startswith(f"{first_epoch}:"))
        self.assertTrue(first_token.endswith(f":{first_generation}"))
        self.assertEqual(first_page["phases"][0]["output_generation"], first_token)

        manager.store.save(loaded)
        persisted = manager.store.load(execution_id, recover=False)
        generation = persisted["phases"][0]["output_generation"]
        token = manager.output(execution_id, "phase")["phases"][0]["output_generation"]

        self.assertEqual(
            json.loads(path.read_text(encoding="utf-8"))["schema_version"],
            execution.EXECUTION_SCHEMA_VERSION,
        )
        self.assertIsNotNone(persisted["output_epoch"])
        self.assertEqual(generation, persisted["phases"][0]["attempts"])
        self.assertEqual(persisted["output_epoch"], first_epoch)
        self.assertEqual(generation, first_generation)
        self.assertIsNotNone(
            execution.records.OUTPUT_GENERATION_PATTERN.fullmatch(token),
        )
        second_page = manager.output(
            execution_id,
            "phase",
            output_generation=first_token,
        )
        self.assertEqual(second_page["phases"][0]["output_generation"], first_token)

    def test_v4_output_generation_must_match_attempts(self):
        manager = self.manager()
        manager.create(
            [self.phase("phase", "phase")],
            execution_id="generation-attempt-mismatch",
        )
        path = manager.store._path("generation-attempt-mismatch")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["phases"][0]["attempts"] = 2
        raw["phases"][0]["output_generation"] = 1
        path.write_text(json.dumps(raw), encoding="utf-8")

        with self.assertRaisesRegex(
            execution.ExecutionRecordError,
            r"phases\[0\]\.output_generation disagrees with attempts",
        ) as raised:
            manager.store.load("generation-attempt-mismatch", recover=False)
        self.assertEqual(raised.exception.reason_code, "MALFORMED_RECORD")

    def test_list_returns_read_only_diagnostic_for_unsupported_schema(self):
        manager = self.manager()
        manager.create([self.phase("future", "future")], execution_id="list-future")
        record = manager.store.load("list-future", recover=False)
        record["schema_version"] = 999
        manager.store.save(record)

        listed = manager.list_public()

        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0]["status"], "unsupported_record")
        self.assertEqual(listed[0]["schema_version"], 999)
        self.assertTrue(listed[0]["read_only"])
        with patch.object(
            manager.store, "inspect_record", side_effect=ValueError("unreadable")
        ):
            self.assertEqual(manager.store.list(), [])

    def test_unsupported_record_is_inspectable_and_never_recovered(self):
        runner = Runner()
        manager = self.manager(runner)
        manager.create([self.phase("future", "future")], execution_id="schema-future")
        path = manager.store._path("schema-future")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["schema_version"] = 999
        raw["phases"][0]["status"] = "started"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0]["output_generation"] = 1
        raw["phases"][0]["process_fence_pending"] = True
        raw["phases"][0]["command"] = (
            "curl --user alice:sensitive-command-secret https://example.invalid"
        )
        raw["phases"][0]["output"] = "private phase output"
        path.write_text(json.dumps(raw), encoding="utf-8")
        original = path.read_bytes()

        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            side_effect=AssertionError("unsupported record reached recovery"),
        ):
            inspected = manager.public("schema-future")

        self.assertEqual(inspected["status"], "unsupported_record")
        self.assertEqual(inspected["reason_code"], "UNSUPPORTED_SCHEMA_VERSION")
        self.assertEqual(inspected["schema_version"], 999)
        self.assertTrue(inspected["read_only"])
        self.assertIn('"schema_version": 999', inspected["record_preview"])
        self.assertTrue(inspected["record_preview_redacted"])
        self.assertNotIn("sensitive-command-secret", inspected["record_preview"])
        self.assertNotIn("private phase output", inspected["record_preview"])
        self.assertEqual(path.read_bytes(), original)
        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "unsupported schema version"
        ):
            manager.resume("schema-future")
        self.assertEqual(runner.calls, [])
        self.assertEqual(path.read_bytes(), original)

    def test_malformed_recovery_fields_are_inspectable_without_side_effects(self):
        runner = Runner()
        manager = self.manager(runner)
        manager.create(
            [self.phase("malformed", "malformed")], execution_id="bad-record"
        )
        path = manager.store._path("bad-record")
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["phases"][0]["status"] = "started"
        raw["phases"][0]["attempts"] = 1
        raw["phases"][0]["output_generation"] = 1
        raw["phases"][0]["process_fence_pending"] = True
        raw["phases"][0]["process_id"] = "123"
        path.write_text(json.dumps(raw), encoding="utf-8")
        original = path.read_bytes()

        with patch.object(
            process_control,
            "_terminate_stale_process_outcome",
            side_effect=AssertionError("malformed record reached recovery"),
        ):
            inspected = manager.public("bad-record")

        self.assertEqual(inspected["status"], "invalid_record")
        self.assertEqual(inspected["reason_code"], "MALFORMED_RECORD")
        self.assertTrue(inspected["read_only"])
        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "process_id is invalid"
        ):
            manager.resume("bad-record")
        self.assertEqual(runner.calls, [])
        self.assertEqual(path.read_bytes(), original)

    def test_record_validation_rejects_malformed_versions_and_fields(self):
        manager = self.manager()
        manager.create([self.phase("valid", "valid")], execution_id="validation-cases")
        path = manager.store._path("validation-cases")
        base = json.loads(path.read_text(encoding="utf-8"))

        def phase_value(key, value):
            return lambda record: record["phases"][0].__setitem__(key, value)

        def record_value(key, value):
            return lambda record: record.__setitem__(key, value)

        def failed_with_pending_status(record):
            record["phases"][0]["status"] = "failed"
            record["execution_status"] = "pending"

        def completed_with_partial_flag(record):
            record["phases"][0]["status"] = "completed"
            record["execution_status"] = "completed"
            record["partial"] = True

        def background_code(value):
            def set_background_code(record):
                record["background_error"] = "background failed"
                record["background_error_code"] = value

            return set_background_code

        cases = [
            ("schema version type", record_value("schema_version", True)),
            ("record identity", record_value("execution_id", "different")),
            ("missing label", record_value("label", None)),
            ("unencodable label", record_value("label", "\ud800")),
            ("oversized label", record_value("label", "x" * 1025)),
            ("overall status", record_value("execution_status", "unknown")),
            (
                "overall/phase status mismatch",
                record_value("execution_status", "completed"),
            ),
            ("pending status with failed phase", failed_with_pending_status),
            ("partial flag", record_value("partial", 1)),
            ("partial/phase mismatch", record_value("partial", False)),
            ("partial flag with completed phases", completed_with_partial_flag),
            ("background error", record_value("background_error", {})),
            ("background code type", background_code({})),
            ("empty background code", background_code("")),
            ("oversized background code", background_code("x" * 65)),
            ("resume policy", record_value("resume_policy", "always")),
            ("invalid creation id", record_value("creation_id", "not-hex")),
            ("missing output epoch", lambda record: record.pop("output_epoch")),
            ("invalid output epoch", record_value("output_epoch", "not-hex")),
            ("empty phases", record_value("phases", [])),
            ("phase object", record_value("phases", [None])),
            (
                "duplicate phase name",
                record_value("phases", [base["phases"][0], base["phases"][0]]),
            ),
            ("phase status", phase_value("status", "unknown")),
            ("attempt count", phase_value("attempts", True)),
            (
                "missing output generation",
                lambda record: record["phases"][0].pop("output_generation"),
            ),
            ("invalid output generation", phase_value("output_generation", "1")),
            (
                "output generation mismatch",
                record_value("output_epoch", None),
            ),
            ("fence flag", phase_value("process_fence_pending", 1)),
            ("side effects", phase_value("side_effects", "maybe")),
            ("unsafe flag", phase_value("unsafe_side_effects", "yes")),
            ("side effect mismatch", phase_value("unsafe_side_effects", True)),
            ("events", phase_value("events", [None])),
            ("attempt results", phase_value("attempt_results", [None])),
            ("result", phase_value("result", [])),
            ("output", phase_value("output", {})),
            ("error", phase_value("error", {})),
            ("metrics object", phase_value("structured_metrics", [])),
            (
                "metrics limit",
                phase_value(
                    "structured_metrics",
                    {"large": "x" * execution.MAX_STRUCTURED_METRICS_BYTES},
                ),
            ),
            ("timeout", phase_value("timeout_seconds", 0)),
            (
                "missing timeout",
                lambda record: record["phases"][0].pop("timeout_seconds"),
            ),
            ("overflowing timeout", phase_value("timeout_seconds", 10**400)),
            ("output limit", phase_value("max_output_bytes", 511)),
            ("process id", phase_value("process_id", True)),
            ("process identity", phase_value("process_start_time", "")),
            ("non-ASCII launch token", phase_value("process_launch_token", "é")),
            ("containment", phase_value("process_containment", 1)),
            ("blocked reason", phase_value("blocked_reason_code", "x" * 65)),
            ("non-finite additive field", record_value("future_field", float("nan"))),
        ]

        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "record must be an object"
        ):
            path.write_text("[]", encoding="utf-8")
            manager.store.load("validation-cases", recover=False)

        for name, update in cases:
            with self.subTest(name=name):
                candidate = json.loads(json.dumps(base))
                update(candidate)
                path.write_text(json.dumps(candidate), encoding="utf-8")
                with self.assertRaises(execution.ExecutionRecordError) as raised:
                    manager.store.load("validation-cases", recover=False)
                self.assertEqual(raised.exception.reason_code, "MALFORMED_RECORD")

    def test_record_size_limits_are_checked_before_and_after_normalization(self):
        manager = self.manager()
        manager.create([self.phase("size", "size")], execution_id="size-limits")
        path = manager.store._path("size-limits")
        record = json.loads(path.read_text(encoding="utf-8"))
        record["phases"][0]["max_output_bytes"] = 512
        compact = json.dumps(record, separators=(",", ":"))
        path.write_text(compact, encoding="utf-8")

        with (
            patch.object(
                execution.records, "MAX_EXECUTION_STATE_BYTES", len(compact) + 1
            ),
            patch.object(
                execution.storage, "MAX_EXECUTION_STATE_BYTES", len(compact) + 1
            ),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionRecordError, "record exceeds the size limit"
            ):
                manager.store.load("size-limits", recover=False)

        with (
            patch.object(execution.records, "MAX_EXECUTION_STATE_BYTES", 16),
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 16),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionRecordError, "record exceeds the size limit"
            ):
                manager.store.load("size-limits", recover=False)

        original_open = Path.open

        def overlong_open(target, mode="r", *args, **kwargs):
            if target == path and mode == "rb":
                return io.BytesIO(b"x" * 33)
            return original_open(target, mode, *args, **kwargs)

        path.write_bytes(b"{}")
        with (
            patch.object(execution.records, "MAX_EXECUTION_STATE_BYTES", 32),
            patch.object(execution.storage, "MAX_EXECUTION_STATE_BYTES", 32),
            patch.object(Path, "open", new=overlong_open),
        ):
            with self.assertRaisesRegex(
                execution.ExecutionRecordError, "record exceeds the size limit"
            ):
                manager.store.load("size-limits", recover=False)

    def test_record_reader_rejects_non_regular_file_and_inspector_is_bounded(self):
        manager = self.manager()
        manager.create(
            [self.phase("inspect", "inspect")], execution_id="inspection-cases"
        )
        path = manager.store._path("inspection-cases")
        error = execution.ExecutionRecordError("invalid", schema_version="v" * 80)

        missing_error = execution.ExecutionRecordError("missing")
        with self.assertRaises(KeyError):
            manager.store.inspect_record("does-not-exist", missing_error)

        path.unlink()
        os.mkfifo(path, 0o600)
        with self.assertRaisesRegex(
            execution.ExecutionRecordError, "not a regular file"
        ):
            manager.store.load("inspection-cases", recover=False)
        with self.assertRaisesRegex(ValueError, "not a regular file"):
            manager.store.inspect_record("inspection-cases", error)
        path.unlink()

        path.write_bytes(b"x" * (execution.MAX_EXECUTION_RECORD_PREVIEW_BYTES + 32))
        inspected = manager.store.inspect_record("inspection-cases", error)
        self.assertEqual(
            inspected["record_preview"],
            "[preview omitted because it could not be safely sanitized]",
        )
        self.assertTrue(inspected["record_preview_sanitized"])
        self.assertTrue(inspected["record_preview_truncated"])
        self.assertEqual(len(inspected["schema_version"]), 64)

        malformed_version = execution.ExecutionRecordError(
            "malformed",
            schema_version={"not": "a scalar"},
        )
        self.assertIsNone(
            manager.store.inspect_record("inspection-cases", malformed_version)[
                "schema_version"
            ]
        )

        original_open = Path.open

        def unavailable_open(target, mode="r", *args, **kwargs):
            if target == path and mode == "rb":
                raise OSError("read unavailable")
            return original_open(target, mode, *args, **kwargs)

        with patch.object(Path, "open", new=unavailable_open):
            with self.assertRaisesRegex(ValueError, "unreadable state"):
                manager.store.inspect_record("inspection-cases", error)

    def test_read_only_inspection_handles_unparseable_integer_schema_version(self):
        manager = self.manager()
        manager.create(
            [self.phase("large-version", "large-version")], execution_id="large-version"
        )
        path = manager.store._path("large-version")
        path.write_text(
            '{"execution_id":"large-version","schema_version":' + "9" * 5000 + "}",
            encoding="utf-8",
        )

        inspected = manager.public("large-version")

        self.assertEqual(inspected["status"], "invalid_record")
        self.assertEqual(inspected["reason_code"], "MALFORMED_RECORD")
        self.assertTrue(inspected["read_only"])

        path.write_text(
            '{"execution_id":"large-version","schema_version":1e10000}',
            encoding="utf-8",
        )
        non_finite = manager.public("large-version")
        self.assertEqual(non_finite["status"], "invalid_record")
        self.assertIsNone(non_finite["schema_version"])
        json.dumps(non_finite, allow_nan=False)

    def test_invalid_record_previews_allowlist_fields_and_omit_unknown_shapes(self):
        manager = self.manager()
        manager.create(
            [self.phase("preview", "preview")], execution_id="preview-shapes"
        )
        path = manager.store._path("preview-shapes")
        malformed = {
            "execution_id": "preview-shapes",
            "schema_version": True,
            "execution_status": "unknown",
            "partial": 1,
            "phases": [
                None,
                {
                    "status": "unknown",
                    "attempts": -1,
                    "side_effects": "maybe",
                    "unsafe_side_effects": "yes",
                    "process_fence_pending": 1,
                    "credential": "private phase value",
                },
            ],
            "credential": "private record value",
        }
        path.write_text(json.dumps(malformed), encoding="utf-8")

        inspected = manager.public("preview-shapes")

        self.assertEqual(inspected["status"], "invalid_record")
        self.assertTrue(inspected["record_preview_sanitized"])
        self.assertTrue(inspected["record_preview_redacted"])
        self.assertNotIn("private phase value", inspected["record_preview"])
        self.assertNotIn("private record value", inspected["record_preview"])
        self.assertEqual(json.loads(inspected["record_preview"])["phases"], [{}])

        malformed["phases"] = {}
        path.write_text(json.dumps(malformed), encoding="utf-8")
        wrong_phases_shape = manager.public("preview-shapes")
        self.assertTrue(wrong_phases_shape["record_preview_truncated"])

        path.write_text("[]", encoding="utf-8")
        non_object = manager.public("preview-shapes")
        self.assertTrue(non_object["record_preview_truncated"])

    def test_worker_scheduling_metadata_is_validated(self):
        manager = self.manager()
        execution_id = "invalid-worker-scheduled-marker"
        manager.create(
            [self.phase("validate-marker", "validate-marker")],
            execution_id=execution_id,
        )
        path = manager.store._path(execution_id)
        record = manager.store._read_record(execution_id)

        for invalid_marker in (1, "true", None):
            with self.subTest(worker_scheduled=invalid_marker):
                record["worker_scheduled"] = invalid_marker
                record.pop("worker_owner", None)
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(
                    execution.ExecutionRecordError,
                    "worker_scheduled must be a boolean",
                ):
                    manager.store.load(execution_id, recover=False)

        for invalid_owner in (None, 1, "not-a-token", "A" * 32, "a" * 31):
            with self.subTest(worker_owner=invalid_owner):
                record["worker_scheduled"] = True
                record["worker_owner"] = invalid_owner
                path.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(
                    execution.ExecutionRecordError,
                    "worker_owner must be a 32-character lowercase hexadecimal token",
                ):
                    manager.store.load(execution_id, recover=False)

        record["worker_scheduled"] = False
        record["worker_owner"] = "a" * 32
        path.write_text(json.dumps(record), encoding="utf-8")
        self.assertEqual(manager.store.load(execution_id, recover=False), record)

    def test_record_listing_helpers_handle_unencodable_ids_and_stat_errors(self):
        manager = self.manager()
        store = manager.store
        self.assertFalse(store._matches_record_filename("\ud800", "0" * 64 + ".json"))

        path = store.state_dir / ("0" * 64 + ".json")
        with patch.object(Path, "stat", side_effect=OSError("stat unavailable")):
            diagnostic = store._listing_file_diagnostic(path)
            sort_time = store._listing_file_sort_time(path)

        self.assertEqual(diagnostic["record_bytes"], 0)
        self.assertEqual(sort_time, "")

    def test_list_uses_name_order_when_summary_disappears_during_stat(self):
        manager = self.manager()
        store = manager.store
        execution_ids = ["stat-race-b", "stat-race-a"]
        for execution_id in execution_ids:
            manager.create(
                [self.phase("phase", execution_id)], execution_id=execution_id
            )

        disappearing_symlink_check = store._summary_path(execution_ids[0])
        disappearing_stat = store._summary_path(execution_ids[1])
        original_stat = Path.stat

        def disappear_during_stat(path, *args, **kwargs):
            if (
                path == disappearing_symlink_check
                and kwargs.get("follow_symlinks") is False
            ):
                raise FileNotFoundError("summary removed during symlink check")
            if path == disappearing_stat and kwargs.get("follow_symlinks") is not False:
                raise FileNotFoundError("summary removed during listing")
            return original_stat(path, *args, **kwargs)

        with patch.object(Path, "stat", new=disappear_during_stat):
            listed = store.list()

        expected = sorted(execution_ids, key=store._filename)
        self.assertEqual([item["execution_id"] for item in listed], expected)

    def test_list_surfaces_unreadable_record_diagnostics_across_summary_races(self):
        manager = self.manager()
        store = manager.store
        store._ensure_state_dir()

        retry_behaviors = {
            "list-summary-recovered": "valid",
            "list-summary-unreadable": "raise",
            "list-summary-nonobject": "nonobject",
        }
        summary_paths = {}
        for execution_id in retry_behaviors:
            main_path = store._path(execution_id)
            main_path.write_text("not json", encoding="utf-8")
            summary_path = store._summary_path(execution_id)
            summary_path.write_text(
                json.dumps(
                    {
                        "execution_id": execution_id,
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            newer_time_ns = main_path.stat().st_mtime_ns + 1_000_000
            os.utime(summary_path, ns=(newer_time_ns, newer_time_ns))
            summary_paths[summary_path] = retry_behaviors[execution_id]

        orphan_summary = store._summary_path("list-orphan-summary")
        orphan_summary.write_text("not json", encoding="utf-8")
        unpaired_main = store._path("list-unpaired-main")
        unpaired_main.write_text("not json", encoding="utf-8")

        original_open = Path.open
        summary_reads = {path: 0 for path in summary_paths}

        def change_summary_between_reads(path, mode="r", *args, **kwargs):
            if path in summary_paths and mode == "r":
                summary_reads[path] += 1
                if summary_reads[path] == 1:
                    return io.StringIO("not json")
                behavior = summary_paths[path]
                if behavior == "raise":
                    raise OSError("summary became unreadable")
                if behavior == "nonobject":
                    return io.StringIO("[]")
            return original_open(path, mode, *args, **kwargs)

        with (
            patch.object(Path, "open", new=change_summary_between_reads),
            patch.object(
                store,
                "inspect_record",
                side_effect=ValueError("record cannot be inspected"),
            ),
        ):
            listed = store.list()

        diagnostics = {item.get("execution_id"): item for item in listed}
        self.assertEqual(len(listed), 4)
        self.assertEqual(
            diagnostics["list-summary-recovered"]["status"],
            "invalid_record",
        )
        self.assertTrue(
            diagnostics["list-summary-recovered"]["record_preview_truncated"]
        )
        self.assertEqual(sum(item.get("execution_id") is None for item in listed), 3)
