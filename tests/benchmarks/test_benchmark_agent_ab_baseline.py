"""Tests for aggregate agent A/B baselines."""

import copy
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from benchmarks.benchmark_agent_ab import (
    DATA_PATH_BYTE_FIELDS,
    RECORDS_SCHEMA_VERSION,
    build_schedule,
    summarize_records,
)
from benchmarks.benchmark_agent_ab_baseline import (
    build_baseline,
    compare_summary,
    load_baseline,
    load_baseline_dict,
    main,
)
from tests.paths import REPOSITORY_ROOT


def summary_fixture():
    schedule = build_schedule(
        repetitions=2, seed=17, design={"selected_repetitions": 2}
    )
    runs = []
    for item in schedule["schedule"]:
        mcp = item["mode"] == "mcp"
        record = {
            "task_id": item["task_id"],
            "repetition": item["repetition"],
            "mode": item["mode"],
            "completed": True,
            "task_success": mcp,
            "signal_retrieved": mcp,
            "criterion_passes": [mcp, mcp],
            "line_reference_diagnostics": [],
            "mcp_tool_failures": [],
            "mcp_invocation_timeout": None,
            "criterion_search_response_hits": [mcp, mcp] if mcp else None,
            "criterion_slice_response_hits": [mcp, mcp] if mcp else None,
            "search_capture_responses": 1 if mcp else 0,
            "get_capture_slice_responses": 1 if mcp else 0,
            "duration_seconds": 2 if mcp else 1,
            "tool_calls": 3,
            "repeated_commands": 0,
            "context_bytes_proxy": 100 if mcp else 80,
            "peak_rss_bytes": 1000,
            "exit_code": 0,
            "failure_reason": None,
            "mcp_tool_calls": 2 if mcp else 0,
            "input_tokens": 100,
            "output_tokens": 20,
            "input_token_samples": [100],
            "output_token_samples": [20],
            "prompt_bytes_proxy": 40,
            "output_bytes_proxy": 60 if mcp else 40,
        }
        record.update({field: 0 for field in DATA_PATH_BYTE_FIELDS})
        runs.append(record)
    payload = {
        "schema_version": 1,
        "benchmark": "agent-ab",
        "records_schema_version": RECORDS_SCHEMA_VERSION,
        "task_fixture_version": schedule["task_fixture_version"],
        "task_rubric_version": schedule["task_rubric_version"],
        "protocol": {
            "model_config": "gpt-5.6-luna",
            "repository_fixture": "fixture-v1",
            "environment": "test",
            "reset_policy": "fresh-copy-per-run",
            "agent_adapter": "codex-cli",
            "embedding_mode": "test",
            "embedding_model": "deterministic-test",
            "embedding_cache": "not-applicable",
            "timeout_seconds": 10,
            "effective_sandbox": "read-only",
            "mcp_launch_fingerprint": "sha256:" + "0" * 64,
            "structured_final_answers": False,
            "answer_schema_sha256": "sha256:" + "1" * 64,
            "task_manifest_sha256": "sha256:" + "2" * 64,
            "max_tool_calls": None,
        },
        "schedule": schedule,
        "runs": runs,
    }
    return summarize_records(payload, schedule)


class TestAgentAbBaseline(unittest.TestCase):
    def assert_threshold_rejected_by_both_loaders(self, summary, baseline, message):
        with self.assertRaisesRegex(ValueError, message):
            load_baseline_dict(copy.deepcopy(baseline))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            path.write_text(json.dumps(baseline), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, message):
                load_baseline(path)

        with self.assertRaisesRegex(ValueError, message):
            compare_summary(summary, copy.deepcopy(baseline))

    def test_build_baseline_is_aggregate_only(self):
        baseline = build_baseline(summary_fixture())
        self.assertEqual(baseline["benchmark"], "agent-ab-baseline")
        self.assertEqual(baseline["schema_version"], 2)
        self.assertEqual(baseline["summary_schema_version"], 9)
        self.assertIn("duration_seconds", baseline["metrics"]["mcp"])
        self.assertEqual(baseline["metrics"]["mcp"]["task_success_rate"], 1.0)
        self.assertNotIn("runs", baseline)
        load_baseline_dict(baseline)

    def test_build_baseline_rejects_invalid_threshold_direction_and_gate(self):
        for override, message in (
            ({"direction": "higer"}, "completion_rate.direction must be one of"),
            ({"gate": "false"}, "completion_rate.gate must be a boolean"),
            ({"gate": 1}, "completion_rate.gate must be a boolean"),
        ):
            with (
                self.subTest(override=override),
                self.assertRaisesRegex(ValueError, message),
            ):
                build_baseline(
                    summary_fixture(), thresholds={"completion_rate": override}
                )

    def test_misspelled_threshold_direction_is_rejected_by_file_and_memory_paths(self):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        baseline["thresholds"]["completion_rate"]["direction"] = "higer"
        changed = copy.deepcopy(summary)
        changed["mode_summaries"]["mcp"]["completion_rate"] = 0.0

        self.assert_threshold_rejected_by_both_loaders(
            changed,
            baseline,
            "completion_rate.direction must be one of higher, lower, informational",
        )

    def test_nonboolean_threshold_gate_is_rejected_by_file_and_memory_paths(self):
        summary = summary_fixture()
        for gate in ("false", 1):
            baseline = build_baseline(summary)
            baseline["thresholds"]["completion_rate"]["gate"] = gate
            with self.subTest(gate=gate):
                self.assert_threshold_rejected_by_both_loaders(
                    summary,
                    baseline,
                    "completion_rate.gate must be a boolean",
                )

    def test_non_numeric_baseline_metrics_are_rejected_by_file_and_memory_paths(self):
        summary = summary_fixture()
        for value in ("fast", True):
            baseline = build_baseline(summary)
            baseline["metrics"]["control"]["duration_seconds"] = value
            with self.subTest(value=value):
                self.assert_threshold_rejected_by_both_loaders(
                    summary,
                    baseline,
                    "baseline metric control.duration_seconds is not numeric or null",
                )

    def test_non_integer_baseline_records_schema_version_is_rejected_by_both_loaders(
        self,
    ):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        baseline["records_schema_version"] = str(baseline["records_schema_version"])

        self.assert_threshold_rejected_by_both_loaders(
            summary,
            baseline,
            "baseline records_schema_version must be an integer",
        )

    def test_summary_schema_version_is_required_and_validated(self):
        summary = summary_fixture()
        summary.pop("schema_version")
        with self.assertRaisesRegex(
            ValueError, "summary schema version must be a positive integer"
        ):
            build_baseline(summary)

        summary = summary_fixture()
        summary["schema_version"] = "9"
        with self.assertRaisesRegex(
            ValueError, "summary schema version must be a positive integer"
        ):
            build_baseline(summary)

        summary = summary_fixture()
        baseline = build_baseline(summary)
        baseline.pop("summary_schema_version")
        self.assert_threshold_rejected_by_both_loaders(
            summary,
            baseline,
            "baseline summary_schema_version must be a positive integer",
        )

    def test_non_integer_baseline_scalar_fields_are_rejected_by_both_loaders(self):
        summary = summary_fixture()
        cases = (
            ("repetitions", True, "baseline repetitions must be a positive integer"),
            ("repetitions", 2.0, "baseline repetitions must be a positive integer"),
            ("schema_version", True, "baseline schema version is invalid"),
            ("schema_version", 1.0, "baseline schema version is invalid"),
            (
                "records_schema_version",
                True,
                "baseline records_schema_version must be an integer",
            ),
            (
                "records_schema_version",
                14.0,
                "baseline records_schema_version must be an integer",
            ),
            (
                "summary_schema_version",
                True,
                "baseline summary_schema_version must be a positive integer",
            ),
            (
                "summary_schema_version",
                9.0,
                "baseline summary_schema_version must be a positive integer",
            ),
        )
        for field, value, message in cases:
            baseline = build_baseline(summary)
            baseline[field] = value
            with self.subTest(field=field, value=value):
                self.assert_threshold_rejected_by_both_loaders(
                    summary, baseline, message
                )

    def test_invalid_baseline_protocol_metadata_is_rejected_by_both_loaders(self):
        summary = summary_fixture()
        cases = (
            ("not-an-object", "baseline protocol metadata is required"),
            ({}, "baseline protocol field model_config is required"),
            (
                {"model_config": "model"},
                "baseline protocol field repository_fixture is required",
            ),
        )
        for protocol, message in cases:
            baseline = build_baseline(summary)
            baseline["protocol"] = protocol
            with self.subTest(protocol=protocol):
                self.assert_threshold_rejected_by_both_loaders(
                    summary, baseline, message
                )

    def test_nonfinite_baseline_metrics_cannot_bypass_higher_is_better_gate(self):
        summary = summary_fixture()
        changed = copy.deepcopy(summary)
        changed["mode_summaries"]["mcp"]["completion_rate"] = 0.0
        for label, value in (
            ("NaN", math.nan),
            ("Infinity", math.inf),
            ("negative Infinity", -math.inf),
        ):
            baseline = build_baseline(summary)
            baseline["metrics"]["mcp"]["completion_rate"] = value
            with self.subTest(value=label):
                self.assert_threshold_rejected_by_both_loaders(
                    changed,
                    baseline,
                    "baseline metric mcp.completion_rate must be finite or null",
                )

    def test_compare_passes_same_summary(self):
        summary = summary_fixture()
        result = compare_summary(summary, build_baseline(summary))
        self.assertTrue(result["passed"])
        self.assertFalse(result["regressions"])

    def test_compare_detects_gated_latency_regression(self):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        changed = copy.deepcopy(summary)
        changed["mode_summaries"]["mcp"]["duration_seconds"]["mean"] = 4.0
        result = compare_summary(changed, baseline)
        self.assertFalse(result["passed"])
        self.assertIn(
            "mcp.duration_seconds exceeded its tolerated change", result["regressions"]
        )

    def test_compare_rejects_embedding_configuration_change(self):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        changed = copy.deepcopy(summary)
        changed["protocol"]["embedding_mode"] = "onnx"
        result = compare_summary(changed, baseline)
        self.assertFalse(result["passed"])
        self.assertIn("protocol.embedding_mode changed", result["regressions"][0])

    def test_compare_rejects_environment_and_reset_policy_changes(self):
        changes = (
            ("environment", "different-environment"),
            ("reset_policy", "different-reset-policy"),
        )
        for field, value in changes:
            with self.subTest(field=field):
                summary = summary_fixture()
                baseline = build_baseline(summary)
                changed = copy.deepcopy(summary)
                changed["protocol"][field] = value
                result = compare_summary(changed, baseline)
                self.assertFalse(result["passed"])
                self.assertIn(f"protocol.{field} changed", result["regressions"][0])

    def test_compare_rejects_rubric_version_change(self):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        changed = copy.deepcopy(summary)
        changed["task_rubric_version"] = 3
        result = compare_summary(changed, baseline)
        self.assertFalse(result["passed"])
        self.assertIn("task_rubric_version changed", result["regressions"])

    def test_build_baseline_accepts_legacy_summary_without_embedding_metadata(self):
        summary = summary_fixture()
        for field in ("embedding_mode", "embedding_model", "embedding_cache"):
            del summary["protocol"][field]
        baseline = build_baseline(summary)
        self.assertNotIn("embedding_mode", baseline["protocol"])

    def test_unavailable_metrics_are_not_regressions(self):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        summary["mode_summaries"]["mcp"]["input_tokens"] = {
            "available": False,
            "count": 0,
        }
        baseline["metrics"]["mcp"]["input_tokens"] = None
        result = compare_summary(summary, baseline)
        self.assertTrue(result["passed"])
        self.assertFalse(result["comparisons"]["mcp"]["input_tokens"]["available"])

    def test_cross_schema_task_success_comparisons_are_unavailable(self):
        summary = summary_fixture()
        baseline = build_baseline(summary)
        baseline["summary_schema_version"] = 8

        result = compare_summary(summary, baseline)

        comparison = result["comparisons"]["mcp"]["task_success_rate"]
        self.assertFalse(comparison["available"])
        self.assertTrue(comparison["passed"])
        self.assertNotIn("delta", comparison)
        self.assertIn(
            "regenerate the baseline from a schema 9 summary", comparison["reason"]
        )
        self.assertTrue(result["comparisons"]["mcp"]["completion_rate"]["available"])
        self.assertTrue(result["passed"])

    def test_legacy_summaries_keep_objective_outcomes_unavailable(self):
        legacy = summary_fixture()
        legacy["records_schema_version"] = 5

        legacy_baseline = build_baseline(legacy)
        for mode in ("control", "mcp"):
            self.assertIsNone(legacy_baseline["metrics"][mode]["task_success_rate"])
            self.assertIsNone(legacy_baseline["metrics"][mode]["signal_retrieval_rate"])

        current_baseline = build_baseline(summary_fixture())
        result = compare_summary(legacy, current_baseline)
        for mode in ("control", "mcp"):
            for metric in ("task_success_rate", "signal_retrieval_rate"):
                comparison = result["comparisons"][mode][metric]
                self.assertIsNone(comparison["current"])
                self.assertFalse(comparison["available"])

    def test_version_six_keeps_task_outcomes_available_without_phrase_scores(self):
        summary = summary_fixture()
        summary["records_schema_version"] = 6
        summary.pop("criterion_summaries_by_mode")
        summary.pop("paired_criterion_deltas_mcp_minus_control")

        baseline = build_baseline(summary)
        self.assertEqual(baseline["metrics"]["control"]["task_success_rate"], 0.0)
        self.assertEqual(baseline["metrics"]["mcp"]["task_success_rate"], 1.0)
        self.assertEqual(baseline["metrics"]["mcp"]["signal_retrieval_rate"], 1.0)

    def test_checked_in_legacy_baseline_does_not_claim_objective_scores(self):
        baseline = load_baseline(
            REPOSITORY_ROOT / "benchmarks" / "data" / "benchmark_agent_ab_baseline.json"
        )
        for mode in ("control", "mcp"):
            self.assertIsNone(baseline["metrics"][mode]["task_success_rate"])
            self.assertIsNone(baseline["metrics"][mode]["signal_retrieval_rate"])
        self.assertEqual(baseline["schema_version"], 2)
        self.assertEqual(baseline["summary_schema_version"], 1)

    def test_create_baseline_rejects_fail_on_regression(self):
        stderr = io.StringIO()
        argv = [
            "benchmark_agent_ab_baseline.py",
            "--summary",
            "summary.json",
            "--create-baseline",
            "--output",
            "baseline.json",
            "--fail-on-regression",
        ]
        with patch.object(sys, "argv", argv), redirect_stderr(stderr):
            with self.assertRaises(SystemExit) as raised:
                main()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("requires --baseline comparison", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
