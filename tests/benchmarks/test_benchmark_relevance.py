"""Tests for deterministic search relevance evaluation."""

import io
import json
import copy
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import benchmarks.benchmark_relevance as benchmark_relevance
import benchmarks.workload_results as wr
import ephemeral_buffer_mcp.semantic_index as semantic_index
from benchmarks.benchmark_relevance import (
    _expected_range_rank,
    _validate_baseline,
    compare_relevance,
    load_baseline,
    relevance_cases,
    run_relevance_benchmark,
    workload_result,
)
from ephemeral_buffer_mcp.engine import EphemeralEngine
from tests.paths import REPOSITORY_ROOT

RELEVANCE_BASELINE = (
    REPOSITORY_ROOT / "benchmarks" / "data" / "benchmark_relevance_baseline.json"
)


class TestRelevanceBenchmark(unittest.TestCase):
    def test_corpus_is_reproducible_and_content_free(self):
        first = relevance_cases()
        second = relevance_cases()
        self.assertEqual(first, second)
        self.assertTrue(
            all("synthetic" not in "\n".join(case["lines"]) for case in first)
        )
        self.assertEqual(len(first), 4)
        engine = EphemeralEngine(
            max_captures=1,
            semantic_chunk_lines=8,
            semantic_chunk_bytes=4096,
            semantic_chunk_overlap=0,
            embedding_warmup=False,
            semantic_prefetch=False,
        )
        try:
            for case in first:
                chunks = engine._semantic_index.semantic_chunk_lines(case["lines"])
                expected = case["expected_range"]
                self.assertEqual(len(chunks), 4)
                self.assertGreater(expected["start_line"], chunks[0].end_line)
                self.assertLessEqual(expected["end_line"], chunks[-1].end_line)
                expected_text = "\n".join(
                    case["lines"][expected["start_line"] - 1 : expected["end_line"]]
                )
                self.assertIn(case["expected_marker"], expected_text)
        finally:
            engine.shutdown()

    def test_relevance_scores_matched_ranges_not_incidental_context(self):
        matches = [
            {
                "matched_range": "L1-L8",
                "context": "unrelated result\nexpected diagnostic",
                "snippet": "unrelated result\nexpected diagnostic",
            },
            {"matched_range": "L9-L16", "context": "expected diagnostic"},
        ]

        self.assertEqual(
            _expected_range_rank(matches, {"start_line": 9, "end_line": 9}),
            2,
        )

    def test_all_modes_report_machine_readable_relevance_scores(self):
        result = run_relevance_benchmark()

        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["fixture_version"], 2)
        self.assertEqual(result["embedding_mode"], "deterministic-test")
        self.assertEqual(result["top_k"], 3)
        self.assertEqual(set(result["summaries"]), {"bm25", "semantic", "hybrid"})
        self.assertEqual(len(result["records"]), 12)
        self.assertTrue(all("rank" in record for record in result["records"]))
        self.assertTrue(
            all(
                0.0 <= summary["mrr"] <= 1.0 for summary in result["summaries"].values()
            )
        )
        self.assertGreaterEqual(result["summaries"]["bm25"]["hit_at_1"], 0.75)
        self.assertEqual(result["summaries"]["semantic"]["hit_at_1"], 1.0)
        self.assertEqual(result["summaries"]["hybrid"]["hit_at_1"], 1.0)

    def test_relevance_benchmark_rejects_invalid_top_k(self):
        with self.assertRaises(ValueError):
            run_relevance_benchmark(top_k=0)

    def test_baseline_comparison_passes_current_scores(self):
        with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}):
            result = run_relevance_benchmark()
        baseline = load_baseline(RELEVANCE_BASELINE)
        comparison = compare_relevance(result, baseline)
        self.assertTrue(comparison["passed"])
        self.assertEqual(comparison["regressions"], [])

    def test_baseline_comparison_reports_material_regression(self):
        with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}):
            result = run_relevance_benchmark()
        baseline = load_baseline(RELEVANCE_BASELINE)
        result["summaries"]["hybrid"]["hit_at_1"] = 0.0
        comparison = compare_relevance(result, baseline)
        self.assertFalse(comparison["passed"])
        self.assertTrue(
            any("hybrid.hit_at_1" in item for item in comparison["regressions"])
        )

    def test_query_insensitive_embeddings_fail_relevance_baseline(self):
        class QueryInsensitiveEmbedding:
            def embed(self, texts):
                return [[1.0] + [0.0] * 383 for _ in texts]

        with (
            patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}),
            patch.object(
                semantic_index.SemanticIndexCoordinator,
                "_get_embedding_model",
                return_value=QueryInsensitiveEmbedding(),
            ),
        ):
            result = run_relevance_benchmark()
        baseline = load_baseline(RELEVANCE_BASELINE)
        comparison = compare_relevance(result, baseline)

        self.assertFalse(comparison["passed"])
        self.assertTrue(
            any(
                item.startswith("semantic.hit_at_1")
                for item in comparison["regressions"]
            )
        )

    def test_baseline_loader_rejects_schema_and_missing_metrics(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            path.write_text('{"schema_version": 99}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_baseline(path)

            path.write_text(
                '{"schema_version": 1, "fixture_version": 1, "benchmark": "search-relevance", '
                '"tolerances": {}, "summaries": {}}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_baseline(path)

    def test_baseline_loader_rejects_non_object_json(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_baseline(path)

    def test_nonfinite_baseline_metrics_are_rejected_and_cannot_mask_a_drop(self):
        with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}):
            expected = load_baseline(RELEVANCE_BASELINE)
        result = {
            "fixture_version": expected["fixture_version"],
            "top_k": expected["top_k"],
            "embedding_mode": expected["embedding_mode"],
            "summaries": copy.deepcopy(expected["summaries"]),
        }
        result["summaries"]["hybrid"]["hit_at_1"] = 0.0

        for label, value, message in (
            ("NaN", math.nan, "must be finite"),
            ("Infinity", math.inf, "must be finite"),
            ("negative Infinity", -math.inf, "must be finite"),
            ("boolean", True, "is not numeric"),
            ("string", "fast", "is not numeric"),
        ):
            baseline = copy.deepcopy(expected)
            baseline["summaries"]["hybrid"]["hit_at_1"] = value
            with self.subTest(value=label):
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "baseline.json"
                    path.write_text(json.dumps(baseline), encoding="utf-8")
                    with self.assertRaisesRegex(
                        ValueError,
                        f"relevance baseline metric hybrid.hit_at_1 {message}",
                    ):
                        load_baseline(path)

                with self.assertRaisesRegex(
                    ValueError,
                    f"relevance baseline metric hybrid.hit_at_1 {message}",
                ):
                    compare_relevance(result, baseline)

    def test_baseline_loader_rejects_out_of_range_tolerances_and_metrics(self):
        with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}):
            baseline = load_baseline(RELEVANCE_BASELINE)

        invalid_tolerances = copy.deepcopy(baseline)
        invalid_tolerances["tolerances"]["mrr"] = 1.01
        with self.assertRaisesRegex(
            ValueError, "tolerance mrr must be between 0 and 1"
        ):
            _validate_baseline(invalid_tolerances)

        invalid_metrics = copy.deepcopy(baseline)
        invalid_metrics["summaries"]["hybrid"]["hit_at_1"] = 5.0
        with self.assertRaisesRegex(
            ValueError, "metric hybrid.hit_at_1 must be between 0 and 1"
        ):
            _validate_baseline(invalid_metrics)

    def test_workload_result_reports_modes_and_baseline_regressions(self):
        record = run_relevance_benchmark()
        result = workload_result(record)
        self.assertEqual(result["workload"]["name"], "search-relevance")
        self.assertEqual(result["workload"]["fixture_version"], 2)
        self.assertFalse(result["workload"]["parameters"]["baseline_compared"])
        self.assertEqual(
            [item["id"] for item in result["runs"]], ["bm25", "semantic", "hybrid"]
        )
        self.assertEqual(result["runs"][0]["labels"], {"mode": "bm25", "top_k": 3})
        self.assertEqual(
            set(result["runs"][0]["measurements"]),
            {"queries", "hit_at_1", "hit_at_k", "mrr"},
        )

        with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}):
            record["baseline_comparison"] = compare_relevance(
                record, load_baseline(RELEVANCE_BASELINE)
            )
        compared = workload_result(record)
        self.assertTrue(compared["workload"]["parameters"]["baseline_compared"])
        self.assertEqual(compared["status"], "success")
        record["baseline_comparison"]["regressions"] = [
            "hybrid.mrr dropped from 1.0000 to 0.5000 (allowed drop 0.0500)"
        ]
        record["baseline_comparison"]["passed"] = False
        regressed = workload_result(record)
        self.assertEqual(regressed["status"], "failure")
        self.assertEqual(regressed["errors"], [])
        self.assertEqual(regressed["runs"][2]["status"], "failure")
        self.assertEqual(
            regressed["runs"][2]["errors"], record["baseline_comparison"]["regressions"]
        )
        self.assertEqual(regressed["runs"][0]["status"], "success")

    def test_workload_result_preserves_global_baseline_incompatibilities(self):
        with patch.dict("os.environ", {"EPHEMERAL_TEST_EMBEDDINGS": "1"}):
            record = run_relevance_benchmark(top_k=2)
        baseline = load_baseline(RELEVANCE_BASELINE)
        baseline["summaries"] = record["summaries"]
        comparison = compare_relevance(record, baseline)
        self.assertFalse(comparison["passed"])
        self.assertEqual(comparison["regressions"], ["top_k changed"])
        record["baseline_comparison"] = comparison

        exported = workload_result(record)
        self.assertEqual(exported["status"], "failure")
        self.assertEqual(exported["errors"], ["top_k changed"])
        self.assertTrue(all(run["status"] == "success" for run in exported["runs"]))
        self.assertEqual(exported["details"]["baseline_comparison"], comparison)

    def test_result_flag_emits_json_on_stdout(self):
        argv = ["benchmark_relevance.py", "--top-k", "2", "--result", "-"]
        with (
            patch("sys.argv", argv),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            benchmark_relevance.main()
        result = wr.validate_result(json.loads(stdout.getvalue()))
        self.assertEqual(result["workload"]["parameters"]["top_k"], 2)
        self.assertEqual(json.loads(stderr.getvalue())["top_k"], 2)


if __name__ == "__main__":
    unittest.main()
