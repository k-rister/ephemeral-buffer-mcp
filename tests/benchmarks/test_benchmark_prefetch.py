"""Tests for the semantic prefetch comparison benchmark."""

import io
import json
import unittest
from unittest.mock import patch

import benchmarks.benchmark_prefetch as benchmark_prefetch
import benchmarks.workload_results as wr
from benchmarks.benchmark_prefetch import run_benchmark, workload_result


class TestPrefetchBenchmark(unittest.TestCase):
    def test_benchmark_reports_both_modes(self):
        result = run_benchmark(line_count=4, samples=2)
        self.assertEqual(result["schema_version"], 2)
        self.assertEqual(
            result["methodology"],
            {
                "version": 3,
                "warmup_engines_per_mode": 1,
                "measurement_order": "balanced-lazy-prefetch-pairs",
            },
        )
        self.assertEqual(set(result["summaries"]), {"false", "true"})
        self.assertTrue(
            all(
                value >= 0
                for summary in result["summaries"].values()
                for value in summary.values()
            )
        )

    def test_benchmark_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            run_benchmark(line_count=0, samples=1)
        with self.assertRaises(ValueError):
            run_benchmark(line_count=1, samples=0)
        with self.assertRaisesRegex(
            ValueError, "samples must be even to balance lazy/prefetch order"
        ):
            run_benchmark(line_count=4, samples=5)

    def test_benchmark_warms_both_modes_and_balances_measurement_order(self):
        calls = []

        def measure(prefetch, line_count):
            calls.append((prefetch, line_count))
            return {
                "prefetch": prefetch,
                "line_count": line_count,
                "ingest_seconds": 1.0,
                "first_search_seconds": 2.0,
                "second_search_seconds": 3.0,
            }

        with patch.object(benchmark_prefetch, "_measure", side_effect=measure):
            result = run_benchmark(line_count=4, samples=2)

        self.assertEqual(
            calls,
            [
                (False, 4),
                (True, 4),
                (False, 4),
                (True, 4),
                (True, 4),
                (False, 4),
            ],
        )
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["summaries"]["false"]["ingest_seconds"], 1.0)
        self.assertEqual(result["summaries"]["true"]["first_search_seconds"], 2.0)

    def test_workload_result_reports_a_phase_timeline_per_mode(self):
        result = workload_result(run_benchmark(line_count=4, samples=2))
        self.assertEqual(result["workload"]["name"], "semantic-prefetch")
        self.assertEqual(
            [item["id"] for item in result["runs"]], ["prefetch-off", "prefetch-on"]
        )
        self.assertEqual(
            result["runs"][1]["labels"],
            {"mode": "prefetch", "prefetch": True, "line_count": 4},
        )
        self.assertEqual(
            result["workload"],
            {
                "name": "semantic-prefetch",
                "kind": "benchmark",
                "producer": "benchmark_prefetch.py",
                "parameters": {
                    "line_count": 4,
                    "samples": 2,
                    "methodology_version": 3,
                    "warmup_engines_per_mode": 1,
                    "measurement_order": "balanced-lazy-prefetch-pairs",
                },
                "producer_schema_version": 2,
            },
        )
        for item in result["runs"]:
            self.assertEqual(
                [entry["name"] for entry in item["phases"]],
                ["ingest", "first_search", "subsequent_search"],
            )
            self.assertTrue(all(entry["samples"] == 2 for entry in item["phases"]))

    def test_result_flag_emits_json_on_stdout(self):
        argv = [
            "benchmark_prefetch.py",
            "--line-count",
            "2",
            "--samples",
            "2",
            "--result",
            "-",
            "--experiment",
            "prefetch-sweep",
            "--metadata",
            "variant=default",
            "--metadata",
            "api_key=hidden",
        ]
        with (
            patch("sys.argv", argv),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            benchmark_prefetch.main()
        result = wr.validate_result(json.loads(stdout.getvalue()))
        self.assertEqual(result["workload"]["name"], "semantic-prefetch")
        self.assertEqual(result["workload"]["producer_schema_version"], 2)
        self.assertEqual(
            result["experiment"],
            {
                "group": "prefetch-sweep",
                "metadata": {"variant": "default", "api_key": wr.REDACTED},
            },
        )
        self.assertIn("prefetch=true", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
