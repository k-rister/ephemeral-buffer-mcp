import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mcp.types import CallToolResult, TextContent

import benchmarks.benchmark_effectiveness as benchmark_effectiveness
import benchmarks.workload_results as wr
from benchmarks.benchmark_effectiveness import (
    run_ab_evaluation,
    run_baseline,
    run_benchmark,
    run_consolidation_benchmark,
    run_mcp,
    run_summary_benchmark,
    scenarios,
    workload_result,
    write_results,
)
from ephemeral_buffer_mcp import create_service_context
from ephemeral_buffer_mcp.config import DEFAULT_SHUTDOWN_GRACE_SECONDS
from ephemeral_buffer_mcp.engine import EphemeralEngine


class TestEffectivenessBenchmark(unittest.TestCase):
    def assert_shutdown_receives_bounded_timeout(self, shutdown):
        shutdown.assert_called_once()
        timeout_seconds = shutdown.call_args.kwargs["timeout_seconds"]
        self.assertGreaterEqual(timeout_seconds, 0.0)
        self.assertLessEqual(timeout_seconds, DEFAULT_SHUTDOWN_GRACE_SECONDS)

    def test_benchmark_engine_disables_prefetch_and_shuts_down_after_failure(self):
        with patch("ephemeral_buffer_mcp.server.EphemeralEngine") as engine_type:
            engine = engine_type.return_value
            with self.assertRaisesRegex(RuntimeError, "benchmark failure"):
                with benchmark_effectiveness._benchmark_engine(3):
                    raise RuntimeError("benchmark failure")

        engine_type.assert_called_once()
        self.assertEqual(engine_type.call_args.kwargs["max_captures"], 3)
        self.assertFalse(engine_type.call_args.kwargs["semantic_prefetch"])
        self.assert_shutdown_receives_bounded_timeout(engine.shutdown)

    def test_summary_engine_disables_prefetch_and_shuts_down(self):
        with patch("ephemeral_buffer_mcp.server.EphemeralEngine") as engine_type:
            with benchmark_effectiveness._IsolatedSummaryMcpServer():
                pass

        engine_type.assert_called_once()
        self.assertEqual(
            engine_type.call_args.kwargs["max_captures"],
            len(benchmark_effectiveness.summary_scenarios()),
        )
        self.assertFalse(engine_type.call_args.kwargs["semantic_prefetch"])
        self.assert_shutdown_receives_bounded_timeout(engine_type.return_value.shutdown)

    def test_fixtures_are_reproducible_and_content_free(self):
        first = scenarios()
        second = scenarios()
        self.assertEqual(first, second)
        self.assertTrue(all("synthetic" in "\n".join(item["lines"]) for item in first))

    def test_baseline_resolves_every_fixture(self):
        results = [run_baseline(scenario) for scenario in scenarios()]
        self.assertTrue(all(result["success"] for result in results))
        self.assertTrue(
            all(
                result["bytes_examined"] == result["bytes_retrieved"]
                for result in results
            )
        )

    def test_mcp_workflow_resolves_every_fixture_with_useful_searches(self):
        engine = EphemeralEngine(max_captures=len(scenarios()))
        results = [run_mcp(scenario, engine) for scenario in scenarios()]
        self.assertTrue(all(result["success"] for result in results))
        self.assertTrue(all(result["search_useful"] for result in results))
        self.assertTrue(all(result["retrievals"] == 1 for result in results))

    def test_both_mode_has_machine_readable_comparison(self):
        record = run_benchmark()
        self.assertEqual(record["schema_version"], 1)
        self.assertEqual(record["aggregate"]["scenario_count"], len(scenarios()))
        self.assertEqual(record["aggregate"]["mcp_successes"], len(scenarios()))
        self.assertGreater(record["aggregate"]["mean_bytes_reduction"], 0)

    def test_results_can_be_written(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "effectiveness.json"
            write_results(path, run_benchmark("baseline"))
            record = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(record["mode"], "baseline")
        self.assertIsNone(record["aggregate"])

    def test_ab_evaluation_is_reproducible_and_paired(self):
        first = run_ab_evaluation(repetitions=3, seed=17)
        second = run_ab_evaluation(repetitions=3, seed=17)
        self.assertEqual(first["schedules"], second["schedules"])
        self.assertEqual(len(first["records"]), 3 * len(scenarios()) * 2)
        self.assertTrue(
            all(
                comparison["baseline"]["runs"] == 3
                for comparison in first["comparisons"]
            )
        )
        self.assertTrue(
            all(comparison["mcp"]["runs"] == 3 for comparison in first["comparisons"])
        )
        self.assertEqual(
            first["controls"]["telemetry"], "none; all measurements are local"
        )

    def test_ab_evaluation_reports_variation_and_recommendations(self):
        record = run_ab_evaluation(repetitions=2)
        comparison = record["comparisons"][0]
        self.assertIn("stdev_time_seconds", comparison["baseline"])
        self.assertIn("mean_bytes_reduction", comparison)
        self.assertTrue(record["recommendations"])

    def test_ab_evaluation_rejects_non_positive_repetitions(self):
        with self.assertRaises(ValueError):
            run_ab_evaluation(repetitions=0)

    def test_consolidation_benchmark_is_paired_and_successful(self):
        first = run_consolidation_benchmark(repetitions=2, seed=17)
        second = run_consolidation_benchmark(repetitions=2, seed=17)

        self.assertEqual(first["schedules"], second["schedules"])
        self.assertEqual(len(first["records"]), 4)
        self.assertEqual(first["summaries"]["sequential"]["success_rate"], 1.0)
        self.assertEqual(first["summaries"]["consolidated"]["success_rate"], 1.0)
        self.assertGreater(first["comparison"]["overview_bytes_reduction"], 0)
        self.assertTrue(
            all(record["retrievals"] == len(scenarios()) for record in first["records"])
        )

    def test_consolidation_benchmark_rejects_non_positive_repetitions(self):
        with self.assertRaises(ValueError):
            run_consolidation_benchmark(repetitions=0)

    def test_summary_benchmark_measures_representative_capture_outcomes(self):
        record = run_summary_benchmark()
        self.assertEqual(record["benchmark"], "capture-summary")
        self.assertEqual(record["aggregate"]["task_count"], 5)
        self.assertAlmostEqual(
            record["aggregate"]["mean_byte_reduction"],
            sum(item["byte_reduction"] for item in record["records"])
            / len(record["records"]),
        )
        self.assertAlmostEqual(
            record["aggregate"]["mean_token_proxy_reduction"],
            sum(item["token_proxy_reduction"] for item in record["records"])
            / len(record["records"]),
        )
        self.assertAlmostEqual(
            record["aggregate"]["mean_prompt_byte_reduction"],
            sum(item["prompt_byte_reduction"] for item in record["records"])
            / len(record["records"]),
        )
        self.assertAlmostEqual(
            record["aggregate"]["mean_prompt_token_proxy_reduction"],
            sum(item["prompt_token_proxy_reduction"] for item in record["records"])
            / len(record["records"]),
        )
        self.assertTrue(
            all(
                item["full_output_available_for_retrieval"]
                for item in record["records"]
            )
        )
        self.assertTrue(all(item["retrieval_verified"] for item in record["records"]))
        self.assertTrue(
            all(item["payload_shapes_aligned"] for item in record["records"])
        )
        self.assertEqual(
            {item["task_id"] for item in record["records"]},
            {
                "successful-test",
                "failed-test",
                "noisy-build",
                "truncated-command",
                "timed-out-command",
            },
        )

    def test_mcp_result_size_includes_text_and_structured_channels(self):
        result = CallToolResult(
            content=[TextContent(type="text", text="readable result")],
            structured_content={"status": "ok", "data": {"capture_id": "capture-1"}},
        )
        serialized = result.model_dump_json(by_alias=True)
        payload = json.loads(serialized)

        self.assertIn("readable result", json.dumps(payload))
        self.assertEqual(payload["structuredContent"]["status"], "ok")
        self.assertEqual(
            benchmark_effectiveness._mcp_tool_result_bytes(result),
            len(serialized.encode("utf-8")),
        )

    def test_summary_benchmark_preserves_caller_engine_on_success_and_failure(self):
        original_engine = EphemeralEngine(
            max_captures=2,
            embedding_warmup=False,
            semantic_prefetch=False,
        )
        capture = original_engine.ingest("caller capture", label="caller")
        contexts = []
        create_context = create_service_context

        def create_isolated_context(*args, **kwargs):
            context = create_context(*args, **kwargs)
            contexts.append(context)
            return context

        try:
            with patch.object(
                benchmark_effectiveness,
                "create_service_context",
                side_effect=create_isolated_context,
            ):
                run_summary_benchmark()
            self.assertIsNotNone(original_engine.get_capture(capture.capture_id))
            with (
                patch.object(
                    benchmark_effectiveness,
                    "create_service_context",
                    side_effect=create_isolated_context,
                ),
                patch.object(
                    benchmark_effectiveness,
                    "_call_mcp_tool",
                    side_effect=RuntimeError("benchmark failure"),
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, "benchmark failure"):
                    run_summary_benchmark()
            self.assertIsNotNone(original_engine.get_capture(capture.capture_id))
            self.assertEqual(len(contexts), 2)
            self.assertTrue(all(context.closing for context in contexts))
        finally:
            original_engine.shutdown()

    def test_summary_benchmark_surfaces_errors_from_tool_handlers(self):
        original_call = benchmark_effectiveness._call_mcp_tool

        async def fail_selected_tool(app, tool_name, arguments, selected_tool, message):
            if tool_name == selected_tool:
                return SimpleNamespace(
                    structured_content={
                        "status": "error",
                        "error": {"code": "benchmark_failure", "message": message},
                    }
                )
            return await original_call(app, tool_name, arguments)

        for tool_name, message in (
            ("execute_and_capture", "command execution failed"),
            ("get_capture_summary", "capture summary unavailable"),
        ):

            async def fail_current_tool(
                app,
                requested_tool,
                arguments,
                selected_tool=tool_name,
                failure_message=message,
            ):
                return await fail_selected_tool(
                    app,
                    requested_tool,
                    arguments,
                    selected_tool,
                    failure_message,
                )

            with (
                self.subTest(tool=tool_name),
                patch.object(
                    benchmark_effectiveness,
                    "_call_mcp_tool",
                    side_effect=fail_current_tool,
                ),
            ):
                with self.assertRaisesRegex(RuntimeError, message):
                    run_summary_benchmark()

    def test_smoke_workload_result_reports_scenarios_and_aggregate(self):
        result = workload_result(run_benchmark())
        self.assertEqual(result["workload"]["name"], "mcp-effectiveness-smoke")
        self.assertEqual(result["workload"]["kind"], "evaluation")
        self.assertEqual(len(result["runs"]), 2 * len(scenarios()))
        self.assertEqual(result["runs"][0]["id"], "large-build-baseline")
        self.assertEqual(
            result["runs"][0]["measurements"]["estimated_tokens"]["value"], None
        )
        self.assertEqual(result["measurements"]["mcp_success_rate"]["value"], 1.0)
        self.assertGreater(
            result["measurements"]["bytes_examined_reduction"]["value"], 0
        )
        baseline_only = workload_result(run_benchmark("baseline"))
        self.assertEqual(baseline_only["measurements"], {})
        self.assertEqual(len(baseline_only["runs"]), len(scenarios()))

    def test_paired_ab_workload_result_reports_both_modes_per_scenario(self):
        result = workload_result(run_ab_evaluation(repetitions=2, seed=5))
        self.assertEqual(result["workload"]["name"], "mcp-effectiveness-paired-ab")
        self.assertEqual(result["workload"]["parameters"]["seed"], 5)
        self.assertEqual(len(result["runs"]), 2 * len(scenarios()))
        mcp = next(item for item in result["runs"] if item["labels"]["mode"] == "mcp")
        self.assertEqual(mcp["measurements"]["wall_time_seconds"]["samples"], 2)
        self.assertIn("bytes_examined_reduction", mcp["measurements"])
        self.assertIn("local_overhead_ratio", mcp["measurements"])
        baseline = next(
            item for item in result["runs"] if item["labels"]["mode"] == "baseline"
        )
        self.assertNotIn("bytes_examined_reduction", baseline["measurements"])
        self.assertEqual(benchmark_effectiveness._rate_status(0.5), "partial")
        self.assertEqual(benchmark_effectiveness._rate_status(0.0), "failure")

    def test_rss_sample_count_excludes_unavailable_observations(self):
        records = [
            {
                "time_seconds": 1.0,
                "success": True,
                "bytes_examined": 10,
                "reruns": 0,
                "rss_delta_bytes": 100,
            },
            {
                "time_seconds": 2.0,
                "success": True,
                "bytes_examined": 20,
                "reruns": 0,
                "rss_delta_bytes": None,
            },
        ]
        summary = benchmark_effectiveness._mode_summary(records)
        self.assertEqual(summary["runs"], 2)
        self.assertEqual(summary["rss_samples"], 1)
        self.assertEqual(summary["mean_rss_delta_bytes"], 100.0)

        record = {
            "schema_version": 1,
            "repetitions": 2,
            "seed": 5,
            "controls": {},
            "comparisons": [
                {
                    "scenario": "sample",
                    "baseline": summary,
                    "mcp": summary,
                    "mcp_useful_search_rate": 1.0,
                    "mean_bytes_reduction": 0.5,
                    "local_mcp_overhead_ratio": 1.0,
                }
            ],
        }
        result = benchmark_effectiveness._ab_result(record)
        for run in result["runs"]:
            self.assertEqual(run["measurements"]["rss_delta_bytes"]["samples"], 1)

    def test_consolidation_workload_result_reports_reductions(self):
        result = workload_result(run_consolidation_benchmark(repetitions=2, seed=5))
        self.assertEqual(result["workload"]["name"], "mcp-effectiveness-consolidation")
        self.assertEqual(
            [item["id"] for item in result["runs"]], ["sequential", "consolidated"]
        )
        self.assertEqual(
            set(result["measurements"]),
            {"overview_bytes_reduction", "retrieval_bytes_reduction", "time_ratio"},
        )
        self.assertEqual(
            result["runs"][0]["measurements"]["success_rate"]["value"], 1.0
        )

    def test_summary_workload_result_reports_token_proxies_and_verification(self):
        record = run_summary_benchmark()
        result = workload_result(record)
        self.assertEqual(result["workload"]["name"], "capture-summary")
        self.assertEqual(result["status"], "success")
        run = result["runs"][0]
        self.assertEqual(run["labels"]["task_id"], record["records"][0]["task_id"])
        self.assertEqual(
            run["measurements"]["retained_summary_tokens"]["value"],
            record["records"][0]["compact_token_proxy"],
        )
        self.assertEqual(
            run["measurements"]["estimated_tokens"]["note"],
            benchmark_effectiveness.TOKEN_PROXY_NOTE,
        )
        self.assertEqual(
            result["measurements"]["task_count"]["value"], len(record["records"])
        )
        record["records"][0]["retrieval_verified"] = False
        failed = workload_result(record)
        self.assertEqual(failed["status"], "partial")
        self.assertEqual(failed["runs"][0]["status"], "failure")
        self.assertTrue(failed["runs"][0]["errors"])

    def test_result_flag_emits_json_on_stdout(self):
        argv = ["benchmark_effectiveness.py", "--mode", "baseline", "--result", "-"]
        with (
            patch("sys.argv", argv),
            patch("sys.stdout", new_callable=io.StringIO) as stdout,
            patch("sys.stderr", new_callable=io.StringIO) as stderr,
        ):
            benchmark_effectiveness.main()
        result = wr.validate_result(json.loads(stdout.getvalue()))
        self.assertEqual(result["workload"]["parameters"]["mode"], "baseline")
        self.assertEqual(json.loads(stderr.getvalue())["mode"], "baseline")

    def test_run_mode_arguments_are_mutually_exclusive(self):
        argvs = (
            ["benchmark_effectiveness.py", "--summary", "--ab-runs", "1"],
            ["benchmark_effectiveness.py", "--summary", "--consolidation-runs", "1"],
            [
                "benchmark_effectiveness.py",
                "--ab-runs",
                "1",
                "--consolidation-runs",
                "1",
            ],
        )
        for argv in argvs:
            with self.subTest(argv=argv):
                with (
                    patch("sys.argv", argv),
                    patch("sys.stderr", new_callable=io.StringIO),
                ):
                    with self.assertRaises(SystemExit):
                        benchmark_effectiveness.main()

    def test_cli_rejects_non_positive_selected_run_counts(self):
        for option in ("--ab-runs", "--consolidation-runs"):
            with self.subTest(option=option):
                stderr = io.StringIO()
                with (
                    patch("sys.argv", ["benchmark_effectiveness.py", option, "0"]),
                    patch("sys.stderr", stderr),
                ):
                    with self.assertRaises(SystemExit):
                        benchmark_effectiveness.main()

                self.assertIn(f"{option} must be positive", stderr.getvalue())

    def test_cli_dispatches_selected_run_mode(self):
        cases = (
            ("run_benchmark", (("both",), {}), []),
            ("run_summary_benchmark", ((), {}), ["--summary"]),
            (
                "run_ab_evaluation",
                ((3, 20260907), {}),
                ["--ab-runs", "3"],
            ),
            (
                "run_consolidation_benchmark",
                ((4, 20260907), {}),
                ["--consolidation-runs", "4"],
            ),
        )
        for function_name, expected_call, arguments in cases:
            with self.subTest(function_name=function_name):
                with patch("sys.argv", ["benchmark_effectiveness.py", *arguments]):
                    with patch.object(
                        benchmark_effectiveness,
                        function_name,
                        return_value={"selected": function_name},
                    ) as selected:
                        benchmark_effectiveness.main()
                self.assertEqual(selected.call_args.args, expected_call[0])
                self.assertEqual(selected.call_args.kwargs, expected_call[1])


if __name__ == "__main__":
    unittest.main()
