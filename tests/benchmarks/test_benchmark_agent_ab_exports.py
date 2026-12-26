"""Compatibility tests for the split agent A/B benchmark modules."""

from __future__ import annotations

import unittest

import benchmarks.benchmark_agent_ab as benchmark_agent_ab


EXPECTED_EXPORTS = frozenset(
    {
        "Any",
        "CODEX_PROFILE_IDENTITY_FIELDS",
        "CONTEXT_PROXY_NOTE",
        "DATA_PATH_BYTE_FIELDS",
        "DEFAULT_AGENT_AB_SEED",
        "DEFAULT_ALPHA",
        "DEFAULT_DESIGN_SEED",
        "DEFAULT_EFFECT",
        "DEFAULT_EXPLORATORY_REPETITIONS",
        "DEFAULT_POWER_SIMULATIONS",
        "DEFAULT_PRACTICAL_EFFECT",
        "DEFAULT_TARGET_POWER",
        "EXPOSURE_STATES",
        "FINAL_LOOK_ALPHA",
        "LEGACY_PROTOCOL_FIELDS",
        "LINE_REFERENCE_DIAGNOSTIC_CATEGORIES",
        "MCP_FAILURE_CATEGORIES",
        "MCP_FAILURE_DIAGNOSTIC_FIELDS",
        "MCP_REQUEST_TYPES",
        "MCP_RESULT_STATUSES",
        "MCP_TOOL_EVENT_NAMES",
        "METRICS",
        "MODES",
        "NormalDist",
        "PAIRED_MEASUREMENTS",
        "Path",
        "PILOT_PARAMETER_FAMILY_ALPHA",
        "PROTOCOL_FIELDS",
        "RECORDS_SCHEMA_VERSION",
        "RECORD_MEASUREMENTS",
        "RUN_KEYS",
        "RUN_KEYS_V10",
        "RUN_KEYS_V11",
        "RUN_KEYS_V12",
        "RUN_KEYS_V13",
        "RUN_KEYS_V14",
        "RUN_KEYS_V2",
        "RUN_KEYS_V3",
        "RUN_KEYS_V4",
        "RUN_KEYS_V5",
        "RUN_KEYS_V6",
        "RUN_KEYS_V7",
        "RUN_KEYS_V8",
        "RUN_KEYS_V9",
        "SCENARIO_EFFECTS",
        "SCENARIO_POWERS",
        "SCHEMA_VERSION",
        "STAGE_ALPHA_SPENDING",
        "STAGE_PERCENTAGES",
        "SUMMARY_SCHEMA_VERSION",
        "TASKS",
        "TASK_FIXTURE_VERSION",
        "TASK_RUBRIC_VERSION",
        "argparse",
        "bootstrap_discordance_upper",
        "build_power_design",
        "build_schedule",
        "estimate_pair_probabilities",
        "exact_mcnemar_pvalue",
        "holm_adjust",
        "json",
        "lru_cache",
        "main",
        "math",
        "newcombe_paired_score_interval",
        "random",
        "re",
        "records_workload_result",
        "schedule_is_powered",
        "schedule_uses_staged_looks",
        "select_simulated_repetitions",
        "statistics",
        "stage_repetitions",
        "summarize_records",
        "summary_workload_result",
        "wr",
        "validate_records",
        "validate_schedule_extension",
    }
)

PRIVATE_HELPERS = frozenset(
    {
        "_bootstrap_model_inputs",
        "_default_power_design",
        "_failure_group_sort_key",
        "_invocation_completed",
        "_is_nonnegative_finite_number",
        "_metric_value",
        "_mode_status",
        "_optional_positive_stats",
        "_optional_stats",
        "_parse_codex_profile_json",
        "_pilot_cost_profile",
        "_rate_status",
        "_read_json",
        "_resolve_pilot_codex_profile",
        "_resolve_pilot_identity",
        "_run_key",
        "_scenario_discordance",
        "_scenario_model_cases",
        "_stage_repetition_counts",
        "_statistical_adequacy",
        "_stats",
        "_stats_measurement",
        "_usage_accounting",
        "_validate_codex_profile_identity",
        "_validate_protocol",
    }
)


class TestBenchmarkAgentAbExports(unittest.TestCase):
    def test_all_matches_legacy_surface(self):
        self.assertEqual(
            len(benchmark_agent_ab.__all__), len(set(benchmark_agent_ab.__all__))
        )
        self.assertEqual(set(benchmark_agent_ab.__all__), EXPECTED_EXPORTS)

    def test_wildcard_import_matches_legacy_surface(self):
        namespace = {}
        exec("from benchmarks.benchmark_agent_ab import *", namespace)
        self.assertEqual(set(namespace) - {"__builtins__"}, EXPECTED_EXPORTS)

    def test_private_helpers_remain_directly_importable(self):
        for name in PRIVATE_HELPERS:
            with self.subTest(name=name):
                self.assertTrue(hasattr(benchmark_agent_ab, name))

    def test_wildcard_import_excludes_private_helpers(self):
        namespace = {}
        exec("from benchmarks.benchmark_agent_ab import *", namespace)
        self.assertFalse(PRIVATE_HELPERS & set(namespace))

    def test_schedule_extension_docstring_is_available(self):
        self.assertEqual(
            benchmark_agent_ab.validate_schedule_extension.__doc__,
            "Require an extension to preserve the seed, rubric, and full old prefix.",
        )

    def test_every_export_resolves(self):
        for name in EXPECTED_EXPORTS:
            with self.subTest(name=name):
                self.assertTrue(hasattr(benchmark_agent_ab, name))


if __name__ == "__main__":
    unittest.main()
