"""Tests for deterministic, privacy-safe agent A/B fixtures."""

import subprocess
import tempfile
import unittest
from pathlib import Path

from benchmarks.benchmark_agent_ab import TASK_FIXTURE_VERSION
from benchmarks.benchmark_agent_ab_fixtures import (
    FIXTURE_VERSION,
    build_manifest,
    create_fixture,
)


class TestAgentAbFixtures(unittest.TestCase):
    def test_manifest_has_balanced_tasks_and_success_criteria(self):
        manifest = build_manifest()
        self.assertEqual(FIXTURE_VERSION, TASK_FIXTURE_VERSION)
        self.assertEqual(manifest["fixture_version"], TASK_FIXTURE_VERSION)
        self.assertEqual(manifest["rubric_version"], 6)
        self.assertIn("synthetic", manifest["privacy"])
        self.assertEqual(len(manifest["tasks"]), 4)
        for task in manifest["tasks"].values():
            self.assertTrue(task["prompt"])
            self.assertTrue(task["signal_marker"])
            criteria = task["success_criteria"]
            self.assertTrue(criteria["description"])
            self.assertGreaterEqual(
                len(criteria["required_phrases"])
                + len(criteria.get("required_line_numbers", []))
                + len(criteria.get("required_source_locations", [])),
                2,
            )
            self.assertIn(task["signal_marker"], criteria["required_phrases"])
            self.assertTrue(task["output_profile"])
            schema = task["response_schema"]
            self.assertEqual(schema["type"], "object")
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["required"]), set(schema["properties"]))
            self.assertTrue(
                all(
                    value["type"] == "string" for value in schema["properties"].values()
                )
            )
        self.assertEqual(
            manifest["tasks"]["targeted-inspection"]["success_criteria"][
                "required_phrases"
            ],
            ["TARGETED_SIGNAL"],
        )
        self.assertEqual(
            manifest["tasks"]["targeted-inspection"]["success_criteria"][
                "required_line_numbers"
            ],
            [32],
        )
        self.assertIn(
            "command-output line in the format `line <number>`",
            manifest["tasks"]["targeted-inspection"]["prompt"],
        )
        self.assertIn(
            "command-output line number",
            manifest["tasks"]["targeted-inspection"]["success_criteria"]["description"],
        )
        self.assertEqual(
            manifest["tasks"]["build-log-search"]["success_criteria"][
                "required_phrases"
            ],
            ["BUILD_FAILURE_SIGNAL", "src/parser.c"],
        )
        self.assertEqual(
            manifest["tasks"]["build-log-search"]["success_criteria"][
                "required_source_locations"
            ],
            [{"path": "src/parser.c", "line": 917}],
        )

    def test_create_fixture_is_deterministic_and_contains_no_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            second_destination = Path(directory) / "fixture-copy"
            create_fixture(destination)
            create_fixture(second_destination)

            def snapshot(root):
                return {
                    path.relative_to(root): path.read_bytes()
                    for path in sorted(root.rglob("*"))
                    if path.is_file()
                }

            self.assertEqual(snapshot(destination), snapshot(second_destination))
            emitter = destination / "emit_log.py"
            self.assertTrue(emitter.is_file())
            self.assertTrue((destination / "FIXTURE.md").is_file())
            self.assertFalse((destination / "tests.log").exists())
            self.assertNotIn(
                "TARGETED_SIGNAL",
                (destination / "FIXTURE.md").read_text(encoding="utf-8"),
            )
            workflows = (
                ("targeted", "TARGETED_SIGNAL", "TARGETED_SIGNAL", 32),
                ("tests", "TEST_FAILURE_SIGNAL", "test_case_1379", 1602),
                ("build", "BUILD_FAILURE_SIGNAL", "src/parser.c:917", 2002),
            )
            for workflow, signal, supporting_phrase, line_count in workflows:
                output = subprocess.check_output(
                    ["python3", str(emitter), workflow], text=True
                )
                self.assertEqual(len(output.splitlines()), line_count)
                matching_lines = [
                    line for line in output.splitlines() if signal in line
                ]
                self.assertEqual(len(matching_lines), 1)
                self.assertIn(supporting_phrase, output)

    def test_create_fixture_rejects_nonempty_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            destination.mkdir()
            (destination / "existing").write_text("keep", encoding="utf-8")
            with self.assertRaises(ValueError):
                create_fixture(destination)

    def test_create_fixture_rejects_file_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            destination.write_text("not a directory", encoding="utf-8")
            with self.assertRaises(ValueError):
                create_fixture(destination)


if __name__ == "__main__":
    unittest.main()
