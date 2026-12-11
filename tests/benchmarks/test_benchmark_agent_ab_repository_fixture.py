"""Tests for the repository-shaped agent A/B fixture."""

import io
import json
import runpy
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from benchmarks.benchmark_agent_ab import TASK_FIXTURE_VERSION
from benchmarks.benchmark_agent_ab_repository_fixture import (
    PROFILE,
    build_manifest,
    create_fixture,
)
from tests.paths import REPOSITORY_ROOT


class TestRepositoryFixture(unittest.TestCase):
    def test_manifest_describes_repository_workflows(self):
        manifest = build_manifest()
        self.assertEqual(manifest["fixture_version"], TASK_FIXTURE_VERSION)
        self.assertEqual(manifest["rubric_version"], 6)
        self.assertEqual(manifest["profile"], PROFILE)
        self.assertIn("synthetic", manifest["privacy"])
        self.assertEqual(len(manifest["tasks"]), 4)
        self.assertTrue(
            all(
                "repository_checks.py" in task["prompt"]
                for task in manifest["tasks"].values()
            )
        )
        for task in manifest["tasks"].values():
            criteria = task["success_criteria"]
            self.assertTrue(criteria["description"])
            self.assertGreaterEqual(
                len(criteria["required_phrases"])
                + len(criteria.get("required_line_numbers", []))
                + len(criteria.get("required_source_locations", [])),
                2,
            )
            self.assertIn(task["signal_marker"], criteria["required_phrases"])
        targeted = manifest["tasks"]["targeted-inspection"]["success_criteria"]
        self.assertEqual(
            targeted["required_phrases"],
            ["TARGETED_SIGNAL", "src/packet_parser/parser.py"],
        )
        self.assertEqual(
            targeted["required_source_locations"],
            [{"path": "src/packet_parser/parser.py", "line": 12}],
        )
        self.assertEqual(targeted["required_line_numbers"], [32])
        self.assertIn(
            "source location in the format `<path>:<source-line>`",
            manifest["tasks"]["targeted-inspection"]["prompt"],
        )
        self.assertIn(
            "command-output line in the format `line <number>`",
            manifest["tasks"]["targeted-inspection"]["prompt"],
        )
        self.assertIn("correct source location", targeted["description"])
        self.assertIn("correct command-output line number", targeted["description"])
        build = manifest["tasks"]["build-log-search"]["success_criteria"]
        self.assertEqual(
            build["required_phrases"], ["BUILD_FAILURE_SIGNAL", "src/parser.c"]
        )
        self.assertEqual(
            build["required_source_locations"], [{"path": "src/parser.c", "line": 917}]
        )

    def test_fixture_has_layout_and_deterministic_workflow_output(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            create_fixture(destination)
            self.assertTrue((destination / "pyproject.toml").is_file())
            self.assertTrue((destination / "src/packet_parser/parser.py").is_file())
            self.assertTrue((destination / "tests/test_parser.py").is_file())
            checks = destination / "tools/repository_checks.py"
            self.assertTrue(checks.stat().st_mode & 0o111)
            workflows = (
                ("targeted", "TARGETED_SIGNAL", "src/packet_parser/parser.py", 32),
                ("tests", "TEST_FAILURE_SIGNAL", "test_case_1379", 1602),
                ("build", "BUILD_FAILURE_SIGNAL", "src/parser.c:917", 2002),
            )
            for workflow, signal, supporting_phrase, line_count in workflows:
                output = subprocess.check_output(
                    ["python3", str(checks), workflow], text=True
                )
                self.assertEqual(len(output.splitlines()), line_count)
                self.assertIn(signal, output)
                self.assertIn(supporting_phrase, output)

    def test_fixture_rejects_nonempty_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            destination.mkdir()
            (destination / "existing").write_text("keep", encoding="utf-8")
            with self.assertRaises(ValueError):
                create_fixture(destination)

    def test_fixture_rejects_file_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "fixture"
            destination.write_text("not a directory", encoding="utf-8")
            with self.assertRaises(ValueError):
                create_fixture(destination)

    def test_command_line_writes_fixture_and_versioned_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture = Path(directory) / "fixture"
            manifest = Path(directory) / "output" / "manifest.json"
            arguments = [
                "benchmark_agent_ab_repository_fixture.py",
                "--fixture-output",
                str(fixture),
                "--manifest-output",
                str(manifest),
            ]
            output = io.StringIO()
            script = (
                REPOSITORY_ROOT
                / "benchmarks"
                / "benchmark_agent_ab_repository_fixture.py"
            )
            with patch.object(sys, "argv", arguments), redirect_stdout(output):
                runpy.run_path(str(script), run_name="__main__")

            self.assertTrue((fixture / "tools/repository_checks.py").is_file())
            self.assertEqual(
                json.loads(manifest.read_text(encoding="utf-8")), build_manifest()
            )
            self.assertEqual(json.loads(output.getvalue())["manifest"], str(manifest))


if __name__ == "__main__":
    unittest.main()
