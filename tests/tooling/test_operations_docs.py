"""Tests for operational documentation invariants."""

import hashlib
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.paths import REPOSITORY_ROOT


class TestOperationsDocs(unittest.TestCase):
    def test_packaged_readmes_match_supported_python_versions(self):
        expected = "Requires Python 3.11 or 3.12."
        paths = (
            REPOSITORY_ROOT / "README.md",
            REPOSITORY_ROOT / "packaging" / "full" / "README.md",
            REPOSITORY_ROOT / "packaging" / "lexical" / "README.md",
        )

        for path in paths:
            with self.subTest(path=path.name):
                self.assertIn(expected, path.read_text(encoding="utf-8"))

    def test_full_packaged_documentation_index_includes_workload_results(self):
        source = (REPOSITORY_ROOT / "packaging" / "full" / "README.md").read_text(
            encoding="utf-8"
        )

        self.assertIn(
            "| Workload result formats and comparisons | [Workload results]",
            source,
        )

    def test_dependency_audit_and_release_check_responsibilities_are_documented(self):
        source = (REPOSITORY_ROOT / "OPERATIONS.md").read_text(encoding="utf-8")
        section = source.split(
            "### Dependency and SDK compatibility audit",
            1,
        )[1].split("\n### ", 1)[0]
        normalized_section = " ".join(section.split())

        self.assertIn("does not validate package versions", normalized_section)
        self.assertIn("`scripts/release_checks.py`", normalized_section)
        self.assertIn("`urllib3>=2.8.0`", normalized_section)

    def test_manual_recovery_identity_gates_every_removal(self):
        source = (REPOSITORY_ROOT / "OPERATIONS.md").read_text(encoding="utf-8")
        section = source.split(
            "### Manual recovery for blocked execution state",
            1,
        )[1].split("\n### ", 1)[0]
        match = re.search(
            r"[ \t]*```bash\n(?P<script>[ \t]*EXECUTION_ID='the-execution-id'.*?)[ \t]*```",
            section,
            re.DOTALL,
        )
        self.assertIsNotNone(match)
        script = match.group("script")

        for label, script_id, record_id, expected_status in (
            ("matching identity", "actual-execution-id", "actual-execution-id", 0),
            ("mismatched identity", "wrong-execution-id", "actual-execution-id", 1),
        ):
            with (
                self.subTest(label=label),
                tempfile.TemporaryDirectory() as directory,
            ):
                state_dir = Path(directory)
                digest = hashlib.sha256(script_id.encode("utf-8")).hexdigest()
                record_path = state_dir / f"{digest}.json"
                summary_path = state_dir / f"{digest}.summary.json"
                reservation_path = state_dir / f".checkpoint-{digest}.json"
                for path in (record_path, summary_path, reservation_path):
                    path.write_text(
                        json.dumps({"execution_id": record_id}), encoding="utf-8"
                    )

                environment = os.environ.copy()
                environment["STATE_DIR"] = str(state_dir)
                completed = subprocess.run(
                    ["bash", "-c", script.replace("the-execution-id", script_id)],
                    env=environment,
                    check=False,
                )

                self.assertEqual(completed.returncode, expected_status)
                self.assertEqual(record_path.exists(), expected_status != 0)
                self.assertEqual(summary_path.exists(), expected_status != 0)
                self.assertEqual(reservation_path.exists(), expected_status != 0)


if __name__ == "__main__":
    unittest.main()
