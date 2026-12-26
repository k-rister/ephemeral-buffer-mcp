"""Tests for the dependency audit policy."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from scripts.dependency_audit import (
    DEFAULT_EXCEPTIONS,
    EDITABLE_SKIP_REASON,
    check_runtime_imports,
    exceptions_for_python,
    load_exceptions,
    main,
    run_audit,
    validate_report,
)


class TestDependencyAudit(unittest.TestCase):
    def test_runtime_imports_map_to_declared_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "pyproject.toml"
            package = root / "src" / "example_package"
            package.mkdir(parents=True)
            project.write_text(
                "\n".join(
                    [
                        "[project]",
                        'name = "example-package"',
                        'dependencies = ["anyio>=4.9,<5"]',
                        "[project.optional-dependencies]",
                        'semantic = ["huggingface-hub>=0.20,<3"]',
                    ]
                ),
                encoding="utf-8",
            )
            (package / "__init__.py").write_text(
                "\n".join(
                    [
                        "from __future__ import annotations",
                        "import anyio",
                        "from huggingface_hub import snapshot_download",
                    ]
                ),
                encoding="utf-8",
            )

            self.assertEqual(check_runtime_imports(project, package), [])

    def test_runtime_import_audit_ignores_audited_package_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "pyproject.toml"
            package = root / "src" / "example_package"
            package.mkdir(parents=True)
            project.write_text(
                '[project]\nname = "example-package"\ndependencies = ["anyio>=4.9,<5"]\n',
                encoding="utf-8",
            )
            (package / "__init__.py").write_text(
                "import anyio\nimport example_package\n",
                encoding="utf-8",
            )

            self.assertEqual(check_runtime_imports(project, package), [])

    def test_runtime_import_audit_rejects_undeclared_imports(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "pyproject.toml"
            package = root / "src" / "example_package"
            package.mkdir(parents=True)
            project.write_text(
                '[project]\nname = "example-package"\ndependencies = []\n',
                encoding="utf-8",
            )
            (package / "__init__.py").write_text(
                "import anyio\n",
                encoding="utf-8",
            )

            errors = check_runtime_imports(project, package)

            self.assertEqual(
                errors,
                ["Runtime import 'anyio' is not declared in pyproject.toml"],
            )

    def test_runtime_import_audit_maps_overridden_import_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "pyproject.toml"
            package = root / "src" / "example_package"
            package.mkdir(parents=True)
            project.write_text(
                "\n".join(
                    [
                        "[project]",
                        'name = "example-package"',
                        "dependencies = [",
                        '    "pillow>=11,<12",',
                        '    "python-dateutil>=2.9,<3",',
                        '    "pyyaml>=6,<7",',
                        "]",
                    ]
                ),
                encoding="utf-8",
            )
            (package / "__init__.py").write_text(
                "\n".join(
                    [
                        "from dateutil import parser",
                        "from PIL import Image",
                        "import yaml",
                    ]
                ),
                encoding="utf-8",
            )

            self.assertEqual(check_runtime_imports(project, package), [])

    def test_runtime_import_audit_still_requires_overridden_distribution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "pyproject.toml"
            package = root / "src" / "example_package"
            package.mkdir(parents=True)
            project.write_text(
                '[project]\nname = "example-package"\ndependencies = []\n',
                encoding="utf-8",
            )
            (package / "__init__.py").write_text(
                "import yaml\n",
                encoding="utf-8",
            )

            errors = check_runtime_imports(project, package)

            self.assertEqual(
                errors,
                ["Runtime import 'yaml' is not declared in pyproject.toml"],
            )

    def test_runtime_import_audit_fails_closed_for_invalid_package(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            project = root / "pyproject.toml"
            file_package = root / "src" / "example_package.py"
            empty_package = root / "src" / "empty_package"
            project.write_text(
                '[project]\nname = "example-package"\ndependencies = []\n',
                encoding="utf-8",
            )
            file_package.parent.mkdir(parents=True)
            file_package.write_text("", encoding="utf-8")
            empty_package.mkdir(parents=True)
            cases = {
                "missing": (
                    root / "src" / "missing_package",
                    "Runtime package directory is missing or not a directory: "
                    f"{root / 'src' / 'missing_package'}",
                ),
                "file": (
                    file_package,
                    "Runtime package directory is missing or not a directory: "
                    f"{file_package}",
                ),
                "empty": (
                    empty_package,
                    f"Runtime package contains no Python source files: {empty_package}",
                ),
            }

            for label, (package, expected_error) in cases.items():
                with self.subTest(case=label):
                    self.assertEqual(
                        check_runtime_imports(project, package),
                        [expected_error],
                    )

    def test_metadata_only_mode_skips_pip_audit(self):
        argv = ["dependency_audit.py", "--metadata-only"]
        with (
            patch("scripts.dependency_audit.run_audit") as audit,
            patch("scripts.dependency_audit.check_runtime_imports", return_value=[]),
            patch("sys.argv", argv),
        ):
            result = main()

        self.assertEqual(result, 0)
        audit.assert_not_called()

    def test_exception_policy_is_empty_for_supported_python_versions(self):
        exceptions = load_exceptions(DEFAULT_EXCEPTIONS)

        self.assertEqual(exceptions, [])
        self.assertEqual(exceptions_for_python(exceptions, "3.11"), [])
        self.assertEqual(exceptions_for_python(exceptions, "3.12"), [])

    def test_unscoped_exceptions_apply_to_every_python_version(self):
        exception = {
            "package": "example-package",
            "version": "1.0.0",
            "vulnerability_ids": ["GHSA-example"],
            "issue": "https://example.com/issue/1",
        }

        self.assertEqual(exceptions_for_python([exception], "3.11"), [exception])

    def test_unapproved_advisory_fails_when_policy_is_empty(self):
        report = {
            "dependencies": [
                {
                    "name": "filelock",
                    "version": "3.32.5",
                    "vulns": [{"id": "CVE-2026-112906"}],
                }
            ]
        }

        errors, matched = validate_report(report, [])

        self.assertEqual(matched, [])
        self.assertEqual(
            errors,
            ["Unapproved vulnerability: filelock==3.32.5 CVE-2026-112906"],
        )

    def test_clean_report_passes_without_exceptions(self):
        errors, matched = validate_report(
            {"dependencies": [{"name": "numpy", "version": "2.5.2", "vulns": []}]}, []
        )

        self.assertEqual(errors, [])
        self.assertEqual(matched, [])

    def test_skipped_editable_dependency_is_valid(self):
        report = {
            "dependencies": [
                {
                    "name": "ephemeral-buffer-mcp-core",
                    "skip_reason": EDITABLE_SKIP_REASON,
                }
            ]
        }

        errors, matched = validate_report(report, [])

        self.assertEqual(errors, [])
        self.assertEqual(matched, [])

    def test_non_editable_skip_reasons_fail_closed(self):
        skip_reasons = [
            "could not deduce package version from URL requirement",
            "Package has invalid version and could not be audited: example (invalid)",
            "some future pip-audit skip reason",
        ]
        for skip_reason in skip_reasons:
            with self.subTest(skip_reason=skip_reason):
                report = {
                    "dependencies": [
                        {"name": "example-package", "skip_reason": skip_reason}
                    ]
                }

                errors, matched = validate_report(report, [])

                self.assertEqual(
                    errors,
                    ["pip-audit returned an unapproved skipped dependency record"],
                )
                self.assertEqual(matched, [])

    def test_editable_skip_reason_requires_a_valid_name(self):
        report = {"dependencies": [{"name": "", "skip_reason": EDITABLE_SKIP_REASON}]}

        errors, matched = validate_report(report, [])

        self.assertEqual(
            errors,
            ["pip-audit returned an unapproved skipped dependency record"],
        )
        self.assertEqual(matched, [])

    def test_exact_explicit_exception_still_matches(self):
        exception = {
            "package": "example-package",
            "version": "1.0.0",
            "vulnerability_ids": ["GHSA-example"],
            "issue": "https://example.com/issue/1",
            "reason": "A test fixture.",
        }
        report = {
            "dependencies": [
                {
                    "name": "example-package",
                    "version": "1.0.0",
                    "vulns": [{"id": "GHSA-example"}],
                }
            ]
        }

        errors, matched = validate_report(report, [exception])

        self.assertEqual(errors, [])
        self.assertIn("example-package==1.0.0", matched[0])

    def test_exception_policy_still_rejects_malformed_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(json.dumps({"exceptions": None}), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError, "must contain an 'exceptions' list"
            ):
                load_exceptions(policy)

    def test_exception_policy_rejects_malformed_python_version_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "exceptions": [
                            {
                                "package": "example-package",
                                "version": "1.0.0",
                                "vulnerability_ids": ["GHSA-example"],
                                "issue": "https://example.com/issue/1",
                                "python_version": "3",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "major.minor components"):
                load_exceptions(policy)

    def test_exception_policy_rejects_noncanonical_duplicate_python_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "exceptions": [
                            {
                                "package": "example-package",
                                "version": "1.0.0",
                                "vulnerability_ids": ["GHSA-example"],
                                "issue": "https://example.com/issue/1",
                                "python_version": "3.11",
                            },
                            {
                                "package": "example-package",
                                "version": "1.0.0",
                                "vulnerability_ids": ["GHSA-example"],
                                "issue": "https://example.com/issue/1",
                                "python_version": "03.11",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError, "Only one exception per package and Python scope"
            ):
                load_exceptions(policy)

    def test_audit_source_modes_build_the_expected_pip_audit_commands(self):
        completed = Mock(returncode=0, stdout='{"dependencies": []}', stderr="")
        requirements = Path("requirements.txt")
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(json.dumps({"exceptions": []}), encoding="utf-8")

            with patch(
                "scripts.dependency_audit.subprocess.run", return_value=completed
            ) as run:
                installed_result = run_audit(requirements, policy, installed=True)
                requirements_result = run_audit(requirements, policy)

        self.assertEqual((installed_result, requirements_result), (0, 0))
        expected_common = [
            sys.executable,
            "-m",
            "pip_audit",
            "--format=json",
            "--desc=off",
            "--aliases=off",
            "--progress-spinner=off",
        ]
        run.assert_has_calls(
            [
                call(
                    [*expected_common, "--local", "--skip-editable"],
                    capture_output=True,
                    text=True,
                    check=False,
                ),
                call(
                    [*expected_common, "-r", str(requirements)],
                    capture_output=True,
                    text=True,
                    check=False,
                ),
            ]
        )

    def test_audit_source_arguments_are_mutually_exclusive(self):
        argv = [
            "dependency_audit.py",
            "--requirements",
            "requirements.txt",
            "--installed",
        ]
        with (
            patch("scripts.dependency_audit.run_audit") as audit,
            patch("sys.argv", argv),
            patch("sys.stderr", new_callable=lambda: io.StringIO()) as stderr,
        ):
            with self.assertRaises(SystemExit) as raised:
                main()

        self.assertEqual(raised.exception.code, 2)
        audit.assert_not_called()
        self.assertIn("--installed", stderr.getvalue())

    def test_exception_policy_rejects_non_ascii_python_scopes(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "exceptions": [
                            {
                                "package": "example-package",
                                "version": "1.0.0",
                                "vulnerability_ids": ["GHSA-example"],
                                "issue": "https://example.com/issue/1",
                                "python_version": "٣.11",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "ASCII major.minor"):
                load_exceptions(policy)

    def test_exception_policy_normalizes_python_scopes(self):
        exception = {
            "package": "example-package",
            "version": "1.0.0",
            "vulnerability_ids": ["GHSA-example"],
            "issue": "https://example.com/issue/1",
            "python_version": "03.11",
        }
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps({"exceptions": [exception]}),
                encoding="utf-8",
            )
            exceptions = load_exceptions(policy)

        self.assertEqual(exceptions[0]["python_version"], "3.11")
        self.assertEqual(exceptions_for_python(exceptions, "3.11"), exceptions)

    def test_python_scoped_exceptions_allow_the_same_package_across_versions(self):
        exception_311 = {
            "package": "example-package",
            "version": "1.0.0",
            "vulnerability_ids": ["GHSA-example"],
            "issue": "https://example.com/issue/1",
            "python_version": "3.11",
        }
        exception_312 = {
            "package": "example-package",
            "version": "1.0.0",
            "vulnerability_ids": ["GHSA-example"],
            "issue": "https://example.com/issue/1",
            "python_version": "3.12",
        }
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps({"exceptions": [exception_311, exception_312]}),
                encoding="utf-8",
            )
            exceptions = load_exceptions(policy)

        self.assertEqual(exceptions_for_python(exceptions, "3.11"), [exception_311])
        self.assertEqual(exceptions_for_python(exceptions, "3.12"), [exception_312])

    def test_exception_policy_rejects_global_and_scoped_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps(
                    {
                        "exceptions": [
                            {
                                "package": "example-package",
                                "version": "1.0.0",
                                "vulnerability_ids": ["GHSA-example"],
                                "issue": "https://example.com/issue/1",
                            },
                            {
                                "package": "example-package",
                                "version": "1.0.0",
                                "vulnerability_ids": ["GHSA-example"],
                                "issue": "https://example.com/issue/1",
                                "python_version": "3.11",
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "cannot overlap"):
                load_exceptions(policy)

    def test_exception_policy_rejects_duplicate_scoped_exceptions(self):
        exception = {
            "package": "example-package",
            "version": "1.0.0",
            "vulnerability_ids": ["GHSA-example"],
            "issue": "https://example.com/issue/1",
            "python_version": "3.11",
        }
        with tempfile.TemporaryDirectory() as directory:
            policy = Path(directory) / "policy.json"
            policy.write_text(
                json.dumps({"exceptions": [exception, dict(exception)]}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError, "Only one exception per package and Python scope"
            ):
                load_exceptions(policy)


if __name__ == "__main__":
    unittest.main()
