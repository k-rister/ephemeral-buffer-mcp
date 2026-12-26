import io
import json
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import scripts.release_checks as release_checks
from scripts.release_checks import (
    ReleaseCheckError,
    changelog_version,
    extract_changelog_notes,
    git,
    is_ancestor,
    package_version,
    run,
    tag_version,
    validate_annotated_tag,
    validate_distribution_metadata,
    validate_metadata,
    validate_source_state,
)
from tests.paths import REPOSITORY_ROOT


class TestReleaseChecks(unittest.TestCase):
    def test_license_metadata_uses_spdx_expression_and_license_files(self):
        project = REPOSITORY_ROOT / "pyproject.toml"
        with project.open("rb") as stream:
            project_metadata = release_checks.tomllib.load(stream)["project"]

        self.assertEqual(project_metadata["license"], "Apache-2.0")
        self.assertEqual(project_metadata["license-files"], ["LICENSE"])

    def test_distributions_ship_matching_license_files(self):
        project_paths = [
            REPOSITORY_ROOT / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "full" / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "lexical" / "pyproject.toml",
        ]
        expected_license = (REPOSITORY_ROOT / "LICENSE").read_bytes()
        for project in project_paths:
            with project.open("rb") as stream:
                project_metadata = release_checks.tomllib.load(stream)["project"]
                license_file_name = project_metadata["license-files"][0]

            self.assertEqual(project_metadata["license"], "Apache-2.0")
            self.assertEqual(project_metadata["license-files"], ["LICENSE"])
            self.assertEqual(
                project.with_name(license_file_name).read_bytes(), expected_license
            )

    def test_distribution_set_resolves_symlinked_project_paths_for_license_validation(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            physical_core = temporary / "physical-core"
            linked_core = temporary / "linked-core"
            full = temporary / "full"
            lexical = temporary / "lexical"
            for directory_path in (physical_core, linked_core, full, lexical):
                directory_path.mkdir()

            (physical_core / "LICENSE").write_bytes(b"physical core license")
            (linked_core / "LICENSE").write_bytes(b"matching license")
            (full / "LICENSE").write_bytes(b"matching license")
            (lexical / "LICENSE").write_bytes(b"matching license")
            (physical_core / "core.toml").write_text(
                '[project]\nname="ephemeral-buffer-mcp-core"\n'
                'version="1.2.3"\nrequires-python=">=3.11"\n'
                'license="Apache-2.0"\nlicense-files=["LICENSE"]\n'
                'classifiers=["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]\n'
                'dependencies=["anyio>=4.9,<5", "mcp==2.3.0", '
                '"pydantic>=2.11,<3", "urllib3>=2.8.0"]\n'
                "[project.optional-dependencies]\n"
                'semantic=["filelock>=4.3,<5", "huggingface-hub>=0.20,<3", '
                '"numpy>=1.24.0", "onnxruntime>=1.17,<2", "tokenizers>=0.15,<2"]\n',
                encoding="utf-8",
            )
            (linked_core / "core.toml").symlink_to(physical_core / "core.toml")
            (full / "full.toml").write_text(
                '[project]\nname="ephemeral-buffer-mcp"\n'
                'version="1.2.3"\nrequires-python=">=3.11"\n'
                'license="Apache-2.0"\nlicense-files=["LICENSE"]\n'
                'classifiers=["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]\n'
                'dependencies=["ephemeral-buffer-mcp-core[semantic]==1.2.3"]\n',
                encoding="utf-8",
            )
            (lexical / "lexical.toml").write_text(
                '[project]\nname="ephemeral-buffer-mcp-lexical"\n'
                'version="1.2.3"\nrequires-python=">=3.11"\n'
                'license="Apache-2.0"\nlicense-files=["LICENSE"]\n'
                'classifiers=["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]\n'
                'dependencies=["ephemeral-buffer-mcp-core==1.2.3"]\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ReleaseCheckError,
                "distribution LICENSE files must have identical contents",
            ):
                validate_distribution_metadata(
                    linked_core / "core.toml",
                    full / "full.toml",
                    lexical / "lexical.toml",
                    "1.2.3",
                )

    def test_distributions_require_setuptools_for_spdx_license(self):
        project_paths = [
            REPOSITORY_ROOT / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "full" / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "lexical" / "pyproject.toml",
        ]
        for project in project_paths:
            with project.open("rb") as stream:
                build_system = release_checks.tomllib.load(stream)["build-system"]

            self.assertIn("setuptools==84.2.1", build_system["requires"])

    def test_wheel_discovers_the_runtime_package_from_src(self):
        project = REPOSITORY_ROOT / "pyproject.toml"
        with project.open("rb") as stream:
            setuptools = release_checks.tomllib.load(stream)["tool"]["setuptools"]

        self.assertEqual(setuptools["package-dir"][""], "src")
        self.assertEqual(setuptools["packages"]["find"]["where"], ["src"])
        self.assertNotIn("py-modules", setuptools)

    def test_mcp_sdk_dependency_declares_the_verified_release(self):
        project = REPOSITORY_ROOT / "pyproject.toml"
        with project.open("rb") as stream:
            dependencies = release_checks.tomllib.load(stream)["project"][
                "dependencies"
            ]

        self.assertIn("anyio>=4.9,<5", dependencies)
        self.assertIn("mcp==2.3.0", dependencies)
        self.assertIn("pydantic>=2.11,<3", dependencies)

    def test_distribution_set_uses_aligned_versions_and_dependency_boundaries(self):
        validate_distribution_metadata(
            REPOSITORY_ROOT / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "full" / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "lexical" / "pyproject.toml",
            package_version(REPOSITORY_ROOT / "pyproject.toml"),
        )

        for project_path in (
            REPOSITORY_ROOT / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "full" / "pyproject.toml",
            REPOSITORY_ROOT / "packaging" / "lexical" / "pyproject.toml",
        ):
            with project_path.open("rb") as stream:
                project = release_checks.tomllib.load(stream)["project"]
            self.assertEqual(project["requires-python"], ">=3.11")
            self.assertEqual(project["license"], "Apache-2.0")
            self.assertEqual(project["license-files"], ["LICENSE"])
            self.assertTrue(project_path.with_name("LICENSE").is_file())
            self.assertEqual(
                {
                    classifier
                    for classifier in project["classifiers"]
                    if classifier.startswith("Operating System ::")
                },
                {
                    "Operating System :: MacOS",
                    "Operating System :: POSIX :: Linux",
                },
            )
            self.assertNotIn(
                "Programming Language :: Python :: 3.10", project["classifiers"]
            )

    def test_distribution_set_rejects_version_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            core = temporary / "core.toml"
            core.write_text(
                '[project]\nname="ephemeral-buffer-mcp-core"\nversion="1.2.3"\nrequires-python=">=3.11"\n'
                'license="Apache-2.0"\nlicense-files=["LICENSE"]\n'
                'classifiers=["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]\n'
                'dependencies=["anyio>=4.9,<5", "mcp==2.3.0", '
                '"pydantic>=2.11,<3", "urllib3>=2.8.0"]\n'
                '[project.optional-dependencies]\nsemantic=["filelock>=4.3,<5", '
                '"huggingface-hub>=0.20,<3", "numpy>=1.24.0", '
                '"onnxruntime>=1.17,<2", '
                '"tokenizers>=0.15,<2"]\n',
                encoding="utf-8",
            )
            full = temporary / "full.toml"
            full.write_text(
                '[project]\nname="ephemeral-buffer-mcp"\nversion="1.2.3"\nrequires-python=">=3.11"\n'
                'license="Apache-2.0"\nlicense-files=["LICENSE"]\n'
                'classifiers=["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]\n'
                'dependencies=["ephemeral-buffer-mcp-core[semantic]==1.2.3"]\n',
                encoding="utf-8",
            )
            lexical = temporary / "lexical.toml"
            lexical.write_text(
                '[project]\nname="ephemeral-buffer-mcp-lexical"\nversion="1.2.2"\nrequires-python=">=3.11"\n'
                'license="Apache-2.0"\nlicense-files=["LICENSE"]\n'
                'classifiers=["Operating System :: MacOS", "Operating System :: POSIX :: Linux"]\n'
                'dependencies=["ephemeral-buffer-mcp-core==1.2.3"]\n',
                encoding="utf-8",
            )
            (temporary / "LICENSE").write_text("Apache-2.0", encoding="utf-8")
            with self.assertRaisesRegex(
                ReleaseCheckError, "does not match release version"
            ):
                validate_distribution_metadata(core, full, lexical, "1.2.3")

    def test_distribution_set_rejects_invalid_metadata_and_dependencies(self):
        def write_set(directory, **overrides):
            directory.mkdir(parents=True)
            values = {
                "core_name": "ephemeral-buffer-mcp-core",
                "full_name": "ephemeral-buffer-mcp",
                "lexical_name": "ephemeral-buffer-mcp-lexical",
                "version": "1.2.3",
                "requires_python": ">=3.11",
                "license": "Apache-2.0",
                "license_files": ["LICENSE"],
                "ship_license": True,
                "license_contents": None,
                "classifiers": [
                    "Programming Language :: Python :: 3",
                    "Programming Language :: Python :: 3.11",
                    "Programming Language :: Python :: 3.12",
                    "Operating System :: MacOS",
                    "Operating System :: POSIX :: Linux",
                ],
                "core_dependencies": [
                    "anyio>=4.9,<5",
                    "mcp==2.3.0",
                    "pydantic>=2.11,<3",
                    "urllib3>=2.8.0",
                ],
                "semantic_extra": [
                    "filelock>=4.3,<5",
                    "huggingface-hub>=0.20,<3",
                    "numpy>=1.24.0",
                    "onnxruntime>=1.17,<2",
                    "tokenizers>=0.15,<2",
                ],
                "full_dependencies": ["ephemeral-buffer-mcp-core[semantic]==1.2.3"],
                "lexical_dependencies": ["ephemeral-buffer-mcp-core==1.2.3"],
            }
            values.update(overrides)
            core_directory = directory / "core"
            full_directory = directory / "full"
            lexical_directory = directory / "lexical"
            for distribution_directory in (
                core_directory,
                full_directory,
                lexical_directory,
            ):
                distribution_directory.mkdir()

            core = core_directory / "core.toml"
            core.write_text(
                f'[project]\nname="{values["core_name"]}"\n'
                f'version="{values["version"]}"\n'
                f'requires-python="{values["requires_python"]}"\n'
                f'license="{values["license"]}"\n'
                f"license-files={json.dumps(values['license_files'])}\n"
                f"classifiers={json.dumps(values['classifiers'])}\n"
                f"dependencies={json.dumps(values['core_dependencies'])}\n"
                "[project.optional-dependencies]\n"
                f"semantic={json.dumps(values['semantic_extra'])}\n",
                encoding="utf-8",
            )
            full = full_directory / "full.toml"
            full.write_text(
                f'[project]\nname="{values["full_name"]}"\n'
                f'version="{values["version"]}"\n'
                f'requires-python="{values["requires_python"]}"\n'
                f'license="{values["license"]}"\n'
                f"license-files={json.dumps(values['license_files'])}\n"
                f"classifiers={json.dumps(values['classifiers'])}\n"
                f"dependencies={json.dumps(values['full_dependencies'])}\n",
                encoding="utf-8",
            )
            lexical = lexical_directory / "lexical.toml"
            lexical.write_text(
                f'[project]\nname="{values["lexical_name"]}"\n'
                f'version="{values["version"]}"\n'
                f'requires-python="{values["requires_python"]}"\n'
                f'license="{values["license"]}"\n'
                f"license-files={json.dumps(values['license_files'])}\n"
                f"classifiers={json.dumps(values['classifiers'])}\n"
                f"dependencies={json.dumps(values['lexical_dependencies'])}\n",
                encoding="utf-8",
            )
            if values["ship_license"]:
                contents = {
                    "core": b"Apache-2.0",
                    "full": b"Apache-2.0",
                    "lexical": b"Apache-2.0",
                }
                contents.update(values["license_contents"] or {})
                for kind, distribution_directory in (
                    ("core", core_directory),
                    ("full", full_directory),
                    ("lexical", lexical_directory),
                ):
                    (distribution_directory / "LICENSE").write_bytes(contents[kind])
            return core, full, lexical

        invalid_cases = (
            ({"core_name": "wrong-core-name"}, "core distribution must be named"),
            ({"full_name": "wrong-full-name"}, "full distribution must be named"),
            (
                {"lexical_name": "wrong-lexical-name"},
                "lexical distribution must be named",
            ),
            ({"requires_python": ">=3.10"}, "must require Python >=3.11"),
            (
                {
                    "classifiers": [
                        "Operating System :: MacOS",
                        "Operating System :: POSIX :: Linux",
                        "Programming Language :: Python :: 3.10",
                    ]
                },
                "must not advertise Python 3.10 support",
            ),
            (
                {"classifiers": ["Operating System :: OS Independent"]},
                "must advertise only macOS and Linux support",
            ),
            (
                {"classifiers": "Operating System :: MacOS"},
                "classifiers must be a list",
            ),
            ({"license": "MIT"}, "license must be the Apache-2.0 expression"),
            ({"license_files": []}, "must ship only the package LICENSE file"),
            ({"ship_license": False}, "must include the LICENSE file"),
            (
                {"license_contents": {"full": b"Apache-2.0 nonmatching"}},
                "distribution LICENSE files must have identical contents",
            ),
            (
                {"classifiers": ["Operating System :: MacOS"]},
                "must advertise only macOS and Linux support",
            ),
            (
                {
                    "classifiers": [
                        "Operating System :: MacOS",
                        "Operating System :: POSIX :: Linux",
                        "Operating System :: Microsoft :: Windows",
                    ]
                },
                "must advertise only macOS and Linux support",
            ),
            ({"core_dependencies": []}, "only the base runtime dependencies"),
            ({"semantic_extra": []}, "must declare the supported ONNX runtime stack"),
            ({"full_dependencies": []}, "matching semantic core"),
            ({"lexical_dependencies": []}, "matching base core"),
        )
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            for index, (overrides, message) in enumerate(invalid_cases):
                with self.subTest(overrides=overrides):
                    core, full, lexical = write_set(temporary / str(index), **overrides)
                    with self.assertRaisesRegex(ReleaseCheckError, message):
                        validate_distribution_metadata(core, full, lexical, "1.2.3")

            core, full, lexical = write_set(temporary / "unreadable-license")
            with patch.object(
                release_checks.Path,
                "read_bytes",
                side_effect=OSError("permission denied"),
            ):
                with self.assertRaisesRegex(
                    ReleaseCheckError, "LICENSE file is not readable"
                ):
                    validate_distribution_metadata(core, full, lexical, "1.2.3")

            with self.assertRaisesRegex(
                ReleaseCheckError, "unable to read project metadata"
            ):
                validate_distribution_metadata(
                    temporary / "missing-core.toml",
                    temporary / "missing-full.toml",
                    temporary / "missing-lexical.toml",
                    "1.2.3",
                )

    def test_changelog_parser_skips_non_heading_lines(self):
        changelog_version("# Changelog\n\n## 1.2.3 - 2026-09-06", "1.2.3")

    def test_tag_version_requires_semver(self):
        self.assertEqual(tag_version("v1.2.3"), "1.2.3")
        with self.assertRaises(ReleaseCheckError):
            tag_version("release-1.2.3")

    def test_metadata_requires_matching_changelog_section(self):
        validate_metadata("v1.2.3", "1.2.3", "## 1.2.3 - 2026-09-06\n\n- Notes\n")

        with self.assertRaisesRegex(ReleaseCheckError, "pyproject.toml"):
            validate_metadata("v1.2.4", "1.2.3", "## 1.2.3 - 2026-09-06")
        with self.assertRaisesRegex(ReleaseCheckError, "release date"):
            changelog_version("## 1.2.3 - Unreleased", "1.2.3")
        with self.assertRaisesRegex(ReleaseCheckError, "release date"):
            changelog_version("## 1.2.3", "1.2.3")
        with self.assertRaisesRegex(ReleaseCheckError, "release date"):
            changelog_version("## 1.2.3 - 2026-09-06 - TBD", "1.2.3")
        with self.assertRaisesRegex(ReleaseCheckError, "invalid release date"):
            changelog_version("## 1.2.3 - 2026-02-30", "1.2.3")
        with self.assertRaisesRegex(ReleaseCheckError, "no release section"):
            changelog_version("## 1.2.2 - 2026-09-06", "1.2.3")

    def test_bracketed_changelog_heading_is_rejected(self):
        with self.assertRaisesRegex(ReleaseCheckError, "no release section"):
            changelog_version("## [1.2.3] - 2026-09-06", "1.2.3")

    def test_release_notes_are_limited_to_the_requested_section(self):
        changelog = "## 1.2.3 - 2026-09-06\n\n- First note\n\n## 1.2.2 - 2026-08-01\n\n- Older note\n"

        self.assertEqual(
            extract_changelog_notes(changelog, "1.2.3"),
            "## 1.2.3 - 2026-09-06\n\n- First note",
        )

    def test_source_state_requires_clean_main_ancestry(self):
        validate_source_state("tag", "main", True, "")

        with self.assertRaisesRegex(ReleaseCheckError, "not clean"):
            validate_source_state("tag", "main", True, " M README.md")
        with self.assertRaisesRegex(ReleaseCheckError, "not contained"):
            validate_source_state("tag", "main", False, "")

    def test_release_tag_must_be_annotated(self):
        with patch("scripts.release_checks.git", return_value="tag"):
            validate_annotated_tag("v1.2.3")

        with patch("scripts.release_checks.git", return_value="commit"):
            with self.assertRaisesRegex(ReleaseCheckError, "annotated Git tag"):
                validate_annotated_tag("v1.2.3")

    def test_changelog_can_be_read_from_a_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "CHANGELOG.md"
            path.write_text("## 1.2.3 - 2026-09-06\n", encoding="utf-8")
            changelog_version(path.read_text(encoding="utf-8"), "1.2.3")

    def test_package_version_reports_missing_or_malformed_files(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.toml"
            with self.assertRaisesRegex(ReleaseCheckError, "unable to read"):
                package_version(missing)

            malformed = Path(directory) / "malformed.toml"
            malformed.write_text("not valid = [", encoding="utf-8")
            with self.assertRaisesRegex(ReleaseCheckError, "unable to read"):
                package_version(malformed)

    def test_git_reports_command_failures(self):
        failure = subprocess.CalledProcessError(
            128, ["git", "status"], stderr="bad ref"
        )
        with patch("scripts.release_checks.subprocess.run", side_effect=failure):
            with self.assertRaisesRegex(
                ReleaseCheckError, "git status failed: bad ref"
            ):
                git("status")

    def test_is_ancestor_reports_both_git_results(self):
        with patch("scripts.release_checks.subprocess.run") as run_git:
            run_git.return_value.returncode = 0
            self.assertTrue(is_ancestor("tag", "main"))
            run_git.return_value.returncode = 1
            self.assertFalse(is_ancestor("tag", "main"))

    def test_git_commands_run_against_the_repository_root(self):
        git_result = SimpleNamespace(returncode=0, stdout="repository\n", stderr="")
        ancestor_result = SimpleNamespace(returncode=0, stdout="", stderr="")
        with patch(
            "scripts.release_checks.subprocess.run",
            side_effect=[git_result, ancestor_result],
        ) as run_git:
            self.assertEqual(git("status"), "repository")
            self.assertTrue(is_ancestor("tag", "main"))

        self.assertEqual(run_git.call_args_list[0].kwargs["cwd"], REPOSITORY_ROOT)
        self.assertEqual(run_git.call_args_list[1].kwargs["cwd"], REPOSITORY_ROOT)

    def test_cli_reports_missing_changelog(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "pyproject.toml"
            project.write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
            missing = Path(directory) / "missing.md"
            stderr = io.StringIO()
            with patch("sys.stderr", stderr):
                result = run(
                    [
                        "--tag",
                        "v1.2.3",
                        "--pyproject",
                        str(project),
                        "--changelog",
                        str(missing),
                    ]
                )

        self.assertEqual(result, 1)
        self.assertIn("release guardrail failed", stderr.getvalue())

    def test_cli_reports_git_and_dirty_state_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "pyproject.toml"
            project.write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
            changelog = Path(directory) / "CHANGELOG.md"
            changelog.write_text("## 1.2.3 - 2026-09-06\n", encoding="utf-8")

            stderr = io.StringIO()
            with (
                patch(
                    "scripts.release_checks.git",
                    side_effect=ReleaseCheckError("git failed"),
                ),
                patch("sys.stderr", stderr),
            ):
                result = run(
                    [
                        "--tag",
                        "v1.2.3",
                        "--pyproject",
                        str(project),
                        "--changelog",
                        str(changelog),
                    ]
                )
        self.assertEqual(result, 1)
        self.assertIn("git failed", stderr.getvalue())

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "pyproject.toml"
            project.write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
            changelog = Path(directory) / "CHANGELOG.md"
            changelog.write_text("## 1.2.3 - 2026-09-06\n", encoding="utf-8")
            stderr = io.StringIO()
            with (
                patch(
                    "scripts.release_checks.git",
                    side_effect=["tag", "tag", "main", " M file.py"],
                ),
                patch("scripts.release_checks.is_ancestor", return_value=True),
                patch("sys.stderr", stderr),
            ):
                result = run(
                    [
                        "--tag",
                        "v1.2.3",
                        "--pyproject",
                        str(project),
                        "--changelog",
                        str(changelog),
                    ]
                )
        self.assertEqual(result, 1)
        self.assertIn("not clean", stderr.getvalue())

    def test_cli_reports_non_ancestor_and_success(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "pyproject.toml"
            project.write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
            changelog = Path(directory) / "CHANGELOG.md"
            changelog.write_text("## 1.2.3 - 2026-09-06\n", encoding="utf-8")

            stderr = io.StringIO()
            with (
                patch(
                    "scripts.release_checks.git",
                    side_effect=["tag", "tag", "main", ""],
                ),
                patch("scripts.release_checks.is_ancestor", return_value=False),
                patch("sys.stderr", stderr),
            ):
                result = run(
                    [
                        "--tag",
                        "v1.2.3",
                        "--pyproject",
                        str(project),
                        "--changelog",
                        str(changelog),
                    ]
                )
        self.assertEqual(result, 1)
        self.assertIn("not contained", stderr.getvalue())

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "pyproject.toml"
            project.write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
            changelog = Path(directory) / "CHANGELOG.md"
            changelog.write_text("## 1.2.3 - 2026-09-06\n", encoding="utf-8")
            stdout = io.StringIO()
            with (
                patch(
                    "scripts.release_checks.git",
                    side_effect=["tag", "tag", "main", ""],
                ),
                patch("scripts.release_checks.is_ancestor", return_value=True),
                patch("sys.stdout", stdout),
            ):
                result = run(
                    [
                        "--tag",
                        "v1.2.3",
                        "--pyproject",
                        str(project),
                        "--changelog",
                        str(changelog),
                    ]
                )
        self.assertEqual(result, 0)
        self.assertIn("Release guardrails passed", stdout.getvalue())

    def test_cli_requires_a_tag(self):
        with self.assertRaises(SystemExit):
            run([])

    def test_cli_defaults_are_anchored_to_the_repository_root(self):
        with tempfile.TemporaryDirectory() as directory:
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch(
                        "scripts.release_checks.package_version",
                        return_value="1.2.3",
                    ) as package_version,
                    patch(
                        "scripts.release_checks.validate_metadata"
                    ) as validate_metadata,
                    patch(
                        "scripts.release_checks.validate_distribution_metadata"
                    ) as validate_distribution,
                    patch(
                        "scripts.release_checks.git",
                        side_effect=["tag", "tag", "main", ""],
                    ),
                    patch("scripts.release_checks.is_ancestor", return_value=True),
                    patch("sys.stdout", io.StringIO()),
                ):
                    result = run(["--tag", "v1.2.3"])
            finally:
                os.chdir(previous_directory)

        self.assertEqual(result, 0)
        self.assertEqual(
            package_version.call_args.args[0], REPOSITORY_ROOT / "pyproject.toml"
        )
        self.assertEqual(
            validate_distribution.call_args.args[0],
            REPOSITORY_ROOT / "pyproject.toml",
        )
        self.assertEqual(
            validate_metadata.call_args.args[2],
            (REPOSITORY_ROOT / "CHANGELOG.md").read_text(encoding="utf-8"),
        )

    def test_script_entrypoint_runs_successfully(self):
        tag = f"v{package_version(REPOSITORY_ROOT / 'pyproject.toml')}"

        def fake_git(command, *args, **kwargs):
            if command[:2] == ["git", "merge-base"]:
                return SimpleNamespace(returncode=0, stdout="", stderr="")
            outputs = {
                ("git", "cat-file", "-t", tag): "tag",
                ("git", "rev-parse", "--verify", f"{tag}^{{commit}}"): "tag",
                ("git", "rev-parse", "--verify", "main"): "main",
                ("git", "status", "--porcelain=v1", "--untracked-files=all"): "",
            }
            return SimpleNamespace(
                returncode=0, stdout=outputs[tuple(command)].strip() + "\n", stderr=""
            )

        stdout = io.StringIO()
        with (
            patch.object(
                sys, "argv", ["release_checks.py", "--tag", tag, "--main-ref", "main"]
            ),
            patch.object(sys, "stdout", stdout),
            patch.object(subprocess, "run", side_effect=fake_git),
        ):
            with self.assertRaisesRegex(SystemExit, "0"):
                runpy.run_path(
                    str(REPOSITORY_ROOT / "scripts" / "release_checks.py"),
                    run_name="__main__",
                )

        self.assertIn("Release guardrails passed", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
