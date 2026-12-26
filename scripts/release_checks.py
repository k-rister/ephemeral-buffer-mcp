#!/usr/bin/env python3
"""Validate the source state and metadata used to build a tagged release."""

import argparse
import datetime
import re
import subprocess
import sys
import tomllib
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class ReleaseCheckError(ValueError):
    """Raised when a release guardrail fails."""


SEMVER = (
    r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?"
)
SEMVER_TAG = re.compile(rf"^v(?P<version>{SEMVER})$")
CHANGELOG_HEADING = re.compile(
    rf"^##\s+(?P<version>{SEMVER})(?:\s+-\s+(?P<label>.*))?\s*$"
)
CHANGELOG_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SUPPORTED_OPERATING_SYSTEM_CLASSIFIERS = {
    "Operating System :: MacOS",
    "Operating System :: POSIX :: Linux",
}


def tag_version(tag: str) -> str:
    """Return the version encoded by a release tag."""
    match = SEMVER_TAG.fullmatch(tag)
    if not match:
        raise ReleaseCheckError(
            f"release tag {tag!r} must use the vMAJOR.MINOR.PATCH format"
        )
    return match.group("version")


def package_version(path: Path) -> str:
    """Read the PEP 621 project version from pyproject.toml."""
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)["project"]["version"]
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise ReleaseCheckError(
            f"unable to read project version from {path}: {exc}"
        ) from exc


def _project_metadata(path: Path) -> dict:
    """Read the project table from a distribution pyproject file."""
    try:
        with path.open("rb") as stream:
            return tomllib.load(stream)["project"]
    except (OSError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        raise ReleaseCheckError(
            f"unable to read project metadata from {path}: {exc}"
        ) from exc


def validate_distribution_metadata(
    core_path: Path,
    full_path: Path,
    lexical_path: Path,
    version: str,
) -> None:
    """Validate names, versions, and dependency boundaries for all PyPI distributions."""
    core_path = core_path.resolve()
    full_path = full_path.resolve()
    lexical_path = lexical_path.resolve()
    core = _project_metadata(core_path)
    full = _project_metadata(full_path)
    lexical = _project_metadata(lexical_path)
    expected_names = {
        "core": "ephemeral-buffer-mcp-core",
        "full": "ephemeral-buffer-mcp",
        "lexical": "ephemeral-buffer-mcp-lexical",
    }
    projects = {
        "core": (core, core_path),
        "full": (full, full_path),
        "lexical": (lexical, lexical_path),
    }
    license_contents = {}
    for kind, (project, project_path) in projects.items():
        if project.get("name") != expected_names[kind]:
            raise ReleaseCheckError(
                f"{kind} distribution must be named {expected_names[kind]!r}"
            )
        if project.get("version") != version:
            raise ReleaseCheckError(
                f"{expected_names[kind]} version {project.get('version')!r} "
                f"does not match release version {version!r}"
            )
        if project.get("requires-python") != ">=3.11":
            raise ReleaseCheckError(
                f"{expected_names[kind]} must require Python >=3.11"
            )
        if project.get("license") != "Apache-2.0":
            raise ReleaseCheckError(
                f"{expected_names[kind]} license must be the Apache-2.0 expression"
            )
        if project.get("license-files") != ["LICENSE"]:
            raise ReleaseCheckError(
                f"{expected_names[kind]} must ship only the package LICENSE file"
            )
        if not project_path.with_name("LICENSE").is_file():
            raise ReleaseCheckError(
                f"{expected_names[kind]} must include the LICENSE file"
            )
        try:
            license_contents[kind] = project_path.with_name("LICENSE").read_bytes()
        except OSError as exc:
            raise ReleaseCheckError(
                f"{expected_names[kind]} LICENSE file is not readable"
            ) from exc
        classifiers = project.get("classifiers", [])
        if not isinstance(classifiers, list):
            raise ReleaseCheckError(
                f"{expected_names[kind]} classifiers must be a list"
            )
        operating_system_classifiers = {
            classifier
            for classifier in classifiers
            if isinstance(classifier, str)
            and classifier.startswith("Operating System ::")
        }
        if operating_system_classifiers != SUPPORTED_OPERATING_SYSTEM_CLASSIFIERS:
            raise ReleaseCheckError(
                f"{expected_names[kind]} must advertise only macOS and Linux support"
            )
        if "Programming Language :: Python :: 3.10" in classifiers:
            raise ReleaseCheckError(
                f"{expected_names[kind]} must not advertise Python 3.10 support"
            )
    if len(set(license_contents.values())) != 1:
        raise ReleaseCheckError(
            "distribution LICENSE files must have identical contents"
        )

    core_dependency = f"ephemeral-buffer-mcp-core=={version}"
    semantic_core_dependency = f"ephemeral-buffer-mcp-core[semantic]=={version}"
    if core.get("dependencies") != [
        "anyio>=4.9,<5",
        "mcp==2.3.0",
        "pydantic>=2.11,<3",
        "urllib3>=2.8.0",
    ]:
        raise ReleaseCheckError(
            "core distribution must contain only the base runtime dependencies"
        )
    semantic_extra = core.get("optional-dependencies", {}).get("semantic", [])
    expected_semantic_extra = {
        "filelock>=4.3,<5",
        "huggingface-hub>=0.20,<3",
        "numpy>=1.24.0",
        "onnxruntime>=1.17,<2",
        "tokenizers>=0.15,<2",
    }
    if set(semantic_extra) != expected_semantic_extra:
        raise ReleaseCheckError(
            "core semantic extra must declare the supported ONNX runtime stack"
        )
    if full.get("dependencies") != [semantic_core_dependency]:
        raise ReleaseCheckError(
            "full distribution must depend on the matching semantic core"
        )
    if lexical.get("dependencies") != [core_dependency]:
        raise ReleaseCheckError(
            "lexical distribution must depend on the matching base core"
        )


def changelog_version(changelog: str, version: str) -> None:
    """Require a dated/non-unreleased changelog section for the version."""
    extract_changelog_notes(changelog, version)


def extract_changelog_notes(changelog: str, version: str) -> str:
    """Return the release heading and notes for a validated version."""
    lines = changelog.splitlines()
    for index, line in enumerate(lines):
        match = CHANGELOG_HEADING.fullmatch(line)
        if not match:
            continue
        heading_version = match.group("version")
        if heading_version != version:
            continue
        label = (match.group("label") or "").strip()
        if not CHANGELOG_DATE.fullmatch(label):
            raise ReleaseCheckError(
                f"CHANGELOG.md section for {version} must use a release date in "
                "YYYY-MM-DD format"
            )
        try:
            datetime.date.fromisoformat(label)
        except ValueError as exc:
            raise ReleaseCheckError(
                f"CHANGELOG.md section for {version} has invalid release date {label!r}"
            ) from exc
        end = next(
            (
                candidate
                for candidate in range(index + 1, len(lines))
                if lines[candidate].startswith("## ")
            ),
            len(lines),
        )
        return "\n".join(lines[index:end]).strip()
    raise ReleaseCheckError(
        f"CHANGELOG.md has no release section for {version}; add a heading such as "
        f"## {version} - YYYY-MM-DD"
    )


def validate_metadata(tag: str, project_version: str, changelog: str) -> None:
    """Validate tag, package, and changelog version agreement."""
    version = tag_version(tag)
    if version != project_version:
        raise ReleaseCheckError(
            f"release tag {tag} resolves to {version}, but pyproject.toml declares "
            f"{project_version}"
        )
    changelog_version(changelog, version)


def validate_source_state(
    tag_commit: str, main_commit: str, is_on_main: bool, status: str
) -> None:
    """Validate that the tagged source is clean and belongs to the default branch."""
    if status:
        raise ReleaseCheckError(
            "release checkout is not clean; commit or remove these paths before tagging:\n"
            + status
        )
    if not is_on_main:
        raise ReleaseCheckError(
            f"tag commit {tag_commit} is not contained in the default branch commit "
            f"{main_commit}; create the tag from main"
        )


def validate_annotated_tag(tag: str) -> None:
    """Validate that the release tag points to an annotated tag object."""
    object_type = git("cat-file", "-t", tag)
    if object_type != "tag":
        raise ReleaseCheckError(
            f"release tag {tag!r} must be an annotated Git tag; got {object_type!r}"
        )


def git(*args: str) -> str:
    """Run Git and return stripped stdout, raising on command failure."""
    try:
        return subprocess.run(
            ["git", *args],
            check=True,
            capture_output=True,
            text=True,
            cwd=REPOSITORY_ROOT,
        ).stdout.strip()
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip() or exc.stdout.strip() or "unknown git error"
        raise ReleaseCheckError(f"git {' '.join(args)} failed: {detail}") from exc


def is_ancestor(ancestor: str, descendant: str) -> bool:
    """Return whether ``ancestor`` is reachable from ``descendant``."""
    return (
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", ancestor, descendant],
            capture_output=True,
            cwd=REPOSITORY_ROOT,
        ).returncode
        == 0
    )


def run(argv: list[str] | None = None) -> int:
    """Validate release metadata and source-state guardrails from CLI options."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True, help="Release tag, for example v0.1.1")
    parser.add_argument(
        "--main-ref", default="origin/main", help="Fetched default-branch ref"
    )
    parser.add_argument(
        "--pyproject", type=Path, default=REPOSITORY_ROOT / "pyproject.toml"
    )
    parser.add_argument(
        "--changelog", type=Path, default=REPOSITORY_ROOT / "CHANGELOG.md"
    )
    args = parser.parse_args(argv)

    try:
        version = package_version(args.pyproject)
        changelog = args.changelog.read_text(encoding="utf-8")
        validate_metadata(args.tag, version, changelog)
        if args.pyproject.resolve() == REPOSITORY_ROOT / "pyproject.toml":
            validate_distribution_metadata(
                args.pyproject,
                REPOSITORY_ROOT / "packaging" / "full" / "pyproject.toml",
                REPOSITORY_ROOT / "packaging" / "lexical" / "pyproject.toml",
                version,
            )
        validate_annotated_tag(args.tag)
        tag_commit = git("rev-parse", "--verify", f"{args.tag}^{{commit}}")
        main_commit = git("rev-parse", "--verify", args.main_ref)
        status = git("status", "--porcelain=v1", "--untracked-files=all")
        validate_source_state(
            tag_commit, main_commit, is_ancestor(tag_commit, main_commit), status
        )
    except (OSError, ReleaseCheckError) as exc:
        print(f"release guardrail failed: {exc}", file=sys.stderr)
        return 1

    print(f"Release guardrails passed for {args.tag} ({version})")
    print(f"Tag commit {tag_commit} is contained in {args.main_ref} ({main_commit})")
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
