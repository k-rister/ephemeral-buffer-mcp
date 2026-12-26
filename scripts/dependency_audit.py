"""Run pip-audit and runtime import/dependency consistency checks."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EXCEPTIONS = REPOSITORY_ROOT / ".github" / "dependency-audit-exceptions.json"
EDITABLE_SKIP_REASON = "distribution marked as editable"
DEFAULT_PROJECT = REPOSITORY_ROOT / "pyproject.toml"
DEFAULT_RUNTIME_PACKAGE = REPOSITORY_ROOT / "src" / "ephemeral_buffer_mcp"
IMPORT_DISTRIBUTION_OVERRIDES = {
    "dateutil": "python-dateutil",
    "pil": "pillow",
    "yaml": "pyyaml",
}


def _requirement_name(requirement: str) -> str:
    """Return the canonical distribution name from a requirement string."""
    match = re.match(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement)
    if match is None:
        raise ValueError(f"Invalid requirement: {requirement!r}")
    return match.group(1).replace("_", "-").casefold()


def _distribution_for_import(module: str) -> str:
    """Map an import name to its distribution metadata name."""
    top_level = module.split(".", 1)[0].casefold()
    return IMPORT_DISTRIBUTION_OVERRIDES.get(top_level, top_level.replace("_", "-"))


def _declared_dependencies(project: Path) -> set[str]:
    """Return core and optional runtime dependencies declared in ``project``."""
    metadata = tomllib.loads(project.read_text(encoding="utf-8"))["project"]
    requirements = list(metadata.get("dependencies", []))
    requirements.extend(
        dependency
        for optional in metadata.get("optional-dependencies", {}).values()
        for dependency in optional
    )
    return {_requirement_name(requirement) for requirement in requirements}


def _external_imports(package: Path) -> tuple[set[str], list[str]]:
    """Return external top-level imports and parse errors for ``package``."""
    imports: set[str] = set()
    errors: list[str] = []
    if not package.is_dir():
        return imports, [
            f"Runtime package directory is missing or not a directory: {package}"
        ]
    paths = sorted(package.rglob("*.py"))
    if not paths:
        return imports, [f"Runtime package contains no Python source files: {package}"]
    for path in paths:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            errors.append(f"Could not parse {path}: {exc}")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            else:
                continue
            for name in names:
                top_level = name.split(".", 1)[0]
                if (
                    top_level in sys.stdlib_module_names
                    or top_level == "__future__"
                    or top_level == package.name
                ):
                    continue
                imports.add(top_level)
    return imports, errors


def check_runtime_imports(
    project: Path = DEFAULT_PROJECT,
    package: Path = DEFAULT_RUNTIME_PACKAGE,
) -> list[str]:
    """Check that every runtime import maps to a declared dependency."""
    errors: list[str] = []
    try:
        declared = _declared_dependencies(project)
    except (OSError, tomllib.TOMLDecodeError, KeyError, TypeError, ValueError) as exc:
        return [f"Could not read project metadata {project}: {exc}"]

    imports, parse_errors = _external_imports(package)
    errors.extend(parse_errors)
    for module in sorted(imports):
        distribution = _distribution_for_import(module)
        if distribution not in declared:
            errors.append(
                f"Runtime import {module!r} is not declared in {project.name}"
            )
    return errors


def _normalize_python_version(python_version: str) -> str:
    """Return the canonical major.minor form of a Python-version scope."""
    parts = python_version.split(".")
    if len(parts) != 2:
        raise ValueError("Python version must use major.minor components")
    if any(not part.isascii() or not part.isdecimal() for part in parts):
        raise ValueError("Python version must use ASCII major.minor components")
    return f"{int(parts[0])}.{int(parts[1])}"


def load_exceptions(path: Path) -> list[dict[str, Any]]:
    """Load and validate explicit package/version/advisory exceptions."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read exception policy {path}: {exc}") from exc

    exceptions = document.get("exceptions") if isinstance(document, dict) else None
    if not isinstance(exceptions, list):
        raise ValueError("Exception policy must contain an 'exceptions' list")

    seen_exceptions: set[tuple[str, str | None]] = set()
    package_scopes: dict[str, set[str | None]] = {}
    for exception in exceptions:
        if not isinstance(exception, dict):
            raise ValueError("Every exception must be a JSON object")
        package = exception.get("package")
        version = exception.get("version")
        vulnerability_ids = exception.get("vulnerability_ids")
        if not isinstance(package, str) or not package.strip():
            raise ValueError("Every exception must name a package")
        normalized_package = package.casefold()
        if not isinstance(version, str) or not version.strip():
            raise ValueError(f"Exception for {package} must pin an exact version")
        python_version = exception.get("python_version")
        if python_version is not None:
            if not isinstance(python_version, str):
                raise ValueError(
                    f"Exception for {package} must use a major.minor Python version"
                )
            python_version = _normalize_python_version(python_version)
            exception["python_version"] = python_version
        exception_key = (normalized_package, python_version)
        if exception_key in seen_exceptions:
            raise ValueError(
                f"Only one exception per package and Python scope is allowed: {package}"
            )
        scopes = package_scopes.setdefault(normalized_package, set())
        if python_version is None and scopes:
            raise ValueError(
                f"Global and Python-scoped exceptions cannot overlap for package: {package}"
            )
        if python_version is not None and None in scopes:
            raise ValueError(
                f"Global and Python-scoped exceptions cannot overlap for package: {package}"
            )
        seen_exceptions.add(exception_key)
        scopes.add(python_version)
        if (
            not isinstance(vulnerability_ids, list)
            or not vulnerability_ids
            or any(
                not isinstance(item, str) or not item.strip()
                for item in vulnerability_ids
            )
        ):
            raise ValueError(f"Exception for {package} must list vulnerability IDs")
        if len(vulnerability_ids) != len(set(vulnerability_ids)):
            raise ValueError(
                f"Exception for {package} contains duplicate vulnerability IDs"
            )
        if (
            not isinstance(exception.get("issue"), str)
            or not exception["issue"].strip()
        ):
            raise ValueError(f"Exception for {package} must link a tracking issue")

    return exceptions


def exceptions_for_python(
    exceptions: list[dict[str, Any]], python_version: str
) -> list[dict[str, Any]]:
    """Return global exceptions and exceptions scoped to this Python version."""
    return [
        exception
        for exception in exceptions
        if exception.get("python_version") in (None, python_version)
    ]


def validate_report(
    report: Any, exceptions: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """Return policy errors and descriptions of the exact exceptions matched."""
    if not isinstance(report, dict) or not isinstance(report.get("dependencies"), list):
        return ["pip-audit JSON is missing its dependencies list"], []

    exception_by_package = {
        exception["package"].casefold(): exception for exception in exceptions
    }
    errors: list[str] = []
    observed_records: dict[str, int] = {name: 0 for name in exception_by_package}
    observed_ids: dict[str, set[str]] = {name: set() for name in exception_by_package}
    observed_versions: dict[str, set[str]] = {
        name: set() for name in exception_by_package
    }
    accepted_ids: dict[str, set[str]] = {name: set() for name in exception_by_package}

    for dependency in report["dependencies"]:
        if not isinstance(dependency, dict):
            errors.append("pip-audit returned a malformed dependency record")
            continue
        name = dependency.get("name")
        version = dependency.get("version")
        vulnerabilities = dependency.get("vulns")
        if "skip_reason" in dependency:
            if (
                dependency["skip_reason"] == EDITABLE_SKIP_REASON
                and isinstance(name, str)
                and name
            ):
                continue
            errors.append("pip-audit returned an unapproved skipped dependency record")
            continue
        if not isinstance(name, str) or not isinstance(version, str):
            errors.append("pip-audit returned a dependency without a name and version")
            continue
        if not isinstance(vulnerabilities, list):
            errors.append(
                f"pip-audit returned malformed vulnerabilities for {name}=={version}"
            )
            continue

        normalized_name = name.casefold()
        exception = exception_by_package.get(normalized_name)
        if exception is not None:
            observed_records[normalized_name] += 1
        for vulnerability in vulnerabilities:
            if not isinstance(vulnerability, dict) or not isinstance(
                vulnerability.get("id"), str
            ):
                errors.append(
                    f"pip-audit returned a malformed vulnerability for {name}=={version}"
                )
                continue
            vulnerability_id = vulnerability["id"]
            if exception is None:
                errors.append(
                    f"Unapproved vulnerability: {name}=={version} {vulnerability_id}"
                )
                continue

            observed_ids[normalized_name].add(vulnerability_id)
            observed_versions[normalized_name].add(version)
            if version != exception["version"]:
                errors.append(
                    f"Unapproved {name} version: expected {name}=={exception['version']}, "
                    f"observed {name}=={version} ({vulnerability_id})"
                )
            elif vulnerability_id not in exception["vulnerability_ids"]:
                errors.append(
                    f"Unapproved vulnerability for {name}=={version}: {vulnerability_id}"
                )
            else:
                accepted_ids[normalized_name].add(vulnerability_id)

    matched: list[str] = []
    for package, exception in exception_by_package.items():
        if observed_records[package] != 1:
            errors.append(
                f"Expected exactly one {package} dependency record, "
                f"found {observed_records[package]}"
            )
        expected_ids = set(exception["vulnerability_ids"])
        seen_ids = observed_ids[package]
        missing_ids = expected_ids - seen_ids
        if missing_ids:
            errors.append(
                f"The {package} exception is stale or the advisory baseline changed; "
                f"no longer observed: {', '.join(sorted(missing_ids))}"
            )
        if len(observed_versions[package]) > 1:
            errors.append(
                f"Multiple versions of {package} appeared in pip-audit output: "
                f"{', '.join(sorted(observed_versions[package]))}"
            )
        if not missing_ids and accepted_ids[package] == expected_ids:
            matched.append(
                f"{package}=={exception['version']} ({len(expected_ids)} known advisories; "
                f"tracking {exception['issue']})"
            )

    return errors, matched


def run_audit(
    requirements: Path | None,
    exceptions_path: Path = DEFAULT_EXCEPTIONS,
    *,
    installed: bool = False,
) -> int:
    """Run pip-audit, allowing only an exact and still-current exception baseline."""
    try:
        exceptions = load_exceptions(exceptions_path)
    except ValueError as exc:
        print(f"Dependency audit policy error: {exc}", file=sys.stderr)
        return 2

    command = [
        sys.executable,
        "-m",
        "pip_audit",
        "--format=json",
        "--desc=off",
        "--aliases=off",
        "--progress-spinner=off",
    ]
    if installed:
        command.extend(("--local", "--skip-editable"))
    else:
        if requirements is None:
            raise ValueError(
                "requirements is required unless installed mode is enabled"
            )
        command.extend(("-r", str(requirements)))
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode not in (0, 1):
        print(f"pip-audit failed with exit code {result.returncode}", file=sys.stderr)
        if result.stderr.strip():
            print(result.stderr.strip(), file=sys.stderr)
        return result.returncode or 2
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        print(f"pip-audit did not return valid JSON: {exc}", file=sys.stderr)
        if result.stderr.strip():
            print(result.stderr.strip(), file=sys.stderr)
        return 2

    current_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    active_exceptions = exceptions_for_python(exceptions, current_python)
    errors, matched = validate_report(report, active_exceptions)
    if result.stderr.strip():
        print(result.stderr.strip(), file=sys.stderr)
    if errors:
        print("Dependency audit failed:", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        print(
            "Review the findings and remove or update the exception in "
            ".github/dependency-audit-exceptions.json.",
            file=sys.stderr,
        )
        return 1

    for exception in matched:
        print(f"Temporary dependency audit exception active: {exception}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    audit_source = parser.add_mutually_exclusive_group(required=True)
    audit_source.add_argument("--requirements", type=Path)
    audit_source.add_argument("--installed", action="store_true")
    audit_source.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--exceptions", type=Path, default=DEFAULT_EXCEPTIONS)
    args = parser.parse_args()

    metadata_errors = check_runtime_imports()
    if metadata_errors:
        print("Runtime dependency audit failed:", file=sys.stderr)
        for error in metadata_errors:
            print(f"- {error}", file=sys.stderr)
        return 2
    if args.metadata_only:
        return 0

    return run_audit(args.requirements, args.exceptions, installed=args.installed)


if __name__ == "__main__":
    raise SystemExit(main())
