"""Tests for the scoped static type-checking policy."""

import tomllib
import unittest

from tests.paths import REPOSITORY_ROOT


EXPECTED_MYPY_FILES = [
    "src/ephemeral_buffer_mcp/tools/payloads.py",
    "src/ephemeral_buffer_mcp/mcp_response.py",
    "src/ephemeral_buffer_mcp/tool_response.py",
    "src/ephemeral_buffer_mcp/socket_protocol.py",
    "src/ephemeral_buffer_mcp/tools/registry.py",
    "src/ephemeral_buffer_mcp/tools/execution.py",
    "src/ephemeral_buffer_mcp/response_formatting.py",
]

CROSS_PLATFORM_LOCK_ARTIFACTS = {
    "ast-serialize": {
        "macOS ARM64": (
            "1b158f1c9e3a0d386913924c57995d6df78224868a4d0f215bdd41587c97b34a"
        ),
        "Linux AArch64": (
            "77a6201b69ce42e919f2fd9a559138d5410b5d8afff7c3a6b1f500b0481ff7d8"
        ),
    },
    "librt": {
        "macOS ARM64": (
            "766b874a93f499ad64b33f0d75c993e218cc113c74f651bb9867f275c92b4059"
        ),
        "Linux AArch64": (
            "3e8ab915c48e949dfcb0a2b299af96a6707d561fa7079a21169a4bb2aafc45e0"
        ),
    },
    "mypy": {
        "macOS ARM64": (
            "d63737426a048a27705a4eedb828669f4bc0873612a1b46b0b9fe892b2ebaaaf"
        ),
        "Linux AArch64": (
            "7344869cad05f073b8cae2826774fa0161e3eb2f5c685b76813574008d77d750"
        ),
    },
}


def _package_blocks(lock: str) -> dict[str, str]:
    return {
        line.split("==", 1)[0]: block
        for block in lock.split("\n\n")
        for line in block.splitlines()
        if line and not line.startswith(("#", " ", "--")) and "==" in line
    }


class TestStaticTyping(unittest.TestCase):
    def test_mypy_contract_allowlist_is_explicit(self):
        with (REPOSITORY_ROOT / "pyproject.toml").open("rb") as stream:
            project = tomllib.load(stream)

        mypy = project["tool"]["mypy"]
        self.assertEqual(mypy["files"], EXPECTED_MYPY_FILES)
        self.assertEqual(mypy["plugins"], ["pydantic.mypy"])
        self.assertEqual(mypy["python_version"], "3.11")
        self.assertEqual(mypy["follow_imports"], "silent")
        self.assertTrue(mypy["strict"])
        self.assertFalse(mypy["disallow_untyped_calls"])
        self.assertFalse(mypy["disallow_untyped_decorators"])

    def test_ci_lint_job_runs_mypy(self):
        workflow = (REPOSITORY_ROOT / ".github" / "workflows" / "ci.yml").read_text()
        lint_job = workflow.split("  lint:\n", 1)[1].split("\n  test:\n", 1)[0]

        self.assertIn("python -m mypy", lint_job)

    def test_mypy_is_pinned_in_development_requirements_and_lock(self):
        requirements = (REPOSITORY_ROOT / "requirements-dev.txt").read_text()
        lock = (REPOSITORY_ROOT / "requirements-dev-lock-py312.txt").read_text()

        self.assertIn("mypy==2.4.1", requirements)
        self.assertRegex(lock, r"(?m)^mypy==2\.4\.1 \\\n")
        self.assertIn("# via -r requirements-dev.txt", lock)

    def test_mypy_lock_includes_cross_platform_artifacts(self):
        lock = (REPOSITORY_ROOT / "requirements-dev-lock-py312.txt").read_text()
        package_blocks = _package_blocks(lock)

        for package, artifacts in CROSS_PLATFORM_LOCK_ARTIFACTS.items():
            for platform, digest in artifacts.items():
                with self.subTest(package=package, platform=platform):
                    self.assertIn(package, package_blocks)
                    self.assertIn(f"--hash=sha256:{digest}", package_blocks[package])

    def test_architecture_records_expansion_candidates(self):
        architecture = (REPOSITORY_ROOT / "docs" / "architecture.md").read_text()

        for module in (
            "response_formatting.py",
            "response_budgets.py",
            "schema_versions.py",
        ):
            self.assertIn(module, architecture)


if __name__ == "__main__":
    unittest.main()
