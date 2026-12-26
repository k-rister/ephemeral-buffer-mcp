"""Regression tests for installed-package MCP smoke path resolution."""

import unittest
from importlib.machinery import ModuleSpec
from pathlib import Path

from scripts.installed_package_mcp_smoke import _expected_relative_path


class TestInstalledPackageSmoke(unittest.TestCase):
    def test_top_level_package_path_is_package_aware(self):
        spec = ModuleSpec(
            "ephemeral_buffer_mcp",
            None,
            origin="ephemeral_buffer_mcp/__init__.py",
            is_package=True,
        )
        spec.submodule_search_locations = ["/tmp/ephemeral_buffer_mcp"]

        self.assertEqual(
            _expected_relative_path("ephemeral_buffer_mcp", spec),
            Path("ephemeral_buffer_mcp") / "__init__.py",
        )

    def test_nested_engine_package_path_is_package_aware(self):
        spec = ModuleSpec(
            "ephemeral_buffer_mcp.engine",
            None,
            origin="ephemeral_buffer_mcp/engine/__init__.py",
            is_package=True,
        )
        spec.submodule_search_locations = ["/tmp/ephemeral_buffer_mcp/engine"]

        self.assertEqual(
            _expected_relative_path("ephemeral_buffer_mcp.engine", spec),
            Path("ephemeral_buffer_mcp") / "engine" / "__init__.py",
        )

    def test_ordinary_module_path_is_preserved(self):
        spec = ModuleSpec(
            "ephemeral_buffer_mcp.server",
            None,
            origin="ephemeral_buffer_mcp/server.py",
            is_package=False,
        )

        self.assertEqual(
            _expected_relative_path("ephemeral_buffer_mcp.server", spec),
            Path("ephemeral_buffer_mcp") / "server.py",
        )


if __name__ == "__main__":
    unittest.main()
