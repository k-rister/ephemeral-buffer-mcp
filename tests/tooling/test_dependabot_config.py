"""Tests for Dependabot update coverage."""

import unittest

import yaml

from tests.paths import REPOSITORY_ROOT

DEPENDABOT_CONFIG = REPOSITORY_ROOT / ".github" / "dependabot.yml"


class TestDependabotConfig(unittest.TestCase):
    def test_pip_updates_cover_root_and_packaging_manifests_and_ignore_core_pin(self):
        config = yaml.safe_load(DEPENDABOT_CONFIG.read_text(encoding="utf-8"))
        pip_updates = [
            update
            for update in config["updates"]
            if update["package-ecosystem"] == "pip"
        ]

        self.assertEqual(len(pip_updates), 1)
        pip_update = pip_updates[0]
        self.assertEqual(
            pip_update["directories"], ["/", "/packaging/full", "/packaging/lexical"]
        )
        self.assertNotIn("directory", pip_update)
        self.assertEqual(
            pip_update["ignore"], [{"dependency-name": "ephemeral-buffer-mcp-core"}]
        )
        self.assertEqual(pip_update["schedule"]["interval"], "weekly")
        self.assertNotIn("allow", pip_update)

    def test_github_actions_updates_cover_workflow_dependencies_weekly(self):
        config = yaml.safe_load(DEPENDABOT_CONFIG.read_text(encoding="utf-8"))
        updates = [
            update
            for update in config["updates"]
            if update["package-ecosystem"] == "github-actions"
        ]

        self.assertEqual(len(updates), 1)
        github_actions_update = updates[0]
        self.assertEqual(github_actions_update["directory"], "/")
        self.assertEqual(github_actions_update["schedule"]["interval"], "weekly")


if __name__ == "__main__":
    unittest.main()
