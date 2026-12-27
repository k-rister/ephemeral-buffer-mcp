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

    def test_tool_reference_limits_matrix_tracks_runtime_contract(self):
        source = (REPOSITORY_ROOT / "docs" / "tool-reference.md").read_text(
            encoding="utf-8"
        )
        section = source.split("## Canonical limits and errors", 1)[1].split(
            "\n## ",
            1,
        )[0]
        normalized = " ".join(section.split())

        from ephemeral_buffer_mcp.config import (
            CODEX_MCP_ENV_NAMES,
            DEFAULT_MAX_ACTIVE_SOCKET_CLIENTS,
            DEFAULT_MAX_ACTIVE_TOOL_WORK,
            DEFAULT_MAX_BUFFER_BYTES,
            DEFAULT_MAX_CAPTURES,
            DEFAULT_MAX_INDEXED_CHUNKS,
            DEFAULT_MAX_QUEUED_SOCKET_CLIENTS,
            DEFAULT_MAX_QUEUED_TOOL_WORK,
            MAX_EXECUTION_STATE_BYTES,
        )
        from ephemeral_buffer_mcp.response_budgets import (
            CONSOLIDATION_MAX_CAPTURES,
            TOOL_RESULT_EFFECTIVE_MAX_BYTES,
            TOOL_RESULT_MAX_BYTES,
            TOOL_RESULT_OVERHEAD_BYTES,
        )
        from ephemeral_buffer_mcp.execution.records import (
            EXECUTION_METADATA_RESERVE_BYTES,
            JSON_OUTPUT_EXPANSION_BOUND,
            MAX_EXECUTION_OUTPUT_CHUNK_BYTES,
            MAX_STRUCTURED_METRICS_BYTES,
        )
        from ephemeral_buffer_mcp.tools import load_tool_handlers
        from ephemeral_buffer_mcp.tools.registry import get_tool_names
        from ephemeral_buffer_mcp.transport_bindings import get_mcp_tool_binding

        one_phase_output_limit = min(
            DEFAULT_MAX_BUFFER_BYTES,
            (MAX_EXECUTION_STATE_BYTES - EXECUTION_METADATA_RESERVE_BYTES)
            // JSON_OUTPUT_EXPANSION_BOUND,
        )

        configuration_section = section.split("### Configuration inventory", 1)[
            1
        ].split("\n### ", 1)[0]
        documented_configuration_names = set(
            re.findall(r"^\| `([^`]+)` \|", configuration_section, flags=re.MULTILINE)
        )
        self.assertSetEqual(
            documented_configuration_names,
            set(CODEX_MCP_ENV_NAMES),
            "Configuration inventory must exactly match CODEX_MCP_ENV_NAMES",
        )

        expected_values = (
            f"{DEFAULT_MAX_CAPTURES} captures",
            f"{DEFAULT_MAX_BUFFER_BYTES // 1024 // 1024} MiB combined retained "
            "content and label bytes",
            f"{DEFAULT_MAX_INDEXED_CHUNKS:,} indexed chunks",
            f"{CONSOLIDATION_MAX_CAPTURES} source captures",
            f"{TOOL_RESULT_EFFECTIVE_MAX_BYTES // 1024} KiB",
            f"{TOOL_RESULT_MAX_BYTES // 1024} KiB response cap",
            f"{TOOL_RESULT_OVERHEAD_BYTES // 1024} KiB",
            f"{MAX_EXECUTION_OUTPUT_CHUNK_BYTES // 1024},",
            f"{MAX_STRUCTURED_METRICS_BYTES:,} JSON bytes",
            "Omitted `max_output_bytes` defaults to `max(512, active engine "
            "buffer limit)`",
            f"active engine buffer limit is {DEFAULT_MAX_BUFFER_BYTES // 1024 // 1024} MiB by default",
            "effective phase cap is min(request limit, (64 MiB − 4 MiB) / "
            "(6 × phase_count))",
            f"with the default {DEFAULT_MAX_BUFFER_BYTES // 1024 // 1024} MiB "
            f"engine limit, one phase defaults to {one_phase_output_limit:,} bytes",
            f"{DEFAULT_MAX_ACTIVE_TOOL_WORK} MCP workers",
            f"{DEFAULT_MAX_QUEUED_TOOL_WORK} MCP",
            f"{DEFAULT_MAX_ACTIVE_SOCKET_CLIENTS} socket clients",
            f"{DEFAULT_MAX_QUEUED_SOCKET_CLIENTS} socket queue slots",
        )
        for value in expected_values:
            self.assertIn(value, normalized)

        expected_semantics = (
            "Per-context storage, semantic, and execution limits",
            "resolved when a service context starts and remain fixed for that "
            "engine instance",
            "Process-wide admission limits and the shared worker executor are "
            "frozen from `startup_settings()` when the admission module is "
            "imported",
            "queue limits are per event loop",
            "Creating another service context changes that context's engine and "
            "execution configuration",
            "not the process-wide admission gates or shared worker pool",
            "process-wide active caps and shared worker pool",
            "per-event-loop queue limits",
            "The runtime lexical-index budget is the exception",
            "set_semantic_index_budget(max_indexed_chunks)",
            "Capture content plus its label count against `max_buffer_bytes`",
            "The admitted capture's content plus its label must fit the active "
            "engine buffer",
            "except for the runtime lexical-index budget described above",
            "Capture and consolidation request bounds may be smaller but "
            "never exceed the active engine limit",
            "Execution is the exception: omitted `max_output_bytes` defaults "
            "to `max(512, active engine buffer limit)`",
            "an engine configured below 512 bytes still gets a 512-byte "
            "request default",
            "Queries above 1,024 UTF-8 bytes return `query_too_large` before search",
            "Number of trailing lines shared by consecutive semantic chunks",
            "must be non-negative and smaller than `EPHEMERAL_SEMANTIC_CHUNK_LINES`",
            "`max_output_bytes`, `execution_id`, `phases[].name`, optional "
            "`phases[].idempotency_key`, `structured_metrics`",
            "256 UTF-8 bytes per `execution_id`, `phases[].name`, and "
            "`phases[].idempotency_key`",
            "Unknown phase fields, including `phase_id`, are rejected",
            "use `phases[].name` and optional `phases[].idempotency_key`",
            "truthy value (`1`, `true`, `yes`, or `on`, case-insensitive)",
            "truthy value: `1`, `true`, `yes`, or `on`, case-insensitive",
            "Sizes both the semantic prefetch executor and the on-demand "
            "semantic-index executor",
            "Early-close UTF-8 byte budget for multi-line semantic chunks",
            "a single oversized line forms one chunk and is subject to "
            "model-token truncation",
            "Persistence across normal shutdowns requires this variable, "
            "`EPHEMERAL_SESSION_ID`, or `EPHEMERAL_SOCKET_PATH`",
            "identity-derived state is retained until retired",
            "the process-private default is removed on normal shutdown where "
            "secure cleanup is available",
            "effective phase cap is min(request limit, (64 MiB − 4 MiB) / "
            "(6 × phase_count))",
            "Output above the effective phase cap is omitted and reported",
            "explicit per-phase values above it are rejected",
            "Derives the private Unix socket whenever no explicit socket path is "
            "configured",
            "when neither an explicit socket path nor an explicit state directory "
            "is configured",
            "overrides only durable-state selection and does not affect the "
            "socket path",
            "`all` clears every active capture",
            "A specific ID clears only that capture",
            "Unknown non-`all` IDs return `capture_not_found`",
        )
        for semantics in expected_semantics:
            self.assertIn(semantics, normalized)

        load_tool_handlers()
        tool_names = get_tool_names()
        expected_admission_lanes = {name: "mcp" for name in tool_names}
        expected_admission_lanes["get_buffer_stats"] = "diagnostics"
        actual_admission_lanes = {
            name: get_mcp_tool_binding(name).admission_lane for name in tool_names
        }
        self.assertEqual(
            actual_admission_lanes,
            expected_admission_lanes,
            "Every registered MCP tool must preserve the documented admission lane",
        )
        self.assertIn(
            "`get_buffer_stats` is the only MCP tool in the `diagnostics` "
            "admission lane",
            normalized,
        )

    def test_architecture_documents_semantic_data_lifecycle(self):
        source = (REPOSITORY_ROOT / "docs" / "architecture.md").read_text(
            encoding="utf-8"
        )
        section = source.split("## Semantic data lifecycle", 1)[1].split(
            "\n## ",
            1,
        )[0]
        normalized = " ".join(section.split())

        expected_phrases = (
            "Each service context owns one engine and semantic coordinator",
            "capture-scoped semantic windows",
            "vectors are stored in memory on the capture state",
            "never written to durable execution state",
            "Hybrid search can also wait for, or trigger, on-demand indexing up "
            "to `EPHEMERAL_SEMANTIC_WAIT_SECONDS`",
            "Pure semantic search waits for indexing to complete",
            "does not apply the hybrid wait deadline",
            "cancels its queued semantic work",
            "cleanup is deferred until that reader releases it",
            "Publication after removal is limited to that existing reader lease",
            "cannot serve a new search",
            "Closing a service context begins a bounded semantic shutdown",
            "queued work is cancelled",
            "running native inference is awaited only until the deadline",
            "unfinished work is reported",
            "does not clear the engine's in-memory capture, lexical index, or "
            "semantic state",
            "released only when the context and engine are discarded",
            "Restarting creates a fresh context and engine",
            "semantic vectors are recomputed on demand or through prefetch",
        )
        for phrase in expected_phrases:
            self.assertIn(phrase, normalized)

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
