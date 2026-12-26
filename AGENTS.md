# Agent and Contributor Guide

This file contains project-level guidance for any coding agent or contributor.
It is intentionally independent of a particular editor, coding-agent product,
MCP client, or operating environment.

## Project workflow

- Keep `main` protected. Make changes on a development branch and open a pull
  request; do not push directly to `main`.
- Ensure the pull request CI checks pass before merging. The repository permits
  maintainer overrides for exceptional cases, but those are exceptions.
- Preserve the linear history policy. When merging, use a rebase-style merge
  without squashing unless the repository owner explicitly chooses otherwise.
- Remove merged development branches locally and remotely, then verify that the
  local checkout is clean and synchronized with `origin/main`.
- Keep commits focused and explain behavior changes in the commit message.

## Project-local skills

- Keep reusable EB-specific Codex skills in the tracked
  `skills/<skill-name>/SKILL.md` structure. The canonical activity report
  skill is `skills/eb-activity-summary/SKILL.md`.
- Generated reports such as `/tmp/activity-summary.html` are local output and
  must not be committed.
- Install project-local skills into a Codex skill root separately when
  automatic discovery outside this repository is needed; do not commit
  machine-specific symlinks or caches.

## Local validation

The supported Python versions are 3.11 and 3.12. Create the development
environment with the committed Python 3.12 lock:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-dev-lock-py312.txt
.venv/bin/python -m pip install --no-deps -e .
```

Run the lint, scoped type-checking, formatting, and shell syntax checks:

```bash
.venv/bin/ruff check --no-cache .
.venv/bin/python -m mypy
.venv/bin/ruff format --check .
find . -type f -name '*.sh' -print0 | xargs -0 -n1 bash -n
```

Mypy is scoped to the seven protocol and payload contract modules in
`pyproject.toml`. `response_limits.py`, `response_budgets.py`, and
`schema_versions.py` are the next candidates; expand one module at a time only
after the current allowlist passes.

Run the focused suite and application coverage with deterministic test
embeddings in an isolated per-command namespace:

```bash
EPHEMERAL_TEST_EMBEDDINGS=1 ./scripts/with-test-env.sh .venv/bin/python -m coverage run \
  --source=ephemeral_buffer_mcp -m unittest \
  tests.unit.test_admission tests.benchmarks.test_benchmark_concurrency tests.benchmarks.test_benchmark_effectiveness \
  tests.benchmarks.test_benchmark_latency tests.benchmarks.test_benchmark_routing tests.benchmarks.test_benchmark_prefetch \
  tests.benchmarks.test_benchmark_semantic_index tests.benchmarks.test_benchmark_semantic_memory tests.benchmarks.test_benchmark_warmup \
  tests.benchmarks.test_codex_profile \
  tests.benchmarks.test_benchmark_relevance tests.benchmarks.test_benchmark_agent_ab tests.benchmarks.test_benchmark_agent_ab_exports \
  tests.benchmarks.test_benchmark_agent_ab_fixtures \
  tests.benchmarks.test_benchmark_agent_ab_repository_fixture tests.benchmarks.test_benchmark_agent_ab_baseline \
  tests.benchmarks.test_run_codex_agent_ab tests.benchmarks.test_analyze_agent_failures tests.benchmarks.test_agent_ab_statistics \
  tests.tooling.test_dependabot_config tests.tooling.test_release_checks tests.tooling.test_dependency_audit \
  tests.tooling.test_release_benchmark_timeout tests.tooling.test_real_model_compatibility_smoke \
  tests.benchmarks.test_benchmark_admission tests.benchmarks.test_workload_results \
  tests.benchmarks.test_compare_workload_results tests.benchmarks.test_list_workload_results tests.tooling.test_ci_workflow tests.tooling.test_static_typing tests.tooling.test_operations_docs \
  tests.tooling.test_installed_package_smoke \
  tests.unit.test_mcpserver_adapter tests.unit.test_semantic_index tests.unit.test_engine tests.unit.test_embedding_backend tests.unit.test_capture_utils tests.unit.test_config \
  tests.unit.test_cli tests.unit.test_socket_protocol tests.unit.test_server_socket tests.unit.test_server_startup \
  tests.unit.test_server_tools tests.unit.test_metrics \
  tests.unit.test_logging_utils tests.unit.test_execution_manager tests.unit.test_execution_records \
  tests.unit.test_execution_recovery tests.unit.test_execution_scheduling tests.unit.test_execution_storage \
  tests.unit.test_execution_exports tests.unit.test_execution_server \
  tests.unit.test_transport_decomposition tests.unit.test_tool_instrumentation
.venv/bin/python -m coverage report -m --fail-under=100
EPHEMERAL_TEST_EMBEDDINGS=1 ./scripts/with-test-env.sh .venv/bin/python -m unittest tests.integration.test_e2e_pipe
```

CI requires 100% coverage for the `ephemeral_buffer_mcp` runtime package.
Coverage reports are uploaded for inspection, and new runtime paths should
include targeted tests.

Track release guardrail coverage separately from application coverage:

```bash
COVERAGE_FILE=.coverage.release EPHEMERAL_TEST_EMBEDDINGS=1 ./scripts/with-test-env.sh .venv/bin/python -m coverage run \
  --source=scripts.release_checks -m unittest tests.tooling.test_release_checks
COVERAGE_FILE=.coverage.release .venv/bin/python -m coverage report \
  --include='scripts/release_checks.py' --fail-under=100
```

The concurrency benchmark is optional and may use the real ONNX embedding model:

```bash
.venv/bin/python -m benchmarks.benchmark_concurrency --captures 32 --workers 8
```

Do not add the benchmark to required pull-request checks; it is intended for
scheduled or manually dispatched workflow runs.

## Documentation and release expectations

- Update the documentation that covers the changed area:
  - Keep `README.md` focused on the project overview, quick start, and links to
    detailed guides; update it when those landing-page details or claims change.
  - Put user setup and usage guidance in `docs/user-guide.md`, registered tool
    behavior and protocol details in `docs/tool-reference.md`, and design
    explanations in `docs/architecture.md`.
  - Put benchmark methodology and interpretation in `docs/benchmarks.md`, and
    recorded workload comparisons in `docs/workload-results.md`.
  - Update `CONTRIBUTING.md` for contributor workflow, `OPERATIONS.md` for
    operational and release procedures, and `CHANGELOG.md` for release
    content. Update this file when contributor or agent instructions change.
- Keep user-facing names and examples environment-neutral. Examples may
  describe environment-specific quirks when that helps users troubleshoot.
- Follow `OPERATIONS.md` for release preparation and verification. Releases
  require matching package metadata, a dated changelog section, a clean source
  state, and a tag contained in the default branch.
- Tagged releases create a GitHub Release with changelog notes, distributions,
  checksums, and a provenance-workflow link before PyPI publication proceeds.

## External artifacts and AI attribution

When an AI tool creates or modifies an externally visible artifact—such as a
commit, tag, issue, pull request, review, or release note—identify the actual
tool, model, and effort level used. For commits, use trailers such as:

```text
AI-Tool: <tool name>
AI-Model: <exact model identifier>
AI-Effort: <effort or not specified>
```

For GitHub artifacts, add a concise signed footer. Preserve human authorship
and co-author information; AI attribution supplements it and does not grant
authorization for external actions.
