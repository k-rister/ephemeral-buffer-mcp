# Contributing to ephemeral-buffer-mcp

Thanks for helping improve ephemeral-buffer-mcp. Contributions should be
focused, documented when user-visible behavior changes, and accompanied by
tests where practical.

## Before you start

- For a bug, check the existing issues and include a minimal reproduction.
- For a feature or behavior change, open an issue first when the scope is not
  obvious. This helps avoid duplicated work.
- Do not include captured command output, credentials, tokens, private paths,
  source code, or user data in issues, pull requests, or test fixtures.

## Development setup

The supported Python versions are 3.11 and 3.12. The development environment
uses Python 3.12 and the committed cross-platform development lock file:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --require-hashes -r requirements-dev-lock-py312.txt
.venv/bin/python -m pip install --no-deps -e .
```

Run the pinned linter, scoped type checker, formatter check, and shell syntax
checks with:

```bash
.venv/bin/ruff check --no-cache .
.venv/bin/python -m mypy
.venv/bin/ruff format --check .
find . -type f -name '*.sh' -print0 | xargs -0 -n1 bash -n
```

Mypy is intentionally limited to the seven protocol and payload contract
modules listed in `pyproject.toml`; `response_limits.py`,
`response_budgets.py`, and `schema_versions.py` are the next candidates.
Expand the allowlist one module at a time only after the current entries pass.

Runtime code lives in `src/ephemeral_buffer_mcp/`. The supported Python
embedding API is the package-level `create_mcp_server` and
`create_service_context` exports; implementation modules are internal.
Benchmarks live in `benchmarks/` and run with `python -m benchmarks.<name>`.
Tests are grouped under `tests/unit/`, `tests/integration/`,
`tests/benchmarks/`, and `tests/tooling/`.

Run the focused suite and coverage checks described in `AGENTS.md` before
opening a pull request. At minimum, run the tests relevant to your change.
Use deterministic test embeddings with `EPHEMERAL_TEST_EMBEDDINGS=1` when
running the application test suite.

## Pull requests

1. Create a development branch from `main`.
2. Keep each commit focused and explain behavior changes in its commit
   message.
3. Update the documentation that covers the changed area:
   `README.md`, `docs/user-guide.md`, `docs/tool-reference.md`,
   `docs/architecture.md`, `docs/benchmarks.md`, `docs/workload-results.md`,
   `OPERATIONS.md`, `CONTRIBUTING.md`, or `CHANGELOG.md`, as applicable.
4. Describe the problem, the solution, and the validation performed in the
   pull request.
5. Wait for the required CI checks to pass before merging.

Changes to `main` go through a pull request. The repository uses linear
history, so merge using the repository's rebase-style workflow without
squashing unless the maintainer explicitly chooses otherwise.

If an AI tool contributed to a pull request, identify the tool, exact model,
and effort level in the description, following the attribution policy in
`AGENTS.md`.

## Code style and tests

Keep changes compatible with the supported Python versions declared in
`pyproject.toml`. Prefer the standard library and existing project patterns.
Add or update tests for changed behavior, including error paths and privacy
boundaries where relevant.

## CI and release checks

CI covers Python 3.11 and 3.12, checks the pinned supported MCP SDK, enforces
runtime coverage, audits dependencies and runtime imports, and builds and
smoke-tests the package.
The MCP compatibility matrix runs the pinned and newest supported MCP SDK on both
Python versions.
The Python 3.11 lane audits the exact installed environment, while Python 3.12
audits its hashed lock. The exact local validation commands are in
[AGENTS.md](AGENTS.md); benchmark commands are in [the benchmark guide](docs/benchmarks.md).
Follow [OPERATIONS.md](OPERATIONS.md) for release verification and publishing.

## Questions

Open an issue with enough context for someone else to reproduce or evaluate
the question. For sensitive security concerns, follow `SECURITY.md` instead.
