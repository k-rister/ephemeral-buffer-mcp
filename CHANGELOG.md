# Changelog

Breaking changes are marked with the `Breaking:` prefix on the affected entry.

## Unreleased

- Release a verified background worker's durable owner after terminal failure,
  keep replacement-owner, active-lease, and process-fence guards, and persist
  stable `background_error_code` values alongside readable background errors,
  retain the code in compact responses, bind it to its originating message with
  an internal durable digest, refresh public execution state under a
  nonblocking lease, retain a process-local failure overlay only when
  persistence fails and post-save identity matches, clear stale overlays before
  execution-ID reuse, and discard orphaned or stale codes after a mixed-version
  rollback. Retry failure recording when storage fails before owner verification,
  perform owner-verified cleanup when cancellation wins the pre-lease race,
  wait for a busy execution lease while persisting that cleanup so cross-manager
  refreshes cannot strand active worker state or checkpoint reservations,
  treat malformed compact summaries as unavailable so authoritative records
  remain readable, reject symlinks, FIFOs, and oversized summary files through
  bounded regular-file reads, abort worker lease handoff promptly during
  shutdown, and retain cancellation diagnostics when an interrupted save commits
  before its final sync fails.
- Share one 30-second lease deadline between background handoff and pre-start
  cancellation cleanup. If cleanup cannot acquire the lease before that deadline,
  keep the worker slot and cancellation mapping so shutdown reports unfinished
  work and a fresh manager can resume the execution.
- Retry pre-start cancellation cleanup after unverified storage failures. Keep
  the worker slot, cancellation mapping, checkpoint reservation, and active
  capacity accounting until owner-verified cleanup durably interrupts the
  pending phase and releases the worker owner.
- Bound shutdown-triggered pre-start cancellation cleanup by the configured
  grace deadline instead of the full worker lease deadline in both the running
  worker and completion-callback paths. A busy cross-manager lease now leaves
  the worker slot, cancellation mapping, durable worker marker, checkpoint
  reservation, and active capacity count retained as reported unfinished work.
  After durable cancellation cleanup clears the worker owner, a failed
  checkpoint reservation release schedules one automatic release-only retry so
  an owner-mismatch recheck cannot leak the reservation.
- Report retained cleanup-pending background slots as active capacity so
  `get_execution_capacity` matches admission and headroom.
- Bind `get_execution_output` continuations to a durable phase attempt with
  phase-scoped `output_generation`, reject stale tokens after retries,
  execution-ID reuse, or cross-phase continuation, fit every response-budget
  candidate from one validated record snapshot, and advance durable execution
  records to schema version 4 with lazy legacy-token backfill.
- Consolidate all MCP SDK-private compatibility logic into
  `mcpserver_adapter.py`, declare Pydantic as a direct runtime dependency,
  document the intentional `urllib3` security floor enforced by release
  checks, fail closed when metadata auditing cannot find runtime source, map
  import names that differ from their distribution names in the dependency
  audit, and test both the pinned and newest supported MCP SDK on Python 3.11
  and 3.12 in CI.
- Advertise tool input schemas without SDK-generated `title` annotations so
  the MCP tool contract stays stable across supported SDK versions.
- Split the oversized server and execution test suites into focused modules,
  decompose the capture engine and agent A/B benchmark into cohesive modules,
  and expand strict mypy coverage to seven protocol and payload contract
  modules, including `response_formatting.py`.
- Add typed MCP output contracts and version `1` payload schemas to
  `capture_text`, `capture_file`, `execute_and_capture`,
  `consolidate_captures`, and `clear_captures`. Their oversized MCP responses
  now use budget-aware compact summaries or typed `response_too_large` errors
  that preserve capture IDs, source-ID counts, command outcomes, and cursors.
- Introduce transport-neutral tool-result and response-budget contracts. Domain
  handlers now use neutral contracts, a shared response-budget policy, and a
  request context; MCP and socket transport bindings are separate from neutral
  tool registration. Direct and MCP calls share request-context semantics, and
  paged execution output uses the same policy abstraction with
  transport-specific measurement: direct calls use neutral JSON text, while MCP
  fits its complete wire result. MCP search candidate fitting includes the
  registered payload version while returning neutral, unversioned domain
  results.
- Breaking: reject relative direct `EPHEMERAL_SOCKET_PATH` and invalid Python
  `state_dir` values at startup, and reject unsupported embedding model names
  during configuration construction. Supplied shell launchers continue
  normalizing relative socket paths before starting child processes.
- Upgrade the pinned development dependency `docutils` to 0.23.1 to resolve
  the published XSS and TeX-injection advisories.
- Record execution provenance (`execution_id`, `phase_name`, `phase_attempt`,
  and `phase_status`) in durable execution phase captures, and build the FTS5
  index before LRU eviction so an indexing failure preserves existing captures.
- Bound MCP stdio request lines and `ephbuf` socket response payloads with
  independently configurable limits (`EPHEMERAL_MAX_MCP_REQUEST_BYTES` and
  `EPHEMERAL_MAX_SOCKET_RESPONSE_BYTES`), rejecting oversized frames before
  buffering or reading their bodies.
- Accept zero-length framed socket requests as empty plain-text captures
  instead of closing the connection without a response.
- Contain Unix socket cleanup failures after failed startup verification,
  preserve proof-backed replacement-safe cleanup, capture listener identity
  before proving a hard-link-published path, and log inaccessible cleanup
  attempts as `socket_cleanup_failed` warnings.
- Carry the socket admission deadline into request-frame reads so a request
  cannot spend nearly all of the timeout waiting for admission and then wait a
  second full timeout for its frame.
- Resolve the 2026-12-14 audit findings: correct record-schema guidance,
  required CI checks, trusted-publisher status, release-action annotations,
  activity-report formatting, and test-environment session ID handling.
- Advance agent A/B summaries to schema version 9: report task success over
  completed runs, use completed-run sample counts, exclude incomplete matched
  pairs from inferential statistics, and stop fully attempted schedules as
  `incomplete_at_cap`, including pilot power inference. Advance agent A/B
  baselines to schema version 2 with recorded summary schema versions, preserve
  zero-completed tasks in reports,
  distinguish incomplete paired evidence from legacy records, require
  concurrency baselines to declare schema version 1, reject bracketed changelog
  headings, synchronize packaged Python-support documentation, and expose agent
  A/B summary schemas to workload comparisons so cross-schema task-success
  rates are marked incompatible.
- Harden benchmark and reporting guardrails: validate relevance score and
  tolerance ranges and positive effectiveness run counts, advance semantic-index
  results to schema version 4 with aggregate throughput, separate current RSS
  from high-water fallback, reject unknown fixture profiles, wait for Codex
  output-pipe EOF, atomically write resumable records, classify missing timeout
  replays, and compare shared workload statistics outside the default selection.
- Require annotated release tags, cover the packaged full and lexical manifests
  with Dependabot, and exclude the synchronized core pin from automated updates.
- Return a bounded `capture_failed` payload when direct `capture_text` ingestion
  fails, make logger initialization concurrency-safe, and roll back immediate
  result counts when a measured tool call is marked unrecorded.
- Preserve legitimate payload and `$defs` titles in composed MCP output schemas
  while stripping generated envelope titles, and emit bounded JSON-RPC error
  frames with a null request ID for oversized or non-UTF-8 request IDs without
  echoing them.
- Reject raw non-UTF-8 stdio request lines before decoding and report corrupt
  pending-retirement archive paths as invalid journals or ineligible retries.
- Refuse synchronous resume while background work is active or queued, and
  report pending retirements after their state pair is removed.
- Reject symlinked retirement archives and validate the execution state
  directory before reading pending-retirement journals.
- Bound socket admission by the client read timeout, reject duplicate socket
  startup, close the background worker/retirement handoff race with a persisted
  `worker_scheduled` marker, reserve execution IDs during pending retirement
  cleanup, reset socket startup after thread creation fails, defer mixed-batch
  pending cleanup until normal archives are durable, clear stale diagnostics on
  socket startup retries, avoid lease files for invalid background-resume IDs,
  document pending-retirement recovery, and add durable retirement-journal retry
  for partially removed execution records.
- Tie failed background-submission cleanup to its cancellation slot, validate
  persisted scheduling markers, and report each retirement item's archive path
  with a bounded compact fallback when full paths exceed the response budget.
- Bind background-worker cleanup to a durable owner token, verify pending
  retirement archives before cleanup, and keep capture failure envelopes valid
  when exception text contains unpaired surrogates. Worker ownership remains
  durable through execution so delayed stale callbacks cannot add failure
  diagnostics to a newer execution.
- Clear unsubmitted resume slots without reacquiring busy execution leases,
  validate retirement journals as bounded regular files, and preserve MCP stdio
  sender-context propagation.
- Breaking: serialize retirement with durable background admission so an active resume
  cannot lose its record, declare AnyIO as a direct dependency, and support only
  the verified MCP 2.3.0 SDK release.
- Require FileLock 4.3 or later and pin the hashed 4.3.3 release to clear the
  newly published vulnerability set in dependency audits.
- Pin the full supervisor descendant tree before stale-process recovery,
  wait through both subreaper cleanup windows, and terminate surviving
  descendants with verified process identities.
- Limit each `preflight_command` input to 8,192 UTF-8 bytes and return the
  bounded `preflight_input_too_large` error code.
- Return controlled diff-parser failures for invalid Git-quoted path byte
  escapes instead of crashing, and reject benchmark integers outside the
  finite-float range.
- Advance agent A/B records to schema version 15 and bind resume to a
  SHA-256 fingerprint of the complete task manifest, prompts, and evaluation
  criteria.
- Tighten agent A/B integer and protocol validation, anchor release-check
  defaults to the repository root, and clarify capture-label, timestamp, and
  sensitive-key documentation.
- Reject conflicting benchmark run-mode options, compare agent A/B environment and
  reset-policy metadata, and advertise only macOS and Linux package support.
- Add a scoped mypy 2.4.1 pilot for protocol and payload contract modules,
  including the Pydantic plugin, CI enforcement, and typed contract helpers.
- Normalize CLI signal exits, close execution reservation and record-status gaps,
  isolate socket capture failures while preserving their instrumentation, clear
  stale in-memory background diagnostics on resume, classify nested structured
  errors, enforce and sanitize workload-result schema validation, reject
  non-integer baseline schema versions, surface directory scan errors, and
  update records-schema documentation.
- Advance durable execution records to schema version 3 while normalizing
  recoverable schema-v2 background-error cleanup states, including mixed-phase
  pending and running records, in memory.
- Reject non-finite benchmark thresholds and baseline metrics, and require
  manual recovery record identity verification before deleting records or
  reservations.
- Generate lightweight design metadata for default and pilot-record-driven
  exploratory agent A/B schedules instead of computing and embedding the powered
  scenario matrix, and omit powered scenario projections from purely
  exploratory reports.
- Fail workload comparison checks when label filters select no comparable run
  pairs for any candidate, including selections that leave runs on only one
  side of a pair.
- Preflight Linux pipe resizing in the enlarged-pipe test so only actual
  `PermissionError` restrictions skip that environment-specific test on Linux.
- Audit the exact installed Python 3.11 CI environment with `pip-audit --local`,
  accept only pip-audit's exact editable skip records, upgrade the lane's vulnerable
  preinstalled setuptools, and retain the Python 3.12 hashed-lock audit.
- Resolve symlinked source-checkout launchers, the sourced session helper, and
  the release benchmark collector to their physical repository paths.
- Use SPDX license metadata and an explicit license-files list for the core
  distribution, and require setuptools 77 or newer to build it.
- Copy the Apache-2.0 LICENSE into the full and lexical distributions and
  require packaged license files to be byte-identical during release
  validation.
- Run release Git checks from the repository root so unrelated clean repositories cannot
  satisfy tag and ancestry guardrails.
- Allow dependency-audit exceptions to be scoped by canonical ASCII Python versions
  while rejecting global/scoped overlaps and duplicate package scopes.
- Add privacy-safe powered agent A/B failure diagnostics by default, including
  structured error codes, result status, public request shapes, and
  capture/cursor presence flags without argument values.
- Advance agent A/B records to schema version 14, preserve version-13 records,
  group failures by error code and request shape, and summarize invocation
  timeouts with the last tool event and pending-call count.
- Retain content-free lifecycle logs for release agent A/B runs and enable raw
  stdout/stderr failure traces automatically in the release collector; direct
  `run_codex_agent_ab.py` invocations still opt in through
  `--failure-artifacts-dir`.
- Add a privacy-safe offline agent failure analyzer that classifies timeout
  recurrences, groups validation failures, reads version-1 and version-2 trace
  metadata, and emits release analysis documents automatically.
- Treat validation-category lifecycle events as authoritative in agent failure
  analysis and accept exception-kind `mcp_tool_result_failed` records so
  input-schema validation failures are not omitted.
- Record MCP input-schema validation failures with content-free request shapes
  and clarify the `get_capture_slice` byte-budget, continuation-cursor, and
  `search_capture` query limits in the published tool contracts.
- Clarify that `search_capture` capture IDs must reference the current
  in-memory buffer and guide stale-ID failures to `latest` or `list_captures`.
- Require finite positive command timeouts, preserve successful process-leader
  exits and all immediately available output when descendants keep pipes open,
  stop post-leader draining at the command deadline, and return a bounded
  cleanup failure status instead of leaking `PermissionError` during
  process-group termination.
  Linux cleanup treats zombie-only process groups as absent so subreaper
  ancestry cannot cause false cleanup failures.

## 0.13.0 - 2026-11-16

- Paginate compact capture slices before applying continuation cursors so
  text-only clients can retrieve every byte, including within long Unicode lines.
- Expose bounded head and tail previews for plain-text captures so short
  targeted results are visible in the initial MCP response.
- Bind agent A/B source-line criteria to their expected files while accepting
  references and prose. Advance task fixtures to version 5; regenerate manifests
  and schedules, and keep historical scores separate from the corrected rubric.
- Add an opt-in powered agent A/B design with staged McNemar and Holm testing,
  validated power bounds, strict response schemas, and pilot-based sizing.
- Run agent A/B benchmarks with a configured Codex profile and file-backed API
  key, and bind the profile configuration to schedules and resumable records.
- Disable profile-inherited MCP servers across agent A/B runs, enabling only the
  ephemeral-buffer server in the treatment arm and preventing mixed-policy resumes.

## 0.12.0 - 2026-10-30

- Breaking: Replace FastEmbed with a text-only ONNX Runtime backend and limit
  `EPHEMERAL_EMBEDDING_MODEL` to the BGE-small fp32 model and its catalogue
  alias; other FastEmbed catalogue entries and Hugging Face IDs are unsupported.
- Breaking: Drop Python 3.10 support and require Python 3.11 or newer across the
  core, full, and lexical distributions.
- Retain the BGE default and legacy FastEmbed cache environment variable, remove
  Pillow from semantic installs, pin the BGE model snapshot, and remove the
  Pillow audit exception while using the patched FileLock release without a
  Python-version-specific exception.
- Require setuptools 77 or newer to build the full and lexical distributions
  with SPDX license metadata.
- Preserve direct helper text and successful response shapes while returning
  stable MCP error codes for capture, retrieval, clear, configuration, and
  preflight failures; add exact response-shape regression assertions.
- Set MCP's native `isError` flag for EB operation failures while preserving
  legacy JSON error text and successful captured command results.
- Declare each tool's MCP result policy explicitly and add independently
  versioned, typed `structuredContent.data` contracts for durable execution,
  search, and capture retrieval while keeping execution JSON text unchanged.
- Accept compact execution and diagnostic summaries in truncated
  `list_executions` MCP payloads so oversized pages remain valid responses.
- Preserve sanitized `list_executions` diagnostics when neither the record nor
  its companion summary contains a recoverable execution ID.
- Keep `get_execution_output` JSON valid under the MCP wire budget by reducing
  oversized MCP pages while preserving byte-offset continuation.
- Accept compact `response_truncated` execution-output summaries as a typed
  success payload when the full output response exceeds its serialization cap.
- Publish MCP `outputSchema` envelopes with the registered payload contracts for
  execution, search, and retrieval tools.
- Include the payload version when sizing capture-slice pages, preserve valid
  JSON when MCP compacts oversized `get_execution` output, and retain
  `record_file_id` in compact malformed execution-list diagnostics.
- Fit every payload-versioned execution tool to the complete MCP envelope before
  generic text truncation, and return typed success metadata for empty searches.
- Model preview/refusal and completed retirement results separately, and include
  search payload-version bytes when fitting MCP match pages.
- Type blocked execution recovery reasons as `{code, remedy}` and preserve
  previously omitted execution-list entries across MCP compaction.
- Normalize Unicode identically in BM25 indexes, queries, and fallback search;
  bound structured search labels and paginate capture listings with stable,
  signed cursors and JSON-safe label limits.
- Share MCP, socket, and diagnostic active-work caps process-wide across event
  loops, while keeping bounded FIFO queues per loop and rotating grants fairly
  among waiting loops; reclaim grants discarded during loop shutdown.

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: documented the Unicode search and bounded capture listing fixes

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: replaced the semantic embedding dependency stack and removed the CI audit exception

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: accepted compact execution-list summaries in the typed MCP result contract

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: modeled ID-less malformed execution-list diagnostics with their record-file fallback

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: bounded execution-output MCP pages without changing Python helper limits or JSON text

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: accepted compact execution-output fallback payloads in the MCP contract

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: exposed registered payload contracts through MCP output schemas

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: bounded execution and retrieval MCP results without losing typed data or diagnostic identity

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: fitted all execution MCP results and completed the empty-search payload contract

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: modeled completed execution retirements and budgeted search payload versions

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: typed blocked execution recovery metadata and preserved cumulative execution-list omissions

— AI-signed: Codex | model: GPT-6 | effort: not specified | contribution: raised the supported minimum Python version to 3.11 and removed version-specific dependency and audit paths

## 0.11.0 - 2026-10-18

- Breaking: On the first upgrade to the shared-core package layout, uninstall
  the previous `ephemeral-buffer-mcp` release before installing the new one.
- Keep hybrid and semantic search in the default install, load their optional
  runtime lazily, and publish an explicit lexical-only distribution backed by
  a shared core package.
- Document response schema-version compatibility and mark breaking release
  entries.
- Handle oversized MCP result envelopes that have no text field.
- Reject relative execution-state paths at runtime and the `:memory:` token
  before path normalization.
- Back off for 60 seconds after embedding model load failures, report the retry
  delay in buffer stats, and preserve lexical hybrid-search results meanwhile.

— AI-signed: Codex | model: GPT-6.1-Sol | effort: not specified | contribution: promoted existing release notes and prepared v0.11.0 package metadata

## 0.10.0 - 2026-10-12

- Raise the default retained-capture limit from 25 to 256.
- Upgrade the MCP Python SDK to v2.3.0 and advertise five-minute cache hints for
  the deterministic tool catalog to modern clients, with modern and legacy
  protocol caching coverage.

## 0.9.0 - 2026-10-09

- Install the generic and Codex shell launchers with the PyPI package, and
  document the Codex MCP config update required for the package server entry
  point.
- Breaking: Compact MCP text results by default to avoid repeating capture
  payloads and search snippets already available in structured results. Set
  `EPHEMERAL_COMPACT_TOOL_RESULTS=0` to restore legacy text output.

## 0.8.0 - 2026-10-08

- Move the runtime into the `ephemeral_buffer_mcp` package and organize
  benchmarks, tests, and release tooling into dedicated directories.
- Breaking: Establish `create_mcp_server` and `create_service_context` as the
  supported Python embedding API. Previous imports from root-level
  implementation modules are no longer available; installed commands and MCP
  behavior remain available.

## 0.7.0 - 2026-10-07

- Record per-criterion phrase exposure in successful MCP search and capture-slice
  responses without retaining response text, summarize retrieval-to-answer
  outcomes by phrase-hit, response-without-hit, and no-successful-response state,
  report per-task success rates and paired deltas, and let release benchmark
  collection run only the agent A/B suite with an independent repetition count.
- Add a controlled MCP and socket admission saturation benchmark with latency,
  throughput, queue occupancy, and busy-rejection measurements; run it in the
  scheduled and manually dispatched benchmark workflow.
- Report unavailable routing ratios safely, write strict semantic-index
  benchmark JSON for unbounded wait budgets, preserve benchmark server errors,
  and include worker output when warm-up subprocesses fail.
- Run summary signal scans outside the engine-wide lock, preserve the available
  output budget when invalid UTF-8 expands during decoding, report effective
  consolidation limits, and make metrics accounting and process cleanup more
  reliable.
- Harden durable execution records against listing races and non-finite JSON,
  preserve failed-phase retry gates when cancellation arrives before a retry,
  invalidate stale summaries after failed writes, and document per-phase output
  paging.
- Return a frozen metadata view from `ingest` and `get_capture`, keep the
  historical lookup as a compatibility wrapper, and expose supported
  semantic-index operations and diagnostics for Python integrations and
  benchmarks.
- Isolate FastMCP private API access behind a compatibility adapter, delegate
  argument parsing and validation to the SDK, report validation-metrics
  limitations without interrupting tool dispatch, and test the minimum and
  latest supported FastMCP 1.x versions.
- Bound MCP and socket foreground work with configurable active slots and
  queues, return explicit busy errors on saturation, let the CLI stop a large
  socket upload when rejected, report admission and reader-pinned storage
  counters, and apply search response budgets while constructing match context.
- Add byte-bounded, resumable capture-slice pages and a versioned structured
  MCP result envelope for capture, search, retrieval, and clear tools while
  retaining their readable text responses.
- Validate optional workload-result environment fields against the published
  schema so malformed tool, machine, CPU-count, and source-revision metadata is
  rejected before listing or comparison consumers inspect it.
- Reject unknown agent A/B baseline threshold directions and nonboolean gate
  values in generated, file-loaded, and in-memory baselines.
- Reject nonfinite concurrency baseline throughput rates before regression
  comparisons so NaN or infinity cannot disable the performance gate.
- Give search-relevance fixtures four competing semantic windows and score
  expected matched ranges, so query-insensitive ranking can fail the baseline.
- Keep BM25 effectiveness benchmarks isolated from semantic prefetch work and
  shut down benchmark engines after each run. Reject nonfinite agent A/B
  measurements, use unique default run directories, clean up interrupted Codex
  process groups, and count response signals from stdout only.

## 0.6.3 - 2026-09-30

- Require urllib3 2.8.0 or newer at runtime so package upgrades replace
  vulnerable versions and receive the upstream fixes for CVE-2026-97687 and
  CVE-2026-97689.

## 0.6.2 - 2026-09-29

- Bound semantic-index memory work with token-length bucketed embedding batches,
  incremental embedding-matrix assembly, a per-capture semantic-input budget,
  and configurable ONNX CPU memory-arena use. Captures above the default 4 MiB
  semantic-input budget retain BM25 and slice access while semantic and hybrid
  search report unavailable semantic coverage and return lexical results.
- Add `benchmark_semantic_memory.py` to report RSS across model loading,
  semantic indexing, and capture cleanup.

## 0.6.1 - 2026-09-23

- Add automatic private JSONL session logs to the agent launchers, with a
  configurable `--log-level` and the active log path and effective level in
  runtime diagnostics. Log files are created with owner-only permissions and
  symlink redirection is rejected.
- Preserve valid TOML configuration when Codex launcher paths contain
  supplementary Unicode characters.

## 0.6.0 - 2026-09-22

- Add privacy-safe MCP transport-session attribution to usage metrics. MCP
  snapshots now report an opaque session scope and isolate coverage, funnel,
  byte, and per-tool counters between clients sharing one process, while
  persisted snapshots retain the aggregate process view. Per-session state is
  bounded and evicted capture IDs are removed from every scope.
- Add bounded per-tool latency distributions and content-free failure
  categories for validation, timeout, socket, embedding, eviction, and other
  operational failures, including coherent task-window deltas.
- Add content-free derived workflow-effectiveness signals with documented
  denominators, zero-denominator handling, response-byte ratios, and
  search/retrieval reduction metrics.
- Add scope-local snapshot tokens and non-resetting task-window deltas to
  `get_usage_metrics()`, distinguishing valid zero-activity windows from
  unavailable tokens across bounded history, MCP sessions, and server
  restarts.
- Add descriptive interface coverage by primary capability category, while
  retaining the complete tool-level coverage and unused-tool list.
- Derive interface coverage from the live MCP registration inventory so the
  available and unused tool lists cannot silently drift from the exposed API.
- Add `get_usage_metrics()`, a versioned JSON MCP interface for content-free
  usage metrics, including scope-lifetime measurement timestamps.
- Add content-free `interface_coverage` metrics to report the number and
  percentage of exposed MCP tools used during the active metrics scope and the
  complete unused-tool list.
- Session-aware coding-agent launchers now default `EPHEMERAL_METRICS=1` for
  their private server sessions, while preserving `EPHEMERAL_METRICS=0` as an
  explicit opt-out. Direct and shared server launches remain opt-in.

## 0.5.0 - 2026-09-18

- Reject duplicate `--line-counts` values in `benchmark_latency.py`,
  `benchmark_semantic_index.py`, and `benchmark_routing.py` before any
  measurement runs, since each size becomes a workload run id and a repeated
  size made `--result` fail with a duplicate-id error after the benchmark had
  finished. The workload result JSON Schema now pins canonical measurement
  names to their unit and rejects identical runs, matching the reference
  validator; run-id uniqueness beyond that stays with
  `workload_results.validate_result`, and the schema and documentation say so.
- Run on-demand semantic indexing on a pool bounded by
  `EPHEMERAL_SEMANTIC_PREFETCH_WORKERS` instead of one thread per capture, and
  cancel queued on-demand jobs when their capture is evicted or cleared, so
  hybrid searches that exceed the wait budget on captures that are then
  evicted no longer accumulate indexing threads beyond the bound. A hybrid
  search whose capture is evicted while it waits answers lexical-first within
  its budget instead of indexing the evicted capture inline, and
  `get_buffer_stats` reports queued on-demand jobs separately as
  `semantic_index_on_demand_queued`. Benchmarks shut their engines down so
  background indexing never delays process exit. A capture
  pulled out of the prefetch queue whose indexing then fails is marked `failed`
  and retries through the lazy path. Empty captures now report
  `semantic_coverage` (`complete` for semantic and hybrid searches,
  `not-requested` for BM25) like every other search response.
- Add a versioned, tool-agnostic workload result format
  (`coding-agent-workload-result`, format version 1) with a reference
  validator and JSON Schema in `workload_results.py` and
  `workload_result.schema.json`. Every benchmark, evaluation, and the Codex
  A/B runner accept `--result PATH` (`-` for stdout) to emit it alongside
  their existing reports, so latency, phase timings, output volume, token
  estimates, resource use, and success status can be compared across
  producers without reading producer-specific records.
- Add `compare_workload_results.py`, which compares two or more workload
  result documents (or single runs selected with `PATH#RUN_ID`) without
  rerunning them: it reports absolute and percentage deltas per run,
  measurement, phase, and statistic, classifies each as improved, regressed,
  changed, unchanged, missing, or incompatible, shows the parameter and
  environment differences that explain a delta, filters runs by label and
  metrics by name, and offers JSON output plus a `--check` mode that fails on
  regressions or non-success results for automated regression checks.
  Non-finite `--tolerance` values (`nan`, `inf`) are rejected as invalid
  input instead of failing with a traceback while writing the comparison.
- Add experiment groups and metadata to workload results: every benchmark,
  evaluation, and the Codex A/B runner accept `--experiment GROUP`,
  `--metadata KEY=VALUE`, and `--redact KEY`, recorded in an optional
  `experiment` block that consumers read alongside run summaries. Metadata
  keys that name credentials are always stored as `[redacted]`. Add
  `list_workload_results.py` to find result documents under directories and
  list or filter them by group, metadata, workload, and status (per document
  or per run, keeping failed and invalid documents visible), and teach
  `compare_workload_results.py` `DIR@GROUP` and `DIR@GROUP,KEY=VALUE`
  references plus an `experiment differences` line. `run_agent_ab_experiment.sh`
  now writes workload result documents tagged from `AGENT_AB_EXPERIMENT` and
  `AGENT_AB_VARIANT`.
- Add a semantic-index latency benchmark that reports ingestion, lazy embedding
  materialization, first and subsequent hybrid or semantic search timings,
  indexing throughput, and needle rank by capture size with the real model.
- Use the upstream fp32 ONNX export of bge-small-en-v1.5, registered with
  FastEmbed as `BAAI/bge-small-en-v1.5-fp32`, as the default embedding model.
  It produces identical vectors to FastEmbed's reduced-precision catalogue file
  but its kernels parallelize. A release-preparation comparison on a 16-vCPU
  Linux x86_64 host measured 69.1 semantic chunks per second and 1.85 seconds
  median indexing for the fp32 export versus 3.1 chunks per second and 41.15
  seconds for the catalogue file at 1,024 lines (about 22x); these are
  host-specific diagnostic measurements, not universal guarantees. The
  catalogue file remains selectable as `BAAI/bge-small-en-v1.5`. First use
  downloads about 130 MB instead of 67 MB.
- Add `EPHEMERAL_EMBEDDING_THREADS` to bound ONNX Runtime threads for embedding
  inference; the runtime default is fastest but uses every core.
- Index semantic embeddings over windows packed separately from the BM25
  sliding grid, bounded by `EPHEMERAL_SEMANTIC_CHUNK_LINES` (default 8),
  `EPHEMERAL_SEMANTIC_CHUNK_BYTES` (default 1024), and
  `EPHEMERAL_SEMANTIC_CHUNK_OVERLAP` (default 0), fuse hybrid results in line
  space so exact BM25 ranges are preserved, and report `chunk_index` per match.
  This stops embedding the two-line overlap twice and roughly halves first
  semantic or hybrid search latency on large captures.
- Replace best-effort semantic prefetch admission with a queue drained
  newest-first by the bounded worker pool, so ingestion bursts never silently
  leave captures unprefetched; searches index a still-queued capture inline,
  and diagnostics report queued and running counts.
- Enable semantic prefetch by default so the first semantic or hybrid search
  after a capture usually finds the index ready; set
  `EPHEMERAL_SEMANTIC_PREFETCH=0` to restore lazy-only indexing.
- Bound first hybrid-search latency on very large captures with
  `EPHEMERAL_SEMANTIC_WAIT_SECONDS` (default 10): hybrid search waits at most
  the budget for a capture's semantic index, then returns BM25 results marked
  `semantic_coverage: pending` while a background job finishes indexing, so
  repeating the search is fully hybrid. Responses always report
  `semantic_coverage` (`complete`, `pending`, `unavailable`, or
  `not-requested`); semantic mode still waits for the index. Searches on a
  queued or unindexed capture now index it on a dedicated thread instead of
  inline, `get_buffer_stats` reports the budget and on-demand job count, and
  `benchmark_semantic_index.py` records the first search's coverage and needle
  rank separately from complete-index quality.
- Add durable phase-level executions with persisted outputs, metrics, status
  history, restart recovery, explicit retries, and unsafe-side-effect resume
  confirmation for long-running agent workflows, including recoverable compact
  responses when detailed execution metadata exceeds the tool response budget,
  bounded list-page fallbacks, owner checks, and crash-durable directory sync.

## 0.4.0 - 2026-09-15

- Warm the embedding model asynchronously after server readiness by default,
  expose warm-up readiness and failures, and preserve lexical hybrid results
  when semantic initialization is unavailable.
- Add a warm-up benchmark covering startup readiness, first-query latency, and
  process RSS impact, with an opt-out for lexical-only deployments.
- Add explicit versioned length-prefix framing for socket requests and
  responses, including bounded and malformed-frame handling.
- Add opt-in runtime semantic-index budget adjustment with deterministic LRU
  eviction, diagnostics, concurrency coverage, and documentation.
- Add opt-in, session-scoped data-path byte counters to local diagnostics for
  capture input/retention, tool responses, and framed socket traffic.
- Extend the Codex A/B records to collect per-run data-path byte counters from
  content-free MCP metrics snapshots.
- Persist benchmark metrics snapshots after each MCP tool call so subprocess
  shutdown still leaves counters available for comparison runs.

## 0.3.1 - 2026-09-13

- Package Codex and generic agent session launchers alongside `ephbuf`.
- Allow explicitly configured stdio-only operation when the host denies Unix
  socket creation while preserving dual-mode startup by default.

## 0.3.0 - 2026-09-11

- Harden capture, search, consolidation, socket, timeout, shutdown, and
  process-group handling with stricter bounds and cleanup guarantees.
- Improve diff parsing, fallback tokenization, hybrid search context handling,
  semantic prefetch behavior, and diagnostic signal accuracy.
- Add repository-shaped agent A/B evaluation fixtures, repeatable Codex
  experiment tooling, provider-usage diagnostics, and privacy-safe baselines.
- Expand release, benchmark, lifecycle, and operational coverage and refresh
  the documented effectiveness measurements.

## 0.2.0 - 2026-09-07

- Add bounded `consolidate_captures` support for building one searchable JSON
  view over multiple active captures while preserving source IDs and line
  numbers.
- Add opt-in, content-free local usage metrics and aggregate diagnostics for
  observing capture, search, retrieval, eviction, cleanup, and process events.
- Add paired and consolidated effectiveness benchmarks, including reproducible
  README results that quantify context-size reductions and document benchmark
  limitations.

## 0.1.2 - 2026-09-06

- Add opt-in runtime diagnostics for content-free version, platform, socket,
  buffer, embedding, and memory reporting.
- Add privacy-safe structured operational logging for timeouts, process
  termination, embedding readiness and failures, limits, eviction, cleanup,
  and socket failures.
- Document field-observation procedures and add a privacy-conscious GitHub
  issue form for reporting real-world behavior.
- Expand project guidance and defensive-path coverage for ongoing maintenance.

## 0.1.1 - 2026-09-05

- Improve socket startup safety and per-session socket assignment.
- Add LRU capture eviction with a default capacity of 25 captures.
- Add command timeouts, process-group cleanup, and more accurate test-run
  signal handling.
- Expose embedding readiness in buffer statistics and close resources during
  shutdown.
- Offload socket ingestion from the asyncio event loop.
- Prepare trusted PyPI publishing with build checks, checksums, and provenance
  attestations.
