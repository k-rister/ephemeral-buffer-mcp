# Architecture and flow

```mermaid
flowchart TD
    subgraph Transports["1. Protocol Transports"]
        A["CLI Pipe: command 2>&1 | ephbuf"] --> S["Unix Socket Transport"]
        B["MCP Client"] --> MT["MCP stdio Transport"]
    end

    subgraph Dispatch["2. Transport Dispatch"]
        MT --> MR["Register every domain-tool entry with MCPServer"]
        MR --> MCPTools["MCP registered tool set"]
        S --> SR["Select the sole socket-enabled registry entry"]
        SR --> SC["capture_text socket request/response adapters"]
    end

    subgraph Service["3. Shared Service and Ingestion"]
        MCPTools --> T["Domain tool handler invocation"]
        SC --> T
        T --> C["Service Context, admission, cancellation, cleanup"]
        C --> E["Ephemeral Ring Buffer Engine"]
        T --> Y["Phase Execution Manager"]
        P["preflight_command(cmd, cwd)"] --> Q["Path, executable & repository diagnostics"]
    end

    subgraph Execution["4. Durable Phase Execution"]
        Y --> Z["Persistent execution state & bounded phase output"]
        Z -->|"phase output handler ingests a searchable snapshot"| E
        Z --> AA["get_execution / get_execution_output / list_executions / capacity / retirement"]
    end

    subgraph Indexing["5. Classification & Search Indexing"]
        E --> F["Normalized SQLite FTS5 (BM25) or aligned Python lexical fallback"]
        E --> G["Optional semantic backend; dependencies load on demand or during warm-up"]
        E --> K["Diff & Signal Parser (File Maps & Conflict Detection)"]
        E --> CO["consolidate_captures: bounded source-aware JSON"]
        CO --> E
    end

    subgraph Querying["6. Agent Query & Retrieval"]
        F & G --> H["Reciprocal Rank Fusion (RRF)"]
        H --> I["search_capture(query, mode='hybrid')"]
        K --> L["get_capture_summary: diff stats & bounded file map"]
        L --> N["get_capture_slice: exact lines"]
        I --> J["Precise Context Chunk + Line Numbers"]
    end
```

`server.py` owns service configuration, contexts, and shared runtime resources.
The supported Python embedding API is `create_mcp_server` and
`create_service_context`. Transport modules load lazily: importing the core
server does not import the MCP SDK, and starting the socket transport does not
load MCP modules.

The transport boundaries expose different entrypoints. `mcp_transport.py`
loads the neutral domain registrations plus their separate MCP bindings, enters
a request context for each call, binds calls to their service context, applies
MCP middleware and admission, converts neutral envelopes to MCP responses, and
fits those responses with the shared response-budget policy. `socket_transport.py`
selects the unique registered socket binding; that entry is `capture_text`. Its
request adapter maps the framed socket payload to the capture handler, its
response adapter maps the neutral result to the socket wire format, and its
request context identifies the socket transport and call. The socket transport
does not expose the MCP tool set.
MCP middleware bounds each raw stdio line with
`EPHEMERAL_MAX_MCP_REQUEST_BYTES` and rejects lines that are not valid UTF-8
and JSON-RPC request IDs whose compact UTF-8 JSON serialization exceeds 256
bytes or cannot be encoded as UTF-8, returning a bounded error response with
the JSON-RPC invalid-request ID `null`. The `ephbuf` client validates each
declared socket response payload against
`EPHEMERAL_MAX_SOCKET_RESPONSE_BYTES` before reading its body. Both unset
defaults derive from the configured buffer limit. Socket admission is bounded
by the client read timeout so a queued connection cannot hold a worker
indefinitely.

`mcpserver_adapter.py` contains the MCP SDK compatibility boundary. Tool
registration uses MCPServer's public `add_tool` API. Optional validation-failure
metrics use a narrowly contained SDK-internal validation hook because the SDK
does not expose a registration hook for them. Instruction refresh first tries
the public property and falls back to the low-level server only when the SDK
does not allow setting it. The same adapter owns the bounded stdio transport
and its private SDK helpers, so `mcp_transport.py` remains focused on
registration, middleware, dispatch orchestration, and public response
conversion. Registration also removes generated `title` annotations from each
advertised input schema, keeping the tool contract identical across supported
MCP SDK versions. If either optional integration is incompatible or fails,
the tool remains registered and dispatchable; validation metrics may be
unavailable or partial, or instruction refresh may be unavailable. Runtime
diagnostics report these limitations.

Runtime dependency metadata is intentionally explicit. The package declares
`anyio`, `mcp`, `pydantic`, and `urllib3`; the first three are directly
imported by runtime code, while `urllib3>=2.8.0` is a transitive security floor
that upgrades older installations to a patched release even though EB does not
import it directly. `scripts/dependency_audit.py` maps every runtime import to
a declared dependency before running pip-audit, with an explicit override
table for imports whose distribution names differ (`dateutil` maps to
`python-dateutil`, `PIL` to `pillow`, and `yaml` to `pyyaml`), so an
undeclared direct import still fails CI. The MCP compatibility workflow checks
both the pinned runtime SDK and the newest supported `2.x` release on Python
3.11 and 3.12 before the runtime pin is relaxed.

BM25 indexes case-folded compatibility-normalized tokens with diacritics
removed. Query parsing and the Python fallback use the same token rules, while
the capture's original lines and chunks remain the source for snippets and
line mapping. Search labels are bounded in the structured response. Capture
inventory uses bounded 25-entry pages and signed creation-sequence cursors, so
later captures and LRU touches do not move entries between pages; evicted
captures may be absent when a later page is read.

Dispatch metadata travels in `RequestContext`, never in hidden tool arguments.
MCP calls establish `transport="mcp"`, a call ID, the registration's neutral
background-execution setting, compact-text preference, and registered payload
version so domain fitters can measure the final serialized MCP envelope.
Socket calls establish `transport="socket"` and a call ID. Direct Python calls
use the default direct context and stay synchronous, while `start_execution`
and `resume_execution` use MCP background execution to schedule work and return
promptly. Response and budget handlers read the context through neutral
accessors and do not import MCP or socket transport implementations.
Transport binding decorators and runtime diagnostics are explicit
transport-facing exceptions; diagnostics may lazily load transport modules.

Execution output has two forms of retention. Each phase's bounded output is
stored with the durable execution record. The execution tool handlers pass an
output handler that ingests each returned phase result as a searchable capture
in the ordinary bounded ring. These phase captures count against the same
capture, byte, and index-chunk budgets as other captures and can therefore
cause normal LRU evictions. Evicting a capture does not delete its durable
execution record.

Durable output paging is attempt-bound. A record owns a random output epoch,
and each phase owns an output generation counter. A retry clears and replaces
the phase output before incrementing that counter; recreating an execution ID
creates a new epoch. `get_execution_output` returns the combined token with each
phase and validates a caller-supplied token against one loaded record snapshot.
Response-budget fitting re-renders smaller pages from that same snapshot rather
than reloading the record. A stale token asks the caller to restart from byte
offset zero; the previous attempt's durable output is not retained for later
reconstruction. Capture IDs identify session-local searchable snapshots and are
diagnostic only; they are not continuity tokens.

## Python module map

The map covers every Python module currently under `src/ephemeral_buffer_mcp/`.

### Service, storage, and execution

- `__init__.py` — lazily exports the supported Python embedding interfaces.
- `server.py` — builds service contexts, owns shared runtime resources, and
  lazily starts transports.
- `config.py` — resolves environment-backed settings, session identity, and
  durable execution state paths.
- `admission.py` — bounds active and queued MCP tool and socket work.
- `engine/` — ingests and retains captures, classifies content, and supports
  lexical and optional semantic search and indexing. `common.py` owns shared
  constants and helpers; `captures.py` owns the bounded capture store;
  `lexical.py`, `semantic.py`, and `hybrid.py` implement search seams;
  `manager.py` composes them behind `EphemeralEngine`; and `__init__.py`
  preserves the public engine import surface.
- `semantic_index.py` — coordinates embedding inference, semantic indexing,
  prefetch, and bounded indexing jobs for retained captures. It owns semantic
  configuration and scheduler state behind `SemanticIndexConfig` and the
  `SemanticCaptureLease` / `SemanticCaptureStore` boundary; the engine passes
  the shared lock so capture eviction and embedding publication remain
  synchronized.
- `embedding_backend.py` — loads the BGE-small ONNX model and tokenizer and
  yields normalized text embeddings.
- `execution/` — runs durable, resumable command phases. `records.py` owns
  schema migration, validation, and bounded record codecs; `storage.py` owns
  atomic persistence, quotas, leases, and retirement; `recovery.py` owns
  process fencing and phase retry logic; `scheduling.py` owns background
  worker lifecycle; and `manager.py` composes those seams behind the public
  manager API.
- `process_control.py` — tracks process identity and safely cleans up or recovers
  command process groups for durable execution.
- `process_tree.py` — reads procfs-based process ancestry and identity without
  sending signals; durable recovery uses it to recognize descendants safely.
- `capture_utils.py` — runs bounded commands and reads bounded files, including
  process cleanup for command capture.

### Transports and protocol

- `cli.py` — sends command output to the local service over the Unix socket.
- `socket_protocol.py` — defines socket frame encoding, decoding, and payload
  contracts.
- `socket_transport.py` — manages the Unix socket lifecycle and dispatches the
  single capture entrypoint selected by its transport binding.
- `mcp_transport.py` — assembles MCPServer, registers the MCP tool set, binds
  service context and middleware, applies each registration's explicit
  `structured_envelope` or `legacy_text` result policy, validates versioned
  payload contracts at the MCP boundary, and converts neutral results to MCP
  responses.
- `mcpserver_adapter.py` — isolates MCP SDK compatibility integrations,
  publishes registered output schemas, and reports when optional capabilities
  degrade.
- `transport_bindings.py` — keeps MCP admission, response-fitter, and legacy
  error-code metadata separate from neutral registrations, and keeps socket
  adapters with the unique socket entrypoint.
- `mcp_response.py` — compatibility aliases for the neutral response contract,
  plus MCP-only composed output-schema publication. Title metadata is removed
  from generated envelope schemas only; payload schemas and their `$defs`
  retain legitimate `title` properties.

### Runtime and response support

- `logging_utils.py` — provides privacy-safe structured logging.
- `metrics.py` — collects opt-in, content-free local usage metrics.
- `response_formatting.py` — formats and truncates UTF-8 and JSON text within
  byte limits.
- `tool_response.py` — defines transport-neutral structured tool results,
  compact readable text, and neutral Python-result byte measurement.
- `response_budgets.py` — centralizes response and metadata budgets and applies
  the shared `ResponseBudgetPolicy`; direct callers use the neutral result
  measurer, while transports can inject their own measurement callback.
- `response_limits.py` — compatibility aliases for the neutral response-budget
  module.
- `schema_versions.py` — defines versions for public response schemas.

### Tool registry and shared context

- `tools/__init__.py` — imports domain modules in stable order and loads their
  registrations.
- `tools/registry.py` — stores transport-neutral handler metadata, including
  result and text policies, payload contracts, and background-execution
  behavior. Categories remain descriptive metadata.
- `tools/payloads.py` — defines strict, per-tool payload models for durable
  execution, search, retrieval, capture, and lifecycle results, including compact success and
  malformed-record summaries used when responses are bounded. Their
  `payload_schema_version` is independent of the MCP envelope and any
  durable-record version.
- `tools/_context.py` — bridges domain handlers to the active service context.
- `tools/request_context.py` — tracks request-local, content-free argument
  metadata for supplied argument names and their JSON-like shapes, and supplies
  the neutral transport, call ID, background, compact-text, and budget policy.
- `tools/instrumentation.py` — wraps handlers with content-free metrics and
  lifecycle logging.

### Tool domains and helpers

- `tools/capture.py` — implements text, file, and command capture, plus capture
  consolidation and the socket capture adapters.
- `tools/capture_responses.py` — fits oversized capture and lifecycle MCP results
  to budget-aware compact typed summaries or `response_too_large` errors,
  preserving capture IDs, command outcomes, source-ID counts, missing-ID counts,
  and cursors.
- `tools/configuration.py` — implements runtime configuration tools, including
  lexical BM25 chunk-budget adjustment through the retained
  `set_semantic_index_budget` compatibility tool name. Semantic windows use
  the separate per-capture input budget governed by
  `EPHEMERAL_SEMANTIC_MAX_INDEX_INPUT_BYTES` and are not limited by
  `max_indexed_chunks`.
- `tools/diagnostics.py` — implements buffer, runtime, and usage diagnostics.
- `tools/execution.py` — implements command preflight and durable execution
  tools, including start, resume, cancellation, retrieval, and retirement.
- `tools/execution_responses.py` — builds execution responses and ingests phase
  output into the searchable capture ring. Direct calls fit oversized execution
  results to the returned JSON text, while MCP calls fit the complete
  `CallToolResult` wire shape.
- `tools/formatting.py` — builds bounded summary and diff-file-map payloads.
- `tools/retrieval.py` — implements capture listing, clearing, summaries, and
  exact-line retrieval, including version-aware response sizing for paged
  capture slices.
- `tools/search.py` — implements capture search and result rendering.
- `tools/summary.py` — builds shared capture summary JSON and responses.

## Static type checking

CI runs mypy 2.4.1 on the seven protocol and payload contract modules in the
current allowlist:

- `tools/payloads.py`
- `mcp_response.py` (compatibility aliases)
- `tool_response.py`
- `socket_protocol.py`
- `tools/registry.py`
- `tools/execution.py`
- `response_formatting.py`

The next candidates are `response_limits.py`, `response_budgets.py`, and
`schema_versions.py`.

The checker uses the Pydantic plugin and strict contract checks. Calls to and
decoration by still-untyped orchestration glue outside the allowlist are
excluded until those modules are added. Runtime schema validation and guards
remain authoritative at trust boundaries.

Expand the allowlist one module at a time, preferring low annotation debt and
direct contract adjacency, and require the current entries to remain clean.

## Admission and storage bounds

Admission control limits active and queued MCP and socket work before requests
run. Active caps are process-wide across all MCP event loops and the socket
server's separate event loop: defaults allow 8 MCP calls, 4 socket clients, and
1 diagnostic call, matching the shared 13-worker executor. Configured queue
limits remain per event loop. Each loop keeps FIFO order, while the process
arbiter rotates grants among loops waiting for the same lane. Diagnostics keep
their own worker slot while MCP and socket lanes are saturated. The capture
engine maintains a bounded LRU buffer; its default limits are
256 captures and 50 MiB of captured UTF-8 content, with a separate lexical
index-chunk budget. When a new capture would exceed a configured limit, least-
recently-used captures are evicted to make room when possible; an individual
capture that cannot fit within a configured budget is rejected. When the FTS5
backend is active, the per-capture index is constructed before destructive LRU
eviction; if construction fails, the prior capture set and budget state are
preserved because no eviction has occurred yet.

Each evicted capture records every limit still exceeded when that LRU removal
is planned (`count`, `bytes`, and/or `chunks`). Runtime index-budget reductions
and explicit clears are recorded as `budget` and `clear`. Fixed reason counters
are available in buffer stats and opt-in usage metrics. Capture admission
responses include up to 25 evicted capture IDs and their reasons, plus an
omitted count; runtime budget adjustment results use the same bound. A missing
capture is reported as an empty buffer only when no captures remain.

Durable execution records use a separate state directory and quota. The
aggregate state quota defaults to 4 GiB, with a configurable checkpoint
reserve for atomic writes. Capture eviction does not remove durable execution
records. Loading a record is separate from including output in a response: the
record is always loaded and validated, while only the bounded output slice is
placed in a tool result. Known legacy records are normalized in memory; their
output tokens read as `null`, and the next save backfills the epoch and
generation fields while persisting schema version 4. Background creation and
resume persist a `worker_scheduled` marker
before the scheduling handoff completes; retirement refuses the record until
the worker acquires the execution lease and clears the marker, and synchronous
resume refuses while that background work is active or queued.

Background failure cleanup verifies the durable worker owner before releasing
it. It removes the owner even when the scheduling marker was already cleared by
worker startup, while retaining guards for replacement owners, active leases,
and process fences. Persisted failures retain a human-readable
`background_error` and the stable machine-readable `background_error_code`,
and an internal durable digest binds the code to its originating message.
Older records may omit the code, and an orphaned or message-mismatched code is
discarded when the record is loaded. Retirement writes a durable
journal after archiving and before unlinking state files, so partially removed
records can be completed by a later retirement retry. The journal reserves the
execution ID until retry cleanup removes it, preventing a recreated record from
being deleted by the earlier retirement.
When a background-failure save fails, the process-local fallback is reconciled
before automatic recovery. A matching legacy fallback is rebound to the
backfilled epoch and generation only when the worker and durable failure
identity remain unchanged, including when another manager sharing the state
directory performed the recovery backfill. Public execution responses build
their durable payload first and finalize activity and failure overlays under
the active-state lock, so a concurrent resume cannot publish a stale fallback
code alongside replacement-work activity.

The shared runtime imports without NumPy, ONNX Runtime, Hugging Face Hub, or
Tokenizers. The default `ephemeral-buffer-mcp` distribution installs these
through the semantic extra; the explicit `ephemeral-buffer-mcp-lexical`
distribution omits them. In a lexical-only install, BM25 remains available and
hybrid or semantic searches return `semantic_backend_unavailable`. With the
semantic extra installed, the dense model loads on demand and may be warmed in
the background after startup.

## Semantic data lifecycle

Each service context owns one engine and semantic coordinator. Every MCP session
served by that context shares the same capture store, model state, semantic
queue, and admission limits; embeddings are not shared across independent
service contexts.

Capture ingestion first splits retained text into capture-scoped semantic
windows. When prefetch is enabled, indexing is queued after ingestion. Hybrid
search can also wait for, or trigger, on-demand indexing up to
`EPHEMERAL_SEMANTIC_WAIT_SECONDS`; if the index is not ready, it returns lexical
results marked `semantic pending`. Pure semantic search waits for indexing to
complete and does not apply the hybrid wait deadline. Dense vectors are
published while the capture remains retained or while an already-active reader
lease still holds it after removal. The embedding model and its disk cache are
reusable resources, but the resulting vectors are stored in memory on the
capture state and are never written to durable execution state.

Evicting or explicitly clearing a capture cancels its queued semantic work and
marks the capture's semantic state as evicted. If a search reader still holds the
capture, cleanup is deferred until that reader releases it. Publication after
removal is limited to that existing reader lease and cannot serve a new search.
Closing a service context begins a bounded semantic shutdown: queued work is
cancelled, running native inference is awaited only until the deadline, and
unfinished work is reported. Closing does not clear the engine's in-memory
capture, lexical index, or semantic state; those objects are released only when
the context and engine are discarded. Restarting creates a fresh context and
engine, so captures must be ingested again and their semantic vectors are
recomputed on demand or through prefetch. `get_buffer_stats` reports the active
model state and deferred semantic storage while keeping captured content and
query text out of diagnostics.
