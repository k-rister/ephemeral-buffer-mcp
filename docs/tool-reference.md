# MCP tool reference

Use this reference after configuring a client with the [user guide](user-guide.md).


The agent has access to the following tools:

The always-listed MCP tool descriptions stay concise. This guide retains the
extended routing, argument, search, safety, and recovery details. See the
[execution path guidance](#choose-the-execution-path-based-on-expected-duration-and-output),
[resumable phase execution](#resumable-phase-execution), and
[repository-sensitive paths and file capture](#repository-sensitive-paths-and-file-capture)
sections for full workflows.

| Tool | Purpose |
| :--- | :--- |
| `execute_and_capture(command, cwd=None, label='', content_type='auto', max_output_bytes=None, timeout_seconds=None, structured_metrics=None)` | Synchronously executes a shell command with bounded capture and returns a compact versioned JSON summary containing status, duration, sizes, approximate token counts, truncation, warnings/errors, and optional structured metrics. Log and plain-text output also includes bounded head and tail previews; review them before searching, and report requested signals, test names, line numbers, and assertion text directly when they appear. Search for earlier details or retrieve a slice only when needed evidence is missing or truncated. `content_type` accepts `auto`, `diff`, `log`, or `text`; other values are rejected before the command runs. Use when expected to finish within the client's tool-call window and noisy output benefits from later search; cancellation or caller disconnection requests subprocess cleanup. |
| `preflight_command(command, cwd=None)` | Performs content-free path, symlink, local Git-root, and executable-resolution diagnostics without executing the requested command. Each input is limited to 8,192 UTF-8 bytes. |
| `start_execution(phases, execution_id=None, label='', resume_policy='safe', cwd=None, timeout_seconds=None, max_output_bytes=None)` | Persists and starts a sequential, durably checkpointed execution, then returns its ID and current status promptly. Use when expected duration may approach or exceed the client's tool-call window, even for one command as one phase; follow with `get_execution` and `get_execution_output`. Requires Linux recovery support and has a combined capacity of eight active or queued executions. |
| `resume_execution(execution_id, retry_failed=False, confirm_unsafe=False)` | Resumes from the first incomplete phase and returns promptly; use `get_execution` to follow progress. Retries and unsafe side effects require explicit controls. |
| `cancel_execution(execution_id)` | Requests cancellation of active durable work by ID. Completed phases remain checkpointed; process cleanup uses the existing interruption and fencing path. |
| `get_execution(execution_id, include_output=False)` | Retrieves persisted phase metadata, event history, retry requirements, and human/machine-readable completion status. When process recovery is blocked, `resume.blocked_reason` and the affected phase's `blocked_reason` contain `code` and `remedy`. If retained output exceeds 64 KiB, the handler avoids materializing it and returns compact JSON with `response_truncated: true` and phase summaries; use `get_execution_output` to page the output. MCP additionally fits the complete `CallToolResult` wire result, while direct string calls retain the existing JSON compaction. |
| `get_execution_output(execution_id, phase_name=None, offset=0, max_bytes=8192, output_generation=None)` | Retrieves bounded persisted output for all phases or one phase, including after a server restart. The all-phase response shares its byte budget across phases; set `phase_name` to page through a phase with a UTF-8 byte `offset`. Returned `offset` and `next_offset` values are byte positions. An input offset inside a multibyte character advances to the next character boundary, and the returned `offset` reports that effective position. Each returned phase also includes an `output_generation` token of the form `<record epoch>:<opaque phase identity>:<attempt generation>` for current records. Known v1–v3 records may return `null` until their next successful save backfills continuity metadata; continue offset-only in that transitional case and never submit `null` as a token. Pass a non-null token with the same `phase_name` and `next_offset` to bind a continuation to one phase attempt; `output_generation` requires `phase_name`. A retry replaces phase output and increments its token, while a recreated execution ID receives a new record epoch. A token from another phase is stale and returns `stale_output_generation` with the selected phase’s current token and `restart_offset: 0`; historical retry output is not retained for reconstruction. Existing offset-only clients continue to receive the current output and token, but should check the token if they need to detect replacement. Capture IDs remain diagnostic session references, not continuity tokens. Both direct and MCP invocation may return a smaller page than `max_bytes` when needed to keep the complete-result budget; every candidate page for one request is rendered from one validated record snapshot. Direct calls measure the JSON text they return, while MCP measures the full `CallToolResult` wire shape, including text and structured content, before the JSON-RPC reserve. Use `next_offset` and the same non-null `output_generation` to continue. If the serialized output exceeds the execution response cap, the tool returns a compact success summary with `response_truncated: true`, phase tokens, and no page offsets; request a smaller `max_bytes` or select one `phase_name` to retrieve output. Offsets beyond the output return an empty, non-truncated page. |
| `list_executions(limit=20, offset=0)` | Lists a bounded page of durable executions and their partial/completed summaries; oversized pages return compact, typed execution summaries with `response_truncated`, `returned_count`, and `omitted_count` metadata. Compact malformed-record diagnostics retain `record_file_id`, including when no execution ID can be recovered. |
| `get_execution_capacity()` | Reports durable record storage and quota diagnostics plus active and queued background execution counts; it does not attempt recovery. |
| `retire_executions(execution_ids, archive_path=None, dry_run=True)` | Previews eligibility and projected reclaimed space; accepts at most 20 execution IDs per request. Preview/refusal results return `items`; completed retirements return `retired`. Actual retirement writes a private tar archive outside the state directory before removing selected record pairs. |
| `capture_text(content, label='', content_type='auto', structured_metrics=None)` | Ingests text directly into the buffer and returns the same compact summary schema. `content_type` accepts `auto`, `diff`, `log`, or `text`; other values are rejected. |
| `capture_file(file_path, label='', content_type='auto', max_bytes=None, structured_metrics=None)` | Ingests a bounded regular file from disk and returns the same compact summary schema. `content_type` accepts `auto`, `diff`, `log`, or `text`; other values are rejected before the file is read. Symlinks are followed, but pipes and devices are rejected. |
| `consolidate_captures(capture_ids=None, label='consolidated captures', max_captures=25, max_bytes=None)` | Creates one bounded, searchable JSON capture from multiple captures while preserving source IDs and source line numbers. `max_captures` limits source captures selected for this operation; the global capture-count default is 256. |
| `search_capture(query, mode='hybrid', capture_id='latest', top_k=5, context_lines=3)` | Hybrid/BM25/Semantic search over the selected capture. `mode` is `hybrid`, `bm25`, or `semantic`; `top_k` must be 1–20 and `context_lines` 0–100. BM25 splits underscores and punctuation—including regex-like characters—into alphanumeric terms, then combines those terms with OR. For example, `database_connection` searches for `database` or `connection`, not one underscore-containing term. FTS5 indexes the same case-folded, compatibility-normalized, diacritic-insensitive tokens used for query parsing; displayed snippets retain the original text. SQLite FTS5 operational errors are logged and fall back to complete-token lexical matching. Hybrid ranking gives lexical matches priority over semantic-only matches. Returns bounded match snippets, exact numeric context boundaries, bounded raw-context previews, and whether the match came from the lexical or semantic chunk grid. Structured matches include `matched_line_numbers`, the one-based source lines containing exact lexical query tokens; semantic-only matches return an empty list. The readable text labels these exact token-hit lines and marks them separately from the broader matched chunk. Structured labels are capped at the summary label limit and include `label_truncated`. Searching an empty capture returns a typed success with the requested `mode`, `total_lines: 0`, and no matches. The complete structured MCP result, including its payload version, is capped at 64 KiB; use `get_capture_slice` for omitted content. Hybrid search waits at most `EPHEMERAL_SEMANTIC_WAIT_SECONDS` for a large capture's semantic index and otherwise returns lexical results marked `semantic pending`; repeat the search for hybrid ranking. For hybrid and semantic searches, `semantic_coverage: complete` means indexing finished for the eligible semantic chunks; it does not guarantee every source token was embedded. A single line larger than the semantic byte cap remains whole in its own semantic chunk, but its representation may be truncated by the tokenizer at the model's token limit. BM25 and `get_capture_slice` retain access to the full captured line. Captures beyond the semantic-input budget return BM25 results with semantic coverage `unavailable`. The lexical-only distribution supports `mode='bm25'`; `hybrid` and `semantic` return `semantic_backend_unavailable` with an install instruction. |
| `get_capture_slice(start_line, end_line, capture_id='latest', max_bytes=65536, cursor=None)` | Retrieves one byte-bounded page from a 1-indexed line range; both line numbers must be at least 1. Omit `cursor` on the first page. A long line can continue across pages; repeat the same capture ID and original range, pass back `next_cursor` until it is null, and do not reuse a cursor after changing the range. `max_bytes` bounds the readable `.text` returned by the direct string helper and must be between 4 KiB and 64 KiB. The typed Python helper returns the complete envelope; its neutral measurement uses `.text` when present and compact serialized structured content otherwise, excluding `payload_schema_version`. MCP fitting also accounts for the complete `CallToolResult` wire shape, including text, structured content, and the payload version. The cursor is opaque; each segment reports a zero-based UTF-8 byte offset within its line, and pages never split a Unicode character. Joining `structuredContent.data.content` from successive pages reconstructs the retained newline-joined text exactly. |
| `get_capture_summary(capture_id='latest', include_previews=False)` | Returns the compact JSON summary; opt into bounded head/tail previews only when needed. |
| `get_buffer_stats()` | Reports aggregate capture count, content bytes, lines, chunks, semantic-backend availability, embedding model readiness, embedding bytes, semantic memory limits, accounted bytes, and process RSS. Tool and socket active capacities are labeled process-wide; queue limits are per event loop. After a model-load failure it shows the failure class and remaining retry delay. Model loading is retried after a 60-second per-engine backoff, while hybrid search continues with lexical results. It always includes fixed `capture_removals_by_reason` counts for `count`, `bytes`, `chunks`, `clear`, and `budget`; overlapping limit reasons increment each matching count. It also reports fixed `capture_rejections_by_reason` counts for `bytes` and `chunks`, incremented when those capacity limits reject an attempted capture. When local metrics are enabled, it also includes the content-free metrics snapshot for the active MCP session (or the aggregate process scope for direct calls). |
| `get_runtime_diagnostics()` | Opt-in, content-free report of runtime version, platform, uptime, socket and durable-state identity, durability, context startup settings, effective engine settings and their origins, effective process-wide admission limits and their origins, active log file and level, buffer limits, semantic-backend availability, embedding readiness, and process memory. Context admission settings are visible but do not control the process gate. Engine origins identify context setting sources or an effective `engine_options` override; a directly supplied engine is marked with an unknown origin. Queue limits are per event loop. The runtime lexical-index budget adjustment permission is re-read for each adjustment request; diagnostics report the context startup snapshot. |
| `get_usage_metrics(since=None)` | Returns a versioned, content-free JSON snapshot of local usage metrics, including interface coverage, per-tool counters, workflow events, byte counters, fixed `capture_removals_by_reason` and `capture_rejections_by_reason` counts, and scope- or task-window measurement timestamps. The rejection map always has `bytes` and `chunks` keys, including in task-window deltas. Pass a prior `snapshot_token` as `since` for a task-window delta. |
| `set_semantic_index_budget(max_indexed_chunks)` | Retained compatibility name for adjusting the session's lexical BM25 chunk budget when `EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET` has a truthy value (`1`, `true`, `yes`, or `on`, case-insensitive); decreases evict least-recently-used captures as needed. Semantic windows use the separate per-capture semantic-input budget. The permission is re-read for every adjustment request. The result includes the total count, up to 25 ID/reason entries in `evicted_capture_details`, and an `evicted_capture_details_omitted` count. |
| `list_captures(limit=25, cursor=None)` | Lists up to 25 active captures per page, newest first. The structured result includes `page_count` and the current active `capture_count`; top-level `next_cursor` and `truncated` indicate another page. Pass the opaque cursor to continue the creation-sequence snapshot, so newer captures and LRU touches do not shift later pages. A capture evicted before its page is read is omitted; an invalid cursor returns `invalid_cursor`, and callers can restart to refresh. Listing labels are capped at 128 JSON-safe bytes with per-entry `label_truncated`. |
| `clear_captures(capture_id='all')` | Clears all active captures when `capture_id` is the `all` sentinel. A specific capture ID clears only that capture; an unknown non-`all` ID returns `capture_not_found`. |

`search_capture` IDs identify the current in-memory buffer only. The default
`latest` is safe when one capture is active; after eviction, clearing, or
uncertainty, use `list_captures` to refresh the ID before searching.

## Canonical limits and errors

Tool schemas are static. Per-context storage, semantic, and execution limits
are resolved when a service context starts and remain fixed for that engine
instance. Process-wide admission limits and the shared worker executor are
frozen from `startup_settings()` when the admission module is imported; queue
limits are per event loop. Creating another service context changes that
context's engine and execution configuration, but not the process-wide
admission gates or shared worker pool. The runtime lexical-index budget is the
exception: when `EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET` has a truthy value
(`1`, `true`, `yes`, or `on`, case-insensitive),
`set_semantic_index_budget(max_indexed_chunks)` can adjust the live budget for
one request and evict captures as needed. The startup configuration snapshot
remains unchanged. `tools/list` describes argument shapes, not the active
instance values. Use this section as the canonical contract map and
`get_buffer_stats` for the active content-free snapshot.

### Bound and error matrix

| Area | Bound | Default or fixed value | Errors and continuation |
| :--- | :--- | :--- | :--- |
| Capture storage | `EPHEMERAL_MAX_CAPTURES`, `EPHEMERAL_MAX_BUFFER_BYTES`, `EPHEMERAL_MAX_INDEXED_CHUNKS` | 256 captures; 50 MiB combined retained content and label bytes; 32,768 indexed chunks | Capture content plus its label count against `max_buffer_bytes`. Admission evicts least-recently-used captures when possible; a single capture that cannot fit is rejected. Use `capture_failed` and `consolidate_captures_failed` for operation failures. |
| Consolidation | `max_captures`, `max_bytes`, source IDs | 25 source captures; default output budget is the active engine byte limit; 256 UTF-8 bytes per source ID | The admitted capture's content plus its label must fit the active engine buffer. Missing or unknown IDs remain in the result and response fitting can omit ID arrays while preserving counts. Failures use `consolidate_captures_failed`. |
| Capture files | `max_bytes` | Read limit is the active engine byte limit when omitted | The admitted capture's content plus its label must fit the active engine buffer. Regular files only; symlinks are followed, pipes and devices are rejected. Failures use `capture_failed`. |
| Search | Query, `top_k`, `context_lines`, response budget | 1,024 UTF-8 bytes; `top_k` 1–20; context 0–100 lines; 63 KiB effective neutral result budget from a 64 KiB result limit and 1 KiB JSON-RPC reserve | Queries above 1,024 UTF-8 bytes return `query_too_large` before search. Response rendering may truncate snippets, context, or omitted matches; use the reported ranges and `get_capture_slice` for full content. Failures include `invalid_query`, `query_too_large`, `unsupported_search_mode`, `invalid_top_k`, `top_k_limit_exceeded`, `invalid_context_lines`, `context_limit_exceeded`, and `invalid_response_budget`. |
| Capture retrieval | `max_bytes`, cursor | 4–64 KiB; opaque continuation cursor | Errors include `capture_not_found`, `retrieval_failed`, `invalid_range`, `invalid_cursor`, `invalid_byte_budget`, and `response_budget_too_small`. Repeat the original range with `next_cursor`. |
| Capture clearing | `capture_id` | `all` sentinel or one active capture ID | `all` clears every active capture. A specific ID clears only that capture. Unknown non-`all` IDs return `capture_not_found`. |
| Execution input | `max_output_bytes`, `execution_id`, `phases[].name`, optional `phases[].idempotency_key`, `structured_metrics` | Omitted `max_output_bytes` defaults to `max(512, active engine buffer limit)`; the active engine buffer limit is 50 MiB by default; effective phase cap is min(request limit, (64 MiB − 4 MiB) / (6 × phase_count)); with the default 50 MiB engine limit, one phase defaults to 10,485,760 bytes; minimum 512 bytes; 256 UTF-8 bytes per `execution_id`, `phases[].name`, and `phases[].idempotency_key`; 16,384 JSON bytes for metrics | Output above the effective phase cap is omitted and reported; explicit per-phase values above it are rejected. Unknown phase fields, including `phase_id`, are rejected; use `phases[].name` and optional `phases[].idempotency_key`. Argument validation is transport-level; operation failures use `execution_failed` or the specific execution error code. |
| Execution output paging | `offset`, `max_bytes`, `output_generation` | UTF-8 byte offsets; page size 512–8,192 bytes; 64 KiB response cap | Continue with returned `next_offset` and `output_generation` for one phase. A malformed token returns `invalid_output_generation`; a changed token returns `stale_output_generation` with `restart_offset: 0`. If the complete result cannot fit, the response uses `response_truncated` or `response_too_large`. |
| Durable execution storage | State quota and checkpoint reserve | 4 GiB aggregate quota; 128 MiB reserve; eight combined active and queued executions | Stable errors include `execution_busy`, `execution_not_found`, `phase_not_found`, `malformed_record`, `unsupported_schema_version`, `quota_exceeded`, `disk_full`, and `execution_storage_error`. |
| Admission | Active and queue lanes; process-wide active caps and shared worker pool; per-event-loop queue limits | 8 MCP workers; 4 socket clients; 1 diagnostics worker; 16 MCP and 8 socket queue slots per event loop | A full MCP queue returns `server_busy`; a closing server returns `server_shutting_down`. Other tools are retried only after the caller receives an admission result. |
| Preflight | Input size | 8,192 UTF-8 bytes | Oversized input returns `preflight_input_too_large`; unexpected failures use `preflight_failed`. |
| Runtime index budget | `max_indexed_chunks` and permission gate | Runtime adjustment disabled unless `EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET` has a truthy value (`1`, `true`, `yes`, or `on`, case-insensitive); permission is re-read for each request | Disabled or invalid adjustments use `index_budget_disabled` or `invalid_index_budget`. Decreases report evicted capture IDs and reasons. |

`get_buffer_stats` is the only MCP tool in the `diagnostics` admission lane.
Every other registered MCP tool uses the `mcp` lane. This mapping keeps buffer
statistics available while the MCP and socket lanes are saturated. The socket
transport uses its own `socket` lane.

### Configuration inventory

This inventory mirrors `CODEX_MCP_ENV_NAMES`. Per-context storage, semantic,
and execution values are immutable for the service context that resolved them,
except for the runtime lexical-index budget described above. Process-wide
admission limits and the shared worker executor are frozen from
`startup_settings()` when the admission module is imported; queue limits are
per event loop. Capture and consolidation request bounds may be smaller but
never exceed the active engine limit. Execution is the exception: omitted
`max_output_bytes` defaults to `max(512, active engine buffer limit)`, so an
engine configured below 512 bytes still gets a 512-byte request default.

| Environment variable | Default when unset | Effect |
| :--- | :--- | :--- |
| `EPHEMERAL_SESSION_ID` | unset | Derives the private Unix socket whenever no explicit socket path is configured. It also derives the durable-state namespace when neither an explicit socket path nor an explicit state directory is configured. |
| `EPHEMERAL_SOCKET_PATH` | platform temporary directory / `ephemeral_buffer.sock` | Selects the private Unix socket and derives the durable-state namespace when no explicit state directory is configured. |
| `EPHEMERAL_EXECUTION_STATE_DIR` | unique process-private temporary directory | Explicit durable execution-state directory; overrides only durable-state selection and does not affect the socket path. Persistence across normal shutdowns requires this variable, `EPHEMERAL_SESSION_ID`, or `EPHEMERAL_SOCKET_PATH`; identity-derived state is retained until retired, while the process-private default is removed on normal shutdown where secure cleanup is available. |
| `EPHEMERAL_LEGACY_STATE_DIR` | unset | Identifies an older execution-state directory only for migration reporting. |
| `EPHEMERAL_REQUIRE_ISOLATION` | `false` | Requires socket ownership and isolation checks. |
| `EPHEMERAL_ALLOW_STDIO_WITHOUT_SOCKET` | `false` | Allows stdio MCP operation without the private socket. |
| `EPHEMERAL_DISABLE_SOCKET_SERVER` | `false` | Disables the private socket server. |
| `EPHEMERAL_METRICS` | `false` | Enables local content-free usage metrics. |
| `EPHEMERAL_COMPACT_TOOL_RESULTS` | `true` | Compacts oversized tool text while retaining structured results. |
| `EPHEMERAL_METRICS_FILE` | unset | Persists metrics snapshots to a private file; unset keeps them in memory. |
| `EPHEMERAL_LOG_LEVEL` | `WARNING` | Sets the structured log level. |
| `EPHEMERAL_LOG_FILE` | unset | Adds a private JSON log file; unset logs to stderr only. |
| `EPHEMERAL_LOG_DIAGNOSTICS` | unset | `traceback` adds protected traceback details to the file log. |
| `EPHEMERAL_SHUTDOWN_GRACE_SECONDS` | `10.0` | Bounds graceful service shutdown. |
| `EPHEMERAL_MAX_CAPTURES` | `256` | Maximum retained captures. |
| `EPHEMERAL_MAX_BUFFER_BYTES` | `52428800` (50 MiB) | Maximum retained UTF-8 capture bytes. |
| `EPHEMERAL_MAX_MCP_REQUEST_BYTES` | derived: six times the capture limit plus 64 KiB | Bounds a raw MCP request frame. |
| `EPHEMERAL_MAX_SOCKET_RESPONSE_BYTES` | derived: six times the capture limit plus 64 KiB | Bounds a private-socket response frame. |
| `EPHEMERAL_SOCKET_TIMEOUT_SECONDS` | `10.0` | Bounds a private-socket request. |
| `EPHEMERAL_SOCKET_STARTUP_TIMEOUT_SECONDS` | `5` | Bounds socket server startup. |
| `EPHEMERAL_MAX_ACTIVE_TOOL_WORK` | `8` | Process-wide active MCP tool workers. |
| `EPHEMERAL_MAX_QUEUED_TOOL_WORK` | `16` | Queued MCP work per event loop. |
| `EPHEMERAL_MAX_ACTIVE_SOCKET_CLIENTS` | `4` | Process-wide active socket clients. |
| `EPHEMERAL_MAX_QUEUED_SOCKET_CLIENTS` | `8` | Queued socket clients per event loop. |
| `EPHEMERAL_EXECUTION_STATE_QUOTA_BYTES` | `4294967296` (4 GiB) | Aggregate durable execution storage quota. |
| `EPHEMERAL_EXECUTION_CHECKPOINT_RESERVE_BYTES` | `134217728` (128 MiB) | Reserved space for atomic execution records. |
| `EPHEMERAL_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5-fp32` | Selects the semantic embedding model. |
| `EPHEMERAL_EMBEDDING_CACHE_DIR` | backend default | Selects the backend-neutral embedding cache directory. |
| `EPHEMERAL_FASTEMBED_CACHE_DIR` | backend default | Legacy alias for the embedding cache directory. |
| `EPHEMERAL_EMBEDDING_THREADS` | backend default | Overrides semantic inference thread count. |
| `EPHEMERAL_EMBEDDING_BATCH_SIZE` | `16` | Semantic embedding batch size. |
| `EPHEMERAL_EMBEDDING_MAX_BATCH_TOKENS` | `4096` | Maximum tokens per semantic batch. |
| `EPHEMERAL_EMBEDDING_CPU_MEM_ARENA` | `false` | Enables the ONNX Runtime CPU memory arena. |
| `EPHEMERAL_EMBEDDING_WARMUP` | `true` | Warms the embedding model in the background after startup. |
| `EPHEMERAL_SEMANTIC_MAX_INDEX_INPUT_BYTES` | `4194304` (4 MiB) | Maximum semantic input per capture. |
| `EPHEMERAL_SEMANTIC_PREFETCH` | `true` | Starts semantic indexing after capture ingestion. |
| `EPHEMERAL_SEMANTIC_PREFETCH_WORKERS` | `1` | Sizes both the semantic prefetch executor and the on-demand semantic-index executor. |
| `EPHEMERAL_SEMANTIC_WAIT_SECONDS` | `10.0`; `inf` is accepted | Maximum hybrid-search wait before answering with lexical results. |
| `EPHEMERAL_SEMANTIC_CHUNK_LINES` | `8` | Maximum lines per semantic chunk. |
| `EPHEMERAL_SEMANTIC_CHUNK_BYTES` | `1024` | Early-close UTF-8 byte budget for multi-line semantic chunks; a single oversized line forms one chunk and is subject to model-token truncation. |
| `EPHEMERAL_SEMANTIC_CHUNK_OVERLAP` | `0` | Number of trailing lines shared by consecutive semantic chunks; it must be non-negative and smaller than `EPHEMERAL_SEMANTIC_CHUNK_LINES`. |
| `EPHEMERAL_MAX_INDEXED_CHUNKS` | `32768` | Maximum retained lexical index chunks. |
| `EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET` | `false` | Enables runtime lexical-index budget adjustment when set to a truthy value: `1`, `true`, `yes`, or `on`, case-insensitive. |

## Private CLI socket payload

The `ephbuf` CLI and MCP server exchange length-prefixed JSON frames over a
private Unix socket. Frame version 1 also identifies the request and response
schemas; incompatible changes to either schema must increment the frame
version. The server accepts these capture request fields; omitted fields use the defaults shown:

| Field | Type | Required | Default |
| :--- | :--- | :--- | :--- |
| `text` | string | yes for current clients; earlier v1 peers may omit it | empty string |
| `label` | string | no | `CLI pipe` |
| `content_type` | `auto`, `diff`, `log`, or `text` | no | `auto` |
| `truncated` | boolean | no | `false` |
| `original_byte_size` | non-negative integer or null | no | `null` |
| `command_exit_code` | integer or null | no | `null` |
| `timed_out` | boolean | no | `false` |
| `duration_ms` | finite number or null | no | `null` |
| `command_cancelled` | boolean | no | `false` |
| `cleanup_confirmed` | boolean or null | no | `null` |
| `structured_metrics` | JSON object or null | no | `null` |

The server ignores unknown fields, rejects invalid values for known fields,
and applies the defaults above. It accepts a missing `text` from earlier v1
peers as an empty string for compatibility; current CLI requests include the
field. The CLI does not send `structured_metrics`, but the server accepts it
for callers that need to attach named metrics. A zero-length frame payload is
accepted as an empty plain-text capture using the `CLI pipe` label; other
payloads that are not valid UTF-8 JSON are kept as plain-text captures with
the same label. Valid JSON that is not an object returns an error.

Successful responses contain `status: "ok"`, `capture_id`, `label`,
`line_count`, and `byte_size`; `summary` is included when available and carries
the command/capture statuses and cleanup certainty for wrapped commands. Error
responses for command capture failures contain `status: "error"`, code
`capture_failed`, and `message`, plus command outcome fields when supplied.
Other error responses contain `status: "error"`, a stable `code`, and
`message`. When the
CLI receives an error from an earlier v1 server that omits `code`, it assigns
`socket_request_failed` while preserving the server's message.
Known socket error codes include `server_starting`, `server_shutting_down`,
`server_busy`, `socket_admission_failed`, `socket_read_timeout`,
`socket_admission_timeout`, `invalid_socket_payload`, and the fallback
`socket_request_failed`. Socket admission is bounded by the configured client
read timeout, and the remaining part of that same deadline bounds request-frame
receipt; a request that cannot be admitted before the deadline is rejected
without reading its payload. Unknown
response fields are ignored, while required fields and their types are
validated.

Capture tools return a compact JSON summary so an agent can decide whether it
needs the full output before spending context on retrieval. For
`execute_and_capture`, `command_status` reports whether the command completed,
timed out, or was cancelled, while `capture_status` reports whether its output
was retained. Successful summaries add `command_status`,
`capture_status: "captured"`, and `cleanup_confirmed` (`null` when the runner
does not report cleanup certainty); the existing `status` continues to describe
the captured command summary. If ingestion fails after the command returns,
the tool reports MCP error code `capture_failed` and preserves a flat outcome
in `structuredContent.data`, including `exit_code`, `duration_ms`, command and
capture statuses, timeout/cancellation state, cleanup certainty, and a bounded
`capture_error`. The output itself is omitted because it was not retained.
Failures before a command result exists do not include command outcome fields.
For log and plain-text output, `execute_and_capture` includes bounded head/tail
previews. Check those first; preserve requested signals, test names, line numbers,
and assertion text verbatim in the response when they appear. Use search for
missing details and slices only when evidence is absent or truncated.
The summary uses
`schema_version: 1` and includes `status` (`captured`, `success`, `failed`, or
`timed_out`), `duration_ms`, retained and original byte sizes, approximate
token counts, truncation and partial-execution flags, typed warning/error
signals, bounded caller-provided `structured_metrics`, and `evicted_captures`.
That array contains up to 25 IDs and all applicable cap reasons for captures
removed to admit the new capture. `evicted_captures_omitted` reports any
additional removals; the array is empty and the count is zero when none occur.
The token values are deterministic planning estimates based on four UTF-8 bytes
per token; they are not provider billing counts. Use `get_capture_summary` for the
compact form, set `include_previews=True` only when a head/tail sample is
useful, and use `get_capture_slice` or `search_capture` for complete or
targeted content. Diff file maps are also bounded and report omitted entries;
use `get_capture_slice` for the complete diff. Raw retained captures are
unchanged by summary generation.

Tools with the `structured_envelope` result policy produce a transport-neutral
result envelope with `schema_version`, `status`, `data`, optional `error`
(`code` and `message`, and optional `details`), and truncation or continuation
metadata. The MCP adapter serializes that envelope as readable
`content[0].text` plus equivalent `structuredContent`. Returned MCP tool errors
include `error.details.call_id`, including admission rejections such as
`server_busy` and `server_shutting_down`, so callers can correlate each
response with its lifecycle or rejection log. Unexpected MCP tool exceptions
return the generic `operation_failed` error and the same call ID; exception text
is not returned. Direct Python string helpers retain their existing JSON or
text shape, typed Python result helpers return neutral envelopes, and MCP SDK
argument-validation responses keep their existing protocol behavior. An EB
operation failure sets MCP's native `isError` flag,
including JSON text errors from execution tools, legacy JSON errors from
configuration and diagnostics tools, and admission or shutdown rejections.
Existing error codes and fields are preserved; successful legacy text remains
unchanged. A captured command with a nonzero exit code is still a successful
MCP call when capture succeeds.

The MCP transport rejects a JSON-RPC request ID when its compact UTF-8 JSON
serialization exceeds 256 bytes or cannot be encoded as UTF-8. Rejections use a
bounded JSON-RPC error response with request ID `null`; the rejected ID is not
echoed. IDs at or below the byte boundary are accepted.

Every registered tool declares its neutral result policy explicitly: either a
`structured_envelope` or `legacy_text` result. Categories such as `execution`,
`retrieval`, and `diagnostics` describe the tool domain and do not select its
wire format. The MCP binding publishes schemas and validates those contracts at
the adapter boundary. The eight durable-execution tools, `search_capture`,
`get_capture_slice`, `get_capture_summary`, `list_captures`, `capture_text`,
`capture_file`, `execute_and_capture`, `consolidate_captures`, and
`clear_captures` also publish a per-tool `payload_schema_version` at the top
level of `structuredContent`. Legacy JSON and text tool families keep their
existing response shapes. `tools/list` publishes an `outputSchema` for those
tools; it describes the
complete `structuredContent` envelope, including the selected tool's typed
`data` contract and an empty `data` object for generic envelope errors.

The recovery-bearing execution tools `start_execution`, `resume_execution`,
`cancel_execution`, `get_execution`, and `list_executions` use payload schema
version `2`; `blocked_reason` is a `{code, remedy}` object when present. Other
payload-versioned tools remain at version `1`, except `search_capture`, which
uses version `2`.
Phase captures created by these tools automatically include execution
provenance in their `structured_metrics`: `execution_id`, `phase_name`,
`phase_attempt`, and `phase_status`. These keys are merged alongside any
caller-provided metrics and take precedence over same-named caller keys, so a
capture remains correlated with its durable execution even if the final state
save fails. When merging provenance with caller metrics would exceed the
16,384-byte `structured_metrics` limit, the capture retains only the
provenance keys; the durable phase record always preserves the full
caller-provided metrics.

The neutral `ResponseBudgetPolicy` measures the readable `.text` when a result
provides one, and falls back to the compact JSON representation of structured
content when text is absent. It does not measure envelope metadata or the
registered `payload_schema_version` before choosing a capture-slice or
execution-output page. MCP execution bindings also apply
domain-aware envelope fitting: `get_execution(include_output=True)` and the
other versioned execution tools compact oversized successes into typed
`response_truncated` summaries or `response_too_large` errors while keeping the
JSON text parseable. Oversized execution-list diagnostics keep their
`record_file_id` through compaction when the durable execution ID is not
available. Direct `get_execution_output` calls use the same neutral policy to
choose a smaller page; direct `get_execution` string calls retain their existing
64 KiB JSON compaction and do not duplicate the payload as both text and
structured content.

All eight payload-versioned execution tools use the MCP binding to size their
complete neutral envelope before the generic text fitter runs. Oversized
results use a typed compact summary or a valid JSON `response_too_large` error;
summaries preserve execution IDs, and the text JSON matches
`structuredContent.data`.

The payload-versioned capture and lifecycle tools use the same MCP binding
boundary. Oversized `capture_text`, `capture_file`, and `execute_and_capture`
successes become `response_truncated` summaries that retain the capture ID,
retrieval handles, size and token counts, and command outcome fields.
`consolidate_captures` also retains source and missing-ID counts; when source
IDs cannot all fit, `source_capture_ids_omitted` and
`missing_capture_ids_omitted` report the dropped entries. Oversized
`clear_captures` acknowledgements retain a bounded message. If no compact
success fits, the fitter returns a valid JSON `response_too_large` error with
available IDs, outcome fields, and cursors in `error.details`. Direct Python
capture helpers continue returning their existing JSON or text strings.

`payload_schema_version` versions one tool's `data` contract. It is independent
of the envelope's `schema_version` and any `schema_version` inside `data`, such
as a capture summary or durable execution record. An additive field keeps the
payload version when existing fields retain their types and meanings; removing,
renaming, or changing an existing field's type or meaning increments that
tool's payload version. Execution tools keep their current JSON text in
`content[0].text` when the complete result fits; oversized MCP results use the
compact JSON summary described above. MCP clients can adopt the equivalent
parsed object in `structuredContent.data` without changing their text handling.
Python execution helpers keep their string return values, as do the existing
search and retrieval text helpers.
Admission active caps are process-wide across MCP event loops and the socket
server's separate event loop: defaults reserve 8 MCP workers, 4 socket clients,
and 1 diagnostic worker. Queue limits remain per event loop; waiters are FIFO
within a loop, and permit grants rotate among loops waiting in the same lane.
The diagnostic worker slot remains independent of saturated MCP and socket
lanes. A full MCP queue returns the existing `server_busy` error.
Stable capture error codes include `capture_failed` and
`consolidate_captures_failed`. Stable retrieval and search error codes include
`capture_not_found`, `retrieval_failed`, `invalid_range`, `invalid_cursor`,
`invalid_byte_budget`, `response_budget_too_small`, `invalid_query`,
`query_too_large`, and `unsupported_search_mode`. Search argument errors also
include `invalid_top_k`, `top_k_limit_exceeded`, `invalid_context_lines`,
`context_limit_exceeded`, and `invalid_response_budget`. Clear failures use
`capture_not_found`. Legacy text handlers without a more specific registration
code use `operation_failed`; a structured error's explicit code takes
precedence. Messages are for display and may change, so use `error.code` for
handling.

`set_semantic_index_budget` and `preflight_command` keep their successful JSON
responses. Their MCP failures use JSON text shaped as
`{"status":"error","error":{"code":"...","message":"..."}}`.
Configuration failures use `index_budget_disabled` when the setting is off and
`invalid_index_budget` for rejected values. Preflight inputs above 8,192 UTF-8
bytes return `preflight_input_too_large`; unexpected preflight failures use
`preflight_failed`. Direct Python calls and MCP calls return the same
configuration error code and message; MCP argument validation remains the SDK's
response. Handle failures by `error.code` because messages are for display and
may change.

Execution tools preserve their successful JSON text responses and Python
`str` return values. A failure returns JSON text with `status: "error"` and
`error.code` / `error.message`; read-only record diagnostics retain their
existing status and fields and add the same `error` object. When available,
`error.details` preserves a record reason code and schema version. Stable
execution error codes include `execution_busy`, `execution_not_found`,
`phase_not_found`, `invalid_output_generation`, `stale_output_generation`,
`malformed_record`,
`unsupported_schema_version`, `quota_exceeded`, `disk_full`,
`execution_storage_error`, `response_too_large`, and `execution_failed`.
`execution_not_found` covers IDs that never existed and IDs that have been
retired. `phase_not_found` means the execution exists but has no phase with the
requested name. If a background task fails outside normal phase handling,
successful inspection and non-compacted listing payloads use the same stable
classification in `background_error_code` alongside readable
`background_error`. When a list response is compacted to fit the transport
budget, each summary retains `background_error_code` but may omit
`background_error`; use `get_execution` to retrieve the readable message.
Records from older builds may omit the code. An orphaned or message-mismatched
code is ignored and removed on the next successful save. Use `error.code` and
`background_error_code` for handling; messages are for display and may change.

MCP argument validation occurs in the SDK before an execution tool runs.
Those validation failures follow the SDK's validation response and do not carry
an execution `error.code`.

When `capture_not_found` is returned, the message says the buffer is empty only
if no captures remain; otherwise it says that other captures remain and directs
the caller to `latest` or a current `list_captures` ID.

### Response schema versioning

Capture summaries, consolidated-capture JSON, and structured MCP tool result
envelopes have independently versioned schemas. Adding fields while preserving
existing field types and meanings does not change a schema version. Removing
or renaming fields, changing their types or meanings, or otherwise changing
how existing data must be interpreted increments that surface's integer
version by one. The private Unix-socket frame has its own version rule,
described above.

Clients should interpret structured data only when they recognize its
`schema_version`. For an unknown version, treat the structured data as
unsupported, preserve any readable text in `content[0].text`, and report the
unsupported version instead of guessing at compatibility.

For tools that expose `payload_schema_version`, clients should also recognize
that per-tool version before interpreting `structuredContent.data`. A payload
version does not replace the envelope version; clients should check both.

The Python text helpers `search_capture` and `get_capture_slice` retain their
string return values. Python callers that need the structured form can use
`search_capture_result` and `get_capture_slice_result`; these return the same
typed envelope and readable `.text` value. For retrieval, concatenate each
page's `data["content"]` value to reconstruct the retained content. Cursor
offsets count UTF-8 bytes from the start of the current line; treat the cursor
itself as opaque and pass it back unchanged.

MCP text content is compact by default and includes bounded evidence for clients
that consume only `TextContent`: up to five search snippets capped at 1 KiB each,
with an exact matched-line label and a verbatim-text heading, and up to 4 KiB
of retrieved slice content per page. Compact slice pages contain the same source
bytes in text and structured content; follow `next_cursor` with the same range
until it is null to retrieve the complete range. The 4 KiB limit is applied
before constructing the cursor, including when a page ends within a long line.
The response advises retrieving a slice only when
the search excerpts do not provide enough context.
The structured result retains its complete bounded payload. Set
`EPHEMERAL_COMPACT_TOOL_RESULTS=0` on the server to restore legacy text output,
including JSON text from capture tools. The setting does not change Python
helper return values or the existing serialized response limits.

Python engine callers receive a frozen `CaptureView` from `ingest`,
`get_capture`, and `get_capture_view`. The historical `get_capture` method
remains as a compatibility wrapper; these views expose supported metadata but
not raw lines, chunks, embeddings, SQLite connections, or reader state. Retrieve
content through the bounded slice and search APIs. Semantic benchmarks should
use `load_embedding_model`, `index_capture`, `wait_for_capture_index`, and
`get_capture_diagnostics`; the underscored model and indexing methods are
engine internals.

The deterministic summary benchmark measures the initial agent-prompt
reduction for representative successful, failed, noisy, truncated, and
timed-out captures. It exercises the public capture API, compares a
parent-contract formatted-text response with the current compact
summary-first decision prompt, and verifies through the public slice API that
retained output can still be retrieved unchanged. The parent response is
reconstructed from the prior `execute_and_capture` contract; the current path
uses the public compact response. The proxy divides UTF-8 prompt bytes by four
and is intended for regression comparison, not provider billing or exact
token accounting. Execution summaries also bound command and label metadata
so unusually long shell commands cannot re-expand the initial response.

To generate the machine-readable benchmark record:

```bash
.venv/bin/python -m benchmarks.benchmark_effectiveness --summary --output /tmp/capture-summary.json
```

## Choose the execution path based on expected duration and output

- Use direct command execution for a small, targeted inspection where the
  output is already bounded and immediate terminal feedback is sufficient.
- Use `execute_and_capture` when a command is expected to finish within the
  current MCP client's tool-call window and noisy, large, or uncertain output
  benefits from bounded capture and later search. A noisy test or build can use
  this path when its expected runtime fits that window.
- Use `start_execution` when a command may approach or exceed the current
  tool-call window, regardless of output size. A single long-running command
  can be submitted as one phase; use `get_execution` to follow progress and
  `get_execution_output` to retrieve bounded output. This is an advisory
  heuristic, not a fixed duration threshold.
- Use `capture_text` when output is already in hand, or `capture_file` for a
  file that has been checked and intentionally selected for ingestion.

Use `preflight_command` when repository identity or path resolution is
uncertain before a sensitive command. It reports resolved facts and explicit
unavailable states without running the requested command or exposing command
output. It cannot predict shell expansion, aliases, pipelines, redirections,
environment changes, or arbitrary shell logic, so normal command validation
and user intent checks remain necessary.

For all capture tools, `content_type` accepts `auto` (default), `diff`, `log`, or `text`; other values are rejected.
An omitted `label` is generated as `Capture #N` for `capture_text`, where `N`
is the capture sequence number; the file basename is used for `capture_file`,
and `consolidated captures` is used for `consolidate_captures`.
`execute_and_capture` prefixes its label with `cmd: `; when the label is
omitted, it is derived from the first 40 characters of the command, with an
ellipsis when the command is longer.
`max_output_bytes` defaults to the configured buffer limit; values above it are rejected.
`timeout_seconds` must be finite and positive. It bounds command runtime;
timeout retains output collected through the deadline and returns exit code 124
when cleanup is confirmed, or exit code 125 when cleanup cannot be confirmed.
Process termination and cleanup happen after that cutoff, so cleanup output is
not awaited. A successful process leader remains successful even when a
descendant keeps the output pipe open; immediately available leader output is
retained while descendant cleanup is tracked separately from the timeout.
`structured_metrics` accepts JSON-compatible named metrics.
For durable execution phase captures, the server also merges execution
provenance (`execution_id`, `phase_name`, `phase_attempt`, and
`phase_status`) into the same JSON object. Provenance keys take precedence
over same-named caller keys, and if the merged object would exceed the
16,384-byte limit, the capture keeps only the provenance keys so the phase
output is still retained and correlated.

## Resumable phase execution

Durable phase execution and its process-group recovery currently require Linux
with file-locking support and `/proc` process identities. The package's
Windows installations remain usable for MCP stdio and text/file capture.
Bounded subprocess capture requires POSIX pipe and process-group support, and
`start_execution` additionally requires Linux leases, `/proc` process
identities, pidfd signaling, and selector support; startup rejects the request
with a clear platform error when those recovery backends are unavailable.

Use `start_execution` when a command may approach or exceed the MCP client's
tool-call window, or when a longer workflow benefits from meaningful phase
checkpoints. Expected runtime determines whether work should run in the
background; output size is a separate choice. A single command is one phase:

```text
start_execution(
  execution_id="long-tests",
  phases=[{"name": "tests", "command": "python -m unittest", "cwd": "/path/to/repository"}],
)
```

The call returns promptly with the execution ID. Follow its status with
`get_execution(execution_id="long-tests")`, then retrieve that phase's
persisted output with
`get_execution_output(execution_id="long-tests", phase_name="tests")`.
Use `cancel_execution` to request termination. Disconnecting the MCP caller
detaches it from the durable execution and does not cancel it.

For workflows with multiple checkpoints, pass multiple phases:

```text
start_execution(
  execution_id="release-checks",
  phases=[
    {"name": "tests", "command": "python -m unittest", "timeout_seconds": 900},
    {"name": "publish", "command": "./publish.sh", "side_effects": "unsafe"},
  ],
)
```

`start_execution` returns the durable execution ID and current status without
waiting for all phases to finish. Use `get_execution` and
`get_execution_output` to follow it. Disconnecting from the MCP request only
detaches the caller; call `cancel_execution(execution_id)` to request
termination. Cancellation records the current phase as `interrupted`, keeps
completed checkpoints, and fences the subprocess if cleanup cannot be
confirmed. `resume_execution` also returns promptly after scheduling work.
Durable execution requires Linux leases, `/proc` process identities, pidfd
signaling, and selector support; startup reports a platform error when these
recovery backends are unavailable. Each server process's manager accepts up to
eight active or queued background executions; this limit is not shared across
processes that use the same state directory. `get_execution_capacity` reports
the current process's counts. The default state directory is process-local;
configure `EPHEMERAL_SESSION_ID`, `EPHEMERAL_SOCKET_PATH`, or
`EPHEMERAL_EXECUTION_STATE_DIR` when state must survive a server restart. If a
background task fails outside normal phase handling, `get_execution` reports a
`background_error`, a stable `background_error_code`, and the recorded
execution state.
A newly scheduled or resumed worker records a `worker_scheduled` marker before
its scheduling handoff completes. Retirement refuses the execution until the
worker acquires the execution lease and clears that marker. The worker's
durable owner token then remains through execution, and retirement continues to
refuse the record until successful completion or verified failure cleanup
removes it. Verified failure cleanup removes the owner even when the earlier
scheduling marker has already been cleared; replacement owners, active leases,
and uncertain process fences remain protected.
While background work is active or queued, synchronous `resume_execution`
returns an execution-busy response and leaves the marker in place.
Failed scheduling cleanup is tied to the worker's cancellation slot, so one
submission cannot remove a replacement submission's retirement guard. Cleanup
is also tied to a durable per-submission owner token, so one manager cannot
remove another manager's marker while that manager still has work queued.
Pre-start cancellation uses the same 30-second deadline as the worker lease
handoff. During shutdown, both the running worker's own cancellation cleanup
and the completion callback's cleanup deadline are bounded by the configured
shutdown grace period, so a busy cross-manager lease cannot extend `shutdown`
past its deadline. If cleanup cannot acquire the lease before the applicable
deadline, the manager keeps the worker slot,
cancellation mapping, durable worker marker, checkpoint reservation, and active
capacity count retained, reports the execution as unfinished, and a fresh
manager can resume it after the lease is released. The completion callback also
retries cleanup after an unverified storage failure, such as a transient record
load. Until owner-verified cleanup succeeds, that retained state is not
released. Once durable cleanup has cleared the worker owner, a failed
checkpoint reservation release retries only that release step without
reloading the record or rechecking the owner. A failed release schedules one
automatic release-only retry, and the local worker and cancellation slots are
removed only after the reservation is released.

Execution IDs are limited to 256 UTF-8 bytes, labels to 1 KiB, working
directories to 4 KiB, and each phase command to 16 KiB. Phase names are limited
to 256 UTF-8 bytes and must be unique within an execution.

Each phase is persisted as `pending`, `started`, `completed`, `failed`,
`interrupted`, or `timed_out`. Output, exit status, duration, truncation, and
caller metrics are written after every finished phase. If the server restarts
while a phase is `started`, the next inspection records it as `interrupted`.
`resume_execution` skips every completed phase and continues at the first
incomplete phase. Failed and timed-out phases require `retry_failed=True`;
safe phases recovered as `interrupted` resume automatically. A timed-out phase
whose process-group cleanup is not confirmed remains fence-pending and blocks
retry. An interrupted
phase marked `side_effects: "unsafe"` additionally requires
`confirm_unsafe=True` unless the execution was created with the explicit
`resume_policy="allow-unsafe"`. The persisted `idempotency_key` is
an audit boundary for an external operation; it does not replace confirmation
or provide an external deduplication guarantee. The compatibility alias
`unsafe_side_effects: true` is normalized to `side_effects: "unsafe"`; if both
fields are supplied, they must agree.
The command is run beneath a Linux subreaper supervisor that adopts and
terminates descendants which escape the original process group. The supervisor
identity and a durable phase launch marker are checkpointed while a phase runs.
During restart recovery, descendants are pinned by process identity before the
supervisor is signalled. The supervisor receives a three-second SIGTERM window
before SIGKILL; recovery then terminates remaining marker-bearing processes,
the pinned descendant snapshot, and any newly observed descendants before the
original process group is checked for absence. Resume stays blocked if identity
lookup, marker scanning, supervisor termination, descendant cleanup, or group
absence cannot be confirmed. Linux process start and boot identities are
revalidated while pidfds are pinned, protecting recovery from signalling reused
process IDs. A phase marks its launch fence before spawning the
command, so a crash before process identity is persisted also fails closed.
An unreadable process environment makes the marker scan inconclusive and keeps
recovery blocked, including when the process belongs to another user.
Older in-progress records without these identity fields are recovered as
fence-pending. Resume and `retire_executions` refuse them. If process absence
can be confirmed, follow the [manual recovery procedure in OPERATIONS.md](../OPERATIONS.md#manual-recovery-for-blocked-execution-state);
otherwise leave the record fenced.

Execution responses include a human-readable `summary`, machine-readable
`execution_status` and `partial` fields, per-phase event history, and the
next resumable phase. If detailed metadata would exceed the 64 KiB tool
response budget, the server returns a compact response with the durable
`execution_id` and `response_truncated: true`; call `get_execution` or the
bounded output tool to retrieve details. Durable JSON state defaults to a
temporary local process-private directory created securely with owner-only
permissions. An explicit `EPHEMERAL_EXECUTION_STATE_DIR` takes precedence for
storage; otherwise an explicit `EPHEMERAL_SOCKET_PATH` identifies the derived
state directory, followed by `EPHEMERAL_SESSION_ID` when no socket path is
explicit. Identity-derived state is retained across normal server shutdowns;
the private process directory is removed on normal shutdown where secure
cleanup is available. State contains commands and bounded output, so protect
explicitly configured directories when those contents are sensitive.
An explicit state directory must resolve to an absolute filesystem path;
tilde-prefixed paths are expanded, while relative paths and `:memory:` are
rejected during startup.
An explicit socket path must also resolve to an absolute filesystem path;
relative values are rejected during startup.

When both an explicit socket and session ID are set, the socket path now
selects the derived state namespace. If an existing session-derived directory
is detected, startup reports its location. Set
`EPHEMERAL_EXECUTION_STATE_DIR` to that exact directory to continue using its
records. EB never moves state automatically.

Execution metadata is bounded to 64 MiB per record, 64 phases, 32 attempts per
phase, 16 KiB of structured metrics, and 1,000 records per state directory;
list results are paginated with a maximum page size of 100. The aggregate state
quota defaults to 4 GiB (`EPHEMERAL_EXECUTION_STATE_QUOTA_BYTES`) with a 128 MiB
checkpoint reserve (`EPHEMERAL_EXECUTION_CHECKPOINT_RESERVE_BYTES`). The reserve
must be at least the per-record limit and smaller than the aggregate quota;
the server refuses to start when this relationship is invalid, and the error
identifies both configured values.
Servers sharing a state directory must use the same values.
Record and summary JSON bytes, atomic-write temporary files (including crash
leftovers), and active phase reservations use the quota;
the configured reserve is excluded from committed data and provides allowance
for atomic checkpoint writes. Before a phase starts, the server checks current
filesystem free space for the bounded checkpoint reservation plus that reserve.
Other processes can still consume filesystem space after this check. There is no
automatic expiry. Use `get_execution_capacity()` to inspect usage, then call
`retire_executions(execution_ids)` to preview which records can be retired and
how many bytes their record/summary pairs occupy. Actual retirement requires
`dry_run=False` and a new `archive_path` outside the state directory. Active,
started, scheduled-worker, or fence-pending records are refused. Retained
cleanup-pending slots are reported as active because they still occupy
in-process admission capacity. After the
archive is durable, EB records a private retirement journal before removing
state files; if removal partially fails, retrying the same execution IDs can
finish cleanup using that journal and archive. The journal records the archive
digest, byte size, and member metadata, and retries verify those values before
cleanup. A retry reports an execution as retired once its record and summary
pair has been removed, even when reservation or journal cleanup remains to be
retried. While that journal remains, the execution ID cannot be reused;
successful retry cleanup removes the journal and makes the ID available again.
For a fence-pending record, unreadable checkpoint reservation, or
pending-retirement journal failure, follow the [manual recovery
procedure in OPERATIONS.md](../OPERATIONS.md#manual-recovery-for-blocked-execution-state).
Each retired item reports its own `archive_path` and whether it came from a
pending-retirement retry. The top-level path remains the archive requested for
newly archived records (or the first pending archive when every selected record
is already pending). Oversized compact responses omit archive paths only after
trying to preserve them, while retaining execution IDs and byte accounting.
State records and execution
leases use the same namespace precedence documented above: explicit state
directory, explicit socket path, then session ID. Without an identity, each
server process receives a fresh private state directory that is removed during
normal shutdown on POSIX platforms. Windows may retain that temporary
directory because secure owner-identity cleanup is not available there.

### Durable output and recovery limits

Capture content is held in a bounded in-memory buffer. When a capture is
evicted by an LRU limit or explicitly cleared, EB tools cannot retrieve it
again. Output omitted by a `max_output_bytes` limit is also not retained; the
response's truncation flag and byte-size metadata report when that happened.

For durable executions, retrying a failed or timed-out phase starts a new
attempt and clears that phase's previous output. Save any partial output needed
for diagnosis before retrying. Retiring an execution removes its managed record
and summary only after writing the requested archive; the archive is then the
remaining copy, and EB does not restore retired records automatically. Keep it
if those records may be needed later.

## Repository-sensitive paths and file capture

Before any repository-sensitive command or file capture, verify the intended
working directory and target path. Prefer an explicit `cwd`, confirm the
repository identity, and resolve symlinks when path identity matters. Shell
expansion, inherited working directories, and symlinks can target a different
location than the spelling suggests. Capture limits protect context size; they
do not validate command intent, path identity, or filesystem safety.

For diff captures, `get_capture_summary` reports the detected file map,
addition/deletion statistics, line ranges, and merge-conflict signals. Use
`get_capture_slice` with those ranges to retrieve the complete file context.

## Consolidating multi-result workflows

When a workflow produces several captures—for example, one command per
repository—use `consolidate_captures` to give the agent one bounded overview:

```text
consolidate_captures(
  capture_ids=["cap_1", "cap_2", "cap_3"],
  label="organization activity",
  max_captures=25,
  max_bytes=20000
)
```

The resulting capture is JSON with source metadata and records containing the
original `capture_id` and `source_line`. It can be searched normally with
`search_capture`, and exact consolidated context can be retrieved with
`get_capture_slice`. The response reports omitted records, missing IDs, and
the original source IDs; use those original IDs to retrieve complete detail
when the consolidated byte budget is reached. Calling the tool without
`capture_ids` consolidates the currently active captures, up to
`max_captures`.

Consolidated captures count against the global capture-count, retained-byte,
and indexed-chunk limits. Admission may evict unrelated least-recently-used
captures to make room; the returned `evicted_captures` array identifies them
and lists every applicable reason. `get_buffer_stats` also reports aggregate
removal counts by reason.

This workflow keeps the server responsible for bounded execution, storage, and
retrieval while leaving prioritization and interpretation to the coding agent.
