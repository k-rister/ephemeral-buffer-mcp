# Operations Guide

This guide covers the settings and maintenance procedures that matter when
running `ephemeral-buffer` outside of a local development session.

## Development and test isolation

Run tests from an active EB shell through `scripts/with-test-env.sh`:

```bash
EPHEMERAL_TEST_EMBEDDINGS=1 ./scripts/with-test-env.sh .venv/bin/python -m unittest \
  tests.unit.test_server_socket tests.unit.test_server_startup tests.unit.test_server_tools
```

The wrapper replaces inherited session, socket, execution-state, metrics, and
log paths with a private temporary namespace. The server, CLI subprocesses, and
execution manager inherit the same paths; strict isolation makes startup fail
if a subprocess loses that identity. The wrapper removes the temporary
namespace after the test command exits. CI assigns each job its own namespace
and uses the wrapper for test commands as well.

Use the active-agent launcher for interactive work and the wrapper for local
development/test commands. This keeps an active listener's socket lock and
execution records separate from test processes.

## Socket configuration

The CLI communicates with the server over a Unix domain socket. If the session
launcher sets `EPHEMERAL_SESSION_ID`, the server and CLI deterministically use
a separate socket for that session:

```bash
export EPHEMERAL_SESSION_ID="agent-session-1"
```

The session ID is hashed before it is included in the socket filename. This
keeps concurrent sessions isolated while allowing both processes to derive the
same path. An explicit path takes precedence when needed:

```bash
export EPHEMERAL_SOCKET_PATH=/run/user/1000/ephemeral-buffer.sock
```

The server probes an existing socket before startup: a live socket is preserved
and the new instance exits with an error, while a verified stale socket is
removed. Regular files, directories, and symlinks at the configured path are
never removed; the server exits with an error instead. The new socket is
created with owner-only permissions (`0600`). The parent directory must
already exist and be writable by the account running the server.

If neither variable is set, the legacy shared default is used. When running
multiple sessions without a session-aware launcher, give each server/CLI pair
its own explicit path rather than relying on that default:

```bash
export EPHEMERAL_SOCKET_PATH="${XDG_RUNTIME_DIR}/ephbuf-${SESSION_ID}.sock"
```

Keep the socket in a private directory when multiple users share a host.

For coding-agent launchers, require isolation so an incomplete environment
cannot accidentally attach to another session's shared socket:

```bash
export EPHEMERAL_REQUIRE_ISOLATION=1
export EPHEMERAL_SESSION_ID="agent-session-1"
```

The same session ID or explicit socket path must be inherited by the MCP server
and the `ephbuf` CLI. Use an absolute explicit path in manually configured
clients; the supplied shell launchers normalize explicit paths before starting
their child processes.
Directly configured explicit socket paths must resolve to an absolute filesystem
path; relative values fail during startup rather than depending on the process
working directory.
The server advertises the policy in its MCP initialization instructions and
also enforces it at startup; the CLI refuses to send when strict mode is
enabled without an explicit session ID or socket path.

This policy is client-neutral. For stdio MCP clients, configure the server's
`env` map with `EPHEMERAL_REQUIRE_ISOLATION=1` and a unique
`EPHEMERAL_SESSION_ID`, and arrange for shell commands in that agent session
to inherit the same values. If the client supports per-session environment
interpolation, use that facility; otherwise generate the ID in the launcher
that starts both the agent and its shell environment.

The default `ephemeral-buffer-mcp` PyPI distribution installs the shared core,
which provides `ephemeral-agent`, `codex-ephemeral`, and
`ephemeral-session-env` alongside `ephbuf` and `ephemeral-config` in the
virtual environment's `bin` directory. The repository also includes these
scripts at its root for source-checkout use. Use the first launcher for generic
CLI agents, the Codex launcher for Codex's explicit MCP environment override,
and source the environment helper when the agent is started separately:

```bash
ephemeral-agent claude
ephemeral-agent gemini
source ephemeral-session-env
```

These private, session-aware launchers default `EPHEMERAL_METRICS=1` so the
session's content-free usage data is available for diagnostics. Preserve the
normal opt-in behavior for direct or shared server launches, or disable metrics
for a launcher-created session with `EPHEMERAL_METRICS=0` before starting it.
They also set `EPHEMERAL_LOG_FILE` to a JSONL file beside the session socket
and default `EPHEMERAL_LOG_LEVEL=INFO`. Set the level before starting the
launcher, for example `EPHEMERAL_LOG_LEVEL=WARNING ephemeral-agent claude`, or
pass `--log-level WARNING` to either launcher. Set `EPHEMERAL_LOG_FILE` to keep
the log elsewhere. Supported levels follow Python logging names: `NOTSET`,
`DEBUG`, `INFO`, `WARNING`, `ERROR`, and `CRITICAL`.

CLI socket operations use a 10-second timeout by default. Override it with a
positive value when needed:

```bash
export EPHEMERAL_SOCKET_TIMEOUT_SECONDS=30
```

The CLI timeout applies to connecting, sending the capture, and receiving the
server response. The server uses the same setting as one budget for admission
and complete request-frame receipt; stalled reads return
`socket_read_timeout` and release their admission slot. A CLI timeout produces
a nonzero result rather than leaving a shell pipeline blocked indefinitely.

## Capture limits and eviction

The buffer is intentionally transient. The defaults are:

- 256 captures (`EPHEMERAL_MAX_CAPTURES`)
- 50 MiB of captured UTF-8 content (`EPHEMERAL_MAX_BUFFER_BYTES`)
- least-recently-used (LRU) eviction when either limit is reached

The retained BM25 (lexical) chunks have a separate total limit of 32,768,
configurable with `EPHEMERAL_MAX_INDEXED_CHUNKS`. This count covers each
capture's lexical sliding chunks; it does not count semantic windows. LRU
eviction also makes room under this limit. If one capture requires more lexical
chunks than the entire configured budget, ingestion is rejected instead of
creating a partial index; this preserves complete lexical search coverage for
retained captures. Semantic inference has its own per-capture byte budget,
described below.
For an explicitly authorized session, set `EPHEMERAL_ALLOW_RUNTIME_INDEX_BUDGET=1`
to enable `set_semantic_index_budget(max_indexed_chunks)`. The adjustment is
session-scoped and not persisted; decreases evict the least-recently-used
captures until the effective budget is satisfied. The result and latest
adjustment are included in `get_buffer_stats` and runtime diagnostics.

The byte budget covers each capture's retained UTF-8 content and label.
Embedding storage, the search index, Python objects, and process RSS are
reported separately by `get_buffer_stats`; process RSS is an approximate
operational metric rather than an allocation limit.

## Foreground work admission

The server bounds MCP tool work and CLI socket clients before dispatching
blocking work or reading a complete socket payload. Defaults allow 8 active MCP
tool calls with 16 queued calls, and 4 active socket clients with 8 queued
clients. When a lane and its queue are full, MCP tools and socket clients
receive a `server_busy` error and can retry shortly. Socket listen backlog is
bounded by the configured active and queued socket-client limits.
`get_buffer_stats` has a reserved worker slot so admission pressure remains
observable when the regular MCP queue is full.

Tune these positive active limits and non-negative queue limits when starting
the server:

```bash
export EPHEMERAL_MAX_ACTIVE_TOOL_WORK=8
export EPHEMERAL_MAX_QUEUED_TOOL_WORK=16
export EPHEMERAL_MAX_ACTIVE_SOCKET_CLIENTS=4
export EPHEMERAL_MAX_QUEUED_SOCKET_CLIENTS=8
```

`get_buffer_stats` reports active, queued, and rejected work by tool or socket
lane. It also reports captures and readers whose storage remains alive after
eviction, with accounted capture-content, label, and materialized embedding
bytes. These controls bound the number of concurrent working sets; they do not
make the retained-byte budget a process RSS cap.

The ONNX embedding backend is warmed in a background thread after socket startup succeeds, so
the MCP handshake and BM25 search remain available while model loading and one
small deterministic embedding complete. Set `EPHEMERAL_EMBEDDING_WARMUP=0` for
lexical-only or memory-constrained deployments. Set `EPHEMERAL_EMBEDDING_MODEL`
to select one of the two supported BGE-small model names and
`EPHEMERAL_EMBEDDING_CACHE_DIR` to place its downloaded model files in a
controlled cache directory. `EPHEMERAL_FASTEMBED_CACHE_DIR` remains a legacy
alias. Set
`EPHEMERAL_EMBEDDING_THREADS` to a small positive integer to bound the ONNX
Runtime threads used for embedding inference; leave it unset for the runtime
default. The model name `BAAI/bge-small-en-v1.5-fp32` maps to a pinned upstream
revision of `BAAI/bge-small-en-v1.5` and downloads about 130 MB on first use.
The older name `BAAI/bge-small-en-v1.5` remains accepted as an alias for that
same fp32 ONNX export. The adapter uses CLS pooling and L2 normalization for
the default BGE model. Other model IDs are rejected because their pooling and
preprocessing behavior have not been validated for this backend. Rerun
`benchmark_semantic_index.py` on the deployment host when changing the model or
thread settings. Warm-up failure does
not block startup: BM25 remains available and hybrid search degrades to lexical
results. `get_buffer_stats` and `get_runtime_diagnostics` report warm-up state
and a content-free exception class on failure.

Semantic inference has bounded defaults: `EPHEMERAL_EMBEDDING_BATCH_SIZE=16`
limits chunks per inference call, and `EPHEMERAL_EMBEDDING_MAX_BATCH_TOKENS=4096`
limits padded token slots across that call. Chunks are grouped by tokenizer
length so a long chunk does not pad every other item, and the retained embedding
matrix is assembled incrementally. ONNX Runtime's CPU memory arena is disabled
by default (`EPHEMERAL_EMBEDDING_CPU_MEM_ARENA=0`) to limit memory retained by
its allocator; set it to `1` to opt back in after measuring on the deployment
host.

Each capture has a 4 MiB semantic-input budget by default
(`EPHEMERAL_SEMANTIC_MAX_INDEX_INPUT_BYTES`). It counts the sum of UTF-8 byte
lengths of the semantic-window text sent for inference, counting text repeated
by overlap again. Above the budget, embedding inference is skipped and semantic
coverage is `unavailable`; hybrid and semantic searches return BM25 results
with `semantic_fallback: SemanticIndexBudgetExceededError`. The captured content
remains available to BM25 and slice tools. This limits semantic inference work;
it is not a hard process RSS cap. Buffer stats and runtime diagnostics report
the effective limits and the number of over-budget captures.

Use `benchmark_semantic_memory.py` to measure RSS before and after model load,
semantic indexing, and capture cleanup on the deployment host.

The benchmark uses the engine's supported `load_embedding_model`,
`index_capture`, `wait_for_capture_index`, and `get_capture_diagnostics`
methods. Python integrations receive the frozen `CaptureView` from `ingest`
and `get_capture` (also available as `get_capture_view`). Capture content
remains available through the bounded slice and search APIs; the view does not
expose raw storage or indexing objects.

Lexical search uses SQLite FTS5 when the host SQLite library provides it. If
FTS5 is unavailable, captures remain searchable through a complete token-based
Python fallback with case- and diacritic-insensitive terms; this preserves
matching coverage but may be slower and does not provide FTS5 BM25 ranking.
`get_buffer_stats` reports the active lexical backend. FTS5 is therefore an
optional capability rather than a package-level platform prerequisite.

Semantic embeddings are computed over windows packed separately from the
BM25 grid: up to `EPHEMERAL_SEMANTIC_CHUNK_LINES` lines (default `8`) or
`EPHEMERAL_SEMANTIC_CHUNK_BYTES` UTF-8 bytes (default `1024`) per window, with
`EPHEMERAL_SEMANTIC_CHUNK_OVERLAP` shared lines (default `0`). The byte cap
keeps windows under the model's 512-token limit for ordinary text, and a single
oversized line becomes its own window. A sufficiently small semantic line cap
can also produce more windows than the BM25 grid's four-line sliding chunks.
Independently, the byte cap can close a semantic window inside a lexical span,
increasing the count even with zero overlap. For example, eight lines of about
700 bytes each produce three BM25 chunks but eight semantic windows under the
default byte cap. Configured overlap can increase the window count further.
Embedding cost scales with the total tokens across these windows, including
repeated overlap. This semantic-input byte budget is separate from the
retained BM25 chunk-count limit described above.
`get_buffer_stats` reports the active window settings and semantic window
count.

Semantic indexing prefetch is enabled by default. Set
`EPHEMERAL_SEMANTIC_PREFETCH=0` for lexical-only or CPU-constrained hosts, and
optionally set `EPHEMERAL_SEMANTIC_PREFETCH_WORKERS` (default `1`) to a small
positive value. Each capture then costs background embedding work right after
ingestion, on the same host as the coding agent; bound it with
`EPHEMERAL_EMBEDDING_THREADS` rather than disabling prefetch when only host
impact is the concern. Ingestion queues every eligible capture and the bounded worker pool drains the
queue newest-first, so bursts are never silently dropped; the queue is bounded
by the capture limit because eviction removes queued work. Semantic and hybrid
search wait for an active job, index a still-queued capture on a dedicated
thread instead of waiting behind older work, and retry failed jobs the same
way, preserving the lazy path as the correctness fallback. Explicit cleanup
drops queued work and lets running jobs finish. After socket startup succeeds
and `_run_server()` takes listener ownership, graceful stdio shutdown or Python
exception unwinding stops new admission, requests Unix socket-listener shutdown,
closes the service context to cancel owned command and durable-execution work,
and then waits for the socket thread and path cleanup within the same grace
period. A required-socket startup failure raises before that ownership block,
so it does not request listener shutdown or wait for path cleanup. An external
`SIGTERM` or `SIGKILL` does not invoke these Python hooks, so a supervisor must
request or reproduce that cleanup if a graceful process exit is required.
Another service
context's admitted work does
not delay its shutdown or private state cleanup. Shutdown reports active work
that remains after that bound. Running native
embedding inference cannot be forcibly stopped by cancelling its await and may
continue in its worker thread; Python may keep the process alive until it
returns. Embedding inference is serialized by one model
lock, so raise
`EPHEMERAL_EMBEDDING_THREADS` rather than the worker count for throughput. Use
the content-free pending, queued, running, and failed counts in runtime
diagnostics when checking host impact.

Hybrid search blocks on a capture's semantic index for at most
`EPHEMERAL_SEMANTIC_WAIT_SECONDS` (default `10`). Past the budget it returns
BM25 results with `semantic_coverage` set to `pending` and a message telling
the caller to repeat the search; indexing continues in the background, so the
repeated search is fully hybrid. `complete` and `unavailable` (semantic backend
failure or an exceeded semantic-input budget, with `semantic_fallback`) are the
other values. The tradeoff is that
identical searches issued before and after indexing finishes can rank
differently on a very large capture; the marker is the contract for that.
Lower the budget on interactive hosts where a fast lexical answer beats a
delayed hybrid one, set it to `0` to never wait, or `inf` to restore the
previous wait-for-index behavior. Semantic mode always waits because an empty
result would only cost the caller a retry. `get_buffer_stats` reports the
budget and the number of on-demand index jobs; a persistently nonzero count
means searches keep arriving before prefetch finishes, so consider
`EPHEMERAL_EMBEDDING_THREADS` or a smaller capture size. On-demand jobs run on
a pool bounded by `EPHEMERAL_SEMANTIC_PREFETCH_WORKERS` (default `1`), and a
job whose capture is evicted or cleared is cancelled while queued and skipped
once it runs, so timed-out searches over churning captures never accumulate
threads beyond that bound.

Override the limits before starting the server:

```bash
export EPHEMERAL_MAX_CAPTURES=50
export EPHEMERAL_MAX_BUFFER_BYTES=$((100 * 1024 * 1024))
```

`execute_and_capture` and `capture_file` reject per-request limits above the
configured byte budget. Oversized command output is retained as a bounded
head/tail sample and marked as truncated. Capture tools return a compact
versioned JSON summary with status, duration, retained and original sizes,
deterministic approximate token counts, truncation and partial-execution
flags, typed warning/error signals, and optional structured metrics. The
default summary omits previews; set `include_previews=True` on
`get_capture_summary` when a bounded sample is needed. Each head or tail
preview is capped at 4 KiB of UTF-8 data. Use `search_capture` or
`get_capture_slice` for complete content. Diff file maps are bounded in the
summary and report omitted entries; retrieve the underlying diff slices for a
complete file map.

Capture, search, retrieval, and clear MCP tools also publish a versioned
structured result alongside their readable text. Applications should read
the stable `status`, `data`, and optional `error.code` fields from
`structuredContent`. Retrieval pages are bounded to 64 KiB. For a long line
or range, pass the returned opaque `next_cursor` back with the same capture ID
and line range. Cursor offsets are zero-based UTF-8 byte positions within a
retained line, and concatenating page `data.content` values reconstructs the
retained newline-joined text.

MCP text content is compact by default: it reports status, useful IDs and
counts, and follow-up guidance without repeating full capture content or
search snippets already present in `structuredContent`. This policy is the
same for every model and client. Set `EPHEMERAL_COMPACT_TOOL_RESULTS=0` on the
server to restore legacy text output, including JSON text from capture tools,
for clients that consume only `TextContent`. The setting does not change
Python helper return values or the existing serialized response limits.

Use `timeout_seconds` with `execute_and_capture` or `--timeout-seconds` with
`ephbuf` when a command might block or run indefinitely. A timed-out command is
terminated as a process group, including descendants that outlive the shell
leader; pipe draining and final reaping remain bounded. Its output collected so
far is retained, and it returns exit status 124 when cleanup is confirmed or
125 when cleanup cannot be confirmed. Closing stdout does not end the command
deadline: the process is still awaited until it exits or the requested deadline
expires. Without a timeout, completion is awaited normally. If timeout cleanup
cannot confirm that the process group is gone, the durable execution keeps its
fence pending and blocks a retry until a later recovery proves cleanup.

### Durable resumable executions

Durable phase execution is currently Linux-only: it relies on Linux file
leases, `/proc` process identities, pidfds, a subreaper supervisor for bounded
subprocess containment, and bounded pipe handling for restart fencing. Windows
remains supported for MCP stdio and text/file capture; bounded subprocess
capture requires POSIX pipe and process-group support. Startup validates the
pidfd, `/proc`, and selector recovery backends before launching a built-in
durable phase, and rejects unsupported hosts rather than leaving a phase
fence-pending. The execution tools return a platform error where the required
restart-safe backends are unavailable.

Use `start_execution` when a command may approach or exceed the MCP client's
tool-call window, including one long command represented as a single phase.
Expected duration determines whether work should run in the background;
`execute_and_capture` remains useful for commands expected to finish within
that window when bounded, searchable output is useful. Multi-step workflows
with meaningful checkpoints can also be represented as sequential phases with
`start_execution`. The server persists each phase transition and its bounded
output in `EPHEMERAL_EXECUTION_STATE_DIR` (by default, a local temporary
process-local directory allocated on first durable use and created securely
with owner-only permissions; use
`EPHEMERAL_SESSION_ID`, `EPHEMERAL_SOCKET_PATH`, or
`EPHEMERAL_EXECUTION_STATE_DIR` when state must survive a server restart; state files are also
owner-readable. `get_execution` exposes a human-readable summary plus structured
status, event history, metrics, and the first incomplete phase;
`get_execution_output` retrieves bounded chunks of persisted phase output after
a restart. The all-phase response shares its byte budget across phases; pass
`phase_name`, `offset`, and `max_bytes` to page through one large phase without
creating an oversized MCP response. `offset` requires `phase_name`. Current
records also return a per-phase `output_generation` token; pass that token with
the same `phase_name` and `next_offset` to bind a continuation to one attempt.
A retry replaces phase output and changes the token. The token also contains an
opaque phase identity, so a token submitted for a different phase is stale. A
continuation submitted with an old or cross-phase token returns
`stale_output_generation`, the current token, and `restart_offset: 0`; a
malformed token returns `invalid_output_generation`.
Legacy v1–v3 records may return `null` tokens until their next successful save
backfills continuity metadata. Offset-only clients remain compatible but should
check the token when output must come from one attempt.
The `capture_id` included with a phase result is a convenience reference into
the active engine's in-memory capture ring. Its `capture_session_id` identifies
the engine session, and `capture_available` is true only when that same session
still owns the capture. Legacy references without a session identifier are
reported unavailable; persisted phase output remains available through
`get_execution_output`.
If detailed execution metadata would exceed the 64 KiB tool-response budget,
the server returns a compact response that preserves the durable execution ID,
any stable `background_error_code`, and `response_truncated: true`.
`start_execution` and `resume_execution` return promptly after scheduling
work. Disconnecting the MCP caller detaches it from the durable execution;
`cancel_execution(execution_id)` requests intentional termination. A command
cancelled during a phase is checkpointed as `interrupted`, and existing
process cleanup and fencing rules determine whether it can be resumed safely.
Unexpected background task failures are exposed by `get_execution` in the
readable `background_error` field and stable `background_error_code` field,
even when normal phase handling could not checkpoint a terminal phase result.
Compact list summaries retain the stable code but may omit the readable
message; use `get_execution` to retrieve it.
Each server process's background manager admits at most eight active or queued
executions; this limit is process-local, not shared by every process using the
same state directory. `get_execution_capacity` reports the current process's
counts. The bounded output allowance is divided across the execution's phases,
so adding phases reduces the amount of output retained for each phase.
The state directory is checked for current-user ownership before use, and
directory metadata is synchronized after atomic record replacement so a
completed phase checkpoint survives normal host-crash recovery.

On restart, a phase left in `started` is recovered as `interrupted`. Recovery
pins descendant identities before signaling the persisted supervisor through a
pidfd, gives the supervisor a three-second SIGTERM window before SIGKILL, scans
for processes carrying the phase's durable launch marker, and terminates both
marked and pinned descendants, including descendants that escaped the original
process group or were observed later. It permits resume only after marker and
descendant cleanup succeeds and the original process group is confirmed absent;
if identity lookup, marker scanning, supervisor termination, descendant
cleanup, or group absence cannot be confirmed, the fence remains pending.
An unreadable process environment makes the marker scan inconclusive and keeps
recovery blocked, including when the process belongs to another user.
Linux process start and boot identities are revalidated while the pidfd is
pinned so a reused process ID is not signalled. The launch fence is written
before spawning, and older in-progress records without process identities
remain fence-pending. Resume and tool-based retirement are refused for these
records; use the manual recovery procedure below only after process absence is
confirmed. A `failed` or
`timed_out` phase is only retried with
`retry_failed=True`; a timed-out phase whose process-group cleanup is not
confirmed remains fence-pending and blocks retry. A safe phase recovered as
`interrupted` resumes on the normal resume call. Recovery is lazy: it runs when
a persisted record is loaded, not from a scan of the state directory. After an abrupt server kill,
leftover child processes can remain until a later record inspection triggers
recovery. Mark operations that can write, deploy, publish, or make
external requests with `side_effects: "unsafe"`; retrying an interrupted
unsafe phase also requires `confirm_unsafe=True`, or the explicit
`resume_policy: "allow-unsafe"` chosen when the execution was created. The
boolean compatibility alias `unsafe_side_effects: true` is normalized to
`side_effects: "unsafe"`; if both fields are supplied, they must agree. The
optional `idempotency_key` is persisted as an audit identifier, not as a
claim that the external system deduplicates requests. Keep the state directory
access-controlled because it contains the stored commands and bounded output.

Execution record schema v4 validates the record version and recovery-critical
fields before recovery can inspect or signal processes. Known v1, v2, and v3
records are normalized in memory through their compatibility adapters; reading
them does not rewrite their files. v4 adds the record-level `output_epoch` and
per-phase `output_generation` fields used to reject stale output continuations.
Legacy records expose `null` continuity metadata until their next successful
save backfills those fields. Unknown schema versions and malformed records stay on
disk and cannot be resumed. `get_execution` returns a read-only diagnostic
response with a bounded, sanitized record preview (`status` is
`unsupported_record` or `invalid_record`, with a stable `reason_code`). Command
and output fields are redacted; previews that cannot be safely parsed are
omitted so operators can inspect record metadata without exposing commands,
captured output, or triggering recovery. `list_executions` validates each
selected record and returns the same diagnostic for invalid or unsupported
records instead of presenting them as successful executions.

When recovery cannot confirm a process fence, `get_execution` and
`list_executions` include a `blocked_reason` with a stable code and operator
remedy on the phase; `get_execution` also includes it under `resume`. Codes
include `PROCESS_IDENTITY_INCOMPLETE`,
`PROCESS_STATE_UNVERIFIABLE`, `PROCESS_NOT_CONFIRMED_GONE`,
`PROCESS_CLEANUP_UNCONFIRMED`, `CLEANUP_HOOK_UNAVAILABLE`, and
`CLEANUP_HOOK_FAILED`. The matching phase event records the same code and
attempt number. A blocked reason does not make resume available; resolve the
reported process or cleanup condition and request recovery again.

Execution records are capped at 64 MiB, 64 phases, 32 attempts per phase, and
1,000 records per state directory; `list_executions` is paginated. The aggregate
state quota defaults to 4 GiB and is configurable with
`EPHEMERAL_EXECUTION_STATE_QUOTA_BYTES`. The default 128 MiB checkpoint reserve
is configurable with `EPHEMERAL_EXECUTION_CHECKPOINT_RESERVE_BYTES`; it must be
at least the 64 MiB per-record limit and smaller than the quota. Processes
sharing one state directory must use the same quota and reserve settings. Record and
summary JSON bytes, atomic-write temporary files (including crash leftovers), and
active phase reservations count toward the usable quota;
the configured reserve is excluded from committed data and provides allowance
for atomic file replacement. Before a phase starts, the server checks that the
filesystem currently has room for its bounded checkpoint reservation plus that
reserve. Capacity reports include filesystem free space, active and
fence-pending records, unpaired files, and stale checkpoint reservations. The
quota accounts for EB-managed files; unrelated processes can still consume
filesystem space after the check. The capacity scan is read-only and does not
attempt process recovery.

Use `get_execution_capacity` to inspect current use and headroom. To reclaim
space, first call `retire_executions(execution_ids)` and review each record's
eligibility and projected reclaimed bytes. The default is a read-only dry run.
For retirement, call it again with `dry_run: false` and an `archive_path` for a
new tar file outside the managed state directory. Its existing parent
directory must be current-user-owned and not group/world writable. The archive
is created with owner-only file permissions and synchronized before the source record and
summary pair are removed. Keep the archive in an access-controlled location;
it contains stored commands and bounded output. Active, started, and
fence-pending executions are refused. There is no automatic expiry. For a
fence-pending record or unreadable checkpoint reservation, use the manual
recovery procedure below. An
explicit `EPHEMERAL_EXECUTION_STATE_DIR` always selects the state directory.
Otherwise an explicit socket path identifies the derived state namespace,
followed by the session ID when no socket path is explicit. When neither
identity value is set, each server process receives a fresh private directory
that is removed during normal shutdown on POSIX platforms. Windows may retain
that temporary directory because secure owner-identity cleanup is not
available there.

### Manual recovery for blocked execution state

Use this procedure only when normal recovery cannot establish whether a
checkpointed process is gone, or when `get_execution_capacity` reports an
unreadable checkpoint reservation. Also use it when retirement reports a
pending-journal failure that normal retry cannot complete. `retire_executions`
intentionally refuses started and fence-pending records. If the process or its
process group cannot be confirmed absent, leave the record fenced and do not
remove its files.

1. Stop every EB server that uses the state directory, including service units,
   background instances, and clients that launched their own server. Verify
   each server process has exited and check the persisted process and process
   group identities against the host process table. Do not continue if any
   process may still be running.
2. Set `STATE_DIR` to the exact directory reported by
   `get_execution_capacity`. Choose a new, access-controlled `ARCHIVE_PATH`
   outside that directory, then create and verify a private archive of the
   whole state directory before changing any files:

   ```bash
   umask 077
   tar -C "$(dirname -- "$STATE_DIR")" -cf "$ARCHIVE_PATH" "$(basename -- "$STATE_DIR")"
   chmod 600 "$ARCHIVE_PATH"
   tar -tf "$ARCHIVE_PATH" >/dev/null
   ```

   Confirm the archive command succeeded and that the archive is outside the
   state directory. It contains stored commands and bounded output.
3. For a specific execution, compute the SHA-256 digest of its UTF-8 execution
   ID. Verify that both files in the intended record pair contain that exact
   execution ID before removing either the record pair or its reservation:

   ```bash
   EXECUTION_ID='the-execution-id'
   digest="$(printf '%s' "$EXECUTION_ID" | sha256sum | cut -d ' ' -f1)"
   python3 -c 'import json, sys; expected = sys.argv[1]; sys.exit(any(json.load(open(path)).get("execution_id") != expected for path in sys.argv[2:]))' \
     "$EXECUTION_ID" \
     "$STATE_DIR/$digest.json" \
     "$STATE_DIR/$digest.summary.json" \
     && rm -- "$STATE_DIR/$digest.json" \
          "$STATE_DIR/$digest.summary.json" \
     && rm -f -- "$STATE_DIR/.checkpoint-$digest.json"
   ```

   If the identity check fails or either record file is missing or unreadable,
   do not remove anything. For an unreadable reservation, derive its digest from
   the `.checkpoint-*.json` filename, verify the corresponding record pair as
   above, and remove only that reservation. Preserve every other record and
   reservation. After either removal, sync the state directory before restarting:

   ```bash
   sync -f "$STATE_DIR"
   ```

   A pending retirement is represented by `.retirement-$digest.json`. Read its
   `archive_path`, verify that archive with `tar -tf`, and retry
   `retire_executions` for the same execution ID. Journals written by the
   current release also record the archive digest, byte size, and member
   metadata; retries verify those values before cleanup. Legacy journals
   without that metadata are not eligible for automatic retry. If the archive
   is missing, restore it to the exact recorded path before retrying. If the
   journal is unreadable or corrupt, restore it from the state-directory
   backup. A journal may be removed only after the complete record and summary
   pair has been verified with the identity check above; after removing it,
   retire that pair to a new archive. If either pending-retirement path is
   unreadable, inspect it without following symlinks, restore the expected
   regular file from backup, or remove only a path confirmed to be accidental.
   Never remove a journal when the record pair is incomplete or unverified.
4. Restart the server with the same state directory and inspect
   `get_execution_capacity`. Confirm `invalid_reservation_count` is zero,
   `invalid_record_count` and unpaired counts are understood, and available
   quota matches the files that remain. Keep the archive until normal recovery
   and the next checkpoint have been verified.

### Durable record layout and format changes

Each execution ID's UTF-8 bytes are hashed with SHA-256 to name its durable
files. The versioned record is `<digest>.json`; its companion summary is
`<digest>.summary.json`; an active checkpoint reservation is
`.checkpoint-<digest>.json`. The record contains
phase state and bounded output, while the summary supports listing and capacity
reporting. Atomic checkpoint writes may also leave temporary files after a
crash; those files count toward the state quota.

Each phase's `events` array keeps ordered transition entries with `status`,
`timestamp`, and `attempt`; event-specific details carry relevant result,
error, or fence metadata.

The record schema version is separate from MCP response schema versions. The
current record reader normalizes known v1, v2, and v3 records into the current
v4 in-memory shape without rewriting their files. v4 adds the record-level
`output_epoch` and per-phase `output_generation`; the next successful save of a
legacy record backfills and persists one stable `output_epoch` with attempt
generations derived from each phase. Treat incompatible changes to stored fields or
their meaning as a record-schema change: increment the record version and
retain an explicit reader for older records that must remain resumable. If an
older version will no longer be supported, document that it will remain
read-only and cannot be resumed. Unknown record versions are not migrated
automatically.

Before deploying an incompatible record-format change, stop submitting work to
servers that share the state directory and let active phases finish. Inspect
the remaining records, then retire eligible completed or terminal records
through `retire_executions` with an archive outside that directory. For records
that must be retained, create and verify an access-controlled state-directory
archive using step 2 of the [manual recovery procedure](#manual-recovery-for-blocked-execution-state).
Resolve or preserve active and fence-pending records using the recovery
guidance above; retirement refuses them. If retained records must remain
resumable, the new release needs a compatible reader. Do not rely on an
automatic state migration.

If both `EPHEMERAL_SOCKET_PATH` and `EPHEMERAL_SESSION_ID` are set, this
precedence can select a different state directory than older versions. Startup
reports an existing session-derived directory and gives its path. To continue
using those records, set `EPHEMERAL_EXECUTION_STATE_DIR` to that exact path;
the server does not migrate records automatically.

Signal summaries recognize successful test-run markers and avoid treating
example error text inside a passing test run as an active failure while still
reporting explicit warnings. The complete captured output remains available
through search and slices. Approximate token counts are planning metrics based
on four UTF-8 bytes per token, not provider-reported usage.

Use `clear_captures("all")` between unrelated investigations when the active
buffer should be released immediately instead of waiting for LRU eviction.

## Agent-visible command and path guidance

MCP clients receive tool names, argument schemas, and tool descriptions; they
do not automatically read this document. The corresponding routing and path
validation reminders are therefore also kept in the `server.py` tool
docstrings and initialization instructions.

Choose command execution by expected duration as well as output. Use direct
command execution for small, bounded inspections. Use `execute_and_capture`
when a command is expected to finish within the current MCP client's tool-call
window and noisy, large, or uncertain output benefits from bounded capture and
later search. Use `start_execution` when a command may approach or exceed that
window, regardless of output size; a single command can be submitted as one
phase. Follow its ID with `get_execution` and retrieve bounded output with
`get_execution_output`. Use `capture_text` for output already held by the
caller and `capture_file` only after intentionally selecting and checking the
file.

`start_execution` requires Linux recovery support and admits at most eight
active or queued executions; `get_execution_capacity` reports current counts.
The default state directory is process-local. Configure
`EPHEMERAL_SESSION_ID`, `EPHEMERAL_SOCKET_PATH`, or
`EPHEMERAL_EXECUTION_STATE_DIR` when execution state must survive a server
restart.

This routing rule is advisory. The synthetic `benchmark_routing.py` harness
compares direct and captured execution for 16-line targeted output, 256-line
test-like output, and 2048-line build/log-like output. Use its median and p95
measurements to calibrate expectations for a deployment; do not treat them as
portable hard thresholds. Direct execution usually minimizes latency for small
bounded output, while capture trades some overhead for bounded context,
searchability, and exact follow-up retrieval.

Before repository-sensitive work, confirm the intended repository and working
directory, pass an explicit `cwd`, and resolve symlinks when path identity
matters. Remember that an omitted `cwd` inherits the server process directory.
Shell expansion and symlinks can target a different location than expected.
The MCP server bounds captured output but does not validate command intent,
filesystem safety, or path identity; the calling agent remains responsible for
those checks.

When those facts need a content-free diagnostic before execution, call
`preflight_command(command, cwd)`. It reports the resolved working directory,
symlink status and target, detectable local Git root, and first executable-token
resolution. For a bare executable token, relative and empty `PATH` entries are
resolved from that working directory, while absolute entries keep their usual
meaning. It never runs the requested command and does not expose captured
output or environment data. A result marked unavailable means the check could
not be established; it is not a safety approval. Shell expansion, aliases,
pipelines, redirections, environment changes, and arbitrary shell logic remain
outside preflight’s scope.

### Socket startup lifecycle

The server treats the Unix socket as part of the normal server lifecycle. On
startup, the socket moves from `starting` to `ready` only after the listener
has bound successfully. If probing, cleanup, binding, or permission checks
fail, the socket enters `failed` and the module entrypoint exits instead of
starting an apparently healthy stdio MCP session. The failure includes only an
error class and message; captured content and command arguments are never
included.

Importing the `server` module does not start or probe the socket. The normal
module entrypoint calls `start_socket_server()` explicitly before waiting for
readiness. Embedders that need the CLI socket can call that function during
their own initialization; imports and package smoke tests can safely use the
MCP tools without creating a Unix-socket side effect.
CLI socket requests and responses use a versioned fixed-width length prefix;
the server rejects unsupported versions, truncated frames, and payloads above
the configured limit before decoding or ingesting them.

Set `EPHEMERAL_SOCKET_STARTUP_TIMEOUT_SECONDS` to control how long the
entrypoint waits for the background listener to report readiness. The default
is five seconds. Tests and embedders that intentionally disable the listener
with `EPHEMERAL_DISABLE_SOCKET_SERVER=1` report `disabled` and do not apply
the startup gate. `get_runtime_diagnostics()` reports the current socket
lifecycle and any startup failure.

## Field-observation checklist

When investigating behavior from a real MCP session, collect operational
metadata rather than captured command content. This keeps reports useful while
avoiding accidental disclosure of source code, logs, credentials, or other
sensitive data.

The privacy model is local and opt-in: `EPHEMERAL_METRICS=1` enables
measurements in the current process, but the server does not transmit them.
MCP requests are attributed to their transport session using a server-generated
opaque ID; each session gets separate coverage, funnel, byte, and per-tool
counters. The process scope remains an aggregate fallback for direct calls and
persisted snapshots. Metrics and runtime logs are metadata-only by default.
They may include counts, durations, sizes, IDs, limits, and error classes, but
must not include captured content, command arguments, labels, query text,
credentials, or session ID values. Keep this boundary when adding integrations
or preparing a report. Scope state is bounded to the most recent 128 process or
client scopes; an inactive client scope can be evicted and starts a fresh
measurement window if that client later returns.

When enabled, each snapshot includes `interface_coverage`: the number and
percentage of the 22 exposed MCP tools called during the process lifetime or
active MCP session, depending on the `scope` field, and the complete list of
tools not called. MCP session snapshots report an opaque `attribution.id`; the
process scope is aggregate and does not identify which client made a call. The
available-tool inventory comes from the same registration path used to expose
the MCP tools. The snapshot also includes `by_category`, which groups the same
`used`, `available`, `percentage`, and `unused_tools` fields by each tool's
primary capability category. Category coverage is descriptive and is not a
requirement that clients use every category.

Use `get_usage_metrics()` when a client needs the same content-free metrics as
versioned JSON rather than embedded JSON inside diagnostic text. The endpoint
returns schema version 2 and a `snapshot_token`. Pass that token as the
optional `since` argument to request a non-resetting task-window delta. The
response's `window.status` is `ok` for valid data, including a valid window
with zero activity, and `unavailable` for an invalid, expired, or pre-restart
token. The token history is bounded in memory, so callers should retain the
most recent token they intend to use. Tokens are bound to the active metrics
scope: a different MCP session or a new server process cannot resolve them.
Non-additive `max_duration_ms` remains the scope-lifetime maximum in delta tool
records; additive counters, durations, events, bytes, and interface coverage
are window-scoped.
Calls that are still in flight at a task-window boundary are attributed
wholly to the following window. Therefore the `get_usage_metrics()` request
that produces a delta is excluded from that returned delta and appears in the
next one. This keeps tool counters, response bytes, and coverage coherent
without changing cumulative diagnostic snapshots.

The `workflow_effectiveness` fields are derived from the same raw counters
and preserve those raw counters in the response. `capture_to_search_rate` is
`capture_to_search / searches`, `search_to_retrieval_rate` is
`search_to_retrieval / retrievals`, `empty_search_rate` is
`empty_searches / searches`, and `successful_call_rate` is
`successes / (successes + failures)`. `response_bytes_per_captured_byte`,
`search_response_reduction`, and `retrieval_response_reduction` use
`capture_input_bytes` as their denominator or baseline; the reduction metrics
also require at least one corresponding search or retrieval operation. A zero
denominator or absent operation produces `status: "unavailable"` and a null
value. Repeated searches or
retrievals are operation counts rather than unique transitions, so these are
descriptive operational signals, not task success or answer-quality scores.

Per-tool records also include bounded `latency_ms` distributions. Latencies
are measured around the MCP tool invocation in milliseconds, including server
work performed by that tool. The histogram has fixed upper-bound buckets at
1, 5, 10, 25, 50, 100, 250, 500, 1,000, 2,500, 5,000, 10,000, 30,000, and
60,000 ms, followed by an overflow bucket. `p50`, `p95`, and `p99` use the
nearest-rank definition and report the upper bound of the selected bucket;
they are estimates rather than raw-sample percentiles. A percentile in the
overflow bucket is `null`; inspect `overflow_count` to distinguish that case
from no calls. Histogram bucket counts are additive, so the same semantics
apply to task-window deltas.

Failed calls are counted in the zero-filled `failure_categories` map under
`validation`, `timeout`, `socket`, `embedding`, `eviction`, or `other`.
Classification uses only bounded operational type/status signals and never
includes exception messages, commands, paths, queries, capture identifiers,
or captured content. `validation` represents caller or request misuse;
`timeout`, `socket`, `embedding`, and `eviction` identify the corresponding
operational failure family; `other` is the fallback for failures that cannot
be classified safely. A valid non-error response that reports a timed-out
bounded command is counted as a timeout failure.
Schema-invalid MCP arguments are measured before the tool function executes,
so they contribute to the tool's validation failures, latency, and completed
call rate without exposing validation details.

The `semantic_index` metrics section separates background `prefetch` work from
search-triggered `on_demand` work. Each source reports queued, completed,
failed, cancelled, evicted, and cleared jobs, indexed chunk totals, and bounded
queue-wait and indexing-duration distributions. Queue wait ends when embedding
starts; indexing duration ends when the job publishes or fails. The `search`
subsection counts hybrid responses returned while indexing was pending and
semantic searches that used lexical fallback. These counters are content-free,
and `throughput` derives indexed chunks per indexing second. Additive task-window
deltas and explicit unavailable statuses for zero denominators make these useful
for distinguishing host indexing cost from repeated searches arriving before
prefetch completes.

Record the following before changing configuration:

- ephbuf version or commit, Python version, operating system, and installation
  method
- whether the server is running in a single session or alongside other
  sessions
- effective socket configuration, including whether
  `EPHEMERAL_SESSION_ID` or `EPHEMERAL_SOCKET_PATH` is set
- embedding model and cache configuration, without including cache contents
- buffer configuration: maximum captures, byte limit, and observed eviction
  behavior

For the behavior being investigated, record:

- the operation involved (`execute_and_capture`, `capture_text`, search, or
  another tool)
- approximate startup, first-capture, and subsequent-operation latency when
  relevant
- whether the issue is reproducible, and the smallest safe reproduction
- expected behavior versus observed behavior
- timeout, readiness, socket, embedding, cleanup, or eviction symptoms

Use `get_runtime_diagnostics()` for a content-free report of the running
version, Python/platform details, uptime, socket and durable-state paths,
identity sources, durability, active log file and level, buffer limits,
embedding readiness, process memory, and the typed startup settings snapshot.
The snapshot reports accepted values, their environment/default/derived
origins, validation status, and fallback behavior. Invalid numeric and
boolean settings warn and use their defaults; empty optional values remain
unset. The runtime lexical-index budget permission is re-read from the
environment for each adjustment request; diagnostics report the context
startup snapshot. Other process settings are fixed at process startup, while
embedded contexts keep their own settings snapshot. Diagnostics
include a short session fingerprint instead of the raw session ID. The report
also indicates when file logging is not configured or when its configured
path could not be opened. Use
`get_buffer_stats` and `get_capture_summary` for more focused aggregate
diagnostics. The runtime report is opt-in and does not include captured text,
labels, command arguments, or the session ID value.
For local workflow measurement, set `EPHEMERAL_METRICS=1` before starting the
server. This keeps aggregate per-tool counters and timers in process memory and
adds capture-to-search, search-to-retrieval, empty-search, eviction, and
cleanup counts to `get_runtime_diagnostics()` and `get_buffer_stats()`. Metrics
are disabled by default, never leave the process, and contain no captured
content, labels, commands, or queries. Event keys are stable and zero-filled;
capture correlation state is bounded by the active capture lifecycle and is
released on eviction or cleanup. Treat the counters as operational signals
rather than measures of task success; task completion and agent usefulness
require an external, privacy-reviewed evaluation.
When the server is launched directly from a checkout, its reported version is
read from that checkout's `pyproject.toml`; installed distributions use their
package metadata. Restarting a checkout-launched server therefore picks up a
version change without reinstalling the package.
When command output is needed, provide only a sanitized excerpt or line range;
do not attach an entire capture by default. Remove credentials, tokens,
private paths, source code, and user data before sharing diagnostics. A useful
report should be actionable without requiring access to the original capture.

## Interpreting effectiveness

Operational metrics describe service behavior: whether calls succeeded, how
many captures/searches/retrievals occurred, whether searches were empty, and
how much local time or memory the server used. They do not prove that a search
was relevant or that an agent completed its task.

Task-level effectiveness requires an evaluation that defines the task's
expected signal and completion criteria. The repository's effectiveness
benchmarks are server-side evaluations over deterministic synthetic fixtures;
they do not invoke a model, measure answer quality, or establish real-agent
performance. In particular:

- `success` means the expected fixture marker was found in the final retrieved
  result.
- `search_useful` means a search result contained that marker.
- byte reductions describe the MCP data path, not tokens saved or end-to-end
  latency.
- local timing covers capture, indexing, search, and retrieval only.

The separate `benchmark_relevance.py` harness evaluates retrieval quality for
BM25, semantic, and hybrid search against synthetic evidence ranges. Each query
has four competing semantic windows, and scoring checks the matched line range
rather than surrounding context. It reports hit@1, hit@k, and mean reciprocal
rank (MRR). These are retrieval metrics only: they do not measure agent answer
quality, token usage, or performance on arbitrary repositories. Run it with
deterministic test embeddings and compare it with the checked-in baseline:

```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_relevance \
  --baseline benchmarks/data/benchmark_relevance_baseline.json \
  --fail-on-regression --output search-relevance.json
```

The baseline is compact and versioned: it stores aggregate scores, query
counts, fixture/schema versions, embedding mode, and per-metric tolerances.
Tolerances must be finite and nonnegative. A baseline update is a deliberate
repository change and should explain the fixture or intended-behavior change in
review. Never add captures, raw command
output, or user queries to the baseline. CI retains relevance, latency, and
effectiveness JSON outputs as machine-readable artifacts; timing artifacts are
diagnostic and are not exact cross-run gates.

The separate `benchmark_agent_ab.py` harness defines the protocol for a real
agent-level A/B evaluation. Generate its counterbalanced schedule, run matched
`control` and `mcp` tasks through an external adapter, then analyze a
metadata-only records envelope:

```bash
.venv/bin/python -m benchmarks.benchmark_agent_ab \
  --schedule-output agent-ab-schedule.json --repetitions 5 --seed 20260909
.venv/bin/python -m benchmarks.benchmark_agent_ab \
  --records agent-ab-records.json --output agent-ab-summary.json
```

The protocol requires non-secret identifiers for model configuration,
repository fixture, environment, reset policy, and adapter. Each run records
only task outcome and resource metadata. The analyzer validates pairing and
reports aggregate completion/retrieval and per-criterion outcomes, cost
metrics, paired deltas, and uncertainty. It does not invoke a model or collect
telemetry. Keep records and captures out of the repository and perform a
privacy review before sharing the aggregate summary.

For Codex CLI experiments, use `run_codex_agent_ab.py` as the external
adapter. It accepts a private task manifest, creates a fresh fixture copy per
scheduled run, invokes `codex --profile PROFILE exec`, disables MCP servers
inherited from the base and selected profile for both arms, and enables only
`ephemeral-buffer` for `mcp` runs. Control runs have no MCP server. The adapter
records this policy in protocol metadata and writes metadata-only records; a
run created under the earlier policy cannot be resumed. It
does not write transcripts or raw command output to the records file. Its
`context_bytes_proxy` field is an observable prompt/event-envelope proxy, not a
provider-reported model-context measurement.
If the fixture does not contain the application package, point the runner at
the source checkout's package with `--mcp-module ephemeral_buffer_mcp.server`
and `--mcp-python-path /absolute/path/to/checkout/src`.
Records schema version 7 adds `criterion_passes`, an ordered list of booleans
for the required answer phrases in each task. The one-based criterion indexes
in summaries are scoped to the task ID and fixture version. Phrase text and
final answers are not stored. An empty or refused answer fails every phrase;
`task_success` remains false unless the run is eligible and every phrase passes.
The existing `completed` field means the Codex invocation exited successfully
and is reported separately from task success. Version 6 adds the objective
`task_success` score. Version 5 records include data-path byte counters for
capture input, retained and original bytes, tool/search/retrieval responses,
and socket requests and responses. Version 4 records include exit code,
failure reason, MCP-specific tool-call counts, optional provider-reported
input/output token counts and samples, and the prompt/output components of the
context proxy. Version 8 adds ordered `criterion_search_response_hits` and
`criterion_slice_response_hits` booleans for MCP runs, along with successful
response counts for `search_capture` and `get_capture_slice`. A hit means the
criterion phrase appeared in at least one successful response from that tool
during the run. Control vectors are null because MCP responses do not apply.
The runner scores returned text in memory and stores only booleans and counts;
it does not persist tool-response text. Per-task, per-criterion exposure rates
and source-specific successful-response counts are included in summary schema
version 2. Summary schema version 3 adds per-task objective success rates and
paired MCP-minus-control task-success deltas with 95% confidence intervals. It
also cross-tabulates each criterion's answer pass/fail against three MCP
response states for each source: phrase matched, successful response without a
phrase match, and no successful response. Phrase matching case-folds text,
normalizes whitespace, and checks phrase boundaries. No successful response
does not establish whether the tool was called, and phrase absence does not
establish semantic irrelevance. The analyzer reads records from versions 1 through 15; a missing
version field is treated as version 1. Data-path and provider metrics absent
from older records are reported as unavailable, not zero. Criterion-level
scores are unavailable for versions 1 through 6; task-success and affirmative
retrieval rates are unavailable for versions 1 through 5 and are never
inferred from a zero exit code or the prior marker-only score. The summary
reports per-criterion pass counts/rates by mode and paired MCP-minus-control
deltas without including phrase or answer content. Response-exposure metrics
are unavailable for records from versions 1 through 7. Older summaries may not
contain per-task success or response/outcome cross-tabs and display those fields
as unavailable.
The aggregate summary reports usage sample counts, monotonicity observations,
and first-to-last deltas. A monotonic sequence is not treated as proof of
cumulative accounting; use a controlled calibration matrix to establish the
provider semantics.

Issue #92's deterministic fixture generator is
`benchmark_agent_ab_fixtures.py`. Generate its synthetic fixture and private
run manifest before an experiment:

```bash
.venv/bin/python -m benchmarks.benchmark_agent_ab_fixtures \
  --fixture-output /tmp/agent-ab-fixture \
  --manifest-output /tmp/agent-ab-tasks.json
```

It emits large test/build output only when a task runs, includes a small
targeted-output control, and defines deterministic required answer phrases for
each task. A task succeeds only when its final answer contains every required
phrase and is not a refusal. A refusal that repeats the marker does not count
as successful retrieval; successful command or MCP result content can still
establish retrieval independently.
Keep generated fixtures, manifests, records, and captures outside the
repository unless they have passed a separate privacy review.

Repeat the complete synthetic five-repetition Codex run with:

```bash
AGENT_AB_CODEX_PROFILE=self-hosted \
AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key \
AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY \
CODEX_HOME=/path/to/writable-codex-home \
  ./benchmarks/run_agent_ab_experiment.sh
```

The script validates the selected profile and key file, creates a unique run directory under
`TMPDIR` (or `/tmp` when unset), executes paired control and MCP sessions, and
writes metadata records, an aggregate summary, `records.result.json` and
`summary.result.json` workload result documents, and content-free lifecycle
logs there. Set `AGENT_AB_RUN_DIR` to choose another output directory, and
`AGENT_AB_EXPERIMENT` and `AGENT_AB_VARIANT` to tag the result documents with
an experiment group and variant so a series of runs can be listed and
compared by group. Use the lower-level runner commands for privacy-reviewed
repository fixtures.

The repeatable script enables `--require-mcp-calls`, so a run that completes
without any MCP tool call is recorded as `mcp_not_used` rather than being
accepted as MCP evidence.

For issue #93, create a checked-in aggregate baseline only from a reviewed
agent A/B summary:

```bash
.venv/bin/python -m benchmarks.benchmark_agent_ab_baseline \
  --summary /tmp/agent-ab-summary.json \
  --create-baseline \
  --output benchmarks/data/benchmark_agent_ab_baseline.json
```

Compare later summaries with `--baseline` and `--fail-on-regression`. The
baseline compares objective task success and affirmative retrieval as primary
gated outcomes, invocation completion separately, latency and context/token
metrics with tolerances, and MCP/tool usage as reported observations. The
checked-in task fixture v1 baseline predates objective scoring, so its
task-success and retrieval values are unavailable; regenerate it from a
reviewed fixture-v5/rubric-v6 experiment before using those outcome gates. Tolerances must be
finite and nonnegative. Missing provider telemetry is unavailable rather than
zero.
Do not make live Codex calls part of required pull-request CI; run this manual
workflow or an explicitly scheduled experiment after privacy review.

The accepted provisional routing guidance from the agent-level evaluation is to
prefer MCP for large noisy output and follow-up retrieval, while preferring
direct execution for small targeted inspections. This is guidance, not a
universal default or a set of hard numeric thresholds. The repository-shaped
evaluation profile is synthetic and should not be treated as representative of
every production repository. Provider-reported token deltas remain diagnostic
until a controlled calibration matrix distinguishes cumulative from per-turn
usage samples.

Example:

```bash
export CODEX_HOME=/path/to/writable-codex-home
export AGENT_AB_CODEX_PROFILE=self-hosted
export AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key
export AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY
.venv/bin/python -m benchmarks.codex_profile
.venv/bin/python -m benchmarks.run_codex_agent_ab \
  --schedule agent-ab-schedule.json \
  --tasks /path/to/private-agent-tasks.json \
  --repository /path/to/privacy-reviewed-fixture \
  --output /tmp/agent-ab-records.json
```

Generate `agent-ab-schedule.json` with the same profile identity using
`benchmarks.benchmark_agent_ab --codex-profile-json` so a profile change
invalidates schedule reuse and powered-run resume.

If the MCP arm is expected to call the configured server, add
`--allow-mcp-approvals`. The adapter then uses Codex automatic review and a
`workspace-write` sandbox for MCP runs so approval policy does not silently
force a shell fallback. Use this only with a disposable, privacy-reviewed
fixture; control runs retain the read-only sandbox without MCP approval routing.

Use a synthetic or privacy-reviewed fixture and do not commit the task
manifest, records, captures, or Codex transcripts.

For a reproducible local report, run the benchmark with a fixed seed and keep
the JSON output:

```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_effectiveness \
  --ab-runs 5 --seed 20260907 --output benchmark-effectiveness-ab.json
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_effectiveness \
  --consolidation-runs 5 --seed 20260907 \
  --output benchmark-effectiveness-consolidation.json
```

Report the evaluation name, seed, repetitions, scenario count, success rate,
useful-search rate, byte measurements, and timing scope. Pair those results
with `get_runtime_diagnostics()` or `get_buffer_stats()` when investigating a
real session, and sanitize all shared output. Never include an entire capture
or raw query merely to make a report reproducible; provide the smallest safe
excerpt or line range only when it is necessary.

## Consuming workload results

Benchmarks, evaluations, and the Codex A/B runner emit a common
`coding-agent-workload-result` document with `--result PATH` (see
[Machine-readable workload results](docs/workload-results.md#machine-readable-workload-results)).
Comparison tooling, regression checks, and dashboards should read that
document instead of producer-specific records:

- Validate first. `python -m benchmarks.workload_results result.json` rejects documents
  that do not match the format; refuse to compare an invalid or differently
  versioned document rather than guessing at its contents. The JSON Schema in
  `benchmarks/schemas/workload_result.schema.json` checks the same structure, including the unit
  pinned to each canonical measurement name, but it cannot enforce unique run
  ids beyond rejecting identical runs, so a schema-only consumer must check
  ids itself before matching runs. The fixed result structure is closed:
  adding a field to the envelope, workload descriptor, run, measurement, phase,
  or experiment record requires a `format_version` change because strict
  readers reject unknown fields. Changes to the type or meaning of declared
  fields also require a version change. Readers refuse versions they do not
  support. Additive entries in the open data maps are compatible within the
  existing version: `workload.parameters`, `environment` (including
  `environment.tool`), workload and run measurement maps, run `labels`,
  `experiment.metadata`, and producer-owned `details`. Consumers should treat
  unrecognized entries in those maps as opaque data.
- Compare like with like. Two results are comparable when `workload.name` and
  `format_version` match; then match runs by `id` and measurements by name and
  statistic (`median` against `median`, never `median` against `mean`).
  Report differences in `workload.parameters` and `environment` (host,
  CPU count, tool version, source revision) alongside any delta so the
  reader can see whether a change is a regression or a different setup.
- Treat `null` as missing. A statistic of `null`, a measurement with
  `samples: 0`, or a name present in only one document means the metric was
  unavailable; report it as incomparable instead of computing a delta. Tokens
  are the usual example: server-side harnesses report `estimated_tokens` as
  unavailable or as a labelled byte proxy, while agent runs report
  provider-counted `input_tokens` and `output_tokens`.
- Respect status. `status` is `success` only when every run succeeded;
  `partial`, `failure`, `timeout`, and `error` runs stay in the document with
  their `errors`. A regression check should fail on a non-success status
  before it looks at numbers, and a comparison should show success rates
  next to cost metrics rather than averaging over failed runs silently.
- Use phases for attribution. `phases` is an ordered timeline in seconds;
  compare it phase by phase to see where time moved, and use run-level
  `wall_time_seconds` for the headline number.
- Ignore `details` unless you are the producer. It is the native record and
  may change shape with `workload.producer_schema_version`.
- Organise by experiment, not by file name. The optional `experiment` block
  (`group` plus flat `metadata`) says which study a document belongs to and
  what varied; `list_workload_results.py` filters by `--group` and `--where
  KEY=VALUE`, and `compare_workload_results.py` accepts `DIR@GROUP` and
  `DIR@GROUP,KEY=VALUE` references (see
  [Organizing experiments](docs/workload-results.md#organizing-experiments)).
  Consumers must accept documents without the block and
  metadata without a group, and must never match an absent metadata key,
  even against `null`. Order the documents of a group by `started_at`
  metadata (an ISO 8601 timestamp with a UTC offset, validated by the format)
  and fall back to `environment.recorded_at`, comparing instants rather than
  strings.
- Treat metadata as identifiers. Values are scalars of at most 256
  characters, keys that name credentials always hold `[redacted]`, and a
  producer's `--redact KEY` masks any other value; a consumer that publishes
  a listing should offer the same (`list_workload_results.py --redact KEY`).

`compare_workload_results.py` applies these rules (see
[Comparing workload results](docs/workload-results.md#comparing-workload-results)).
It refuses invalid documents and mismatched workload names, pairs runs by `id`,
compares each statistic only with the same
statistic, lists missing and incompatible metrics instead of skipping them,
and prints the parameter and environment differences next to the deltas.

### Regression checks

Keep a baseline result per workload and host class (results from different
hosts are different setups, not regressions), regenerate it deliberately when
the workload or its parameters change, and gate on the headline metrics with a
tolerance wide enough for run-to-run noise on that host. Recording the
baseline and each candidate with `--experiment GROUP --metadata
environment=HOST_CLASS` lets `list_workload_results.py --group GROUP` show the
series and `DIR@GROUP,variant=baseline` name the baseline without a fixed
path:

```bash
.venv/bin/python -m benchmarks.compare_workload_results baseline.result.json candidate.result.json \
  --metric wall_time_seconds --statistic median --tolerance 25 --check \
  --output comparison.json
```

`--check` exits with status 2 when any compared metric regressed by more than
the tolerance or when either document has a non-success `status` (a document
narrowed with `PATH#RUN_ID` or `--select` is judged by its selected runs, so a
failure elsewhere in the file does not fail the check); invalid or
incomparable input exits with status 1. With `--check`, a `--select` filter
that selects no runs or a `--metric` filter that selects no measurements fails
the check. The JSON written by `--output` is a
`coding-agent-workload-comparison` document that records the options, every
document's workload block and environment, and each entry's outcome, so a
failed check can be reviewed without rerunning the workload. Missing metrics
and missing runs never fail the check on their own; inspect the `missing`
count in the summary when a producer stops reporting something.

Result documents contain workload parameters and host details but never
captured content, prompts, or user data; review any wrapper or attached
`details` block before sharing, as with every other benchmark output. A
comparison document embeds the same metadata and follows the same rule.

## Operational logging

Runtime events are emitted as one privacy-safe JSON object per stderr line and,
when `EPHEMERAL_LOG_FILE` is set, to that file. Direct server launches default
to warnings and errors; the session launchers default to `INFO`, which includes
normal embedding readiness, capture eviction, and process lifecycle events.
Log files are opened without following symlinks and use owner-only `0600`
permissions. If the configured path is unsafe or cannot be opened, file logging
is skipped and events remain available on stderr; runtime diagnostics report
the file as unavailable.
Exception records are sanitized at the shared logging formatter used by worker
and server logs. By default they contain the safe event name `exception`, the
exception class, bounded frame metadata (file basename, function, and line),
and a correlation ID. They omit exception messages, interpolation arguments,
structured fields, source lines, and local values.

For a temporary investigation, set `EPHEMERAL_LOG_DIAGNOSTICS=traceback` before
starting the server and configure `EPHEMERAL_LOG_FILE`. This adds full traceback
text, including exception messages, only to the securely opened owner-only
`0600` log file; stderr remains sanitized. The setting has no effect if the
private file cannot be opened. Treat this file as sensitive diagnostic data,
review it before sharing, and restart the server without this setting when the
investigation ends.

MCP tool lifecycle events include only a local call ID, tool name, duration,
success state, error class, stable error code, result status, public argument
names and types, and booleans showing whether capture-ID or cursor arguments
were supplied; captured content, labels, query text, command text, argument
values, and secrets are not logged. A start event without a matching completion
or failure event identifies a stalled tool/session boundary.
For the Codex A/B adapter, pass `--diagnostic-log-dir /path/to/logs` to write
one content-free lifecycle log per MCP run. Keep this directory outside the
repository and review it as diagnostic data.

Important events include command timeouts and termination, rejected capture or
socket payload limits, embedding load failures, capture eviction, storage
cleanup failures, and socket conflicts. Treat repeated cleanup, readiness, or
socket events as an investigation signal and pair them with the runtime
diagnostics report.

## Release verification

Releases are distributed as GitHub Actions artifacts and, once the trusted
publishers are configured, PyPI distributions.

### Dependency and SDK compatibility audit

Before a release, run the metadata-only dependency audit:

```bash
python scripts/dependency_audit.py --metadata-only
```

This check parses runtime imports, maps them to declared dependencies in
`pyproject.toml`, and fails on an undeclared direct import. It does not
validate package versions. `scripts/release_checks.py` enforces the exact base
runtime dependency list, including the intentional `urllib3>=2.8.0`
transitive security floor. The
`mcp-sdk-compatibility` workflow tests both the pinned runtime SDK and the
newest supported `2.x` release on Python 3.11 and 3.12; do not relax the runtime
pin until all four matrix lanes pass.

Before cutting a release, collect the benchmark and agent A/B bundle against
the previous release from a clean candidate checkout:

```bash
git fetch --tags
AGENT_AB_CODEX_PROFILE=self-hosted \
  AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key \
  AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY \
CODEX_HOME=/path/to/writable-codex-home \
  ./scripts/collect-release-benchmarks.sh \
  --baseline-ref "$(git describe --tags --abbrev=0 HEAD)"
```

The runner creates a temporary worktree at the baseline ref, runs every
available benchmark on both revisions, compares their workload-result files,
and runs the same synthetic agent A/B schedule against each revision (five
exploratory repetitions per task and mode by default, in one shot). General
benchmark sampling defaults to five, while semantic prefetch uses six even
samples to balance direction order. The A/B default does not carry the powered
design's statistical guarantee. Pass
`--agent-ab-powered` to use the staged powered design; it cannot be combined
with `--repetitions` or `--agent-ab-repetitions`. The current powered design
uses 1,419 repetitions per task and mode, so it requires substantially more
Codex calls. It uses deterministic test embeddings for synthetic
retrieval and effectiveness checks, and the configured ONNX model for
performance, indexing, memory, and warm-up measurements. Agent A/B runs make
live Codex CLI calls with the selected profile and its API-key environment
variable. The default output directory is
under `/tmp`; `manifest.json` records the revisions, run settings, Python and
platform details, artifact paths, and command status counts. `REPORT.md`,
`STATUS.tsv`, native measurements, common result files, comparison reports,
and logs are collected alongside it. A benchmark absent from the baseline is
recorded as skipped. A cross-release semantic-prefetch comparison with an
incompatible methodology version is also skipped, while each revision's
prefetch-policy comparison remains available. Keep the generated bundle
outside the repository.
For each `agent-ab/<revision>` directory, release collection retains
content-free lifecycle logs under `agent-ab/<revision>/lifecycle` and
automatically enables raw stdout/stderr traces for unsuccessful invocations
under `agent-ab/<revision>/failure-traces`. Those raw traces may contain
private prompts and tool output; privacy-review or remove them before sharing
the bundle or retaining it beyond diagnosis. Direct
`run_codex_agent_ab.py` invocations still opt into those traces with
`--failure-artifacts-dir`.
For every revision with records, collection also emits
`failure-analysis.json` and `failure-analysis.result.json`. These documents are
privacy-safe timeout and validation summaries; they do not replace the raw
trace privacy review. To compare a replay with an earlier timeout cluster, run
`python -m benchmarks.analyze_agent_failures` with `--records`,
`--lifecycle-dir`, `--failure-traces-dir`, and
`--timeout-source-records`. Keep the default 900-second agent timeout unless a
direct recurrence is classified as `budget-limited`.
Validation grouping uses validation-category lifecycle events when they are
available and falls back to the records envelope only when no such event is
present. `mcp_tool_result_failed` may report either `result` or `exception`
as its failure kind; both are valid, and exception-kind input-schema failures
must remain in the validation summaries.

Each local benchmark is bounded by `--benchmark-timeout` (3600 seconds by
default). On timeout, the runner sends SIGTERM to the benchmark process group,
waits up to five seconds, then sends SIGKILL to any remaining group members.
The command is recorded as failed with exit code 124 when cleanup is confirmed,
or 125 when cleanup cannot be confirmed; collection continues with later
benchmarks. Agent A/B tasks keep their separate per-task
`--agent-timeout` (900 seconds by default).

To run a one-shot exploratory agent A/B comparison with a custom count without
rerunning local benchmarks, add `--agent-ab-repetitions N --agent-ab-only`.
The A/B-specific count takes precedence over `--repetitions`; an explicit
generic `--repetitions` supplies the A/B count when the A/B-specific option is
omitted. Both options produce exploratory results, even at or above the powered
count. The selected Codex profile, seed, and one shared counterbalanced schedule are
used across control and MCP runs on both revisions. For example,
`--agent-ab-repetitions 20` produces 20 scheduled repetitions per task and mode
on each revision. The report shows
per-criterion final-answer rates and paired deltas, plus whether each required
phrase appeared in any successful `search_capture` or `get_capture_slice`
response. Those exposure measurements help distinguish missing retrieval
content from details that were returned but absent from the final answer.

1. Update the matching version in `pyproject.toml`,
   `packaging/full/pyproject.toml`, and `packaging/lexical/pyproject.toml`, and
   add release notes to `CHANGELOG.md`.
2. Run the focused and end-to-end test suites locally.
3. Replace the matching `Unreleased` changelog heading with release notes under
   a heading in the exact form `## X.Y.Z - YYYY-MM-DD`; the date must be a real
   calendar date. Then create and push an annotated `vX.Y.Z` tag from `main`. The tag
   must match the project version exactly and point to a commit contained in
   the default branch.
4. Wait for the tagged release workflow and all three PyPI publishing jobs to
   finish. The core package publishes first; the full and lexical packages
   depend on that matching core version.
5. Review the automatically created GitHub Release. It contains the wheel,
   source distribution, `SHA256SUMS`, release notes from `CHANGELOG.md`, and a
   link to the workflow run containing the provenance attestation.
6. Verify the checksums from the directory containing the distributions:

   ```bash
   sha256sum --check SHA256SUMS
   ```

7. Inspect both install modes from the built distributions before distributing
   them:

   ```bash
   python -m venv /tmp/ephbuf-release-check
   /tmp/ephbuf-release-check/bin/python -m pip install --find-links dist dist/ephemeral_buffer_mcp-*.whl
   /tmp/ephbuf-release-check/bin/ephbuf --help
   python -m venv /tmp/ephbuf-lexical-release-check
   /tmp/ephbuf-lexical-release-check/bin/python -m pip install --find-links dist dist/ephemeral_buffer_mcp_lexical-*.whl
   /tmp/ephbuf-lexical-release-check/bin/python scripts/installed_lexical_package_smoke.py
   ```

8. Confirm all three packages are available from PyPI and their published
   metadata and files match the verified workflow artifacts. Existing users
   upgrading from the pre-split package must uninstall it once before installing
   the new full distribution; lexical-only deployments should use a clean
   virtual environment to avoid retaining semantic dependencies.

The release workflow also checks tag format, package/changelog consistency
(including the exact dated heading format `## X.Y.Z - YYYY-MM-DD`),
clean source state, and tag ancestry before building. GitHub Release creation
must succeed before any PyPI publishing job is allowed to run. Treat a failed
check, checksum mismatch, missing release asset, or missing attestation as a
release blocker.

### PyPI trusted publishing setup

Configure one GitHub Actions trusted publisher for each distribution. All
three existing publishers are active after the successful `v0.13.0` release.
For any future package, configure its pending publisher from the PyPI
account-level **Publishing** page before the first upload; that form includes
the new PyPI project name.

Use these values, with a distinct GitHub environment for each project:

| PyPI project | Environment |
| --- | --- |
| `ephemeral-buffer-mcp` | `pypi` |
| `ephemeral-buffer-mcp-core` | `pypi-core` |
| `ephemeral-buffer-mcp-lexical` | `pypi-lexical` |

For all three publishers, set Owner to `k-rister`, Repository to
`ephemeral-buffer-mcp`, and Workflow to `release.yml`. The Environment value
must match the `environment.name` in the corresponding release job. This is
the same name on both sides: PyPI uses it to match the workflow's OIDC identity,
while GitHub Environments provide optional deployment controls such as
approvals and branch restrictions. GitHub creates an environment automatically
the first time a workflow references a name that does not exist yet. Create it
under repository Settings → Environments only if you want to configure those
controls before a release. The release workflow has a separate publishing job
for each environment and stages only that project's wheel and source
distribution for upload. The full package uses the existing `pypi`
environment; the distinct `pypi-core` and `pypi-lexical` names give the core
and lexical publishers separate OIDC identities. The core publishing job runs
before the full and lexical jobs because both distributions depend on that
core version.

PyPI converts each pending publisher into a regular project publisher on its
first successful upload. No long-lived PyPI token is stored in GitHub. PyPI
rejects reuse of an already-published version, so each release must use a new
version number.

## CI and branch protection

Changes to `main` must come through a pull request. The required checks are
`lint`, `test (3.11)`, and `test (3.12)`, and linear history is required.
Reviews are not currently required. The concurrency benchmark is optional and
runs only on its weekly schedule or through manual workflow dispatch. The
real-model compatibility smoke uses the same schedule and manual dispatch,
exercises its three dependency lanes, and uploads a JSON diagnostic report for
each lane.
Both jobs stay outside the required pull-request checks. All GitHub Actions
are pinned to full commit SHAs; when updating an action, resolve the intended
release tag to its commit, retain the version comment beside the pin, and let
the required CI checks validate the change.

Pull-request CI uses a concurrency group keyed by the workflow, event, and
pull-request number. Pushing a newer commit to the same pull request cancels
the older in-progress run, including both Python test-matrix jobs. Runs for
different pull requests are independent; default-branch pushes, scheduled
runs, and manual dispatches use separate groups and are not canceled by PR
updates. When checking a pull request, use the completed or in-progress run
whose head SHA matches the current PR head; canceled runs for earlier commits
are no longer authoritative.

Repository administrators retain an explicit emergency bypass: an admin may
merge a pull request despite a failed required check when necessary. This is
an exception path, not the normal release process; record the reason in the
pull request before using it. Normal merges should wait for all required CI
checks to pass.

## Troubleshooting checklist

When a CLI capture fails:

1. Confirm the server is running.
2. Check that both processes resolve the same `EPHEMERAL_SOCKET_PATH`.
3. Check that the socket parent directory exists and is accessible.
4. Inspect `get_buffer_stats` for capture or byte-budget pressure.
5. Use `get_capture_summary` before retrieving larger slices or repeating a
   command.
