# Benchmarks and measured comparisons

This guide is for contributors evaluating performance and effectiveness. It
documents benchmark commands and selected results. The machine-readable result
format is described in [Workload result documents](workload-results.md).

## Context-reduction comparison (2026-10-09)

The exhaustive collection compared the revision immediately before the context-reduction work with the revision after it:

- Baseline: `6c716cc931439bbe16c6fdd8af6b2e661b997e9d`
- Candidate: `be18d05b52d4ed3924f899924552f6961b335558`, including `bf1cc26` and `be18d05`
- Model: `gpt-6-luna`; five repetitions per task; seed `20261006`
- All 48 collection steps completed successfully.

The comparison evaluates the context-reduction changes. It does not estimate the effect of changing MCP SDK versions.

| Mean measurement in the MCP condition | Before | After | Change |
|---|---:|---:|---:|
| MCP tool response bytes | 6,681.45 | 1,500.55 | −77.5% |
| Codex context proxy bytes | 23,909.85 | 17,642.60 | −26.2% |
| Context overhead over the control condition | 16,650.65 | 10,404.30 | −37.5% |
| Input tokens | 130,008.70 | 95,917.05 | −26.2% |

Agent task success was 16/20 (80%) before and 17/20 (85%) after; signal retrieval was 100% in both runs. The agent comparison also flagged regressions in some duration, output-token, and peak-memory measures. With five repetitions per task and wide task-level intervals, these results are indicative for this workload rather than a general performance guarantee.

`tool_response_bytes` counts bytes returned by MCP tools. `context_bytes` is a Codex CLI prompt/event-envelope proxy; it does not expose the model's internal context size. The checked-in summary records the comparison; detailed run logs remain local to the benchmark environment.

## Benchmark command reference

Run the concurrency benchmark:
```bash
.venv/bin/python -m benchmarks.benchmark_concurrency --captures 32 --workers 8
```
The benchmark accepts `--min-ingest-per-second` and `--min-reads-per-second`
thresholds for direct checks. For repeatable regression checks, pass
`--baseline benchmarks/data/benchmark_baseline.json --output benchmark-concurrency.json`.
The checked-in baseline uses a 20% tolerance: a run fails only when ingest or
read throughput drops below 80% of its baseline. Custom baseline files must
include `"schema_version": 1`; pre-existing files without that field must be
regenerated. Each scheduled or manually
dispatched GitHub Actions run records the raw JSON result as an artifact and
adds the measurements and regression status to the workflow summary. This
benchmark remains optional and is not part of the required pull-request checks;
update the baseline deliberately when the runner or benchmark workload changes.

Interpret summary-read results in light of the workload. The built-in benchmark
uses 20 identical plain-text lines per capture and `benchmark-N` labels, so it
does not exercise the log-signal scan in `detect_signals`. Treat its read rate
as a microbenchmark; use representative logs and mixed read/ingest load when
assessing user impact.

For [issue #370](https://github.com/k-rister/ephemeral-buffer-mcp/issues/370),
local reruns compared `v0.6.3` with `f70c14c` on Python 3.12.12. With 32 plain-text
captures and 8 workers, the median paired read rate fell 25.7%, while the median
read batch grew by about 1.4 ms. With 2,000-line log captures, the median read
rate fell 3.5% and the 32-summary batch grew by 28 ms. In a mixed run with 8
concurrent log summaries and an ingest, median ingest latency fell from 150.4 ms
to 26.0 ms, while summary-batch latency stayed roughly flat (209.6 ms to
205.8 ms). We accepted this isolated read-throughput cost to keep summary
construction outside the engine-wide lock, which lets ingestion proceed during
large log scans. These local measurements are workload- and machine-specific.

A 20-pair follow-up on the same Linux host and Python 3.12.12 compared
`6d2dc21` with `80ecfc6`, alternating revision order between runs. Median
paired summary-read throughput change was +41.7% (95% paired bootstrap
interval: +36.5% to +50.9%); ingest throughput's paired median change was +2.5%
(interval: -2.6% to +4.2%).
Across the four deterministic MCP capture/search/slice scenarios, paired median
latency decreased 5.7% for `large-build` (95% interval: 3.2% to 10.8%), 10.0%
for `failure-log` (6.4% to 12.4%), 19.0% for `review-diff` (15.1% to 22.6%),
and 8.2% for `timeout-log` (2.8% to 12.0%). The intervals are percentile
bootstrap intervals over paired run changes, using 20,000 resamples. The MCP
timings cover capture, search, and slice retrieval together; they do not isolate
snippet-formatting time. These results are specific to this host and workload.

Measure MCP and Unix-socket admission under controlled saturation:

```bash
.venv/bin/python -m benchmarks.benchmark_admission \
  --repetitions 3 \
  --output /tmp/benchmark-admission.json \
  --result /tmp/benchmark-admission.result.json
```

The benchmark uses the configured active and queued limits, adds four overflow
requests by default, and reports successful throughput, request latency, and
`server_busy` rejection rates for each transport. MCPServer tool dispatch runs a
short local sleep command. Socket clients hold idle connections until the
active slots and queue are full, then send complete requests; this lets the
benchmark read overflow responses without unread request bytes. The MCP timings
cover the server tool adapter without external client transport framing.
Semantic prefetch is disabled so model work does not mask admission behavior.
It fails if either transport does not reach its configured capacity, reject
the overflow requests, or return to idle. The scheduled and manually dispatched
benchmark workflow uploads both the detailed report and a common workload-result
document.

Measure command-capture latency by output size and pipeline phase:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_latency \
  --samples 5 --output benchmark-latency.json
```
The latency harness reports cold-start time plus warm median and p95 timings
for command execution, BM25 capture/indexing, deferred semantic indexing,
summary generation, and the combined pipeline. Semantic embeddings are now
materialized when semantic or hybrid search first needs them, so the warmup
explicitly materializes the warm engine's embeddings before timed samples begin.
Use the separate semantic-index phase when evaluating end-to-end costs; cold
start includes the first engine's model and embedding setup, while warm samples
reuse the configured model cache and engine. The benchmark is diagnostic and
optional, not a required pull-request check.

Compare lazy semantic indexing with the default asynchronous prefetch:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_prefetch \
  --line-count 256 --samples 6 --output benchmark-prefetch.json
```
The prefetch harness reports ingestion, first semantic search, and subsequent
semantic search medians for both modes. Prefetch can reduce first-query latency
when work completes during ingestion, while adding bounded background resource
use. The harness warms both modes once before measured samples, requires an
even sample count, and alternates the lazy/prefetch order in each sample pair;
warmups are excluded from medians. Producer schema 2 records methodology
version 3 in `methodology`, and comparison tooling rejects direct pairing with
an older differently measured result.
In the release-preparation 256-line Linux run, first-search median changed
from 0.435 seconds without prefetch to 0.425 seconds with it, while ingestion
changed from 1.19 ms to 1.63 ms. That run predates methodology version 3, so
retain its numbers as historical diagnostic evidence rather than directly
comparable current-methodology measurements or a guaranteed improvement.

Measure semantic indexing cost and first hybrid-search latency by capture size:
```bash
.venv/bin/python -m benchmarks.benchmark_semantic_index \
  --samples 3 --output benchmark-semantic-index.json
```
The semantic-index harness ingests a fresh deterministic log-like capture per
sample, then reports median and p95 timings for ingestion, lazy embedding
  materialization, the first hybrid (or `--mode semantic`) search that triggers
  it, and a subsequent search over the complete index, plus chunk count and
  indexing throughput. Throughput is the sum of semantic chunk counts across all
  samples divided by the total semantic-index elapsed time across all samples. The first
search runs against the semantic wait budget
(`--semantic-wait-seconds`, default `EPHEMERAL_SEMANTIC_WAIT_SECONDS` or 10),
so the report shows how often it answered with pending semantic coverage
(`first_search_pending_rate`) and the needle rank it achieved
(`first_search_needle_mrr`) next to the rank over the complete index
(`needle_mrr`); pass `--semantic-wait-seconds inf` to time the full lazy
indexing cost inside the first search instead. Default sizes are 16, 256,
2,048, and 8,192 lines. Run it without `EPHEMERAL_TEST_EMBEDDINGS=1` to measure
the configured ONNX model; with deterministic test embeddings it only
validates the harness. Prefetch and startup warm-up are disabled inside the
harness so the lazy cost is visible. Results are host-specific diagnostic
evidence, not a required CI gate.

A five-sample release comparison on Linux with Python 3.12.12, the
`BAAI/bge-small-en-v1.5-fp32` model, one embedding thread, hybrid mode, an
unbounded semantic wait, and the CPU memory arena disabled measured:

| Release | Median semantic indexing | Throughput | Process peak RSS |
| --- | ---: | ---: | ---: |
| 0.6.1 | 154.03 s | 6.65 chunks/s | 4,320,944 KiB |
| 0.6.2 | 108.34 s | 9.45 chunks/s | 508,476 KiB |

Needle MRR and hit-at-1 were 1.00 for both releases, and subsequent search
remained about 12.85 ms. Peak RSS came from `/usr/bin/time -v` over the whole
five-sample benchmark process. The 8,192-line fixture was 566,736 bytes, below
the default 4 MiB semantic-input budget, so this comparison measures normal
indexing rather than the over-budget fallback. Treat these results as
single-host diagnostic evidence, not a general performance guarantee.

A separate three-run boundary probe with deterministic test embeddings checked
the fallback behavior:

| Fixture | 0.6.1 | 0.6.2 |
| --- | --- | --- |
| 56,000 lines; 3,914,474 semantic-input bytes | Complete coverage; 10,752,000 embedding bytes; target rank 1 in both modes | Same |
| 64,000 lines; 4,474,505 semantic-input bytes | Complete coverage; 12,288,000 embedding bytes; hybrid rank 1, semantic rank 2 | Budget fallback; zero embedding bytes; BM25 target rank 1 in both modes |

This is a deterministic behavior comparison, not a real-model latency or RSS
comparison. A separate real-model 0.6.2 memory run above the limit also reported
zero retained embeddings and passed both BM25 fallback searches.

Measure process RSS for model loading and bounded semantic indexing with the
memory harness:

```bash
.venv/bin/python -m benchmarks.benchmark_semantic_memory --threads 1
```

It reports the model-load and indexing sampled peaks, whether semantic indexing
completed or exceeded its work budget, retained embedding bytes, and RSS after
clearing the capture and collecting Python objects. Current-RSS sampling uses
`/proc` when available; otherwise the reported peak is the process high-water
mark and current-RSS deltas are unavailable. When the budget is exceeded,
it also checks that semantic and hybrid searches report the fallback and retrieve
a fixed BM25 sentinel. The defaults reproduce a 256 KiB synthetic capture using
the configured model. Run it on the deployment host with the same model, thread,
arena, and batch settings; it is a diagnostic measurement, not a CI gate.
It also accepts `--result PATH` or `--result -` to emit the shared versioned
workload format. The export includes separate model-load and semantic-index
runs with timing and RSS measurements, and preserves the native record under
`details`. With `--result PATH`, the common document is written to that path and
the existing native JSON stays on stdout. With `--result -`, stdout contains
the workload JSON and a concise human-readable report moves to stderr.

For a release comparison, record the same workload and model configuration for
each release, then compare the selected runs with the versioned result tool. The
two supported BGE names map to the same model, so they are aliases rather than
separate benchmark variants:

```bash
.venv/bin/python -m benchmarks.benchmark_semantic_index \
  --embedding-model BAAI/bge-small-en-v1.5-fp32 --line-counts 1024 --samples 3 \
  --result results/baseline.result.json --experiment embedding-backend \
  --metadata variant=baseline --metadata host_class=linux-x86_64
.venv/bin/python -m benchmarks.benchmark_semantic_index \
  --embedding-model BAAI/bge-small-en-v1.5-fp32 --line-counts 1024 --samples 3 \
  --result results/candidate.result.json --experiment embedding-backend \
  --metadata variant=candidate --metadata host_class=linux-x86_64
.venv/bin/python -m benchmarks.compare_workload_results \
  results/baseline.result.json#lines-1024 results/candidate.result.json#lines-1024 \
  --statistic median --statistic value \
  --metric semantic_index --metric throughput_per_second
```

Keep result documents together with the release benchmark artifacts. Compare
results only within the same host class and record model, thread, chunking,
prefetch, warm-up, and wait-budget settings; do not treat a different host as
a regression.

Compare lazy model loading with background startup warm-up:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_warmup \
  --samples 5 --output benchmark-warmup.json
```
The warm-up harness reports engine initialization, time to embedding readiness,
first semantic-search latency, and process RSS change for both policies. For the
lazy policy, embedding readiness is measured through completion of the first
semantic search rather than reported as instantaneous. Run it without
deterministic test embeddings to measure the configured ONNX model and host
cache; each policy is measured in a fresh worker process so model pages retained
by the allocator do not contaminate the other policy. In the release-preparation
Linux run, first-search median was 0.335 seconds without warm-up versus 0.0122
seconds with warm-up, with approximately 186 MB RSS increase in both modes.
Each RSS measurement’s `samples` count reflects the number of successfully
observed RSS deltas, not the total number of requested runs.
Results are deployment-specific and the benchmark is optional.

Measure direct-versus-captured routing tradeoffs with synthetic output profiles:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_routing \
  --samples 5 --output benchmark-routing.json
```
The routing harness compares direct command completion with bounded capture and
summary generation for targeted (16 lines), test-like (256 lines), and
build/log-like (2048 lines) output. Use the medians and p95 values to keep the
heuristic honest: direct execution generally has lower latency for small,
bounded output, while capture adds searchable context and bounded response
size for noisy or uncertain output. These synthetic measurements are guidance,
not universal thresholds or a required CI gate. Both benchmark summaries use
the nearest-rank p95 convention: for `n` samples, p95 is the value at sorted
rank `ceil(0.95 * n)`, with ranks starting at one.
Routing overhead is computed from paired direct/captured samples, and the
benchmark records both paths’ output bytes and line counts; a truncated or
otherwise incomparable captured sample is rejected before overhead reporting.

Measure command-output handling effectiveness with deterministic synthetic data:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_effectiveness \
  --mode both --output benchmark-effectiveness.json
```
The effectiveness harness compares a full-output baseline with an
engine-backed MCP workflow across large output, failure logs, diffs, and
follow-up searches. It reports per-scenario success, search usefulness,
retrievals, bytes examined, resolution time, and an aggregate comparison as
machine-readable JSON. Token usage is explicitly marked unavailable because
this harness does not invoke a model. Fixtures contain no project content and
are generated in code, so runs are reproducible. This is a server-side smoke
evaluation, not a claim about any particular coding agent or model.

The `--summary` mode dispatches capture, summary, and slice-retrieval calls
through the registered MCP tool surface using an isolated service context.
`retrieval_bytes` counts the serialized MCP result, including both its readable
text and structured-content channels; it includes server-side tool dispatch but
not stdio JSON-RPC framing or an external client connection.

Evaluate search relevance across supported modes with deterministic synthetic
fixtures:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_relevance \
  --top-k 3 --baseline benchmarks/data/benchmark_relevance_baseline.json \
  --output search-relevance.json
```
The relevance benchmark covers exact errors, punctuation-heavy queries,
conceptual semantic queries, and lexical/semantic conflicts. It reports
hit@1, hit@k, and mean reciprocal rank (MRR) for BM25, semantic, and hybrid
search. Each query has four competing semantic windows, and fixtures define
expected evidence ranges scored against each result's matched lines, not its
surrounding context. This measures retrieval relevance only—not agent answer
quality, token usage, or universal performance. CI compares deterministic
scores with `benchmark_relevance_baseline.json` and fails only when a metric
drops by more than the recorded tolerance. Baseline changes must be deliberate,
reviewable, and accompanied by a fixture or intended-behavior explanation. The
evaluation uploads its machine-readable JSON result with the other benchmark
artifacts.

The baseline stores only schema and fixture versions, deterministic embedding
mode, aggregate per-mode scores, query counts, and explicit tolerances. It does
not store captures, raw command output, or user queries. Environment-specific
latency and effectiveness results remain CI artifacts and summaries rather than
exact cross-run gates; retention follows the workflow artifact policy.

## Synthetic effectiveness example (2026-09-11)

The reproducible paired evaluation was run on 2026-09-11 with five
repetitions, seed `20260907`, and deterministic test embeddings. Across four
synthetic scenarios, both the direct-output baseline and the MCP workflow
completed all 20 tasks, and every MCP search was useful. The MCP workflow
examined 30–85% fewer bytes than the baseline per scenario (68% on average):

| Scenario | Bytes examined reduction | Completion |
| :--- | ---: | ---: |
| Large build output | 85% | 5/5 |
| Failure log | 77% | 5/5 |
| Review diff | 30% | 5/5 |
| Timeout log | 79% | 5/5 |

The consolidation evaluation, using the same seed and five repetitions,
reduced the initial multi-result overview from an average of 4,298 bytes to
213 bytes (95% fewer overview bytes), while preserving a 100% targeted
retrieval success rate. The consolidated workflow retrieved 3.6% fewer bytes
overall and took 2.2 times as long locally as sequential processing in this
run. These measurements quantify the MCP data path: fewer bytes need to be
returned to the agent before it asks for targeted detail.

They are not universal performance guarantees. The fixtures are synthetic,
the harness does not invoke a model, and the byte reduction is not a direct
token-savings measurement. In this run, consolidated processing took about 2.2
times longer locally than sequential processing, while retrieving
similar detail. The benchmark therefore demonstrates context-size and
workflow-shaping benefits, not that every workload will be faster or that
search results will be relevant for arbitrary repositories. Re-run the
commands below with representative, privacy-reviewed tasks before making
project-specific claims.

Run a controlled local A/B evaluation with repeated paired measurements:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_effectiveness \
  --ab-runs 5 --seed 20260907 --output benchmark-effectiveness-ab.json
```
The A/B report uses the same deterministic fixtures in both modes, seeded task
and mode ordering, and local-only measurements. It reports completion rate,
mean/min/max time, standard deviation, repeated commands, search usefulness,
byte reduction, and local MCP processing overhead for each scenario. The timing
ratio covers only local capture, indexing, search, and retrieval; it is not an
agent-level performance measurement. Since no model is invoked, token usage is
unavailable. Treat the recommendations as synthetic benchmark guidance and
repeat the evaluation with representative agent tasks before generalizing the
results.

Internally, `benchmarks/benchmark_agent_ab.py` is the compatibility facade and
CLI entry point. Schedule schemas and record validation live in
`benchmark_agent_ab_schema.py`; schedule generation and powered-design logic
live in `benchmark_agent_ab_design.py`; summary statistics live in
`benchmark_agent_ab_summary.py`; and `benchmark_agent_ab_runner.py` composes
the operations behind the CLI.

For an end-to-end coding-agent evaluation, generate a counterbalanced,
privacy-safe schedule. By default, it uses five repetitions per task and mode,
runs in one shot, and is labeled exploratory. Exploratory results do not carry
the powered design's statistical guarantee, even when an explicit count equals
or exceeds the powered design. Add `--powered` to opt into the staged design;
it cannot be combined with `--repetitions` or used with `--records`.

Default exploratory schedules embed only a lightweight design summary marked
`design_mode: "exploratory"`; they do not compute or embed the powered
scenario matrix. Supplying a design explicitly preserves that object as
provided, and `selected_design_repetitions` still records the one-shot
exploratory count.
```bash
export CODEX_HOME=/path/to/writable-codex-home
export AGENT_AB_CODEX_PROFILE=self-hosted
export AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key
export AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY
profile_json="$(.venv/bin/python -m benchmarks.codex_profile)"
model_id="$(.venv/bin/python -c 'import json,sys; print(json.loads(sys.argv[1])["model_id"])' "$profile_json")"
.venv/bin/python -m benchmarks.benchmark_agent_ab \
  --schedule-output agent-ab-schedule.json --powered --seed 20260909 \
  --model-config "$model_id" --codex-profile-json "$profile_json" \
  --repository-fixture synthetic-eb-heavy-v2
```
The profile must be configured at
`$CODEX_HOME/self-hosted.config.toml` and select the intended model and custom
provider. The provider's `env_key` must match `AGENT_AB_CODEX_API_KEY_ENV`, and
it must use environment-variable authentication rather than
`requires_openai_auth = true`. Store the nonempty API key in the file named by
`AGENT_AB_CODEX_API_KEY_FILE`; the scripts do not require Codex account login.
Preflight checks these settings before generating fixtures or schedules.
Schedules and records retain the profile name, model and provider IDs, and a
SHA-256 hash of the base and selected profile configuration. They omit the API
key and key-file path. The Codex process receives the key in its environment,
and Codex is configured to exclude that variable from spawned command
environments.
With `--powered`, the A/B scheduler plans a design for an absolute 10
percentage-point task-success difference with 80% power. Its
outcome model is paired binary data: each repetition runs the same task in both
modes, then exact two-sided McNemar tests are adjusted across the four tasks
with Holm's procedure. A simulated direction is detected only when the
Holm-adjusted exact McNemar result passes and the Bonferroni-adjusted Newcombe
paired score interval excludes zero. A normal approximation proposes a
discovery candidate; the scheduler validates that candidate on independent
seeded simulation streams for both positive and negative effects, using exact
one-sided Clopper-Pearson lower confidence bounds on each task's direction
detection power. Validation alpha is split across tasks, directions, and
retries; if a candidate fails, the next candidate grows by 5% and receives an
independent validation stream. Retry `k` spends `0.05/[k*(k+1)]` of alpha, so
validation error across retries sums to 0.05. The reported count is the first
independently validated retry, not an unadjusted pointwise power estimate.
If retry alpha spending would make the requested lower bound unreachable even
with all simulated runs detecting the effect, the validator increases the
simulation count enough to keep that bound attainable; the effective count is
recorded with each scenario.
Paired binary power depends on discordance, because concordant pairs do not
contribute to McNemar's test ([paired binary sample size
methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC5738522/)).

No raw current fixture-v5/rubric-v6 pilot records are checked in. Until a pilot
is supplied, the reproducible fallback uses fully discordant pairs (`d = 1`)
and a direction-specific control baseline `(1 - delta) / 2` for signed effect
`delta`. This feasible model centers the two marginal success rates and
maximizes paired discordance over the unknown baseline range. It also applies
when a pilot has fewer than 20 completed matched pairs or its baseline interval
cannot
support one effect direction. The generated design records the fallback model,
selected repetition count, and independently validated lower power bounds. It
is a planning stress case, not an empirical estimate for a particular model
configuration. Current-version records can be supplied with
`--pilot-records` (and `--pilot-schedule` if the schedule is not embedded).
For tasks with at least 20 completed matched pairs, the scheduler uses a 99.375%
two-sided
Clopper-Pearson interval for baseline success and a one-sided exact 99.375%
Clopper-Pearson upper bound for discordance. These eight bounds split the 5%
pilot-parameter error budget across baseline and discordance for all four tasks,
giving at least 95% joint coverage for the complete task set. The paired
bootstrap percentile is retained as a diagnostic only. The finite-sample bound
stays nonzero when few or no discordances are observed. For each effect
direction, the scheduler selects the baseline value inside the exact interval
that allows the largest feasible discordance, capped by the discordance upper
bound. An under-sampled task instead uses the same full-discordance directional
fallback; the design remains marked as requiring a fuller pilot.
If a direction has no feasible baseline anywhere in the pilot interval, that
direction also uses the full-discordance directional fallback.
The model and repository fixture are derived from the pilot protocol, and
optional identity flags must match it. Generated schedules bind those
identities for runner validation.
Fixture version 5 and the current rubric version 6 must match; historical
rubric results are never pooled.

The scenario table uses design seed `20261031` and 1,000 independent power
validation simulations per row. Its power targets use the final look's local
alpha allocation (0.030); the three local allocations sum to the overall 0.05
familywise budget. Each row's listed lower bound is the minimum across tasks;
per-task and per-direction validation confidence is recorded in the generated design. Cost is
per variant (one baseline or candidate): four tasks × two modes × repetitions.
Release comparisons run two variants. Score-interval precision is an expected
95% Newcombe paired score half-width; the report also shows a simultaneous
interval adjusted across tasks. Newcombe's method-10 score interval is used for
paired binary differences ([Newcombe 1998](https://www.site.uottawa.ca/~nat/Courses/csi5388/Newcombe.1998.pdf)).

| Difference | Power | Repetitions/task/mode | Minimum validated power lower bound | Paired score CI half-width | Holm-adjusted CI half-width | Invocations/variant | Runtime | Input tokens | Output tokens |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 pp | 80% | 5,709 | 80.0% | 2.6 pp | 3.5 pp | 45,672 | n/a | n/a | n/a |
| 5 pp | 90% | 7,229 | 90.7% | 2.3 pp | 3.1 pp | 57,832 | n/a | n/a | n/a |
| 10 pp | 80% | **1,419** | 81.8% | 5.2 pp | 7.1 pp | **11,352** | n/a | n/a | n/a |
| 10 pp | 90% | 1,885 | 91.1% | 4.5 pp | 6.1 pp | 15,080 | n/a | n/a | n/a |
| 20 pp | 80% | 363 | 83.4% | 10.1 pp | 13.8 pp | 2,904 | n/a | n/a | n/a |
| 20 pp | 90% | 436 | 90.2% | 9.2 pp | 12.5 pp | 3,488 | n/a | n/a | n/a |

Runtime is unavailable until current-protocol timing records are available.
Provider token projections stay unavailable until usage semantics can be
interpreted reliably. The summary records the simulation seed, directional
paired models, assumptions, selection-adjusted power bounds, interval method,
and cost basis so the matrix can be reproduced. Historical statistical-design
schema v3 and v4 summaries remain readable, but their earlier power bounds are
not rendered as validated under the current least-favorable fallback model.

Run each scheduled task with MCP disabled (`control`) and enabled (`mcp`) using
the same model configuration, repository fixture, environment, and reset policy.
Have an external agent adapter write a records envelope containing only the
schedule, non-secret protocol identifiers, and per-run fields: completion,
task success, signal retrieval, task-scoped criterion pass booleans, duration,
tool calls, repeated commands, context proxy bytes (total plus prompt/output
components), provider usage samples, and peak RSS bytes sampled from that
invocation's process. On hosts without a supported
per-process RSS interface, peak RSS is recorded as zero and should be treated
as unavailable. Summarize it with:
```bash
.venv/bin/python -m benchmarks.benchmark_agent_ab \
  --records agent-ab-records.json --output agent-ab-summary.json
```
The analyzer validates balanced paired runs, reports per-mode and per-criterion
aggregates plus MCP-minus-control deltas with uncertainty, and emits
recommendations. It does not invoke a model, require credentials, or accept raw
prompts, transcripts, commands, captures, or user content. Do not commit agent
records or generated captures; share only the aggregate summary after privacy
review.

The Codex runner writes records schema v15. Resume checks bind to the timeout,
effective sandbox, privacy-safe MCP launch fingerprint, and a SHA-256
fingerprint of the complete normalized task manifest—including prompts and
evaluation criteria—so a staged run cannot mix execution protocols or task
definitions. Records from every schema version before v15 remain readable for
summaries but cannot be resumed or extended by the v15 runner.

The repository includes a Codex CLI adapter for executing that protocol. The
selected Codex profile supplies the model. The adapter creates a fresh fixture
copy for every run and disables inherited MCP servers in both arms. The MCP
arm enables one stdio instance of the Ephemeral Buffer server. It normally uses
the `ephemeral-buffer` server name; if that name is already configured, it
selects a collision-free benchmark name because Codex merges profile tables.
The adapter writes metadata-only records and binds the MCP server policy into
the protocol metadata so runs created under the earlier isolation policy
cannot be resumed with this configuration.
Create a private task manifest (do not commit it) with fixture version 5 and
rubric version 6, a
prompt, signal marker, and objective success criteria for each scheduled task.
Use `required_phrases` for exact names and descriptions, and
`required_line_numbers` for command-output lines. Use
`required_source_locations` for file-bound source lines, for example
`[{"path": "src/parser.c", "line": 917}]`. A file-bound criterion accepts
`src/parser.c:917`, `src/parser.c#L917`, `src/parser.c, line 917`,
`line 917 of src/parser.c`, and adjacent ranges containing the required line.
It does not combine a filename with a line reference belonging to another file.
A task that asks for both a command-output line and a source-file line should
include both criteria so the two line references are scored independently.
Paths accept slash normalization, optional `./`, and absolute checkout prefixes;
matching is case-insensitive and requires complete path components.
An unbound line criterion accepts explicit forms such as `line 32`, `line number: 32`, `L32`,
`src/parser.c:32`, and ranges such as `lines 32-35` that contain the required
line. A reference number must be a whole integer token: `132` and `32.5` do not
match the expected number `32`, and a grouped number such as `1,232` does not
match the expected number `232`:

```json
{
  "fixture_version": 5,
  "rubric_version": 6,
  "tasks": {
    "targeted-inspection": {
      "prompt": "Inspect the fixture and report the marker and command-output line in the format `line <number>`.",
      "signal_marker": "TARGETED_SIGNAL",
      "success_criteria": {
        "description": "Report the signal and its correct command-output line number.",
        "required_phrases": ["TARGETED_SIGNAL"],
        "required_line_numbers": [32]
      },
      "response_schema": {
        "type": "object",
        "additionalProperties": false,
        "required": ["signal", "command_output_line"],
        "properties": {
          "signal": {"type": "string"},
          "command_output_line": {"type": "string", "pattern": "^line [0-9]+$"}
        }
      }
    },
    "noisy-test-failure": {
      "prompt": "Run the fixture test and report the failed test, marker, and assertion.",
      "signal_marker": "TEST_FAILURE_SIGNAL",
      "success_criteria": {
        "description": "Identify the failed test, marker, and assertion.",
        "required_phrases": [
          "test_case_1379",
          "TEST_FAILURE_SIGNAL",
          "expected status=ready, got status=stalled"
        ]
      },
      "response_schema": {
        "type": "object",
        "additionalProperties": false,
        "required": ["failed_test", "signal", "assertion"],
        "properties": {
          "failed_test": {"type": "string"},
          "signal": {"type": "string"},
          "assertion": {"type": "string"}
        }
      }
    },
    "build-log-search": {
      "prompt": "Inspect the build log and report the marker, source file, and line.",
      "signal_marker": "BUILD_FAILURE_SIGNAL",
      "success_criteria": {
        "description": "Report the marker and its source location.",
        "required_phrases": ["BUILD_FAILURE_SIGNAL", "src/parser.c"],
        "required_source_locations": [{"path": "src/parser.c", "line": 917}]
      },
      "response_schema": {
        "type": "object",
        "additionalProperties": false,
        "required": ["signal", "source_location"],
        "properties": {
          "signal": {"type": "string"},
          "source_location": {"type": "string", "pattern": "^.+:[0-9]+$"}
        }
      }
    },
    "follow-up-context": {
      "prompt": "Find the earlier marker and report which test failed.",
      "signal_marker": "TEST_FAILURE_SIGNAL",
      "success_criteria": {
        "description": "Identify the earlier failed test and marker.",
        "required_phrases": ["test_case_1379", "TEST_FAILURE_SIGNAL"]
      },
      "response_schema": {
        "type": "object",
        "additionalProperties": false,
        "required": ["failed_test", "signal"],
        "properties": {
          "failed_test": {"type": "string"},
          "signal": {"type": "string"}
        }
      }
    }
  }
}
```

Regenerate manifests and schedules for fixture version 5. Include one strict
`response_schema` object per task. Historical records
remain readable, but their scores must stay separate from the corrected rubric.
Criterion vectors are ordered by required phrases, unbound line numbers, then
source locations; paths and criterion text remain private and are not recorded.

Run the adapter from the repository checkout:

```bash
.venv/bin/python -m benchmarks.run_codex_agent_ab \
  --schedule agent-ab-schedule.json \
  --tasks /path/to/private-agent-tasks.json \
  --repository /path/to/privacy-reviewed-fixture \
  --output /tmp/agent-ab-records.json
.venv/bin/python -m benchmarks.benchmark_agent_ab \
  --records /tmp/agent-ab-records.json \
  --output /tmp/agent-ab-summary.json
```

The runner requires the profile and key-file environment settings above and a
`codex` CLI on `PATH`. It uses `codex --profile PROFILE exec --json --ephemeral`
with a read-only sandbox by default. The profile selects the model for both
arms; the runner does not override it with `--model`.
`context_bytes_proxy` is an observable prompt/event-envelope proxy because the
CLI does not expose the model's internal context size.
Records now retain privacy-safe failure diagnostics by default: structured
error codes, result-versus-exception status, public request argument names and
types, whether capture-ID or cursor arguments were supplied, and a timeout
summary with the last observed tool event and pending-call count. To retain the
complete Codex event stream for unsuccessful runs, opt in with
`--failure-artifacts-dir /path/to/private-failure-traces`. The runner creates
one directory per failed scheduled run with `stdout.jsonl`, `stderr.txt`, and
`metadata.json`. It includes task-criterion failures, MCP-not-used outcomes,
nonzero exits, spawn errors, and timeouts (including partial output). Only the
failed run is saved; a passing paired run is not. Keep this directory outside
the source fixture and away from any directory linked into it; the runner
rejects paths reachable from `--repository` so a saved transcript cannot enter
a later fixture copy. These raw streams may
include private task prompts, assistant output, tool requests and results, and
command output. Keep the directory local, review it before sharing, and remove
it when it is no longer needed. It is separate from the metadata-only `--output`
and `--result` files and is never generated unless the option is supplied. A
`--resume` run warns about earlier unsuccessful records without a trace; it
does not rerun completed tasks to recreate one.

Input-schema validation failures are also retained before tool dispatch. They
use error code `input_validation`, result status `exception`, and the same
public request-shape/capture/cursor fields as in-tool failures. This
distinguishes a client-side schema mistake from an engine result such as
`invalid_range`, `invalid_byte_budget`, `unsupported_search_mode`, or
`query_too_large`. The `get_capture_slice` schema explicitly documents that
`max_bytes` is a 4,096–65,536-byte total JSON response budget and that narrow
line ranges—not small byte budgets—are the way to request a short excerpt. It
also states that `cursor` must be omitted on the first page and reused only
with the immediately previous response's capture and line range.
The `search_capture` schema documents the 1,024-byte UTF-8 query limit.

Classify invocation timeouts with the offline analyzer:

```bash
.venv/bin/python -m benchmarks.analyze_agent_failures \
  --records /tmp/agent-ab/records.json \
  --lifecycle-dir /tmp/agent-ab/lifecycle \
  --failure-traces-dir /tmp/agent-ab/failure-traces \
  --timeout-source-records /tmp/original-powered-run/records.json \
  --output /tmp/agent-ab/failure-analysis.json \
  --result /tmp/agent-ab/failure-analysis.result.json
```

When `--timeout-source-records` identifies an original timeout, a matched replay
that completes is `not-reproduced`; that result is never promoted to a causal
explanation for the original run. A source timeout with no matched replay record
is `missing-replay` and remains part of the classification totals. Without a
matched completed replay, a pending
tool call or a lifecycle log with startup but no tool event is `blocked`; the
same command or safe tool signature repeated at least three times without a new
result is `loop`; a local activity gap longer than `--inactivity-threshold`
(300 seconds by default) is `external-inactivity-suspected`; and distinct,
non-repeating actions within 60 seconds of the deadline are `budget-limited`.
Everything else is `insufficient-evidence`. Classification order follows that
list, with `not-reproduced` taking precedence only for a matched replay.

The analyzer reads raw traces only to count structural signatures and never
emits prompts, commands, argument values, tool results, transcripts, or
signature digests. Its output contains task identity, timestamps, duration,
timeout budget, last tool state, pending/repeated/distinct-action counts,
provider usage sample counts, malformed-input counts, and validation groups.
Validation failures are grouped by tool, error code, public request shape,
result status, capture/cursor presence, count, and mean duration. Use the
smallest evidence-based response: raise the timeout only for confirmed
budget-limited work, add a repeated-action guardrail only for confirmed loops,
and improve tool guidance only for confirmed blocked calls.

When lifecycle logs are supplied, validation-category lifecycle events are the
authoritative source for validation grouping; record-envelope failures are
used only when no validation lifecycle event exists. A
`mcp_tool_result_failed` lifecycle event may have `failure_kind: result` or
`failure_kind: exception`. Both forms are retained, so an input-schema
exception that occurs before tool dispatch is not omitted from validation
counts.

When the fixture does not contain the application package, select the source
checkout's server module and add its `src` directory, for example
`--mcp-module ephemeral_buffer_mcp.server --mcp-python-path /path/to/checkout/src`.
For a matched MCP comparison where the client must call the configured server,
add `--allow-mcp-approvals`. It applies Codex automatic review and the same
`workspace-write` sandbox to both arms; inherited profile servers stay disabled
and only the MCP arm receives the Ephemeral Buffer stdio server.
Use it with a disposable, privacy-reviewed fixture. The records protocol
identifies the matched policy. Add `--require-mcp-calls` when the MCP arm must
exercise at least one MCP tool; runs that bypass MCP are marked with reason
`mcp_not_used`. A zero
exit records invocation completion, while objective task success is scored
separately from all required answer criteria. Explicit refusals do not pass
task scoring, even if they repeat a signal marker.
Review prompts, fixtures, and generated records for privacy before sharing;
the runner does not persist transcripts in its records output.

Runner records use version 15. Version 7 added `criterion_passes`, ordered
booleans for the task's required answer criteria, including literal phrases and
typed line numbers. Summary indexes are one-based and scoped to the task ID and
fixture version. Criterion text and final answers are not stored. Empty or
refused answers fail every criterion; objective `task_success` also requires
an eligible invocation and all criteria to pass. The `completed`
invocation flag remains separate. Records include exit code, failure reason,
MCP-specific tool-call count, provider-reported input/output token counts, and
every provider usage sample when Codex emits them. They break the observable
context proxy into prompt and output byte components. Version-1 through
version-14 records remain readable. Criterion scores are unavailable for
versions 1 through 6; task-success and affirmative retrieval scores are
unavailable for versions 1 through 5. Missing values are not inferred from
invocation status or marker-only scoring. Missing provider metrics are
reported as unavailable rather than zero. Version-5 and later MCP records
include content-free session data-path byte counters for capture
input/retention, tool/search/retrieval responses, and framed socket traffic.
The adapter enables local metrics for MCP runs and collects the server
snapshot after each run; missing snapshots are represented as zero counters
and should be treated as unavailable when diagnosing a failed run. Summaries
include per-criterion pass counts/rates by mode and paired MCP-minus-control
deltas, without exposing criterion or answer text. Version 8 adds ordered
`criterion_search_response_hits` and `criterion_slice_response_hits` vectors
for MCP runs, plus counts of successful `search_capture` and
`get_capture_slice` responses. Version 8 criterion-hit vectors searched both
readable text and structured payloads, which may include data that a client
does not pass to the model. Version 9 keeps the same fields but counts phrase
and line-number hits only in the MCP result's readable text content; this is
the evidence the model can consume through `TextContent`. Control vectors are null because no
MCP response exists. Summary exposure rates are scoped by task and criterion
index. Versions 1 through 7 report these exposure metrics as unavailable. The
runner reads response text in memory to score it, then retains only booleans
and counts; it does not write tool-response text to the records or summary.
Aggregate summary schema version 2 includes source-specific successful-response
counts and per-task exposure rates.
Summary schema version 3 added per-task objective task-success rates by mode and
paired MCP-minus-control deltas with 95% confidence intervals. It cross-tabulates
criterion answer pass/fail against criterion-hit, successful-response-without-hit,
and no-successful-response states for each MCP source. Phrase matching uses
case-folded text, normalized whitespace, and phrase boundaries; line-number
criteria accept explicit labels, path-and-line references, and ranges containing
the required line. Summary schema version 5 adds statistical design and
stopping-adequacy metadata; it uses generic `criterion_hit` and
`response_without_criterion_hit` state names so the cross-tabs also describe
typed line-number criteria. Version 11 added and requires the timeout,
effective sandbox, and privacy-safe MCP launch fingerprint for resumable runs.
Version 12 adds one fixed diagnostic category and a one-based criterion index
for each unbound line-number criterion: `recognized_reference`,
`expected_number_present_unrecognized_format`, or `expected_number_absent`.
The expected number, answer text, phrase criteria, and source paths are not
stored. Diagnostics are computed in memory from the final answer before
refusal gating, so refusal answers remain unsuccessful while their line
reference formatting can still be classified. File-bound source-location
criteria do not receive these diagnostics. Summary schema version 6 reports
per-mode category counts and rates by task and criterion, and the report
renderer includes those aggregates. The report renderer continues to read
version 3 phrase-only state names. No successful response does not prove that
a tool was called, and no criterion match does not prove that semantically
useful evidence was absent. Older summaries show these new fields as
unavailable.
Version 15 adds the complete task-manifest fingerprint to the resume protocol
while retaining the separate response-schema fingerprint. Version 13 adds
per-run MCP tool failure events containing the tool name, one
fixed category (`validation`, `timeout`, `socket`, `embedding`, `eviction`, or
`other`), whether a failure came from an error result or an exception, and the
duration in milliseconds. Version 14 enriches those events with the structured
error code, result status, public request shape (argument names and JSON types
only), and booleans showing whether capture-ID or cursor arguments were
supplied. It also records an `mcp_invocation_timeout` summary with the last
observed tool event, tool name, lifecycle call ID, pending-call count, and an
explicit no-tool-event flag. These are correlated with task, repetition, and
mode by their containing run record. Records omit messages, argument values,
capture IDs, cursor values, responses, and traces. The summary groups failures
by error code and request shape and reports timeout aggregates; the Markdown
renderer includes both. Version 14 reads version-13 records, marks the new
diagnostic fields unavailable for them, and requires the current fixture and
protocol for resumed current-schema runs. Summary schema version 8 carries the
new failure and timeout aggregates. Summary schema version 9 adds
`completed_runs` to each mode summary, defines task-success rates and their
sample counts over completed runs, and excludes incomplete matched pairs from
task-success inferential statistics. It also distinguishes attempted from
completed matched pairs and reports `incomplete_at_cap` with `continue: false`
when a powered schedule has been fully attempted but lacks its planned
completed evidence. Scheduled-run counts, invocation completion, and failure
reasons continue to report every planned run.

The runner accepts `--structured-final-answers` to constrain both arms to the
task-specific strict JSON response schema. This option is off by default and
its enabled state and schema fingerprint are part of the resume protocol. The
optional `--max-tool-calls N` ceiling is also off by default; when enabled, it
counts tool calls as Codex emits JSONL, deduplicating lifecycle events with
stable call IDs, and terminates an invocation on the first call beyond N. It
applies equally to control and MCP runs, records
`tool_call_budget_exceeded`, and is included in protocol metadata. This is a
live cap, so a capped run is recorded as an incomplete invocation even when
partial output already contains an answer.
Summaries also report usage sample counts, monotonicity observations, and
first-to-last deltas. Monotonic samples are explicitly inconclusive: they may
be cumulative or per-turn values and require a controlled calibration matrix.

From a clean candidate checkout, collect only the paired agent A/B runs and
use a separate repetition count from local benchmarks:

```bash
AGENT_AB_CODEX_PROFILE=self-hosted \
AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key \
AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY \
CODEX_HOME=/path/to/writable-codex-home \
  ./scripts/collect-release-benchmarks.sh \
  --baseline-ref v0.6.3 \
  --agent-ab-only \
  --seed 20261006
```

The wrapper creates one counterbalanced schedule and reuses it for control and
MCP runs on both revisions, passing the same profile to every run. The bundle
always passes `--failure-artifacts-dir` and stores raw unsuccessful-run traces
under `agent-ab/<variant>/failure-traces`; keep that directory local and
privacy-review it before sharing or retaining it beyond diagnosis.
After each revision produces records, the collector also runs
`benchmarks/analyze_agent_failures.py` and writes
`agent-ab/<variant>/failure-analysis.json` plus its workload-result companion.

The report includes per-task success counts over completed runs and paired
MCP-minus-control deltas, per-criterion final-answer counts and paired deltas,
and source-specific MCP response exposure cross-tabs against answer pass/fail.
Tasks or modes with zero completed runs retain an explicit `n/a` entry; that
unavailable rate does not imply a zero task-success result. `criterion_hit`
means the criterion matched in a successful response;
`response_without_criterion_hit` means a successful response was returned
without a criterion match. Criterion absence does not establish semantic
irrelevance.
`--agent-ab-only` skips the other benchmark sections. The default A/B run uses
five repetitions per task and mode, runs once, and is labeled exploratory; it
does not carry the powered design's statistical guarantee. An explicit
`--agent-ab-repetitions N` overrides `--repetitions N` for A/B, while an
explicit `--repetitions N` supplies the A/B count when the A/B-specific option
is omitted. Either count makes A/B exploratory, including counts at or above
the powered design. Use `--agent-ab-powered` to request the staged powered
design; it cannot be combined with either repetition option. Baseline and
candidate records use the same schedule, and powered runs extend in matched
stages while skipping completed pairs.
Keep the generated schedule unchanged across stages; an in-progress run using
an earlier statistical design must finish with that schedule or restart under
the current design.

Generate the reviewed synthetic EB-heavy fixture and its task manifest with:

```bash
.venv/bin/python -m benchmarks.benchmark_agent_ab_fixtures \
  --fixture-output /tmp/agent-ab-fixture \
  --manifest-output /tmp/agent-ab-tasks.json
```

The fixture generates large test and build output at runtime, plus a small
targeted-output task and a follow-up retrieval task. The manifest includes
output-size bands, expected signals, and objective success criteria. It is
synthetic and contains no user logs or captured output.

For a repository-shaped evaluation, set `AGENT_AB_FIXTURE_PROFILE`:

```bash
AGENT_AB_FIXTURE_PROFILE=repository-shaped-v1 \
  AGENT_AB_CODEX_PROFILE=self-hosted \
  AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key \
  AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY \
  CODEX_HOME=/path/to/writable-codex-home \
  ./benchmarks/run_agent_ab_experiment.sh
```

This profile contains source, tests, configuration, and repository workflow
tooling. Its test and build commands inspect that layout while producing
deterministic noisy signals. It is still synthetic and privacy-safe; it does
not contain a production repository or user data.

The repository script defaults to five repetitions per task and mode. This
one-shot run is exploratory and does not carry the powered design's statistical
guarantee. To run the staged powered Codex A/B evaluation, set
`AGENT_AB_POWERED=1`; it cannot be combined with `AGENT_AB_REPETITIONS`. The
current default powered design is 1,419 repetitions per task and mode under
the least-favorable model above, so it makes substantially more Codex calls.
The script looks at 50%, 75%, and 100% of that design, applying Holm correction
within tasks at local alpha-spending increments of 0.005, 0.015, and 0.030
(cumulative family alpha 0.005, 0.020, and 0.050). It continues while adjusted
intervals neither establish a direction nor fit inside the ±10-point practical
range. At the cap, unresolved outcomes are
reported as **powered but inconclusive**. An explicit
`AGENT_AB_REPETITIONS` value selects a one-shot exploratory run regardless of
whether it is below, equal to, or above the powered count. Set
`--max-repetitions` only to one of the schedule's planned look counts; arbitrary
interim caps are rejected so an alpha allocation cannot be reused. A zero cap
is invalid. Explicit repetition schedules cannot be resumed to a larger count;
use `AGENT_AB_POWERED=1` when later looks may be needed.
Resume also requires the same timeout, effective sandbox, MCP launch
configuration, and Codex profile configuration. The MCP launch settings are
represented in records by a privacy-safe fingerprint; configured paths and
environment values are not written into that fingerprint field. Set
`CODEX_HOME` to a writable Codex home containing the selected profile; generated
fixtures, records, and lifecycle logs remain under a unique temporary directory
(normally `/tmp`) by default:

```bash
AGENT_AB_CODEX_PROFILE=self-hosted \
AGENT_AB_CODEX_API_KEY_FILE=/path/to/private-api-key \
AGENT_AB_CODEX_API_KEY_ENV=SELF_HOSTED_API_KEY \
CODEX_HOME=/path/to/writable-codex-home \
  ./benchmarks/run_agent_ab_experiment.sh
```

Override `AGENT_AB_RUN_DIR`, `AGENT_AB_REPETITIONS`,
`AGENT_AB_POWERED=1`,
`AGENT_AB_SEED`, `AGENT_AB_TIMEOUT_SECONDS`, or `AGENT_AB_TEST_EMBEDDINGS` to
repeat a different experiment. The script also writes
`records.result.json` and `summary.result.json` in the common workload result
format; set `AGENT_AB_EXPERIMENT` and `AGENT_AB_VARIANT` to assign them to an
experiment group (see
[Organizing experiments](workload-results.md#organizing-experiments)).
The test embedding setting defaults to `1` for deterministic, offline runs;
set it to `0` to exercise the configured ONNX model and measure real model
startup and first-query behavior. Keep the model, embedding cache, and other
environment settings identical across paired runs.
To seed the design from current records, set `AGENT_AB_PILOT_RECORDS` and
optionally `AGENT_AB_PILOT_SCHEDULE`; records must use fixture version 5,
rubric version 6, and the same model/configuration. Historical versions are
rejected.
The script uses the synthetic fixture by default; set
`AGENT_AB_FIXTURE_PROFILE=repository-shaped-v1` for the repository-shaped
synthetic profile. Use the lower-level runner commands above for a
privacy-reviewed production-repository fixture and private task manifest.

Create and compare an aggregate agent A/B baseline after a privacy review:

```bash
.venv/bin/python -m benchmarks.benchmark_agent_ab_baseline \
  --summary /tmp/agent-ab-summary.json \
  --create-baseline \
  --output benchmarks/data/benchmark_agent_ab_baseline.json
.venv/bin/python -m benchmarks.benchmark_agent_ab_baseline \
  --summary /tmp/agent-ab-summary.json \
  --baseline benchmarks/data/benchmark_agent_ab_baseline.json \
  --fail-on-regression \
  --output /tmp/agent-ab-comparison.json
```

The baseline uses schema version 2 and stores the summary schema version that
produced its metrics. Task-success rates are not comparable across summary
schema versions because schema 9 uses completed runs as the denominator; such
comparisons are unavailable until the older baseline is regenerated. The
baseline stores agent and embedding model configuration, embedding mode and
cache, fixture, seed, repetition, aggregate metrics, and explicit tolerances
only. Objective task success and affirmative signal retrieval are primary
gated outcomes; invocation completion is reported separately. The checked-in
fixture v1 baseline predates objective scoring and records summary schema
version 1, so its task-success and retrieval values are unavailable. Regenerate
it from a reviewed fixture-v5/rubric-v6 schema-9 experiment before using those
gates. It never stores prompts, transcripts, commands,
captures, or user content. This comparison is a documented manual workflow;
live model calls are not part of required pull-request CI. Update a checked-in
baseline only when fixture or model changes are explained in review.

The current agent-level evaluation supports a provisional routing policy:
prefer MCP for large noisy output and follow-up retrieval, and prefer direct
execution for small targeted inspections. Do not treat this as a universal
default or convert it into hard numeric thresholds yet. The repository-shaped
profile is synthetic, so production-repository behavior should be validated
separately before generalizing the result. Provider-reported token deltas are
diagnostic until a calibration matrix establishes whether usage samples are
cumulative or per-turn.

Compare sequential per-capture retrieval with the consolidated workflow:
```bash
EPHEMERAL_TEST_EMBEDDINGS=1 .venv/bin/python -m benchmarks.benchmark_effectiveness \
  --consolidation-runs 5 --seed 20260907 \
  --output benchmark-effectiveness-consolidation.json
```
This report measures overview and retrieval response bytes, targeted retrieval
success, search/retrieval counts, local processing time, and omitted records.
It models each synthetic scenario as a repository result and does not invoke a
coding-agent model; response-byte reductions therefore describe the MCP data
path, not end-to-end agent performance.

When sharing a result, include the command, seed, repetitions, benchmark
evaluation name, success rate, useful-search rate, byte reduction, and timing
scope. Do not attach generated captures or paste raw command output. Check any
surrounding report or wrapper for repository-specific content before sharing
the benchmark JSON.
