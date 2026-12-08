#!/usr/bin/env bash
# shellcheck shell=bash
set -euo pipefail

benchmark_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_dir="$(cd "$benchmark_dir/.." && pwd)"
cd "$project_dir"
export PYTHONPATH="$project_dir/src:$project_dir${PYTHONPATH:+:$PYTHONPATH}"
python_bin="${PYTHON_BIN:-$project_dir/.venv/bin/python}"
repetitions="${AGENT_AB_REPETITIONS:-}"
powered="${AGENT_AB_POWERED:-0}"
seed="${AGENT_AB_SEED:-20260909}"
timeout_seconds="${AGENT_AB_TIMEOUT_SECONDS:-900}"
fixture_profile="${AGENT_AB_FIXTURE_PROFILE:-synthetic-eb-heavy-v2}"
test_embeddings="${AGENT_AB_TEST_EMBEDDINGS:-1}"
run_dir="${AGENT_AB_RUN_DIR:-}"
experiment="${AGENT_AB_EXPERIMENT:-}"
variant="${AGENT_AB_VARIANT:-}"
codex_profile="${AGENT_AB_CODEX_PROFILE:-}"
codex_api_key_file="${AGENT_AB_CODEX_API_KEY_FILE:-}"
codex_api_key_env="${AGENT_AB_CODEX_API_KEY_ENV:-}"
started_at="$(date -u +%Y-%m-%dT%H:%M:%S+00:00)"

case "$fixture_profile" in
    synthetic-eb-heavy-v2|repository-shaped-v1) ;;
    *)
        echo "AGENT_AB_FIXTURE_PROFILE must be synthetic-eb-heavy-v2 or repository-shaped-v1" >&2
        exit 2
        ;;
esac

if [[ -z "${CODEX_HOME:-}" ]]; then
    echo "CODEX_HOME must point to a writable Codex home" >&2
    exit 2
fi
if [[ ! -d "$CODEX_HOME" || ! -w "$CODEX_HOME" ]]; then
    echo "CODEX_HOME is missing or not writable: $CODEX_HOME" >&2
    exit 2
fi
CODEX_HOME="$(cd "$CODEX_HOME" && pwd)"
export CODEX_HOME
if [[ ! -x "$python_bin" ]]; then
    echo "Python executable not found: $python_bin" >&2
    exit 2
fi
if ! command -v codex >/dev/null 2>&1; then
    echo "codex CLI is not on PATH" >&2
    exit 2
fi
export AGENT_AB_CODEX_PROFILE="$codex_profile"
export AGENT_AB_CODEX_API_KEY_FILE="$codex_api_key_file"
export AGENT_AB_CODEX_API_KEY_ENV="$codex_api_key_env"
if [[ "$test_embeddings" != "0" && "$test_embeddings" != "1" ]]; then
    echo "AGENT_AB_TEST_EMBEDDINGS must be 0 or 1" >&2
    exit 2
fi
if [[ "$powered" != "0" && "$powered" != "1" ]]; then
    echo "AGENT_AB_POWERED must be 0 or 1" >&2
    exit 2
fi
if [[ "$powered" == "1" && -n "${AGENT_AB_REPETITIONS+x}" ]]; then
    echo "AGENT_AB_POWERED=1 cannot be combined with AGENT_AB_REPETITIONS" >&2
    exit 2
fi
if [[ -n "$repetitions" && ! "$repetitions" =~ ^[1-9][0-9]*$ ]]; then
    echo "AGENT_AB_REPETITIONS must be a positive integer" >&2
    exit 2
fi

if ! profile_metadata="$("$python_bin" -B -m benchmarks.codex_profile --format json)"; then
    echo "Codex profile preflight failed" >&2
    exit 2
fi
model="$("$python_bin" -c 'import json,sys; print(json.loads(sys.argv[1])["model_id"])' "$profile_metadata")"
codex_profile="$("$python_bin" -c 'import json,sys; print(json.loads(sys.argv[1])["name"])' "$profile_metadata")"
if [[ -z "$run_dir" ]]; then
    run_dir="$(mktemp -d "${TMPDIR:-/tmp}/agent-ab-run.XXXXXX")"
fi
mkdir -p "$run_dir"

# Experiment group and metadata recorded in both workload result documents so
# list_workload_results.py and compare_workload_results.py can organise runs.
workload_size="${repetitions:-5}"
if [[ "$powered" == "1" ]]; then
    workload_size="powered"
fi
experiment_args=(
    --metadata "model=$model"
    --metadata "task_type=$fixture_profile"
    --metadata "workload_size=$workload_size"
    --metadata "environment=$([[ "$test_embeddings" == "1" ]] && echo test-embeddings || echo onnx)"
    --metadata "started_at=$started_at"
)
if [[ -n "$experiment" ]]; then
    experiment_args+=(--experiment "$experiment")
fi
if [[ -n "$variant" ]]; then
    experiment_args+=(--metadata "variant=$variant")
fi

if [[ "$fixture_profile" == "repository-shaped-v1" ]]; then
    "$python_bin" -m benchmarks.benchmark_agent_ab_repository_fixture \
        --fixture-output "$run_dir/fixture" \
        --manifest-output "$run_dir/tasks.json"
else
    "$python_bin" -m benchmarks.benchmark_agent_ab_fixtures \
        --fixture-output "$run_dir/fixture" \
        --manifest-output "$run_dir/tasks.json"
fi

schedule_args=(
    --schedule-output "$run_dir/schedule.json"
    --seed "$seed"
    --model-config "$model"
    --codex-profile-json "$profile_metadata"
    --repository-fixture "$fixture_profile"
)
if [[ -n "$repetitions" ]]; then
    schedule_args+=(--repetitions "$repetitions")
fi
if [[ "$powered" == "1" ]]; then
    schedule_args+=(--powered)
fi
if [[ -n "${AGENT_AB_PILOT_RECORDS:-}" ]]; then
    schedule_args+=(--pilot-records "$AGENT_AB_PILOT_RECORDS")
    if [[ -n "${AGENT_AB_PILOT_SCHEDULE:-}" ]]; then
        schedule_args+=(--pilot-schedule "$AGENT_AB_PILOT_SCHEDULE")
    fi
fi
"$python_bin" -m benchmarks.benchmark_agent_ab "${schedule_args[@]}"

stage_repetitions_path="$run_dir/stage-repetitions.txt"
if ! "$python_bin" -c 'import json,sys; schedule=json.load(open(sys.argv[1], encoding="utf-8"))["stage_schedule"]; sys.stdout.write("\n".join(str(item["repetitions"]) for item in schedule) + ("\n" if schedule else ""))' \
    "$run_dir/schedule.json" > "$stage_repetitions_path"; then
    echo "Failed to parse agent A/B stage schedule: $run_dir/schedule.json" >&2
    exit 2
fi
mapfile -t stage_repetitions < "$stage_repetitions_path"
if [[ ${#stage_repetitions[@]} -eq 0 ]]; then
    echo "Agent A/B stage schedule is empty: $run_dir/schedule.json" >&2
    exit 2
fi
for stage_count in "${stage_repetitions[@]}"; do
    if [[ ! "$stage_count" =~ ^[1-9][0-9]*$ ]]; then
        echo "Agent A/B stage schedule contains an invalid repetition count: $stage_count" >&2
        exit 2
    fi
done
resume_args=()
for stage_count in "${stage_repetitions[@]}"; do
    EPHEMERAL_TEST_EMBEDDINGS="$test_embeddings" CODEX_HOME="$CODEX_HOME" \
    "$python_bin" -m benchmarks.run_codex_agent_ab \
        --schedule "$run_dir/schedule.json" \
        --tasks "$run_dir/tasks.json" \
        --repository "$run_dir/fixture" \
        --repository-fixture "$fixture_profile" \
        --mcp-module ephemeral_buffer_mcp.server \
        --mcp-python-path "$project_dir/src" \
        --mcp-python "$python_bin" \
        --allow-mcp-approvals \
        --require-mcp-calls \
        --sandbox read-only \
        --timeout "$timeout_seconds" \
        --max-repetitions "$stage_count" \
        --diagnostic-log-dir "$run_dir/lifecycle" \
        --output "$run_dir/records.json" \
        --result "$run_dir/records.result.json" \
        "${resume_args[@]}" \
        "${experiment_args[@]}"

    "$python_bin" -m benchmarks.benchmark_agent_ab \
        --records "$run_dir/records.json" \
        --output "$run_dir/summary.json" \
        --result "$run_dir/summary.result.json" \
        "${experiment_args[@]}"
    continue_stage="$("$python_bin" -c 'import json,sys; print("1" if json.load(open(sys.argv[1], encoding="utf-8")).get("statistical_adequacy", {}).get("continue") else "0")' "$run_dir/summary.json")"
    if [[ "$continue_stage" != "1" ]]; then
        break
    fi
    resume_args=(--resume)
done

echo "Run complete:"
echo "  records: $run_dir/records.json"
echo "  summary: $run_dir/summary.json"
echo "  workload results: $run_dir/records.result.json $run_dir/summary.result.json"
echo "  lifecycle: $run_dir/lifecycle/"
