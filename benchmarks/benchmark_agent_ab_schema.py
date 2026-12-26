"""Agent A/B schema constants, validation, and compatibility contracts."""

import math
import re
from typing import Any

SCHEMA_VERSION = 2

SUMMARY_SCHEMA_VERSION = 9

RECORDS_SCHEMA_VERSION = 15

TASK_FIXTURE_VERSION = 5

TASK_RUBRIC_VERSION = 6

MODES = ("control", "mcp")

LINE_REFERENCE_DIAGNOSTIC_CATEGORIES = (
    "recognized_reference",
    "expected_number_present_unrecognized_format",
    "expected_number_absent",
)

MCP_FAILURE_CATEGORIES = (
    "validation",
    "timeout",
    "socket",
    "embedding",
    "eviction",
    "other",
)

MCP_REQUEST_TYPES = (
    "null",
    "boolean",
    "integer",
    "number",
    "string",
    "bytes",
    "array",
    "object",
    "other",
)

MCP_RESULT_STATUSES = ("error", "text_error", "exception")

MCP_FAILURE_DIAGNOSTIC_FIELDS = (
    "error_code",
    "request_shape",
    "result_status",
    "capture_id_supplied",
    "cursor_supplied",
)

MCP_TOOL_EVENT_NAMES = (
    "mcp_tool_started",
    "mcp_tool_completed",
    "mcp_tool_result_failed",
    "mcp_tool_failed",
)

CODEX_PROFILE_IDENTITY_FIELDS = {"name", "model_id", "provider_id", "config_sha256"}

DEFAULT_AGENT_AB_SEED = 20260909

DEFAULT_EXPLORATORY_REPETITIONS = 5

DEFAULT_DESIGN_SEED = 20261031

DEFAULT_POWER_SIMULATIONS = 1000

DEFAULT_ALPHA = 0.05

PILOT_PARAMETER_FAMILY_ALPHA = DEFAULT_ALPHA

DEFAULT_EFFECT = 0.10

DEFAULT_TARGET_POWER = 0.80

DEFAULT_PRACTICAL_EFFECT = 0.10

STAGE_PERCENTAGES = (50, 75, 100)

STAGE_ALPHA_SPENDING = (0.005, 0.015, 0.030)

FINAL_LOOK_ALPHA = STAGE_ALPHA_SPENDING[-1]

SCENARIO_EFFECTS = (0.05, 0.10, 0.20)

SCENARIO_POWERS = (0.80, 0.90)

EXPOSURE_STATES = (
    "criterion_hit",
    "response_without_criterion_hit",
    "no_successful_response",
)

TASKS = (
    {"id": "targeted-inspection", "category": "small-targeted-output"},
    {"id": "noisy-test-failure", "category": "noisy-test-output"},
    {"id": "build-log-search", "category": "noisy-build-output"},
    {"id": "follow-up-context", "category": "search-and-retrieval"},
)

RUN_KEYS = {
    "task_id",
    "repetition",
    "mode",
    "completed",
    "signal_retrieved",
    "duration_seconds",
    "tool_calls",
    "repeated_commands",
    "context_bytes",
    "peak_rss_bytes",
}

RUN_KEYS_V2 = RUN_KEYS - {"context_bytes"} | {
    "context_bytes_proxy",
    "exit_code",
    "failure_reason",
    "mcp_tool_calls",
    "input_tokens",
    "output_tokens",
}

RUN_KEYS_V3 = RUN_KEYS_V2 | {"input_token_samples", "output_token_samples"}

RUN_KEYS_V4 = RUN_KEYS_V3 | {"prompt_bytes_proxy", "output_bytes_proxy"}

DATA_PATH_BYTE_FIELDS = (
    "capture_input_bytes",
    "capture_retained_bytes",
    "capture_original_bytes",
    "tool_response_bytes",
    "search_response_bytes",
    "retrieval_response_bytes",
    "socket_request_bytes",
    "socket_response_bytes",
)

RUN_KEYS_V5 = RUN_KEYS_V4 | set(DATA_PATH_BYTE_FIELDS)

RUN_KEYS_V6 = RUN_KEYS_V5 | {"task_success"}

RUN_KEYS_V7 = RUN_KEYS_V6 | {"criterion_passes"}

RUN_KEYS_V8 = RUN_KEYS_V7 | {
    "criterion_search_response_hits",
    "criterion_slice_response_hits",
    "search_capture_responses",
    "get_capture_slice_responses",
}

RUN_KEYS_V9 = RUN_KEYS_V8

RUN_KEYS_V10 = RUN_KEYS_V9

RUN_KEYS_V11 = RUN_KEYS_V10

RUN_KEYS_V12 = RUN_KEYS_V11 | {"line_reference_diagnostics"}

RUN_KEYS_V13 = RUN_KEYS_V12 | {"mcp_tool_failures"}

RUN_KEYS_V14 = RUN_KEYS_V13 | {"mcp_invocation_timeout"}

METRICS = (
    "completed",
    "task_success",
    "signal_retrieved",
    "duration_seconds",
    "tool_calls",
    "mcp_tool_calls",
    "repeated_commands",
    "context_bytes_proxy",
    "peak_rss_bytes",
)

PROTOCOL_FIELDS = (
    "model_config",
    "repository_fixture",
    "environment",
    "reset_policy",
    "agent_adapter",
    "embedding_mode",
    "embedding_model",
    "embedding_cache",
    "effective_sandbox",
    "mcp_launch_fingerprint",
    "mcp_server_policy",
    "task_manifest_sha256",
)

LEGACY_PROTOCOL_FIELDS = PROTOCOL_FIELDS[:5]

CONTEXT_PROXY_NOTE = (
    "prompt plus event envelope bytes; the agent CLI does not expose context size"
)

RECORD_MEASUREMENTS = {
    "duration_seconds": ("wall_time_seconds", "seconds"),
    "tool_calls": ("tool_calls", "count"),
    "mcp_tool_calls": ("mcp_tool_calls", "count"),
    "repeated_commands": ("repeated_commands", "count"),
    "context_bytes_proxy": ("context_bytes", "bytes"),
    "prompt_bytes_proxy": ("prompt_bytes", "bytes"),
    "output_bytes_proxy": ("output_bytes", "bytes"),
    "peak_rss_bytes": ("peak_rss_bytes", "bytes"),
    "input_tokens": ("input_tokens", "tokens"),
    "output_tokens": ("output_tokens", "tokens"),
    **{field: (field, "bytes") for field in DATA_PATH_BYTE_FIELDS},
}

PAIRED_MEASUREMENTS = {
    "completed": ("invocation_completion_rate", "ratio"),
    "task_success": ("success_rate", "ratio"),
    "signal_retrieved": ("signal_retrieval_rate", "ratio"),
    **RECORD_MEASUREMENTS,
}


def _validate_protocol(protocol: Any, records_schema_version: int = 1) -> None:
    from benchmarks.benchmark_agent_ab_design import _validate_codex_profile_identity

    if not isinstance(protocol, dict):
        raise ValueError("records protocol metadata is required")
    for field in LEGACY_PROTOCOL_FIELDS:
        value = protocol.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"records protocol field {field} must be a non-empty identifier"
            )
    # Embedding metadata was added after records schema versions 1-4. Preserve
    # validation of those historical records while validating new metadata
    # whenever it is present.
    for field in PROTOCOL_FIELDS[len(LEGACY_PROTOCOL_FIELDS) :]:
        if field in protocol:
            value = protocol[field]
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"records protocol field {field} must be a non-empty identifier"
                )
    if "codex_profile" in protocol:
        _validate_codex_profile_identity(protocol["codex_profile"])
    timeout = protocol.get("timeout_seconds")
    if timeout is not None and (
        isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1
    ):
        raise ValueError("records protocol timeout_seconds must be a positive integer")
    effective_sandbox = protocol.get("effective_sandbox")
    if effective_sandbox is not None and effective_sandbox not in (
        "read-only",
        "workspace-write",
    ):
        raise ValueError("records protocol effective_sandbox is invalid")
    fingerprint = protocol.get("mcp_launch_fingerprint")
    if fingerprint is not None and (
        not isinstance(fingerprint, str)
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", fingerprint)
    ):
        raise ValueError(
            "records protocol mcp_launch_fingerprint must be a SHA-256 fingerprint"
        )
    if records_schema_version >= 13:
        if not isinstance(protocol.get("structured_final_answers"), bool):
            raise ValueError(
                "records protocol structured_final_answers must be boolean"
            )
        schema_fingerprint = protocol.get("answer_schema_sha256")
        if not isinstance(schema_fingerprint, str) or not re.fullmatch(
            r"sha256:[0-9a-f]{64}", schema_fingerprint
        ):
            raise ValueError(
                "records protocol answer_schema_sha256 must be a SHA-256 fingerprint"
            )
        if records_schema_version >= 15:
            manifest_fingerprint = protocol.get("task_manifest_sha256")
            if not isinstance(manifest_fingerprint, str) or not re.fullmatch(
                r"sha256:[0-9a-f]{64}", manifest_fingerprint
            ):
                raise ValueError(
                    "records protocol task_manifest_sha256 must be a SHA-256 fingerprint"
                )
        max_tool_calls = protocol.get("max_tool_calls")
        if max_tool_calls is not None and (
            isinstance(max_tool_calls, bool)
            or not isinstance(max_tool_calls, int)
            or max_tool_calls < 1
        ):
            raise ValueError(
                "records protocol max_tool_calls must be null or a positive integer"
            )
    if records_schema_version >= 11:
        if timeout is None:
            raise ValueError("current records protocol requires timeout_seconds")
        if effective_sandbox is None:
            raise ValueError("current records protocol requires effective_sandbox")
        if fingerprint is None:
            raise ValueError("current records protocol requires mcp_launch_fingerprint")


def _run_key(record: dict[str, Any]) -> tuple[int, str, str]:
    return (int(record["repetition"]), record["task_id"], record["mode"])


def _stage_repetition_counts(schedule: dict[str, Any]) -> list[int]:
    """Return valid, strictly increasing repetition counts for planned looks."""
    looks = schedule.get("stage_schedule")
    if not isinstance(looks, list) or not looks:
        return []
    counts = []
    for look in looks:
        if not isinstance(look, dict):
            raise ValueError("schedule stage_schedule entries must be objects")
        count = look.get("repetitions")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("schedule stage repetitions must be positive integers")
        if counts and count <= counts[-1]:
            raise ValueError("schedule stage repetitions must be strictly increasing")
        counts.append(count)
    return counts


def _is_nonnegative_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 0
    return isinstance(value, float) and math.isfinite(value) and value >= 0


def validate_records(
    payload: dict[str, Any],
    schedule: dict[str, Any],
    *,
    allow_staged_prefix: bool = False,
) -> list[dict[str, Any]]:
    """Validate balanced metadata-only agent records against a schedule."""
    if (
        payload.get("schema_version") not in (1, SCHEMA_VERSION)
        or payload.get("benchmark") != "agent-ab"
    ):
        raise ValueError("records schema or benchmark name is invalid")
    if payload.get("task_fixture_version") != schedule.get("task_fixture_version"):
        raise ValueError("records task_fixture_version does not match schedule")
    payload_rubric = payload.get("task_rubric_version")
    schedule_rubric = schedule.get("task_rubric_version")
    if (
        payload_rubric is not None
        and schedule_rubric is not None
        and payload_rubric != schedule_rubric
    ):
        raise ValueError("records task_rubric_version does not match schedule")
    records_schema_version = payload.get("records_schema_version", 1)
    if isinstance(records_schema_version, bool) or not isinstance(
        records_schema_version, int
    ):
        raise ValueError("records schema version must be an integer")
    if records_schema_version not in range(1, RECORDS_SCHEMA_VERSION + 1):
        raise ValueError("records schema version is unsupported")
    _validate_protocol(payload.get("protocol"), records_schema_version)
    if records_schema_version == 12 and (
        payload.get("task_fixture_version") != 4
        or schedule.get("task_fixture_version") != 4
        or payload_rubric not in (5, 6)
        or schedule_rubric not in (5, 6)
    ):
        raise ValueError(
            "records schema version 12 requires matching fixture-v4/rubric-v5 or rubric-v6 metadata"
        )
    if records_schema_version >= 13 and (
        payload.get("task_fixture_version") != TASK_FIXTURE_VERSION
        or schedule.get("task_fixture_version") != TASK_FIXTURE_VERSION
        or payload_rubric != TASK_RUBRIC_VERSION
        or schedule_rubric != TASK_RUBRIC_VERSION
    ):
        raise ValueError(
            f"records schema version {records_schema_version} requires "
            "matching fixture-v5/rubric-v6 metadata"
        )
    if 10 <= records_schema_version <= 11 and (
        payload_rubric != 4 or schedule_rubric != 4
    ):
        raise ValueError("records schema versions 10 and 11 require rubric-v4 metadata")
    run_keys = (
        RUN_KEYS
        if records_schema_version == 1
        else RUN_KEYS_V2
        if records_schema_version == 2
        else RUN_KEYS_V3
        if records_schema_version == 3
        else RUN_KEYS_V4
        if records_schema_version == 4
        else RUN_KEYS_V5
        if records_schema_version == 5
        else RUN_KEYS_V6
        if records_schema_version == 6
        else RUN_KEYS_V7
        if records_schema_version == 7
        else RUN_KEYS_V8
        if records_schema_version == 8
        else RUN_KEYS_V14
        if records_schema_version >= 14
        else RUN_KEYS_V13
        if records_schema_version == 13
        else RUN_KEYS_V12
        if records_schema_version == 12
        else RUN_KEYS_V11
    )
    expected = {_run_key(item): item for item in schedule.get("schedule", [])}
    runs = payload.get("runs")
    if not isinstance(runs, list):
        raise ValueError("records runs must be a list")
    actual = {}
    criterion_counts_by_task: dict[str, int] = {}
    criterion_diagnostic_indices_by_task: dict[str, list[int]] = {}
    for record in runs:
        if not isinstance(record, dict) or set(record) != run_keys:
            raise ValueError(
                "each run must contain exactly the documented metadata fields"
            )
        key = _run_key(record)
        if key not in expected:
            raise ValueError(f"run is not present in schedule: {key}")
        if key in actual:
            raise ValueError(f"duplicate run: {key}")
        if not isinstance(record["task_id"], str) or record["mode"] not in MODES:
            raise ValueError(f"invalid task or mode in run: {key}")
        if not isinstance(record["repetition"], int) or record["repetition"] < 1:
            raise ValueError(f"invalid repetition in run: {key}")
        for field in ("completed", "signal_retrieved"):
            if not isinstance(record[field], bool):
                raise ValueError(f"{field} must be boolean in run: {key}")
        if records_schema_version >= 6 and not isinstance(record["task_success"], bool):
            raise ValueError(f"task_success must be boolean in run: {key}")
        if records_schema_version >= 7:
            criterion_passes = record["criterion_passes"]
            if (
                not isinstance(criterion_passes, list)
                or len(criterion_passes) < 2
                or any(not isinstance(passed, bool) for passed in criterion_passes)
            ):
                raise ValueError(
                    f"criterion_passes must contain at least two booleans in run: {key}"
                )
            prior_count = criterion_counts_by_task.setdefault(
                record["task_id"], len(criterion_passes)
            )
            if len(criterion_passes) != prior_count:
                raise ValueError(
                    f"criterion_passes length must be consistent for task: {record['task_id']}"
                )
            if record["task_success"] and not all(criterion_passes):
                raise ValueError(
                    f"task_success requires every criterion to pass in run: {key}"
                )
        if records_schema_version >= 12:
            diagnostics = record["line_reference_diagnostics"]
            if not isinstance(diagnostics, list):
                raise ValueError(
                    f"line_reference_diagnostics must be a list in run: {key}"
                )
            diagnostic_indices = []
            for diagnostic in diagnostics:
                if not isinstance(diagnostic, dict) or set(diagnostic) != {
                    "criterion_index",
                    "category",
                }:
                    raise ValueError(
                        f"line-reference diagnostics may contain only criterion_index and category in run: {key}"
                    )
                criterion_index = diagnostic["criterion_index"]
                category = diagnostic["category"]
                if (
                    isinstance(criterion_index, bool)
                    or not isinstance(criterion_index, int)
                    or not 1 <= criterion_index <= len(record["criterion_passes"])
                ):
                    raise ValueError(
                        f"line-reference diagnostic criterion_index is invalid in run: {key}"
                    )
                if (
                    not isinstance(category, str)
                    or category not in LINE_REFERENCE_DIAGNOSTIC_CATEGORIES
                ):
                    raise ValueError(
                        f"line-reference diagnostic category is invalid in run: {key}"
                    )
                diagnostic_indices.append(criterion_index)
            if diagnostic_indices != sorted(set(diagnostic_indices)):
                raise ValueError(
                    f"line-reference diagnostic criterion indexes must be unique and ordered in run: {key}"
                )
            prior_indices = criterion_diagnostic_indices_by_task.setdefault(
                record["task_id"], diagnostic_indices
            )
            if diagnostic_indices != prior_indices:
                raise ValueError(
                    f"line-reference diagnostic indexes must be consistent for task: {record['task_id']}"
                )
        if records_schema_version >= 13:
            failures = record["mcp_tool_failures"]
            if not isinstance(failures, list):
                raise ValueError(f"mcp_tool_failures must be a list in run: {key}")
            if record["mode"] == "control" and failures:
                raise ValueError(
                    f"MCP tool failures must be empty for control runs: {key}"
                )
            failure_fields = (
                {
                    "tool",
                    "category",
                    "kind",
                    "error_code",
                    "request_shape",
                    "result_status",
                    "capture_id_supplied",
                    "cursor_supplied",
                    "duration_ms",
                }
                if records_schema_version >= 14
                else {"tool", "category", "kind", "duration_ms"}
            )
            for failure in failures:
                if not isinstance(failure, dict) or set(failure) != failure_fields:
                    raise ValueError(
                        f"MCP tool failure fields are invalid in run: {key}"
                    )
                if not isinstance(failure["tool"], str) or not re.fullmatch(
                    r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", failure["tool"]
                ):
                    raise ValueError(f"MCP tool failure tool is invalid in run: {key}")
                if failure["category"] not in MCP_FAILURE_CATEGORIES:
                    raise ValueError(
                        f"MCP tool failure category is invalid in run: {key}"
                    )
                if failure["kind"] not in ("result", "exception"):
                    raise ValueError(f"MCP tool failure kind is invalid in run: {key}")
                if not _is_nonnegative_finite_number(failure["duration_ms"]):
                    raise ValueError(
                        f"MCP tool failure duration is invalid in run: {key}"
                    )
                if records_schema_version >= 14:
                    diagnostic_values = [
                        failure[field] for field in MCP_FAILURE_DIAGNOSTIC_FIELDS
                    ]
                    diagnostics_available = all(
                        value is not None for value in diagnostic_values
                    )
                    if (
                        any(value is not None for value in diagnostic_values)
                        and not diagnostics_available
                    ):
                        raise ValueError(
                            f"MCP tool failure diagnostics are incomplete in run: {key}"
                        )
                    if diagnostics_available:
                        request_shape = failure["request_shape"]
                        shape_is_valid = isinstance(request_shape, dict) and all(
                            isinstance(argument_name, str)
                            and re.fullmatch(
                                r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", argument_name
                            )
                            and argument_type in MCP_REQUEST_TYPES
                            for argument_name, argument_type in request_shape.items()
                        )
                        if (
                            not isinstance(failure["error_code"], str)
                            or not re.fullmatch(
                                r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", failure["error_code"]
                            )
                            or not shape_is_valid
                            or failure["result_status"] not in MCP_RESULT_STATUSES
                            or not isinstance(failure["capture_id_supplied"], bool)
                            or not isinstance(failure["cursor_supplied"], bool)
                        ):
                            raise ValueError(
                                f"MCP tool failure diagnostics are invalid in run: {key}"
                            )
                        if failure["kind"] == "exception" and (
                            failure["result_status"] != "exception"
                            or not failure["error_code"].startswith("exception_")
                        ):
                            raise ValueError(
                                f"MCP tool exception diagnostics are invalid in run: {key}"
                            )
        if records_schema_version >= 14:
            timeout_summary = record["mcp_invocation_timeout"]
            expected_timeout = (
                record["mode"] == "mcp" and record["failure_reason"] == "timeout"
            )
            if not expected_timeout:
                if timeout_summary is not None:
                    raise ValueError(
                        f"mcp_invocation_timeout must be null in run: {key}"
                    )
            elif not isinstance(timeout_summary, dict) or set(timeout_summary) != {
                "last_tool_event",
                "last_tool_name",
                "last_tool_call_id",
                "pending_tool_calls",
                "no_tool_event",
            }:
                raise ValueError(
                    f"mcp_invocation_timeout fields are invalid in run: {key}"
                )
            else:
                last_tool_event = timeout_summary["last_tool_event"]
                last_tool_name = timeout_summary["last_tool_name"]
                last_tool_call_id = timeout_summary["last_tool_call_id"]
                pending_tool_calls = timeout_summary["pending_tool_calls"]
                if (
                    not isinstance(timeout_summary["no_tool_event"], bool)
                    or isinstance(pending_tool_calls, bool)
                    or not isinstance(pending_tool_calls, int)
                    or pending_tool_calls < 0
                ):
                    raise ValueError(
                        f"mcp_invocation_timeout summary is invalid in run: {key}"
                    )
                if timeout_summary["no_tool_event"]:
                    if any(
                        value is not None
                        for value in (
                            last_tool_event,
                            last_tool_name,
                            last_tool_call_id,
                        )
                    ):
                        raise ValueError(
                            f"mcp_invocation_timeout no-tool-event summary is invalid in run: {key}"
                        )
                elif (
                    last_tool_event not in MCP_TOOL_EVENT_NAMES
                    or not isinstance(last_tool_name, str)
                    or not re.fullmatch(
                        r"[A-Za-z_][A-Za-z0-9_.-]{0,127}", last_tool_name
                    )
                    or not isinstance(last_tool_call_id, str)
                    or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", last_tool_call_id)
                ):
                    raise ValueError(
                        f"mcp_invocation_timeout tool summary is invalid in run: {key}"
                    )
        if records_schema_version >= 8:
            exposure_fields = (
                "criterion_search_response_hits",
                "criterion_slice_response_hits",
            )
            if record["mode"] == "control":
                if any(record[field] is not None for field in exposure_fields):
                    raise ValueError(
                        f"MCP response exposure must be null for control runs: {key}"
                    )
                if (
                    record["search_capture_responses"] != 0
                    or record["get_capture_slice_responses"] != 0
                ):
                    raise ValueError(
                        f"MCP response counts must be zero for control runs: {key}"
                    )
            else:
                for field in exposure_fields:
                    values = record[field]
                    if (
                        not isinstance(values, list)
                        or len(values) != len(record["criterion_passes"])
                        or any(not isinstance(value, bool) for value in values)
                    ):
                        raise ValueError(
                            f"{field} must align with criterion_passes in run: {key}"
                        )
            for field in ("search_capture_responses", "get_capture_slice_responses"):
                value = record[field]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(
                        f"{field} must be a non-negative integer in run: {key}"
                    )
        numeric_fields = (
            "duration_seconds",
            "tool_calls",
            "repeated_commands",
            "peak_rss_bytes",
        )
        if records_schema_version == 1:
            numeric_fields += ("context_bytes",)
        elif records_schema_version < 4:
            numeric_fields += ("context_bytes_proxy", "mcp_tool_calls")
        else:
            numeric_fields += (
                "context_bytes_proxy",
                "prompt_bytes_proxy",
                "output_bytes_proxy",
                "mcp_tool_calls",
            )
        for field in numeric_fields:
            value = record[field]
            if not _is_nonnegative_finite_number(value):
                raise ValueError(f"{field} must be a non-negative number in run: {key}")
        if records_schema_version >= 2:
            if record["exit_code"] is not None and (
                isinstance(record["exit_code"], bool)
                or not isinstance(record["exit_code"], int)
            ):
                raise ValueError(f"exit_code must be an integer or null in run: {key}")
            if record["failure_reason"] is not None and not isinstance(
                record["failure_reason"], str
            ):
                raise ValueError(
                    f"failure_reason must be a string or null in run: {key}"
                )
            for field in ("input_tokens", "output_tokens"):
                value = record[field]
                if value is not None and not _is_nonnegative_finite_number(value):
                    raise ValueError(
                        f"{field} must be a non-negative number or null in run: {key}"
                    )
        if records_schema_version >= 3:
            for field in ("input_token_samples", "output_token_samples"):
                samples = record[field]
                if not isinstance(samples, list):
                    raise ValueError(f"{field} must be a list in run: {key}")
                if any(not _is_nonnegative_finite_number(value) for value in samples):
                    raise ValueError(
                        f"{field} must contain non-negative numbers in run: {key}"
                    )
        if records_schema_version >= 4:
            if (
                record["prompt_bytes_proxy"] + record["output_bytes_proxy"]
                != record["context_bytes_proxy"]
            ):
                raise ValueError(
                    f"context byte proxy components must sum to the total in run: {key}"
                )
        if records_schema_version >= 5:
            for field in DATA_PATH_BYTE_FIELDS:
                value = record[field]
                if not _is_nonnegative_finite_number(value):
                    raise ValueError(
                        f"{field} must be a non-negative number in run: {key}"
                    )
        actual[key] = record
    missing = sorted(set(expected) - set(actual))
    if missing:
        if not allow_staged_prefix or not actual:
            raise ValueError(f"records are missing scheduled runs: {missing[0]}")
        completed_repetitions = sorted(
            {record["repetition"] for record in actual.values()}
        )
        last_repetition = completed_repetitions[-1]
        if completed_repetitions != list(range(1, last_repetition + 1)):
            raise ValueError(
                "staged records must contain a contiguous repetition prefix"
            )
        if last_repetition not in _stage_repetition_counts(schedule):
            raise ValueError("staged records must end at a planned stage look")
        expected_prefix = {
            key
            for key, item in expected.items()
            if item["repetition"] <= last_repetition
        }
        if set(actual) != expected_prefix:
            raise ValueError(
                "staged records must contain every matched run through the latest repetition"
            )
    return list(actual.values())


def validate_schedule_extension(
    previous_schedule: dict[str, Any],
    extended_schedule: dict[str, Any],
) -> None:
    """Require an extension to preserve the seed, rubric, and full old prefix."""
    from benchmarks.benchmark_agent_ab_design import schedule_uses_staged_looks

    previous_staged = schedule_uses_staged_looks(previous_schedule)
    if not previous_staged and extended_schedule.get(
        "repetitions", 0
    ) > previous_schedule.get("repetitions", 0):
        raise ValueError(
            "exploratory schedules cannot be extended; use a powered staged schedule"
        )
    stable_fields = (
        "benchmark",
        "seed",
        "task_fixture_version",
        "task_rubric_version",
        "tasks",
        "modes",
        "model_config",
        "codex_profile",
        "repository_fixture",
        "selected_design_repetitions",
        "repetitions_explicit",
        "statistical_design",
    )
    for field in stable_fields:
        if previous_schedule.get(field) != extended_schedule.get(field):
            raise ValueError(f"schedule extension changed {field}")
    if previous_schedule.get("stage_schedule") != extended_schedule.get(
        "stage_schedule"
    ):
        raise ValueError("schedule extension changed stage_schedule")
    previous_items = previous_schedule.get("schedule")
    extended_items = extended_schedule.get("schedule")
    if not isinstance(previous_items, list) or not isinstance(extended_items, list):
        raise ValueError("schedule extension requires schedule item lists")
    if (
        len(extended_items) < len(previous_items)
        or extended_items[: len(previous_items)] != previous_items
    ):
        raise ValueError(
            "schedule extension must preserve the previous schedule as an exact prefix"
        )
    if extended_schedule.get("repetitions", 0) < previous_schedule.get(
        "repetitions", 0
    ):
        raise ValueError("schedule extension cannot reduce planned repetitions")
