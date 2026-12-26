"""Agent A/B statistical summaries and workload-result conversion."""

import statistics
from typing import Any
import benchmarks.workload_results as wr
from benchmarks.agent_ab_statistics import (
    exact_mcnemar_pvalue,
    holm_adjust,
    newcombe_paired_score_interval,
)

from benchmarks.benchmark_agent_ab_schema import (
    CONTEXT_PROXY_NOTE,
    DATA_PATH_BYTE_FIELDS,
    DEFAULT_ALPHA,
    DEFAULT_PRACTICAL_EFFECT,
    EXPOSURE_STATES,
    LINE_REFERENCE_DIAGNOSTIC_CATEGORIES,
    MCP_FAILURE_DIAGNOSTIC_FIELDS,
    METRICS,
    MODES,
    PAIRED_MEASUREMENTS,
    RECORD_MEASUREMENTS,
    SUMMARY_SCHEMA_VERSION,
    TASKS,
    TASK_FIXTURE_VERSION,
    TASK_RUBRIC_VERSION,
    validate_records,
)

from benchmarks.benchmark_agent_ab_design import (
    schedule_is_powered,
    schedule_uses_staged_looks,
)


def _metric_value(record: dict[str, Any], metric: str) -> float:
    """Read a normalized metric from either records schema version."""
    if metric == "context_bytes_proxy":
        return float(record.get("context_bytes_proxy", record.get("context_bytes", 0)))
    return float(record.get(metric, 0))


def _invocation_completed(
    record: dict[str, Any], records_schema_version: int
) -> bool | None:
    """Return invocation completion when the records schema can distinguish it."""
    if records_schema_version >= 6:
        return record["completed"]
    if records_schema_version >= 2:
        exit_code = record.get("exit_code")
        return exit_code == 0 if exit_code is not None else None
    return None


def _optional_stats(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [record[field] for record in records if record.get(field) is not None]
    if not values:
        return {"available": False, "count": 0}
    result = _stats([float(value) for value in values])
    result["available"] = True
    return result


def _optional_positive_stats(
    records: list[dict[str, Any]], field: str
) -> dict[str, Any]:
    """Summarize measurements where zero is the documented unavailable sentinel."""
    values = [record[field] for record in records if record.get(field, 0) > 0]
    if not values:
        return {"available": False, "count": 0}
    result = _stats([float(value) for value in values])
    result["available"] = True
    return result


def _stats(values: list[float]) -> dict[str, float | int]:
    count = len(values)
    mean = statistics.mean(values) if values else 0.0
    deviation = statistics.stdev(values) if count > 1 else 0.0
    return {
        "count": count,
        "mean": mean,
        "stdev": deviation,
        "ci95_half_width": 1.96 * deviation / (count**0.5) if count > 1 else 0.0,
    }


def _usage_accounting(records: list[dict[str, Any]], field: str) -> dict[str, Any]:
    """Describe observed usage sequences without asserting their semantics."""
    sequences = [record.get(field, []) for record in records if record.get(field)]
    sample_counts = [len(sequence) for sequence in sequences]
    multi_sample_sequences = [sequence for sequence in sequences if len(sequence) > 1]
    monotonic_count = sum(
        all(current >= previous for previous, current in zip(sequence, sequence[1:]))
        for sequence in multi_sample_sequences
    )
    non_monotonic_count = len(multi_sample_sequences) - monotonic_count
    if not sequences:
        observation = "unavailable"
    elif not multi_sample_sequences:
        observation = "insufficient_samples"
    elif non_monotonic_count:
        observation = "non_monotonic_samples"
    else:
        observation = "monotonic_samples_inconclusive"
    empty_stats = {"count": 0, "mean": 0.0, "stdev": 0.0, "ci95_half_width": 0.0}
    return {
        "runs_with_samples": len(sequences),
        "runs_with_multiple_samples": len(multi_sample_sequences),
        "sample_count": _stats([float(value) for value in sample_counts]),
        "monotonic_runs": monotonic_count,
        "non_monotonic_runs": non_monotonic_count,
        "first_to_last_delta": (
            _stats(
                [
                    float(sequence[-1] - sequence[0])
                    for sequence in multi_sample_sequences
                ]
            )
            if multi_sample_sequences
            else empty_stats
        ),
        "observation": observation,
        "interpretation": (
            "Monotonic samples may be cumulative or per-turn; use a controlled calibration matrix."
            if observation == "monotonic_samples_inconclusive"
            else "Inspect sample boundaries and event types before interpreting token totals."
        ),
    }


def _statistical_adequacy(
    runs: list[dict[str, Any]],
    schedule: dict[str, Any],
    records_schema_version: int,
    records_rubric_version: int | None,
) -> dict[str, Any]:
    """Summarize paired binary evidence and staged stopping decisions."""
    design = schedule.get("statistical_design")
    if records_schema_version < 6 or not isinstance(design, dict):
        return {
            "status": "unknown",
            "adequacy_known": False,
            "continue": False,
            "reason": (
                "legacy records lack paired objective outcomes"
                if records_schema_version < 6
                else "summary predates the statistical design metadata"
            ),
            "tasks": {},
        }
    if (
        schedule.get("task_fixture_version") != TASK_FIXTURE_VERSION
        or schedule.get("task_rubric_version") != TASK_RUBRIC_VERSION
        or records_rubric_version != TASK_RUBRIC_VERSION
    ):
        return {
            "status": "unknown",
            "adequacy_known": False,
            "continue": False,
            "reason": "statistical evidence cannot be pooled across fixture or rubric versions",
            "tasks": {},
        }

    grouped: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for record in runs:
        grouped.setdefault((record["repetition"], record["task_id"]), {})[
            record["mode"]
        ] = record
    attempted_pairs_by_task: dict[str, list[dict[str, Any]]] = {
        task["id"]: [] for task in TASKS
    }
    for (_, task_id), pair in grouped.items():
        if task_id in attempted_pairs_by_task and set(pair) == set(MODES):
            attempted_pairs_by_task[task_id].append(pair)
    pairs_by_task = {
        task_id: [
            pair for pair in pairs if all(pair[mode]["completed"] for mode in MODES)
        ]
        for task_id, pairs in attempted_pairs_by_task.items()
    }
    attempted_counts = {
        task_id: len(pairs) for task_id, pairs in attempted_pairs_by_task.items()
    }
    counts = {task_id: len(pairs) for task_id, pairs in pairs_by_task.items()}
    attempted = min(attempted_counts.values(), default=0)
    completed = min(counts.values(), default=0)
    planned = int(schedule.get("repetitions", 0))
    target = int(
        schedule.get(
            "selected_design_repetitions", design.get("selected_repetitions", planned)
        )
    )
    powered = schedule_is_powered(schedule)
    exploratory_override = not powered
    looks = schedule.get("stage_schedule", [])
    look = next(
        (item for item in reversed(looks) if attempted >= item.get("repetitions", 0)),
        None,
    )
    if look is None and looks:
        look = looks[0]
    alpha_increment = (
        float(look.get("alpha_spending", DEFAULT_ALPHA)) if look else DEFAULT_ALPHA
    )
    cumulative_alpha = (
        float(look.get("cumulative_alpha", alpha_increment)) if look else DEFAULT_ALPHA
    )
    alpha = alpha_increment
    simultaneous_confidence = 1.0 - alpha / max(1, len(pairs_by_task))
    p_values: list[float | None] = []
    interim: dict[str, dict[str, Any]] = {}
    for task in TASKS:
        task_id = task["id"]
        pairs = sorted(
            pairs_by_task[task_id], key=lambda pair: pair["mcp"]["repetition"]
        )
        if not pairs:
            p_values.append(None)
            interim[task_id] = {
                "matched_repetitions": 0,
                "status": "unknown",
                "paired_score_interval": None,
                "exact_mcnemar_p": None,
            }
            continue
        both_successes = sum(
            pair["control"]["task_success"] and pair["mcp"]["task_success"]
            for pair in pairs
        )
        mcp_only = sum(
            pair["mcp"]["task_success"] and not pair["control"]["task_success"]
            for pair in pairs
        )
        control_only = sum(
            pair["control"]["task_success"] and not pair["mcp"]["task_success"]
            for pair in pairs
        )
        interval = newcombe_paired_score_interval(
            both_successes=both_successes,
            mcp_only_successes=mcp_only,
            control_only_successes=control_only,
            count=len(pairs),
            confidence=simultaneous_confidence,
        )
        p_value = exact_mcnemar_pvalue(mcp_only, control_only)
        p_values.append(p_value)
        interim[task_id] = {
            "matched_repetitions": len(pairs),
            "control_successes": both_successes + control_only,
            "mcp_successes": both_successes + mcp_only,
            "both_successes": both_successes,
            "mcp_only_successes": mcp_only,
            "control_only_successes": control_only,
            "difference": (mcp_only - control_only) / len(pairs),
            "paired_score_interval": interval,
            "exact_mcnemar_p": p_value,
            "interval_confidence_simultaneous": simultaneous_confidence,
        }
    adjusted = holm_adjust(p_values)
    task_results = {}
    attempted_at_cap = attempted >= planned and planned >= target
    incomplete_at_cap = attempted_at_cap and completed < planned
    for task, adjusted_p in zip(TASKS, adjusted):
        task_id = task["id"]
        result = interim[task_id]
        task_incomplete_at_cap = attempted_at_cap and counts[task_id] < planned
        interval = result.get("paired_score_interval")
        interval_excludes_zero = isinstance(interval, dict) and (
            interval["lower"] > 0.0 or interval["upper"] < 0.0
        )
        direction_established = (
            adjusted_p is not None
            and adjusted_p <= alpha
            and result.get("difference") is not None
            and result["difference"] != 0
            and interval_excludes_zero
        )
        equivalent = (
            isinstance(interval, dict)
            and interval["lower"] >= -DEFAULT_PRACTICAL_EFFECT
            and interval["upper"] <= DEFAULT_PRACTICAL_EFFECT
        )
        if exploratory_override:
            task_status = "exploratory"
        elif task_incomplete_at_cap:
            task_status = "incomplete_at_cap"
        elif direction_established:
            task_status = "direction_established"
        elif equivalent:
            task_status = "within_practical_range"
        elif attempted_at_cap:
            task_status = "powered_but_inconclusive"
        else:
            task_status = "collect_more"
        task_results[task_id] = {
            **result,
            "holm_adjusted_p": adjusted_p,
            "direction_established": direction_established,
            "within_practical_range": equivalent,
            "status": task_status,
            "target_repetitions": target,
            "adequate_repetitions": powered and result["matched_repetitions"] >= target,
        }

    if exploratory_override:
        status = "exploratory"
        should_continue = False
    elif incomplete_at_cap:
        status = "incomplete_at_cap"
        should_continue = False
    elif all(
        item["status"] in {"direction_established", "within_practical_range"}
        for item in task_results.values()
    ):
        status = "evidence_ready"
        should_continue = False
    elif attempted_at_cap:
        status = "powered_but_inconclusive"
        should_continue = False
    else:
        status = "collecting"
        should_continue = True
    return {
        "status": status,
        "adequacy_known": True,
        "continue": should_continue,
        "planned_repetitions": planned,
        "selected_design_repetitions": target,
        "attempted_matched_repetitions_by_task": attempted_counts,
        "completed_matched_repetitions_by_task": counts,
        "extension_stage": look,
        "look_alpha_spending": alpha_increment,
        "look_cumulative_alpha": cumulative_alpha,
        "family_alpha": DEFAULT_ALPHA,
        "multiplicity_method": "Holm exact McNemar p-values across tasks",
        "interval_method": "Newcombe 1998 method 10 paired score interval with Bonferroni simultaneous confidence",
        "practical_effect_range": [-DEFAULT_PRACTICAL_EFFECT, DEFAULT_PRACTICAL_EFFECT],
        "tasks": task_results,
    }


def _failure_group_sort_key(group: tuple[Any, ...]) -> tuple[tuple[bool, Any], ...]:
    return tuple((value is None, value if value is not None else "") for value in group)


def summarize_records(
    payload: dict[str, Any], schedule: dict[str, Any]
) -> dict[str, Any]:
    """Return aggregate and paired outcome summaries without raw agent data."""
    runs = validate_records(
        payload,
        schedule,
        allow_staged_prefix=schedule_uses_staged_looks(schedule),
    )
    records_schema_version = payload.get("records_schema_version", 1)
    by_mode = {}
    for mode in MODES:
        selected = [record for record in runs if record["mode"] == mode]
        completed_selected = [record for record in selected if record["completed"]]
        invocation_statuses = [
            _invocation_completed(record, records_schema_version) for record in selected
        ]
        by_mode[mode] = {
            "runs": len(selected),
            "completed_runs": len(completed_selected),
            "completion_rate": sum(record["completed"] for record in selected)
            / len(selected),
            "invocation_completion_rate": (
                sum(invocation_statuses) / len(invocation_statuses)
                if all(status is not None for status in invocation_statuses)
                else None
            ),
            "task_success_rate": (
                sum(record["task_success"] for record in completed_selected)
                / len(completed_selected)
                if completed_selected
                and all("task_success" in record for record in completed_selected)
                else None
            ),
            "signal_retrieval_rate": (
                sum(record["signal_retrieved"] for record in selected) / len(selected)
                if all("task_success" in record for record in selected)
                else None
            ),
            "duration_seconds": _stats(
                [_metric_value(record, "duration_seconds") for record in selected]
            ),
            "tool_calls": _stats(
                [_metric_value(record, "tool_calls") for record in selected]
            ),
            "mcp_tool_calls": _stats(
                [_metric_value(record, "mcp_tool_calls") for record in selected]
            ),
            "repeated_commands": _stats(
                [_metric_value(record, "repeated_commands") for record in selected]
            ),
            "context_bytes_proxy": _stats(
                [_metric_value(record, "context_bytes_proxy") for record in selected]
            ),
            "prompt_bytes_proxy": _optional_stats(selected, "prompt_bytes_proxy"),
            "output_bytes_proxy": _optional_stats(selected, "output_bytes_proxy"),
            "peak_rss_bytes": _optional_positive_stats(selected, "peak_rss_bytes"),
            "data_path_bytes": {
                field: _optional_stats(selected, field)
                for field in DATA_PATH_BYTE_FIELDS
            },
            "input_tokens": _optional_stats(selected, "input_tokens"),
            "output_tokens": _optional_stats(selected, "output_tokens"),
            "usage_accounting": {
                "input_tokens": _usage_accounting(selected, "input_token_samples"),
                "output_tokens": _usage_accounting(selected, "output_token_samples"),
            },
            "failure_reasons": {
                reason: sum(
                    record.get("failure_reason") == reason for record in selected
                )
                for reason in sorted(
                    {
                        record.get("failure_reason")
                        for record in selected
                        if record.get("failure_reason")
                    }
                )
            },
        }

    paired = {}
    grouped: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for record in runs:
        grouped.setdefault((record["repetition"], record["task_id"]), {})[
            record["mode"]
        ] = record

    task_success_by_mode = {mode: {"available": False, "tasks": {}} for mode in MODES}
    paired_task_success_deltas: dict[str, Any] = {"available": False, "tasks": {}}
    if records_schema_version >= 6:
        task_success_by_mode = {}
        for mode in MODES:
            mode_records = [record for record in runs if record["mode"] == mode]
            task_summaries = {}
            for task_id in sorted({record["task_id"] for record in mode_records}):
                task_records = [
                    record
                    for record in mode_records
                    if record["task_id"] == task_id and record["completed"]
                ]
                successes = sum(record["task_success"] for record in task_records)
                task_summaries[task_id] = {
                    "successes": successes,
                    "count": len(task_records),
                    "success_rate": (
                        successes / len(task_records) if task_records else None
                    ),
                }
            task_success_by_mode[mode] = {"available": True, "tasks": task_summaries}

        paired_task_success = {}
        for task_id in sorted({task_id for _, task_id in grouped}):
            task_pairs = [
                pair
                for (repetition, paired_task_id), pair in grouped.items()
                if paired_task_id == task_id
                and pair["control"]["completed"]
                and pair["mcp"]["completed"]
            ]
            deltas = [
                int(pair["mcp"]["task_success"]) - int(pair["control"]["task_success"])
                for pair in task_pairs
            ]
            stats = _stats(deltas)
            stats["available"] = bool(deltas)
            paired_task_success[task_id] = stats
        paired_task_success_deltas = {"available": True, "tasks": paired_task_success}

    criterion_summaries_by_mode = {
        mode: {"available": False, "tasks": {}} for mode in MODES
    }
    paired_criterion_deltas: dict[str, Any] = {"available": False, "tasks": {}}
    if records_schema_version >= 7:
        criterion_summaries_by_mode = {}
        for mode in MODES:
            mode_records = [record for record in runs if record["mode"] == mode]
            task_summaries = {}
            for task_id in sorted({record["task_id"] for record in mode_records}):
                task_records = [
                    record for record in mode_records if record["task_id"] == task_id
                ]
                criterion_count = len(task_records[0]["criterion_passes"])
                task_summaries[task_id] = [
                    {
                        "criterion_index": index + 1,
                        "passed": sum(
                            record["criterion_passes"][index] for record in task_records
                        ),
                        "count": len(task_records),
                        "pass_rate": sum(
                            record["criterion_passes"][index] for record in task_records
                        )
                        / len(task_records),
                    }
                    for index in range(criterion_count)
                ]
            criterion_summaries_by_mode[mode] = {
                "available": True,
                "tasks": task_summaries,
            }

        paired_tasks = {}
        for task_id in sorted({task_id for _, task_id in grouped}):
            task_pairs = [
                pair
                for (repetition, paired_task_id), pair in grouped.items()
                if paired_task_id == task_id
            ]
            criterion_count = len(task_pairs[0]["control"]["criterion_passes"])
            paired_tasks[task_id] = []
            for index in range(criterion_count):
                deltas = [
                    int(pair["mcp"]["criterion_passes"][index])
                    - int(pair["control"]["criterion_passes"][index])
                    for pair in task_pairs
                ]
                stats = _stats(deltas)
                stats.update(
                    {
                        "available": bool(deltas),
                        "criterion_index": index + 1,
                    }
                )
                paired_tasks[task_id].append(stats)
        paired_criterion_deltas = {"available": True, "tasks": paired_tasks}

    criterion_exposure_summaries_by_mode = {
        mode: {"available": False, "sources": {}} for mode in MODES
    }
    if records_schema_version >= 8:
        source_fields = (
            (
                "search_capture",
                "criterion_search_response_hits",
                "search_capture_responses",
            ),
            (
                "get_capture_slice",
                "criterion_slice_response_hits",
                "get_capture_slice_responses",
            ),
        )
        criterion_exposure_summaries_by_mode["mcp"] = {"available": True, "sources": {}}
        for source, hit_field, response_count_field in source_fields:
            source_tasks = {}
            response_counts_by_task = {}
            mcp_task_ids = {
                record["task_id"] for record in runs if record["mode"] == "mcp"
            }
            for task_id in sorted(mcp_task_ids):
                task_records = [
                    record
                    for record in runs
                    if record["mode"] == "mcp" and record["task_id"] == task_id
                ]
                response_counts = [
                    record[response_count_field] for record in task_records
                ]
                criterion_count = len(task_records[0][hit_field])
                response_counts_by_task[task_id] = {
                    "total": sum(response_counts),
                    "runs": len(response_counts),
                    "runs_with_response": sum(count > 0 for count in response_counts),
                }
                criteria = []
                for index in range(criterion_count):
                    exposure_count = sum(
                        record[hit_field][index] for record in task_records
                    )
                    outcomes_by_state = {
                        state: {"passed": 0, "failed": 0, "count": 0, "pass_rate": None}
                        for state in EXPOSURE_STATES
                    }
                    for record in task_records:
                        if record[hit_field][index]:
                            state = "criterion_hit"
                        elif record[response_count_field] > 0:
                            state = "response_without_criterion_hit"
                        else:
                            state = "no_successful_response"
                        outcome = outcomes_by_state[state]
                        passed = record["criterion_passes"][index]
                        outcome["passed" if passed else "failed"] += 1
                        outcome["count"] += 1
                    for outcome in outcomes_by_state.values():
                        if outcome["count"]:
                            outcome["pass_rate"] = outcome["passed"] / outcome["count"]
                    criteria.append(
                        {
                            "criterion_index": index + 1,
                            "exposed": exposure_count,
                            "count": len(task_records),
                            "exposure_rate": exposure_count / len(task_records),
                            "answer_outcomes_by_response_state": outcomes_by_state,
                        }
                    )
                source_tasks[task_id] = criteria
            criterion_exposure_summaries_by_mode["mcp"]["sources"][source] = {
                "response_counts_by_task": response_counts_by_task,
                "tasks": source_tasks,
            }

    line_reference_diagnostics_by_mode = {
        mode: {"available": False, "tasks": {}} for mode in MODES
    }
    if records_schema_version >= 12:
        line_reference_diagnostics_by_mode = {}
        for mode in MODES:
            mode_records = [record for record in runs if record["mode"] == mode]
            task_summaries = {}
            for task_id in sorted({record["task_id"] for record in mode_records}):
                task_records = [
                    record for record in mode_records if record["task_id"] == task_id
                ]
                criterion_indices = [
                    diagnostic["criterion_index"]
                    for diagnostic in task_records[0]["line_reference_diagnostics"]
                ]
                criteria = []
                for criterion_index in criterion_indices:
                    category_counts = {
                        category: sum(
                            diagnostic["category"] == category
                            for record in task_records
                            for diagnostic in record["line_reference_diagnostics"]
                            if diagnostic["criterion_index"] == criterion_index
                        )
                        for category in LINE_REFERENCE_DIAGNOSTIC_CATEGORIES
                    }
                    criteria.append(
                        {
                            "criterion_index": criterion_index,
                            "count": len(task_records),
                            "categories": {
                                category: {
                                    "count": category_counts[category],
                                    "rate": category_counts[category]
                                    / len(task_records),
                                }
                                for category in LINE_REFERENCE_DIAGNOSTIC_CATEGORIES
                            },
                        }
                    )
                task_summaries[task_id] = criteria
            line_reference_diagnostics_by_mode[mode] = {
                "available": True,
                "tasks": task_summaries,
            }

    mcp_tool_failures_by_mode = {
        mode: {"available": False, "tasks": {}} for mode in MODES
    }
    if records_schema_version >= 13:
        mcp_tool_failures_by_mode = {}
        for mode in MODES:
            mode_records = [record for record in runs if record["mode"] == mode]
            diagnostic_fields_available = records_schema_version >= 14 and all(
                all(
                    failure[field] is not None
                    for field in MCP_FAILURE_DIAGNOSTIC_FIELDS
                )
                for record in mode_records
                for failure in record["mcp_tool_failures"]
            )
            task_summaries = {}
            for task_id in sorted({record["task_id"] for record in mode_records}):
                task_records = [
                    record for record in mode_records if record["task_id"] == task_id
                ]
                grouped_failures: dict[tuple[Any, ...], list[float]] = {}
                for record in task_records:
                    for failure in record["mcp_tool_failures"]:
                        if records_schema_version >= 14:
                            request_shape = failure["request_shape"]
                            group = (
                                failure["tool"],
                                failure["category"],
                                failure["kind"],
                                failure["error_code"],
                                tuple(sorted(request_shape.items()))
                                if request_shape is not None
                                else None,
                            )
                        else:
                            group = (
                                failure["tool"],
                                failure["category"],
                                failure["kind"],
                            )
                        grouped_failures.setdefault(group, []).append(
                            float(failure["duration_ms"])
                        )
                failure_rows = []
                for group, durations in sorted(
                    grouped_failures.items(),
                    key=lambda item: _failure_group_sort_key(item[0]),
                ):
                    if records_schema_version >= 14:
                        tool, category, kind, error_code, request_shape = group
                    else:
                        tool, category, kind = group
                        error_code = None
                        request_shape = None
                    failure_rows.append(
                        {
                            "tool": tool,
                            "category": category,
                            "kind": kind,
                            "error_code": error_code,
                            "request_shape": dict(request_shape)
                            if request_shape is not None
                            else None,
                            "count": len(durations),
                            "duration_ms": _stats(durations),
                        }
                    )
                task_summaries[task_id] = {
                    "runs": len(task_records),
                    "runs_with_failures": sum(
                        bool(record["mcp_tool_failures"]) for record in task_records
                    ),
                    "failure_count": sum(
                        len(record["mcp_tool_failures"]) for record in task_records
                    ),
                    "failures": failure_rows,
                }
            mcp_tool_failures_by_mode[mode] = {
                "available": True,
                "diagnostic_fields_available": diagnostic_fields_available,
                "tasks": task_summaries,
            }

    mcp_invocation_timeout_by_mode = {
        mode: {"available": False, "tasks": {}} for mode in MODES
    }
    if records_schema_version >= 14:
        mcp_invocation_timeout_by_mode = {}
        for mode in MODES:
            mode_records = [record for record in runs if record["mode"] == mode]
            task_summaries = {}
            for task_id in sorted({record["task_id"] for record in mode_records}):
                task_records = [
                    record for record in mode_records if record["task_id"] == task_id
                ]
                timeout_records = [
                    record["mcp_invocation_timeout"]
                    for record in task_records
                    if record["mcp_invocation_timeout"] is not None
                ]
                last_timeout = timeout_records[-1] if timeout_records else None
                task_summaries[task_id] = {
                    "timeout_count": len(timeout_records),
                    "no_tool_event_count": sum(
                        summary["no_tool_event"] for summary in timeout_records
                    ),
                    "last_tool_event": last_timeout["last_tool_event"]
                    if last_timeout
                    else None,
                    "last_tool_name": last_timeout["last_tool_name"]
                    if last_timeout
                    else None,
                    "last_tool_call_id": last_timeout["last_tool_call_id"]
                    if last_timeout
                    else None,
                    "pending_tool_calls": _stats(
                        [summary["pending_tool_calls"] for summary in timeout_records]
                    ),
                }
            mcp_invocation_timeout_by_mode[mode] = {
                "available": True,
                "tasks": task_summaries,
            }

    for metric in METRICS:
        deltas = []
        for pair in grouped.values():
            if metric == "task_success" and not all(
                pair[mode]["completed"] for mode in MODES
            ):
                continue
            if metric in {"task_success", "signal_retrieved"} and not all(
                metric in pair[mode] and "task_success" in pair[mode] for mode in MODES
            ):
                continue
            if metric == "peak_rss_bytes" and (
                pair["control"].get(metric, 0) <= 0 or pair["mcp"].get(metric, 0) <= 0
            ):
                continue
            if metric == "completed":
                control = _invocation_completed(pair["control"], records_schema_version)
                mcp = _invocation_completed(pair["mcp"], records_schema_version)
                if control is None or mcp is None:
                    continue
            else:
                control = _metric_value(pair["control"], metric)
                mcp = _metric_value(pair["mcp"], metric)
            deltas.append(mcp - control)
        paired[metric] = _stats(deltas)
        if metric in {"completed", "task_success", "signal_retrieved"}:
            paired[metric]["available"] = bool(deltas)
        if metric == "peak_rss_bytes":
            paired[metric]["available"] = bool(deltas)
    for metric in ("prompt_bytes_proxy", "output_bytes_proxy"):
        if all(metric in record for record in runs):
            deltas = []
            for pair in grouped.values():
                deltas.append(
                    _metric_value(pair["mcp"], metric)
                    - _metric_value(pair["control"], metric)
                )
            paired[metric] = _stats(deltas)
    for field in DATA_PATH_BYTE_FIELDS:
        if all(field in record for record in runs):
            paired[field] = _stats(
                [
                    _metric_value(pair["mcp"], field)
                    - _metric_value(pair["control"], field)
                    for pair in grouped.values()
                ]
            )

    recommendations = [
        "Treat objectively scored task success and affirmative signal retrieval as primary outcomes; interpret invocation completion and cost metrics as secondary.",
        "Repeat with representative privacy-reviewed agent tasks before changing defaults.",
    ]
    if records_schema_version < 6 and not paired["task_success"].get("available"):
        recommendations.insert(
            1,
            "Legacy records lack objective task-success criteria and cannot support task-success or signal-retrieval comparisons.",
        )
    elif records_schema_version >= 6 and not paired["task_success"].get("available"):
        recommendations.insert(
            1,
            "No completed matched pairs are available; investigate incomplete invocations before comparing task success or signal retrieval.",
        )
    elif paired["task_success"]["mean"] > 0 or paired["signal_retrieved"]["mean"] > 0:
        recommendations.insert(
            1,
            "MCP improved at least one paired task outcome; inspect task-level variance before generalizing.",
        )
    elif paired["task_success"]["mean"] < 0 or paired["signal_retrieved"]["mean"] < 0:
        recommendations.insert(
            1,
            "MCP reduced at least one paired task outcome; inspect failures and routing choices before enabling broader use.",
        )

    adequacy = _statistical_adequacy(
        runs,
        schedule,
        records_schema_version,
        payload.get("task_rubric_version"),
    )
    return {
        "schema_version": SUMMARY_SCHEMA_VERSION,
        "benchmark": "agent-ab",
        "records_schema_version": max(payload.get("records_schema_version", 1), 1),
        "task_fixture_version": schedule["task_fixture_version"],
        "task_rubric_version": schedule.get("task_rubric_version"),
        "seed": schedule["seed"],
        "repetitions": schedule["repetitions"],
        "planned_repetitions": schedule["repetitions"],
        "completed_repetitions_by_task": adequacy.get(
            "completed_matched_repetitions_by_task", {}
        ),
        "extension_stage": adequacy.get("extension_stage"),
        "statistical_design": schedule.get("statistical_design"),
        "statistical_adequacy": adequacy,
        "protocol": payload["protocol"],
        "mode_summaries": by_mode,
        "paired_deltas_mcp_minus_control": paired,
        "task_success_by_mode": task_success_by_mode,
        "paired_task_success_deltas_mcp_minus_control": paired_task_success_deltas,
        "criterion_summaries_by_mode": criterion_summaries_by_mode,
        "paired_criterion_deltas_mcp_minus_control": paired_criterion_deltas,
        "criterion_exposure_summaries_by_mode": criterion_exposure_summaries_by_mode,
        "line_reference_diagnostics_by_mode": line_reference_diagnostics_by_mode,
        "mcp_tool_failures_by_mode": mcp_tool_failures_by_mode,
        "mcp_invocation_timeout_by_mode": mcp_invocation_timeout_by_mode,
        "recommendations": recommendations,
        "privacy": "summary contains aggregate metadata, task-scoped criterion indices, fixed line-reference and MCP failure categories, tool identifiers, public argument names and types, and timing statistics only; raw prompts, criterion text, tool arguments, tool responses, commands, captures, transcripts, and user content are excluded",
    }


def _stats_measurement(
    stats: dict[str, Any], unit: str, note: str | None = None
) -> dict[str, Any]:
    """Map an aggregate ``_stats`` block onto a workload measurement."""
    if stats.get("available") is False or not stats.get("count"):
        return wr.unavailable(unit, note)
    return wr.measurement(
        unit,
        mean=stats["mean"],
        stdev=stats["stdev"],
        samples=stats["count"],
        note=note,
    )


def _rate_status(rate: float) -> str:
    return "success" if rate >= 1.0 else "failure" if rate <= 0.0 else "partial"


def _mode_status(block: dict[str, Any]) -> str:
    if block["task_success_rate"] is None:
        return "partial"
    if block.get("completion_rate", 1.0) < 1.0:
        return "partial"
    return _rate_status(block["task_success_rate"])


def summary_workload_result(summary: dict[str, Any]) -> dict[str, Any]:
    """Return the tool-agnostic workload result for an aggregate A/B summary."""
    runs = []
    for mode, block in summary["mode_summaries"].items():
        count = block["runs"]
        success_samples = block.get("completed_runs", count)
        success_note = (
            "no completed runs; task success cannot be measured"
            if summary.get("schema_version", 1) >= 9 and success_samples == 0
            else "legacy records lack objective task-success criteria"
        )
        invocation_completion_rate = block["invocation_completion_rate"]
        measurements = {
            "invocation_completion_rate": (
                wr.measurement("ratio", value=invocation_completion_rate, samples=count)
                if invocation_completion_rate is not None
                else wr.unavailable(
                    "ratio",
                    "legacy records lack exit codes to determine invocation completion",
                )
            ),
            "success_rate": (
                wr.measurement(
                    "ratio", value=block["task_success_rate"], samples=success_samples
                )
                if block["task_success_rate"] is not None
                else wr.unavailable("ratio", success_note)
            ),
            "signal_retrieval_rate": (
                wr.measurement(
                    "ratio", value=block["signal_retrieval_rate"], samples=count
                )
                if block["signal_retrieval_rate"] is not None
                else wr.unavailable(
                    "ratio",
                    "legacy records use the prior marker-only retrieval scoring",
                )
            ),
        }
        for field, (name, unit) in RECORD_MEASUREMENTS.items():
            stats = (
                block["data_path_bytes"].get(field)
                if field in DATA_PATH_BYTE_FIELDS
                else block.get(field)
            )
            if stats is None:
                continue
            note = CONTEXT_PROXY_NOTE if field == "context_bytes_proxy" else None
            measurements[name] = _stats_measurement(stats, unit, note)
        runs.append(
            wr.run(
                mode,
                labels={"mode": mode},
                status=_mode_status(block),
                measurements=measurements,
                errors=[
                    f"{reason}: {total}"
                    for reason, total in block["failure_reasons"].items()
                ],
            )
        )
    paired = {}
    for metric, stats in summary["paired_deltas_mcp_minus_control"].items():
        name, unit = PAIRED_MEASUREMENTS[metric]
        paired[name] = _stats_measurement(
            stats, unit, "mcp minus control, paired by task and repetition"
        )
    runs.append(
        wr.run(
            "paired-delta",
            labels={"comparison": "mcp_minus_control"},
            measurements=paired,
        )
    )
    return wr.build_result(
        workload="agent-ab",
        kind="evaluation",
        producer="benchmark_agent_ab.py",
        producer_schema_version=summary["records_schema_version"],
        fixture_version=summary["task_fixture_version"],
        parameters={
            "seed": summary["seed"],
            "repetitions": summary["repetitions"],
            "summary_schema_version": summary["schema_version"],
            "task_rubric_version": summary.get("task_rubric_version"),
            "protocol": summary["protocol"],
        },
        runs=runs,
        details=summary,
        privacy=summary["privacy"],
    )


def records_workload_result(
    payload: dict[str, Any],
    schedule: dict[str, Any] | None = None,
    producer: str = "benchmark_agent_ab.py",
) -> dict[str, Any]:
    """Return one workload run per agent execution in a records envelope."""
    schedule = schedule if schedule is not None else payload["schedule"]
    records_schema_version = payload.get("records_schema_version", 1)
    runs = []
    for record in validate_records(
        payload,
        schedule,
        allow_staged_prefix=schedule_uses_staged_looks(schedule),
    ):
        failure_reason = record.get("failure_reason")
        task_success = record.get("task_success")
        invocation_completed = _invocation_completed(record, records_schema_version)
        if task_success is True:
            status = "success"
        elif failure_reason == "timeout":
            status = "timeout"
        elif task_success is None:
            status = "failure" if invocation_completed is False else "partial"
        else:
            status = "failure"
        measurements = {
            "invocation_completion_rate": (
                wr.measurement(
                    "ratio", value=1.0 if invocation_completed else 0.0, samples=1
                )
                if invocation_completed is not None
                else wr.unavailable(
                    "ratio",
                    "legacy record lacks an exit code to determine invocation completion",
                )
            ),
            "success_rate": (
                wr.measurement("ratio", value=1.0 if task_success else 0.0, samples=1)
                if task_success is not None
                else wr.unavailable(
                    "ratio", "legacy record has no objective task-success score"
                )
            ),
            "signal_retrieval_rate": (
                wr.measurement(
                    "ratio", value=1.0 if record["signal_retrieved"] else 0.0, samples=1
                )
                if task_success is not None
                else wr.unavailable(
                    "ratio", "legacy record uses marker-only retrieval scoring"
                )
            ),
            "context_bytes": wr.measurement(
                "bytes",
                value=_metric_value(record, "context_bytes_proxy"),
                samples=1,
                note=CONTEXT_PROXY_NOTE,
            ),
        }
        for field, (name, unit) in RECORD_MEASUREMENTS.items():
            if field == "context_bytes_proxy" or field not in record:
                continue
            value = record[field]
            if field == "peak_rss_bytes" and (value is None or value <= 0):
                measurements[name] = wr.unavailable(
                    unit, "zero peak RSS means the adapter could not measure it"
                )
            elif value is None:
                measurements[name] = wr.unavailable(unit)
            else:
                measurements[name] = wr.measurement(unit, value=value, samples=1)
        runs.append(
            wr.run(
                f"{record['task_id']}-r{record['repetition']}-{record['mode']}",
                labels={
                    "task_id": record["task_id"],
                    "repetition": record["repetition"],
                    "mode": record["mode"],
                },
                status=status,
                measurements=measurements,
                errors=[failure_reason] if failure_reason else [],
            )
        )
    return wr.build_result(
        workload="agent-ab",
        kind="agent-run",
        producer=producer,
        producer_schema_version=payload.get("records_schema_version", 1),
        fixture_version=schedule["task_fixture_version"],
        parameters={
            "seed": schedule["seed"],
            "repetitions": schedule["repetitions"],
            "task_rubric_version": schedule.get("task_rubric_version"),
            "protocol": payload["protocol"],
        },
        runs=runs,
        privacy=payload.get("privacy", "records contain metadata only"),
    )
