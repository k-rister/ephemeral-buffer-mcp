"""Agent A/B experimental design and schedule construction."""

import json
import math
import random
import re
import statistics
from functools import lru_cache
from statistics import NormalDist
from typing import Any
from benchmarks.agent_ab_statistics import (
    bootstrap_discordance_upper,
    estimate_pair_probabilities,
    select_simulated_repetitions,
)

from benchmarks.benchmark_agent_ab_schema import (
    CODEX_PROFILE_IDENTITY_FIELDS,
    DEFAULT_AGENT_AB_SEED,
    DEFAULT_ALPHA,
    DEFAULT_DESIGN_SEED,
    DEFAULT_EFFECT,
    DEFAULT_EXPLORATORY_REPETITIONS,
    DEFAULT_POWER_SIMULATIONS,
    DEFAULT_TARGET_POWER,
    FINAL_LOOK_ALPHA,
    MODES,
    PILOT_PARAMETER_FAMILY_ALPHA,
    SCENARIO_EFFECTS,
    SCENARIO_POWERS,
    SCHEMA_VERSION,
    STAGE_ALPHA_SPENDING,
    STAGE_PERCENTAGES,
    TASKS,
    TASK_FIXTURE_VERSION,
    TASK_RUBRIC_VERSION,
    _is_nonnegative_finite_number,
    validate_records,
)


def stage_repetitions(repetitions: int) -> list[dict[str, int | float]]:
    """Return the preplanned 50%, 75%, and 100% cumulative looks."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    values = []
    prior = 0
    cumulative_alpha = 0.0
    for percentage, alpha in zip(STAGE_PERCENTAGES, STAGE_ALPHA_SPENDING):
        count = max(prior, math.ceil(repetitions * percentage / 100))
        cumulative_alpha += alpha
        if count == prior and values:
            values[-1]["percent"] = percentage
            values[-1]["alpha_spending"] = float(values[-1]["alpha_spending"]) + alpha
            values[-1]["cumulative_alpha"] = cumulative_alpha
            continue
        values.append(
            {
                "percent": percentage,
                "repetitions": count,
                "alpha_spending": alpha,
                "cumulative_alpha": cumulative_alpha,
            }
        )
        prior = count
    return values


def _bootstrap_model_inputs(
    payload: dict[str, Any] | None,
    schedule: dict[str, Any] | None,
    *,
    seed: int,
) -> tuple[dict[str, dict[str, Any]], str, bool]:
    """Build task-specific paired-model inputs from current-rubric records."""
    defaults = {
        task["id"]: {
            "baseline_success_rate": None,
            "discordance_rate": None,
            "matched_repetitions": 0,
            "source": "least-favorable-unknown-baseline-full-discordance",
            "planning_assumption": (
                "baseline is unknown; use the full-discordance least-favorable paired model "
                "for each effect direction"
            ),
        }
        for task in TASKS
    }
    if payload is None and schedule is None:
        return defaults, "least-favorable-unknown-baseline-full-discordance", True
    if payload is None or schedule is None:
        raise ValueError("power pilot payload and schedule must be supplied together")
    if (
        payload.get("task_fixture_version") != TASK_FIXTURE_VERSION
        or payload.get("task_rubric_version") != TASK_RUBRIC_VERSION
        or schedule.get("task_fixture_version") != TASK_FIXTURE_VERSION
        or schedule.get("task_rubric_version", TASK_RUBRIC_VERSION)
        != TASK_RUBRIC_VERSION
        or payload.get("records_schema_version", 1) < 6
    ):
        raise ValueError(
            "power pilot records must contain current fixture-v5/rubric-v6 paired task-success outcomes"
        )
    _resolve_pilot_identity(
        payload,
        schedule,
        model_config=None,
        repository_fixture=None,
    )
    records = validate_records(payload, schedule)
    grouped: dict[tuple[int, str], dict[str, dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault((record["repetition"], record["task_id"]), {})[
            record["mode"]
        ] = record
    results = {}
    insufficient = False
    for task_index, task in enumerate(TASKS):
        task_pairs = [
            (pair["control"]["task_success"], pair["mcp"]["task_success"])
            for (_, task_id), pair in grouped.items()
            if task_id == task["id"]
            and set(pair) == set(MODES)
            and all(pair[mode]["completed"] for mode in MODES)
        ]
        if not task_pairs:
            insufficient = True
            results[task["id"]] = {
                **defaults[task["id"]],
                "source": "missing-pilot-least-favorable-full-discordance",
            }
            continue
        if len(task_pairs) < 20:
            insufficient = True
            results[task["id"]] = {
                **defaults[task["id"]],
                "matched_repetitions": len(task_pairs),
                "source": "under-20-pair-least-favorable-full-discordance",
                "planning_assumption": (
                    "fewer than 20 completed matched pilot pairs; treat baseline as "
                    "unknown and use the full-discordance least-favorable model for "
                    "each direction"
                ),
            }
            continue
        bootstrap = bootstrap_discordance_upper(
            task_pairs,
            simulations=5000,
            seed=seed + task_index,
            quantile=1.0 - PILOT_PARAMETER_FAMILY_ALPHA / (2 * len(TASKS)),
        )
        results[task["id"]] = {
            **bootstrap,
            "discordance_rate": bootstrap["discordance_upper_estimate"],
            "source": "paired-records-familywise-exact-clopper-pearson-upper-bound",
        }
    evidence_source = (
        "paired-records-exact-bounds-with-conservative-fallback"
        if insufficient
        else "paired-records-exact-bounds"
    )
    return results, evidence_source, insufficient


def _scenario_model_cases(
    model_inputs: dict[str, dict[str, Any]],
    task_ids: list[str],
    effect: float,
) -> list[dict[str, Any]]:
    """Build conservative paired models for both directions of an effect."""
    cases = []
    for signed_effect, name in (
        (abs(effect), "mcp-higher"),
        (-abs(effect), "mcp-lower"),
    ):
        baselines = []
        discordances = []
        baseline_sources = []
        for task_id in task_ids:
            model = model_inputs[task_id]
            baseline_value = model.get("baseline_success_rate", 0.5)
            baseline = (
                float(baseline_value)
                if isinstance(baseline_value, (int, float))
                and not isinstance(baseline_value, bool)
                and 0.0 <= baseline_value <= 1.0
                else 0.5
            )
            baseline_interval = model.get("baseline_success_rate_interval")
            observed_upper = model.get("discordance_rate")
            if observed_upper is None or not isinstance(baseline_interval, dict):
                # Unknown baselines permit fully discordant pairs at the point
                # that centers the two marginal success rates around .5.
                baseline = (1.0 - signed_effect) / 2.0
                discordance = 1.0
                baseline_source = "least-favorable-unknown-baseline-full-discordance"
            else:
                lower = float(baseline_interval.get("lower", baseline))
                upper = float(baseline_interval.get("upper", baseline))
                if not 0.0 <= lower <= upper <= 1.0:
                    raise ValueError(
                        "baseline success interval must be ordered probabilities"
                    )
                feasible_lower = max(lower, -signed_effect, 0.0)
                feasible_upper = min(upper, 1.0 - signed_effect, 1.0)
                if feasible_lower > feasible_upper:
                    # The pilot's entire baseline interval makes this target
                    # effect impossible in that direction. Keep scenario sizing
                    # conservative without claiming a nonexistent paired model.
                    baseline = (1.0 - signed_effect) / 2.0
                    discordance = 1.0
                    baseline_source = "least-favorable-no-feasible-pilot-baseline"
                else:
                    vertex = (1.0 - signed_effect) / 2.0
                    baseline = min(max(vertex, feasible_lower), feasible_upper)
                    feasible_cap = min(
                        2.0 * (1.0 - baseline) - signed_effect,
                        2.0 * baseline + signed_effect,
                    )
                    discordance = max(
                        abs(effect),
                        min(float(observed_upper), feasible_cap),
                    )
                    baseline_source = "exact-baseline-interval"
            # Validate the conservative point lies in the paired 2x2 simplex.
            estimate_pair_probabilities(baseline, signed_effect, discordance)
            baselines.append(baseline)
            discordances.append(discordance)
            baseline_sources.append(baseline_source)
        cases.append(
            {
                "name": name,
                "effect": signed_effect,
                "baseline_success_rates": baselines,
                "discordance_rates": discordances,
                "baseline_source_by_task": dict(zip(task_ids, baseline_sources)),
            }
        )
    return cases


def _scenario_discordance(model: dict[str, Any], effect: float) -> float:
    """Use the largest feasible discordance supported by pilot/bootstrap data."""
    baseline_value = model.get("baseline_success_rate", 0.5)
    p0 = (
        float(baseline_value)
        if isinstance(baseline_value, (int, float))
        and not isinstance(baseline_value, bool)
        and 0.0 <= baseline_value <= 1.0
        else 0.5
    )
    baseline_interval = model.get("baseline_success_rate_interval")
    if isinstance(baseline_interval, dict):
        baseline_lower = float(baseline_interval["lower"])
        baseline_upper = float(baseline_interval["upper"])
        if not 0.0 <= baseline_lower <= baseline_upper <= 1.0:
            raise ValueError("baseline success interval must be ordered probabilities")
    else:
        baseline_lower = baseline_upper = p0
    observed_upper = model.get("discordance_rate")
    if observed_upper is None:
        return 1.0
    upper = float(observed_upper)
    feasible_caps = []
    for signed_effect in (abs(effect), -abs(effect)):
        # The feasible cap is a tent-shaped function of baseline success. Its
        # maximum over the confidence interval is at the vertex or nearest end.
        vertex = (1.0 - signed_effect) / 2.0
        plausible_baseline = min(max(vertex, baseline_lower), baseline_upper)
        cap = min(
            2.0 * (1.0 - plausible_baseline) - signed_effect,
            2.0 * plausible_baseline + signed_effect,
        )
        if cap >= abs(effect):
            feasible_caps.append(cap)
    if not feasible_caps:
        return 1.0
    return max(abs(effect), min(upper, max(feasible_caps), 1.0))


def _pilot_cost_profile(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Estimate scale from current records without guessing token semantics."""
    if payload is None:
        return {
            "mean_duration_seconds_per_invocation": None,
            "mean_input_tokens_per_invocation": None,
            "mean_output_tokens_per_invocation": None,
            "runtime_note": "unavailable without current-protocol timing records",
            "token_estimates_note": "unavailable until provider usage semantics are calibrated",
        }
    runs = payload.get("runs", [])
    durations = [
        float(record["duration_seconds"])
        for record in runs
        if isinstance(record, dict)
        and _is_nonnegative_finite_number(record.get("duration_seconds"))
    ]
    usage = payload.get("usage_interpretation", {})
    means: dict[str, float | None] = {}
    for field in ("input_tokens", "output_tokens"):
        declared = (
            isinstance(usage, dict) and usage.get(field) == "per-invocation-total"
        )
        values = [
            float(record[field])
            for record in runs
            if isinstance(record, dict)
            and _is_nonnegative_finite_number(record.get(field))
        ]
        means[field] = (
            statistics.mean(values)
            if declared and values and len(values) == len(runs)
            else None
        )
    return {
        "mean_duration_seconds_per_invocation": statistics.mean(durations)
        if durations
        else None,
        "mean_input_tokens_per_invocation": means["input_tokens"],
        "mean_output_tokens_per_invocation": means["output_tokens"],
        "runtime_note": "mean duration from supplied current-protocol records"
        if durations
        else "unavailable without current-protocol timing records",
        "token_estimates_note": (
            "provider usage declared per-invocation-total"
            if all(value is not None for value in means.values())
            else "unavailable until provider usage semantics are calibrated"
        ),
    }


def build_power_design(
    pilot_payload: dict[str, Any] | None = None,
    pilot_schedule: dict[str, Any] | None = None,
    *,
    seed: int = DEFAULT_DESIGN_SEED,
    simulations: int = DEFAULT_POWER_SIMULATIONS,
) -> dict[str, Any]:
    """Create a reproducible paired-McNemar design and scenario cost table."""
    model_inputs, evidence_source, pilot_required = _bootstrap_model_inputs(
        pilot_payload, pilot_schedule, seed=seed
    )
    cost_profile = _pilot_cost_profile(pilot_payload)
    task_ids = [task["id"] for task in TASKS]
    default_model_cases = _scenario_model_cases(model_inputs, task_ids, DEFAULT_EFFECT)
    default_discordance = [
        max(case["discordance_rates"][index] for case in default_model_cases)
        for index in range(len(task_ids))
    ]
    selected = select_simulated_repetitions(
        effect=DEFAULT_EFFECT,
        target_power=DEFAULT_TARGET_POWER,
        discordance_rates=default_discordance,
        model_cases=default_model_cases,
        simulations=simulations,
        family_alpha=FINAL_LOOK_ALPHA,
        seed=seed,
    )
    scenarios = []
    for effect_index, effect in enumerate(SCENARIO_EFFECTS):
        model_cases = _scenario_model_cases(model_inputs, task_ids, effect)
        discordance_rates = [
            max(case["discordance_rates"][index] for case in model_cases)
            for index in range(len(task_ids))
        ]
        for power_index, target_power in enumerate(SCENARIO_POWERS):
            scenario_seed = (
                seed + 100 + effect_index * len(SCENARIO_POWERS) + power_index
            )
            if effect == DEFAULT_EFFECT and target_power == DEFAULT_TARGET_POWER:
                selected_scenario = selected
                repetitions = selected_scenario["repetitions"]
                simulated = selected["power_simulation"]
            else:
                selected_scenario = select_simulated_repetitions(
                    effect=effect,
                    target_power=target_power,
                    discordance_rates=discordance_rates,
                    model_cases=model_cases,
                    simulations=simulations,
                    family_alpha=FINAL_LOOK_ALPHA,
                    seed=scenario_seed,
                )
                repetitions = selected_scenario["repetitions"]
                simulated = selected_scenario["power_simulation"]
            variance = max(
                discordance - effect * effect for discordance in discordance_rates
            )
            expected_ci = 1.96 * math.sqrt(variance / repetitions)
            adjusted_z = NormalDist().inv_cdf(
                1.0 - FINAL_LOOK_ALPHA / (2.0 * len(task_ids))
            )
            adjusted_ci = adjusted_z * math.sqrt(variance / repetitions)
            invocations = repetitions * len(task_ids) * len(MODES)
            scenarios.append(
                {
                    "effect_pp": round(effect * 100),
                    "target_power": target_power,
                    "family_alpha": DEFAULT_ALPHA,
                    "final_look_alpha": FINAL_LOOK_ALPHA,
                    "task_count": len(task_ids),
                    "discordance_rates": dict(zip(task_ids, discordance_rates)),
                    "paired_model_cases": model_cases,
                    "repetitions_per_task_and_mode": repetitions,
                    "simulated_power_by_task": dict(
                        zip(task_ids, simulated["power_by_task"])
                    ),
                    "power_lower_bound_by_task": dict(
                        zip(task_ids, simulated["power_lower_bound_by_task"])
                    ),
                    "power_lower_confidence_by_task": dict(
                        zip(task_ids, simulated["power_lower_confidence_by_task"])
                    ),
                    "validation_simulations": simulated["simulations"],
                    "validated_power_by_model_case": simulated["validation_cases"],
                    "power_validation_attempt": selected_scenario["validation_attempt"],
                    "power_validation_alpha_spending": selected_scenario[
                        "validation_alpha_spending"
                    ],
                    "expected_paired_score_ci95_half_width_pp": expected_ci * 100,
                    "holm_first_step_adjusted_ci_half_width_pp": adjusted_ci * 100,
                    "invocations_per_variant": invocations,
                    "estimated_runtime_seconds_per_variant": (
                        cost_profile["mean_duration_seconds_per_invocation"]
                        * invocations
                        if cost_profile["mean_duration_seconds_per_invocation"]
                        is not None
                        else None
                    ),
                    "estimated_input_tokens_per_variant": (
                        cost_profile["mean_input_tokens_per_invocation"] * invocations
                        if cost_profile["mean_input_tokens_per_invocation"] is not None
                        else None
                    ),
                    "estimated_output_tokens_per_variant": (
                        cost_profile["mean_output_tokens_per_invocation"] * invocations
                        if cost_profile["mean_output_tokens_per_invocation"] is not None
                        else None
                    ),
                    "token_estimates_note": cost_profile["token_estimates_note"],
                }
            )
    return {
        "schema_version": 5,
        "method": (
            "seeded four-cell paired binary simulation; direction requires Holm-adjusted exact "
            "two-sided McNemar rejection and a Bonferroni-adjusted Newcombe interval excluding zero"
        ),
        "effect_target": DEFAULT_EFFECT,
        "power_target": DEFAULT_TARGET_POWER,
        "family_alpha": DEFAULT_ALPHA,
        "task_count": len(task_ids),
        "pilot_evidence_source": evidence_source,
        "pilot_required": pilot_required,
        "pilot_minimum_repetitions_per_task": 20,
        "unknown_baseline_fallback": (
            "for each signed effect delta, control success=(1-delta)/2 and discordance=1; "
            "this feasible model maximizes discordance and centers both marginal success rates"
        ),
        "pilot_parameter_family_alpha": PILOT_PARAMETER_FAMILY_ALPHA,
        "pilot_parameter_bound_count": 2 * len(task_ids),
        "baseline_interval_method": (
            f"{(1.0 - PILOT_PARAMETER_FAMILY_ALPHA / (2 * len(task_ids))) * 100:.3f}% "
            "two-sided exact Clopper-Pearson interval for control success"
        ),
        "bootstrap_method": (
            "resample matched current-rubric pairs 5000 times for a diagnostic percentile; "
            "sizing uses a familywise one-sided exact Clopper-Pearson upper bound"
        ),
        "pilot_parameter_confidence_rule": (
            "Bonferroni splits 5% across baseline and discordance bounds for every task, "
            "giving at least 95% joint coverage across the full task set"
        ),
        "paired_model_by_task": model_inputs,
        "simulation_seed": seed,
        "power_simulations": simulations,
        "power_confidence_rule": (
            "independent exact one-sided Clopper-Pearson lower bounds meet target; "
            "validation alpha 0.05/[attempt*(attempt+1)] is split across tasks and both effect directions"
        ),
        "final_look_alpha": FINAL_LOOK_ALPHA,
        "selected_repetitions": selected["repetitions"],
        "selected_power_by_task": dict(
            zip(task_ids, selected["power_simulation"]["power_by_task"])
        ),
        "selected_power_lower_bound_by_task": dict(
            zip(task_ids, selected["power_simulation"]["power_lower_bound_by_task"])
        ),
        "selected_power_confidence_by_task": dict(
            zip(
                task_ids, selected["power_simulation"]["power_lower_confidence_by_task"]
            )
        ),
        "selected_validation_attempt": selected["validation_attempt"],
        "selected_validation_alpha_spending": selected["validation_alpha_spending"],
        "selected_discovery_candidate_repetitions": selected[
            "discovery_candidate_repetitions"
        ],
        "selected_power_rule": selected["selection_rule"],
        "stage_percentages": list(STAGE_PERCENTAGES),
        "stage_alpha_spending": list(STAGE_ALPHA_SPENDING),
        "scenario_matrix": scenarios,
        "cost_basis": "one invocation for each task, mode, and repetition; costs are per variant",
        "runtime_note": cost_profile["runtime_note"],
        "token_estimates_note": cost_profile["token_estimates_note"],
    }


@lru_cache(maxsize=1)
def _default_power_design() -> dict[str, Any]:
    """Cache the default design so smoke schedules do not resimulate it."""
    return build_power_design()


def build_schedule(
    repetitions: int | None = None,
    seed: int = DEFAULT_AGENT_AB_SEED,
    *,
    powered: bool = False,
    design: dict[str, Any] | None = None,
    model_config: str | None = None,
    repository_fixture: str | None = None,
    codex_profile: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a deterministic counterbalanced task/mode schedule."""
    codex_profile = _validate_codex_profile_identity(codex_profile)
    if powered and repetitions is not None:
        raise ValueError(
            "powered schedules cannot be combined with an explicit repetition count"
        )
    is_explicit = repetitions is not None
    power_design = design
    if powered and design is None:
        power_design = _default_power_design()
    if powered:
        selected_repetitions = power_design["selected_repetitions"]
    elif repetitions is not None:
        selected_repetitions = repetitions
    else:
        selected_repetitions = DEFAULT_EXPLORATORY_REPETITIONS
    if selected_repetitions < 1:
        raise ValueError("repetitions must be positive")
    rng = random.Random(seed)
    schedule = []
    sequence = 1
    for repetition in range(1, selected_repetitions + 1):
        task_order = [task["id"] for task in TASKS]
        rng.shuffle(task_order)
        for task_id in task_order:
            mode_order = list(MODES)
            rng.shuffle(mode_order)
            for mode in mode_order:
                schedule.append(
                    {
                        "sequence": sequence,
                        "repetition": repetition,
                        "task_id": task_id,
                        "mode": mode,
                    }
                )
                sequence += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "agent-ab",
        "task_fixture_version": TASK_FIXTURE_VERSION,
        "task_rubric_version": TASK_RUBRIC_VERSION,
        "seed": seed,
        "repetitions": selected_repetitions,
        "selected_design_repetitions": (
            power_design["selected_repetitions"] if powered else selected_repetitions
        ),
        "repetitions_explicit": is_explicit,
        "requested_repetitions": repetitions,
        "powered": powered,
        "run_label": "evidence-ready-schedule" if powered else "exploratory",
        "stage_schedule": (
            stage_repetitions(selected_repetitions)
            if powered
            else [
                {
                    "percent": 100,
                    "repetitions": selected_repetitions,
                    "alpha_spending": DEFAULT_ALPHA,
                    "cumulative_alpha": DEFAULT_ALPHA,
                }
            ]
        ),
        "model_config": model_config,
        "codex_profile": codex_profile,
        "repository_fixture": repository_fixture,
        "statistical_design": (
            power_design
            if power_design is not None
            else {
                "design_mode": "exploratory",
                "selected_repetitions": selected_repetitions,
                "pilot_evidence_source": (
                    "requested exploratory repetition count; powered design not computed"
                ),
                "pilot_required": False,
            }
        ),
        "modes": list(MODES),
        "tasks": list(TASKS),
        "schedule": schedule,
        "privacy": "schedule contains task IDs and categories only; no prompts, captures, commands, or user content",
    }


def schedule_is_powered(schedule: dict[str, Any]) -> bool:
    """Return the powered intent, preserving legacy schedule interpretation."""
    if isinstance(schedule.get("powered"), bool):
        return schedule["powered"]
    planned = int(schedule.get("repetitions", 0))
    design = schedule.get("statistical_design")
    if isinstance(design, dict) and design.get("design_mode") == "exploratory":
        return False
    if isinstance(design, dict) and "selected_repetitions" in design:
        target = int(design["selected_repetitions"])
    else:
        target = int(schedule.get("selected_design_repetitions", planned))
    # Before explicit opt-in was added, omitted counts selected the staged design;
    # shorter explicit counts were labeled exploratory.
    return not (bool(schedule.get("repetitions_explicit", False)) and planned < target)


def schedule_uses_staged_looks(schedule: dict[str, Any]) -> bool:
    """Return whether a schedule allows partial records and staged resumption."""
    if isinstance(schedule.get("powered"), bool):
        return schedule["powered"]
    return not schedule.get("repetitions_explicit", True)


def _resolve_pilot_identity(
    pilot_payload: dict[str, Any],
    pilot_schedule: dict[str, Any] | None,
    *,
    model_config: str | None,
    repository_fixture: str | None,
) -> tuple[str, str]:
    """Resolve intended run identities from the pilot and reject mismatches."""
    protocol = pilot_payload.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("pilot records protocol metadata is required")
    if pilot_schedule is not None and not isinstance(pilot_schedule, dict):
        raise ValueError("pilot schedule metadata must be an object")

    resolved = {}
    for field, requested in (
        ("model_config", model_config),
        ("repository_fixture", repository_fixture),
    ):
        value = protocol.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"pilot protocol field {field} must be a non-empty identifier"
            )
        if requested is not None and requested != value:
            raise ValueError(
                f"pilot records {field} does not match --{field.replace('_', '-')}"
            )
        scheduled = pilot_schedule.get(field) if pilot_schedule is not None else None
        if scheduled is not None and scheduled != value:
            raise ValueError(
                f"pilot schedule {field} does not match pilot records protocol"
            )
        resolved[field] = value
    return resolved["model_config"], resolved["repository_fixture"]


def _resolve_pilot_codex_profile(
    pilot_payload: dict[str, Any],
    pilot_schedule: dict[str, Any] | None,
    requested: dict[str, str] | None,
) -> dict[str, str] | None:
    """Require a profile-backed schedule to match the pilot run identity."""
    protocol = pilot_payload.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("pilot records protocol metadata is required")
    pilot_profile = protocol.get("codex_profile")
    if pilot_profile != requested:
        raise ValueError(
            "pilot records Codex profile does not match the requested profile"
        )
    if (
        pilot_schedule is not None
        and pilot_schedule.get("codex_profile") != pilot_profile
    ):
        raise ValueError(
            "pilot schedule Codex profile does not match pilot records protocol"
        )
    return requested


def _parse_codex_profile_json(value: str | None) -> dict[str, str] | None:
    if value is None:
        return None
    try:
        profile = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError("--codex-profile-json must be a JSON object") from exc
    if profile is None:
        raise ValueError("--codex-profile-json must be a JSON object")
    try:
        return _validate_codex_profile_identity(profile)
    except ValueError:
        raise ValueError(
            "--codex-profile-json has an invalid profile identity"
        ) from None


def _validate_codex_profile_identity(value: Any) -> dict[str, str] | None:
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or set(value) != CODEX_PROFILE_IDENTITY_FIELDS
        or any(
            not isinstance(value[field], str) or not value[field].strip()
            for field in CODEX_PROFILE_IDENTITY_FIELDS
        )
        or not re.fullmatch(r"sha256:[0-9a-f]{64}", value["config_sha256"])
    ):
        raise ValueError("Codex profile identity is invalid")
    return {
        field: value[field]
        for field in ("name", "model_id", "provider_id", "config_sha256")
    }
