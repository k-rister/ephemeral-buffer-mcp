"""Agent A/B command-line orchestration."""

import argparse
import json
from pathlib import Path
from typing import Any
import benchmarks.workload_results as wr

from benchmarks.benchmark_agent_ab_schema import (
    DEFAULT_AGENT_AB_SEED,
)

from benchmarks.benchmark_agent_ab_design import (
    _default_power_design,
    _parse_codex_profile_json,
    _resolve_pilot_codex_profile,
    _resolve_pilot_identity,
    build_power_design,
    build_schedule,
)

from benchmarks.benchmark_agent_ab_summary import (
    summarize_records,
    summary_workload_result,
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid JSON file {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root in {path} must be an object")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=("Plan and summarize privacy-safe agent-level MCP A/B evaluations.")
    )
    parser.add_argument(
        "--schedule-output", type=Path, help="Write a deterministic run schedule"
    )
    parser.add_argument(
        "--repetitions", type=int, help="Exploratory run count (default: 5; runs once)"
    )
    parser.add_argument(
        "--powered",
        action="store_true",
        help="Use the powered staged design; incompatible with --repetitions and --records",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_AGENT_AB_SEED)
    parser.add_argument(
        "--model-config", help="Model identifier used to validate resumable stages"
    )
    parser.add_argument(
        "--codex-profile-json",
        help="Privacy-safe Codex profile identity from benchmarks.codex_profile",
    )
    parser.add_argument(
        "--repository-fixture", help="Fixture profile used to validate resumable stages"
    )
    parser.add_argument(
        "--pilot-records",
        type=Path,
        help="Current fixture-v5/rubric-v6 records used to bootstrap paired outcomes",
    )
    parser.add_argument(
        "--pilot-schedule",
        type=Path,
        help="Schedule for --pilot-records when not embedded",
    )
    parser.add_argument(
        "--records",
        type=Path,
        help="Analyze an external metadata-only records envelope",
    )
    parser.add_argument(
        "--schedule", type=Path, help="Schedule JSON when it is not embedded in records"
    )
    parser.add_argument("--output", type=Path, help="Write an aggregate summary JSON")
    wr.add_result_argument(parser)
    args = parser.parse_args()
    if args.powered and args.repetitions is not None:
        parser.error("--powered cannot be combined with --repetitions")
    if args.powered and args.records:
        parser.error("--powered is only valid when generating a schedule")
    if bool(args.schedule_output) == bool(args.records):
        parser.error("provide exactly one of --schedule-output or --records")
    if args.schedule_output and (
        args.result or args.experiment or args.metadata or args.redact
    ):
        parser.error(
            "--result, --experiment, --metadata, and --redact require --records"
        )
    if args.schedule_output:
        try:
            requested_codex_profile = _parse_codex_profile_json(args.codex_profile_json)
        except ValueError as exc:
            parser.error(str(exc))
        resolved_model_config = args.model_config
        if requested_codex_profile is not None:
            profile_model = requested_codex_profile["model_id"]
            if (
                resolved_model_config is not None
                and resolved_model_config != profile_model
            ):
                parser.error("--model-config does not match the Codex profile model")
            resolved_model_config = profile_model
        pilot_payload = _read_json(args.pilot_records) if args.pilot_records else None
        pilot_schedule = (
            _read_json(args.pilot_schedule)
            if args.pilot_schedule
            else pilot_payload.get("schedule")
            if pilot_payload is not None
            else None
        )
        if args.pilot_schedule and not args.pilot_records:
            parser.error("--pilot-schedule requires --pilot-records")
        resolved_repository_fixture = args.repository_fixture
        if pilot_payload is not None:
            try:
                resolved_model_config, resolved_repository_fixture = (
                    _resolve_pilot_identity(
                        pilot_payload,
                        pilot_schedule,
                        model_config=args.model_config,
                        repository_fixture=args.repository_fixture,
                    )
                )
                _resolve_pilot_codex_profile(
                    pilot_payload,
                    pilot_schedule,
                    requested_codex_profile,
                )
            except ValueError as exc:
                parser.error(str(exc))
        if args.powered:
            design = (
                build_power_design(pilot_payload, pilot_schedule)
                if pilot_payload is not None
                else _default_power_design()
            )
        else:
            design = None
        schedule = build_schedule(
            args.repetitions,
            args.seed,
            powered=args.powered,
            design=design,
            model_config=resolved_model_config,
            repository_fixture=resolved_repository_fixture,
            codex_profile=requested_codex_profile,
        )
        args.schedule_output.parent.mkdir(parents=True, exist_ok=True)
        args.schedule_output.write_text(
            json.dumps(schedule, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "schedule": str(args.schedule_output),
                    "repetitions": schedule["repetitions"],
                    "selected_design_repetitions": schedule[
                        "selected_design_repetitions"
                    ],
                    "run_label": schedule["run_label"],
                    "pilot_required": schedule["statistical_design"]["pilot_required"],
                },
                sort_keys=True,
            )
        )
        return

    payload = _read_json(args.records)
    schedule = _read_json(args.schedule) if args.schedule else payload.get("schedule")
    if not isinstance(schedule, dict):
        parser.error("records must embed a schedule or provide --schedule")
    summary = summarize_records(payload, schedule)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(
        json.dumps(summary, indent=2, sort_keys=True),
        file=wr.report_stream(args.result),
    )
    if args.result:
        wr.write_result(
            summary_workload_result(summary),
            args.result,
            experiment=wr.experiment_from_args(args),
        )
