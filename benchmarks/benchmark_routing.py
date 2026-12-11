#!/usr/bin/env python3
"""Measure direct versus captured execution for routing guidance."""

import argparse
import json
import platform
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

import benchmarks.workload_results as wr
from ephemeral_buffer_mcp.capture_utils import run_command_bounded
from ephemeral_buffer_mcp.engine import EphemeralEngine

from .benchmark_latency import _nearest_rank

SCHEMA_VERSION = 1
DEFAULT_LINE_COUNTS = (16, 256, 2048)
PROFILE_NAMES = {16: "targeted", 256: "test", 2048: "build-or-log"}


def _command_for_lines(line_count: int) -> str:
    """Return a portable shell command with predictable line-oriented output."""
    return f"printf 'benchmark line\\n%.0s' $(seq 1 {line_count})"


def _measure_direct(command: str) -> dict[str, float | int]:
    """Measure a direct command that returns its complete output to the caller."""
    started = time.perf_counter()
    completed = subprocess.run(
        command, shell=True, capture_output=True, check=False, text=True
    )
    output = completed.stdout + completed.stderr
    return {
        "seconds": time.perf_counter() - started,
        "output_bytes": len(output.encode("utf-8")),
        "line_count": len(output.splitlines()),
        "exit_code": completed.returncode,
    }


def _measure_captured(
    command: str, engine: EphemeralEngine, label: str
) -> dict[str, float | int]:
    """Measure bounded capture, ingestion, and summary generation."""
    started = time.perf_counter()
    output, exit_code, truncated, original_bytes, timed_out = run_command_bounded(
        command, cwd=None, max_output_bytes=engine.max_buffer_bytes
    )
    command_seconds = time.perf_counter() - started
    started = time.perf_counter()
    capture = engine.ingest(
        output,
        label=f"routing-{label}",
        truncated=truncated,
        original_byte_size=original_bytes if truncated else None,
        command_exit_code=exit_code,
        timed_out=timed_out,
    )
    ingest_seconds = time.perf_counter() - started
    started = time.perf_counter()
    engine.get_summary(capture.capture_id)
    summary_seconds = time.perf_counter() - started
    return {
        "seconds": command_seconds + ingest_seconds + summary_seconds,
        "command_seconds": command_seconds,
        "ingest_seconds": ingest_seconds,
        "summary_seconds": summary_seconds,
        "output_bytes": len(output.encode("utf-8")),
        "captured_output_bytes": len(output.encode("utf-8")),
        "line_count": len(output.splitlines()),
        "captured_line_count": len(output.splitlines()),
        "exit_code": exit_code,
    }


def _summary(samples: list[dict[str, float | int]], line_count: int) -> dict[str, Any]:
    """Return stable median and p95 timings for one output profile."""
    if not samples:
        raise ValueError("samples must not be empty")
    direct = sorted(float(sample["direct_seconds"]) for sample in samples)
    captured = sorted(float(sample["captured_seconds"]) for sample in samples)
    overheads = [
        float(sample["captured_seconds"]) - float(sample["direct_seconds"])
        for sample in samples
    ]
    ratios = [
        float(sample["captured_seconds"]) / float(sample["direct_seconds"])
        for sample in samples
        if sample["direct_seconds"]
    ]
    if any(
        sample["captured_output_bytes"] != sample["output_bytes"] for sample in samples
    ) or any(sample["captured_line_count"] != line_count for sample in samples):
        raise ValueError("captured output must match direct output")
    direct_median = statistics.median(direct)
    captured_median = statistics.median(captured)
    return {
        "profile": PROFILE_NAMES.get(line_count, "custom"),
        "line_count": line_count,
        "output_bytes": samples[0]["output_bytes"],
        "captured_output_bytes": samples[0]["captured_output_bytes"],
        "captured_line_count": samples[0]["captured_line_count"],
        "samples": len(samples),
        "direct_seconds_median": direct_median,
        "direct_seconds_p95": _nearest_rank(direct),
        "captured_seconds_median": captured_median,
        "captured_seconds_p95": _nearest_rank(captured),
        "capture_overhead_seconds_median": statistics.median(overheads),
        "capture_overhead_ratio_median": statistics.median(ratios) if ratios else None,
    }


def run_benchmark(line_counts: tuple[int, ...], samples: int) -> dict[str, Any]:
    """Run direct/captured comparisons for each requested output size."""
    if not line_counts or any(line_count < 1 for line_count in line_counts):
        raise ValueError("line_counts must contain only positive values")
    if len(set(line_counts)) != len(line_counts):
        # Sizes become workload run IDs, so a repeated size would yield duplicate IDs.
        raise ValueError("line_counts must not contain duplicates")
    if samples < 1:
        raise ValueError("samples must be positive")
    # Prefetch is disabled so captured-path timings reflect ingestion and summary only.
    engine = EphemeralEngine(
        max_captures=max(25, samples * len(line_counts) + 1), semantic_prefetch=False
    )
    measurements = []
    try:
        for line_count in line_counts:
            command = _command_for_lines(line_count)
            for _ in range(samples):
                direct = _measure_direct(command)
                captured = _measure_captured(
                    command, engine, PROFILE_NAMES.get(line_count, "custom")
                )
                measurements.append(
                    {
                        "line_count": line_count,
                        "output_bytes": direct["output_bytes"],
                        "captured_output_bytes": captured["captured_output_bytes"],
                        "captured_line_count": captured["captured_line_count"],
                        "direct_seconds": direct["seconds"],
                        "captured_seconds": captured["seconds"],
                    }
                )
    finally:
        # Background index work must not outlive the run and delay process exit.
        engine.shutdown()
    return {
        "schema_version": SCHEMA_VERSION,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "profiles": [
            _summary(
                [
                    sample
                    for sample in measurements
                    if sample["line_count"] == line_count
                ],
                line_count,
            )
            for line_count in line_counts
        ],
    }


def workload_result(results: dict[str, Any]) -> dict[str, Any]:
    """Return the tool-agnostic workload result for a benchmark record."""
    runs = []
    for profile in results["profiles"]:
        samples = profile["samples"]
        runs.append(
            wr.run(
                f"{profile['profile']}-{profile['line_count']}",
                labels={
                    "profile": profile["profile"],
                    "line_count": profile["line_count"],
                },
                measurements={
                    "output_bytes": wr.measurement(
                        "bytes", value=profile["output_bytes"]
                    ),
                    "captured_output_bytes": wr.measurement(
                        "bytes", value=profile["captured_output_bytes"]
                    ),
                    "captured_line_count": wr.measurement(
                        "count", value=profile["captured_line_count"]
                    ),
                    "direct_seconds": wr.measurement(
                        "seconds",
                        median=profile["direct_seconds_median"],
                        p95=profile["direct_seconds_p95"],
                        samples=samples,
                        note="direct execution returning complete output",
                    ),
                    "captured_seconds": wr.measurement(
                        "seconds",
                        median=profile["captured_seconds_median"],
                        p95=profile["captured_seconds_p95"],
                        samples=samples,
                        note="bounded capture, ingestion, and summary",
                    ),
                    "capture_overhead_seconds": wr.measurement(
                        "seconds",
                        median=profile["capture_overhead_seconds_median"],
                        samples=samples,
                    ),
                    "capture_overhead_ratio": wr.measurement(
                        "ratio",
                        median=profile["capture_overhead_ratio_median"],
                        samples=samples,
                    ),
                },
            )
        )
    return wr.build_result(
        workload="capture-routing",
        kind="benchmark",
        producer="benchmark_routing.py",
        producer_schema_version=results["schema_version"],
        parameters={
            "line_counts": [profile["line_count"] for profile in results["profiles"]],
            "samples": results["profiles"][0]["samples"] if results["profiles"] else 0,
        },
        runs=runs,
        details=results,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--line-counts", nargs="+", type=int, default=DEFAULT_LINE_COUNTS
    )
    parser.add_argument(
        "--samples", type=int, default=5, help="Samples per output size"
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output path")
    wr.add_result_argument(parser)
    args = parser.parse_args()
    try:
        results = run_benchmark(tuple(args.line_counts), args.samples)
    except ValueError as exc:
        parser.error(str(exc))
    report = wr.report_stream(args.result)
    for profile in results["profiles"]:
        overhead_ratio = profile["capture_overhead_ratio_median"]
        overhead_ratio_text = (
            f"{overhead_ratio:.2f}x" if overhead_ratio is not None else "n/a"
        )
        print(
            f"profile={profile['profile']} lines={profile['line_count']} bytes={profile['output_bytes']} "
            f"direct_median={profile['direct_seconds_median']:.6f}s "
            f"captured_median={profile['captured_seconds_median']:.6f}s "
            f"overhead_ratio={overhead_ratio_text}",
            file=report,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if args.result:
        wr.write_result(
            workload_result(results),
            args.result,
            experiment=wr.experiment_from_args(args),
        )


if __name__ == "__main__":
    main()
