#!/usr/bin/env python3
"""Compare lazy semantic indexing with bounded asynchronous prefetch."""

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any

import benchmarks.workload_results as wr
from ephemeral_buffer_mcp.engine import EphemeralEngine

SCHEMA_VERSION = 2
METHODOLOGY_VERSION = 3
WARMUP_ENGINES_PER_MODE = 1
MEASUREMENT_ORDER = "balanced-lazy-prefetch-pairs"


def _fixture(line_count: int) -> str:
    return "\n".join(f"semantic benchmark line {index}" for index in range(line_count))


def _measure(prefetch: bool, line_count: int) -> dict[str, float | int | bool]:
    engine = EphemeralEngine(
        max_captures=2,
        semantic_prefetch=prefetch,
        semantic_prefetch_workers=1,
    )
    try:
        started = time.perf_counter()
        capture = engine.ingest(_fixture(line_count), label=f"prefetch-{prefetch}")
        ingest_seconds = time.perf_counter() - started

        started = time.perf_counter()
        engine.search(
            "semantic benchmark", mode="semantic", capture_id=capture.capture_id
        )
        first_search_seconds = time.perf_counter() - started

        started = time.perf_counter()
        engine.search(
            "semantic benchmark", mode="semantic", capture_id=capture.capture_id
        )
        second_search_seconds = time.perf_counter() - started
        return {
            "prefetch": prefetch,
            "line_count": line_count,
            "ingest_seconds": ingest_seconds,
            "first_search_seconds": first_search_seconds,
            "second_search_seconds": second_search_seconds,
        }
    finally:
        engine.shutdown()


def run_benchmark(line_count: int, samples: int) -> dict[str, Any]:
    if line_count < 1:
        raise ValueError("line_count must be positive")
    if samples < 1:
        raise ValueError("samples must be positive")
    if samples % 2 != 0:
        raise ValueError("samples must be even to balance lazy/prefetch order")
    for prefetch in (False, True):
        _measure(prefetch, line_count)
    records = []
    for sample_index in range(samples):
        order = (False, True) if sample_index % 2 == 0 else (True, False)
        records.extend(_measure(prefetch, line_count) for prefetch in order)
    summaries = {}
    for prefetch in (False, True):
        selected = [record for record in records if record["prefetch"] == prefetch]
        summaries[str(prefetch).lower()] = {
            field: statistics.median(float(record[field]) for record in selected)
            for field in (
                "ingest_seconds",
                "first_search_seconds",
                "second_search_seconds",
            )
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "methodology": {
            "version": METHODOLOGY_VERSION,
            "warmup_engines_per_mode": WARMUP_ENGINES_PER_MODE,
            "measurement_order": MEASUREMENT_ORDER,
        },
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "line_count": line_count,
        "samples": samples,
        "summaries": summaries,
    }


def workload_result(result: dict[str, Any]) -> dict[str, Any]:
    """Return the tool-agnostic workload result for a benchmark record."""
    runs = []
    for mode, summary in result["summaries"].items():
        prefetch = mode == "true"
        runs.append(
            wr.run(
                "prefetch-on" if prefetch else "prefetch-off",
                labels={
                    "mode": "prefetch" if prefetch else "lazy",
                    "prefetch": prefetch,
                    "line_count": result["line_count"],
                },
                phases=[
                    wr.phase(
                        "ingest",
                        median=summary["ingest_seconds"],
                        samples=result["samples"],
                    ),
                    wr.phase(
                        "first_search",
                        median=summary["first_search_seconds"],
                        samples=result["samples"],
                    ),
                    wr.phase(
                        "subsequent_search",
                        median=summary["second_search_seconds"],
                        samples=result["samples"],
                    ),
                ],
            )
        )
    return wr.build_result(
        workload="semantic-prefetch",
        kind="benchmark",
        producer="benchmark_prefetch.py",
        producer_schema_version=result["schema_version"],
        parameters={
            "line_count": result["line_count"],
            "samples": result["samples"],
            "methodology_version": result["methodology"]["version"],
            "warmup_engines_per_mode": result["methodology"]["warmup_engines_per_mode"],
            "measurement_order": result["methodology"]["measurement_order"],
        },
        runs=runs,
        details=result,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line-count", type=int, default=256)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--output", type=Path)
    wr.add_result_argument(parser)
    args = parser.parse_args()
    try:
        result = run_benchmark(args.line_count, args.samples)
    except ValueError as exc:
        parser.error(str(exc))
    report = wr.report_stream(args.result)
    for mode, summary in result["summaries"].items():
        print(
            f"prefetch={mode} ingest_median={summary['ingest_seconds']:.6f}s "
            f"first_search_median={summary['first_search_seconds']:.6f}s "
            f"second_search_median={summary['second_search_seconds']:.6f}s",
            file=report,
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    if args.result:
        wr.write_result(
            workload_result(result),
            args.result,
            experiment=wr.experiment_from_args(args),
        )


if __name__ == "__main__":
    main()
