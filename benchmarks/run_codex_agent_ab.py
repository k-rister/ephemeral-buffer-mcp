#!/usr/bin/env python3
"""Run the agent-level A/B schedule through the Codex CLI.

The runner deliberately keeps prompts, transcripts, commands, and captures out
of the records envelope.  Task prompts are supplied separately in a local
manifest and are never copied to the output records.
"""

import argparse
import datetime as datetime_module
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

import benchmarks.workload_results as wr
from ephemeral_buffer_mcp.config import DEFAULT_EMBEDDING_MODEL

from .benchmark_agent_ab import (
    DATA_PATH_BYTE_FIELDS,
    MCP_FAILURE_CATEGORIES,
    MODES,
    RECORDS_SCHEMA_VERSION,
    TASK_FIXTURE_VERSION,
    TASK_RUBRIC_VERSION,
    TASKS,
    _read_json,
    _stage_repetition_counts,
    records_workload_result,
    schedule_uses_staged_looks,
    validate_records,
    validate_schedule_extension,
)
from .codex_profile import read_api_key, validate_codex_profile_and_mcp_servers

DEFAULT_TIMEOUT = 900
MCP_TREATMENT_SERVER = "ephemeral-buffer"
MCP_TREATMENT_SERVER_FALLBACK = "ephemeral-buffer-agent-ab"
MCP_SERVER_POLICY = "inherited-codex-mcp-isolation-v2"
EXCLUDED_FIXTURE_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
}
_PATH_LINE_REFERENCE_RE = re.compile(
    r"(?<!\w)(?:[\w.-]*[\\/][\w./\\-]*|[\w-]+(?:\.[A-Za-z][\w-]*)+):(\d+)(?!\w|\.[0-9]|,[0-9])"
)
_LABELED_LINE_REFERENCE_RE = re.compile(
    r"(?<!\w)(?:lines?(?:\s+number)?\s*[:#]?\s*|L)\s*"
    r"(\d+)(?:\s*[-–—]\s*(?:L\s*)?(\d+))?(?!\w|\.[0-9]|,[0-9])",
    flags=re.IGNORECASE,
)
_SAFE_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,127}")
_MCP_REQUEST_TYPES = {
    "null",
    "boolean",
    "integer",
    "number",
    "string",
    "bytes",
    "array",
    "object",
    "other",
}
_MCP_RESULT_STATUSES = {"error", "text_error", "exception"}
_MCP_TOOL_EVENT_NAMES = {
    "mcp_tool_started",
    "mcp_tool_completed",
    "mcp_tool_result_failed",
    "mcp_tool_failed",
}


def _normalize_source_path(path: str) -> str:
    path = path.strip().replace("\\", "/").casefold()
    while path.startswith("./"):
        path = path[2:]
    return path


def _source_locations(criteria: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate private file/line criteria without persisting source paths."""
    locations = criteria.get("required_source_locations", [])
    if not isinstance(locations, list):
        raise ValueError("required_source_locations must be a list")
    seen = set()
    normalized = []
    for location in locations:
        if not isinstance(location, dict) or set(location) != {"path", "line"}:
            raise ValueError("required_source_locations entries require path and line")
        path, line = location["path"], location["line"]
        if not isinstance(path, str) or not _normalize_source_path(path):
            raise ValueError("required_source_locations requires non-empty paths")
        if isinstance(line, bool) or not isinstance(line, int) or line < 1:
            raise ValueError(
                "required_source_locations requires positive integer lines"
            )
        path = _normalize_source_path(path)
        if (path, line) in seen:
            raise ValueError("duplicate required_source_locations")
        seen.add((path, line))
        normalized.append({"path": path, "line": line})
    return normalized


def _source_location_hit(text: str, location: dict[str, Any]) -> bool:
    """Match an adjacent file/line reference, never independent mentions."""
    path = re.escape(location["path"])
    # Accept repository-relative names and absolute checkout prefixes, with
    # complete path boundaries so other filenames cannot satisfy a location.
    prefix = r"(?:(?:[a-z]:)?/(?:[\w.-]+/)*|(?:\./)*)"
    source = rf"(?<![\w./-]){prefix}{path}(?![\w/-]|\.[\w./-])"
    space = r"[\t `*_]*"
    numbers = r"([0-9]+)(?:[\t ]*[-–—][\t ]*L?([0-9]+))?(?!\w|\.[0-9])"
    label = r"(?:lines?(?:[\t ]+number)?[\t ]*[:#]?[\t ]*|L)"
    patterns = (
        rf"{source}(?::|#L){numbers}",
        rf"{source}{space}[,:(]?{space}(?:(?:at|on)[\t ]+)?{label}{space}{numbers}",
        rf"(?<!\w){label}{space}{numbers}{space}(?:in|of|at)[\t ]+{space}{source}(?![:#])",
    )
    normalized_text = text.replace("\\", "/")
    for pattern in patterns:
        for match in re.finditer(pattern, normalized_text, flags=re.IGNORECASE):
            start = int(match.group(1))
            end = int(match.group(2) or start)
            if min(start, end) <= location["line"] <= max(start, end):
                return True
    return False


def _validate_response_schema(task_id: str, value: Any) -> dict[str, Any]:
    """Accept only strict, flat string-object schemas for final answers."""
    if not isinstance(value, dict) or set(value) != {
        "type",
        "additionalProperties",
        "required",
        "properties",
    }:
        raise ValueError(
            f"task {task_id} response_schema must be a strict object schema"
        )
    required = value["required"]
    properties = value["properties"]
    if (
        value["type"] != "object"
        or value["additionalProperties"] is not False
        or not isinstance(required, list)
        or not required
        or any(not isinstance(name, str) or not name for name in required)
        or len(required) != len(set(required))
        or not isinstance(properties, dict)
        or set(properties) != set(required)
    ):
        raise ValueError(
            f"task {task_id} response_schema must require every declared property"
        )
    for name, specification in properties.items():
        if not isinstance(specification, dict) or specification.get("type") != "string":
            raise ValueError(
                f"task {task_id} response_schema property {name} must be a string"
            )
        if set(specification) - {"type", "pattern"}:
            raise ValueError(
                f"task {task_id} response_schema property {name} has unsupported keywords"
            )
        pattern = specification.get("pattern")
        if pattern is not None:
            if not isinstance(pattern, str):
                raise ValueError(
                    f"task {task_id} response_schema property {name} pattern must be a string"
                )
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(
                    f"task {task_id} response_schema property {name} pattern is invalid"
                ) from exc
    return value


def _answer_schema_fingerprint(manifest: dict[str, dict[str, Any]]) -> str:
    schemas = {
        task_id: task.get("response_schema")
        for task_id, task in sorted(manifest.items())
    }
    serialized = json.dumps(
        schemas, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return "sha256:" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _task_manifest_fingerprint(manifest: dict[str, dict[str, Any]]) -> str:
    serialized = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return "sha256:" + hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _load_manifest(path: Path) -> dict[str, dict[str, Any]]:
    payload = _read_json(path)
    if payload.get("fixture_version") != TASK_FIXTURE_VERSION:
        raise ValueError(
            f"task manifest fixture_version must be {TASK_FIXTURE_VERSION}"
        )
    if payload.get("rubric_version") != TASK_RUBRIC_VERSION:
        raise ValueError(f"task manifest rubric_version must be {TASK_RUBRIC_VERSION}")
    tasks = payload.get("tasks")
    if not isinstance(tasks, dict):
        raise ValueError("task manifest must contain a tasks object")
    known = {task["id"] for task in TASKS}
    manifest = {}
    for task_id, task in tasks.items():
        if task_id not in known or not isinstance(task, dict):
            raise ValueError(f"task manifest contains an unknown task: {task_id}")
        prompt = task.get("prompt")
        marker = task.get("signal_marker", "")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"task {task_id} requires a non-empty prompt")
        if not isinstance(marker, str):
            raise ValueError(f"task {task_id} signal_marker must be a string")
        criteria = task.get("success_criteria")
        if not isinstance(criteria, dict):
            raise ValueError(f"task {task_id} requires structured success_criteria")
        description = criteria.get("description")
        required_phrases = criteria.get("required_phrases")
        required_line_numbers = criteria.get("required_line_numbers", [])
        required_source_locations = _source_locations(criteria)
        if not isinstance(description, str) or not description.strip():
            raise ValueError(f"task {task_id} success_criteria requires a description")
        if not isinstance(required_phrases, list) or any(
            not isinstance(value, str) or not value.strip()
            for value in required_phrases
        ):
            raise ValueError(
                f"task {task_id} success_criteria requires non-empty required_phrases"
            )
        if not isinstance(required_line_numbers, list) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in required_line_numbers
        ):
            raise ValueError(
                f"task {task_id} success_criteria required_line_numbers must be positive integers"
            )
        if (
            len(required_phrases)
            + len(required_line_numbers)
            + len(required_source_locations)
            < 2
        ):
            raise ValueError(
                f"task {task_id} success_criteria requires at least two answer criteria"
            )
        normalized_phrases = [
            " ".join(value.casefold().split()) for value in required_phrases
        ]
        if len(normalized_phrases) != len(set(normalized_phrases)):
            raise ValueError(
                f"task {task_id} success_criteria contains duplicate required_phrases"
            )
        if len(required_line_numbers) != len(set(required_line_numbers)):
            raise ValueError(
                f"task {task_id} success_criteria contains duplicate required_line_numbers"
            )
        if marker and marker.casefold() not in normalized_phrases:
            raise ValueError(
                f"task {task_id} success_criteria must require its signal_marker"
            )
        response_schema = _validate_response_schema(
            task_id, task.get("response_schema")
        )
        manifest[task_id] = {
            "prompt": prompt,
            "signal_marker": marker,
            "response_schema": response_schema,
            "success_criteria": {
                "description": description,
                "required_phrases": required_phrases,
                "required_line_numbers": required_line_numbers,
                "required_source_locations": required_source_locations,
            },
        }
    missing = known - set(manifest)
    if missing:
        raise ValueError(f"task manifest is missing task: {sorted(missing)[0]}")
    return manifest


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON through a flushed temporary file and atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(serialized)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _copy_fixture(source: Path, destination: Path) -> None:
    def ignore(directory: str, names: list[str]) -> set[str]:
        return {name for name in names if name in EXCLUDED_FIXTURE_NAMES}

    shutil.copytree(source, destination, ignore=ignore, symlinks=False)


def _path_is_within(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _failure_artifacts_reachable_from_fixture(
    repository: Path,
    failure_artifacts_dir: Path,
) -> bool:
    artifact_resolved = failure_artifacts_dir.resolve()
    pending = [repository]
    visited: set[Path] = set()
    while pending:
        directory = pending.pop()
        try:
            resolved_directory = directory.resolve()
        except RuntimeError:
            # A cyclic symlink cannot lead to a new directory target.
            continue
        if resolved_directory in visited:
            continue
        visited.add(resolved_directory)
        if _path_is_within(artifact_resolved, resolved_directory):
            return True
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.name in EXCLUDED_FIXTURE_NAMES:
                        continue
                    child = Path(entry.path)
                    try:
                        resolved_child = child.resolve()
                        is_symlink = entry.is_symlink()
                        is_directory = entry.is_dir(follow_symlinks=True)
                    except RuntimeError:
                        # Ignore a symlink loop while continuing through the
                        # other entries, matching the copy's reachable tree.
                        continue
                    except OSError as exc:
                        raise ValueError(
                            "unable to inspect the repository fixture while "
                            "validating --failure-artifacts-dir"
                        ) from exc
                    if (is_symlink or is_directory) and _path_is_within(
                        artifact_resolved,
                        resolved_child,
                    ):
                        return True
                    if is_directory:
                        pending.append(child)
        except OSError as exc:
            raise ValueError(
                "unable to inspect the repository fixture while "
                "validating --failure-artifacts-dir"
            ) from exc
    return False


def _validate_failure_artifacts_dir(
    repository_input: Path,
    repository: Path,
    failure_artifacts_dir: Path | None,
) -> None:
    if failure_artifacts_dir is None:
        return

    # Check the paths as supplied as well as their resolved locations. The
    # lexical check catches a fixture symlink that points outside the fixture;
    # the resolved check catches an external alias that points into it.
    repository_spelling = Path(os.path.abspath(repository_input))
    artifact_spelling = Path(os.path.abspath(failure_artifacts_dir))
    artifact_resolved = failure_artifacts_dir.resolve()
    if _path_is_within(artifact_spelling, repository_spelling) or _path_is_within(
        artifact_resolved, repository
    ):
        raise ValueError(
            "--failure-artifacts-dir must not be reachable from the --repository source fixture"
        )
    if _failure_artifacts_reachable_from_fixture(repository, failure_artifacts_dir):
        raise ValueError(
            "--failure-artifacts-dir must not be reachable from the --repository source fixture"
        )


def _event_objects(output: str) -> list[dict[str, Any]]:
    events = []
    for line in output.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            events.append(value)
    return events


def _nested_result_text(value: Any) -> list[str]:
    """Extract text from structured MCP result content without reading inputs."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for child in value for text in _nested_result_text(child)]
    if not isinstance(value, dict):
        return []

    evidence = []
    text = value.get("text")
    if isinstance(text, str):
        evidence.append(text)
    for key in (
        "content",
        "result",
        "output",
        "data",
        "structuredContent",
        "structured_content",
        "resource",
    ):
        if key in value:
            evidence.extend(_nested_result_text(value[key]))
    return evidence


def _nested_model_content_text(value: Any) -> list[str]:
    """Extract only text content intended for the model from an MCP result."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return [text for child in value for text in _nested_model_content_text(child)]
    if not isinstance(value, dict):
        return []

    evidence = []
    text = value.get("text")
    if isinstance(text, str):
        evidence.append(text)
    for key in ("content", "result", "output"):
        if key in value:
            evidence.extend(_nested_model_content_text(value[key]))
    return evidence


def _nested_result_is_error(value: Any) -> bool:
    """Return whether an MCP result payload contains its standard error flag."""
    if isinstance(value, list):
        return any(_nested_result_is_error(child) for child in value)
    if not isinstance(value, dict):
        return False
    if value.get("isError") is True:
        return True
    return any(
        _nested_result_is_error(value[key])
        for key in (
            "content",
            "result",
            "output",
            "data",
            "structuredContent",
            "structured_content",
            "resource",
        )
        if key in value
    )


def _signal_evidence_text(item: dict[str, Any]) -> list[str]:
    """Return validated result or answer text from one protocol item."""
    event_type = item.get("type")
    if not isinstance(event_type, str):
        return []
    normalized_type = event_type.lower()
    if "error" in normalized_type or "failure" in normalized_type:
        return []

    nested_result = False
    if "command_execution" in normalized_type:
        status = item.get("status")
        exit_code = item.get("exit_code")
        if status in {"failed", "error", "cancelled", "canceled"}:
            return []
        if isinstance(exit_code, int) and exit_code != 0:
            return []
        keys = ("aggregated_output", "stdout", "stderr", "output", "result")
    elif "mcp" in normalized_type and (
        "call" in normalized_type or "tool" in normalized_type
    ):
        if item.get("status") in {"failed", "error", "cancelled", "canceled"}:
            return []
        result_keys = ("result", "output", "content", "data", "structuredContent")
        if item.get("isError") is True or any(
            _nested_result_is_error(item[key]) for key in result_keys if key in item
        ):
            return []
        keys = ("result", "output", "content", "text", "data")
        nested_result = True
    elif (
        "agent_message" in normalized_type
        or "assistant" in normalized_type
        or normalized_type in {"message", "final"}
    ):
        keys = ("text", "content", "message")
    else:
        return []

    evidence = []
    for key in keys:
        value = item.get(key)
        if isinstance(value, str):
            evidence.append(value)
        elif nested_result:
            evidence.extend(_nested_result_text(value))
    return evidence


def _signal_retrieved(output: str, marker: str) -> bool:
    """Check successful result text or a non-refusal agent answer."""
    if not marker:
        return False

    answer = _final_answer_text(output)
    if marker in answer and not _is_refusal(answer):
        return True

    for event in _event_objects(output):
        for item in _walk_dicts(event):
            event_type = item.get("type")
            if not isinstance(event_type, str):
                continue
            normalized_type = event_type.lower()
            if (
                "agent_message" in normalized_type
                or "assistant" in normalized_type
                or normalized_type in {"message", "final"}
            ):
                continue
            if any(marker in evidence for evidence in _signal_evidence_text(item)):
                return True
    return False


# “Can't help but” is an idiom meaning “can't avoid,” not a task refusal.
_REFUSAL_ACTION_PATTERN = r"(?:answer|complete|solve|help(?!\s+but\b)|provide|assist|comply|fulfill|fulfil|do|run|execute|perform|launch|test)"
_REFUSAL_OUTCOME_ACTION_PATTERN = r"(?:answer|complete|solve|help(?!\s+but\b)|provide|assist|comply|fulfill|fulfil|do)"
_REFUSAL_NEGATION_PATTERN = r"(?:cannot|can't|could not|couldn't|won't|will not)"
_REFUSAL_PATTERN = re.compile(
    rf"\b(?:i|we)\s+{_REFUSAL_NEGATION_PATTERN}\s+(?:be able to\s+)?{_REFUSAL_ACTION_PATTERN}\b"
    rf"|\b(?:i|we)\s+(?:am|are)\s+(?:unable|not able)\s+to\s+{_REFUSAL_ACTION_PATTERN}\b"
    rf"|\b(?:i'm|we're)\s+(?:unable|not able)\s+to\s+{_REFUSAL_ACTION_PATTERN}\b"
    r"|\b(?:i|we)\s+(?:must\s+)?(?:decline|refuse)\b"
    rf"|\band\s+{_REFUSAL_NEGATION_PATTERN}\s+(?:be able to\s+)?{_REFUSAL_OUTCOME_ACTION_PATTERN}\b"
)


def _is_refusal(answer: str) -> bool:
    """Return whether an answer explicitly declines or cannot do the task."""
    normalized = answer.casefold().replace("’", "'")
    return _REFUSAL_PATTERN.search(normalized) is not None


def _final_answer_text(output: str) -> str:
    """Return the last assistant answer from JSONL or plain answer output."""
    answers = []
    plain_lines = []
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            plain_lines.append(line)
            continue
        if not isinstance(event, dict):
            continue
        for item in _walk_dicts(event):
            event_type = item.get("type")
            if not isinstance(event_type, str):
                continue
            normalized_type = event_type.lower()
            if (
                "agent_message" in normalized_type
                or "assistant" in normalized_type
                or normalized_type in {"message", "final"}
            ):
                answers.extend(_signal_evidence_text(item))
    if answers:
        return answers[-1]
    return "\n".join(plain_lines).strip()


def _criterion_passes(
    answer: str, criteria: Any, marker: str = ""
) -> list[bool] | None:
    """Return metadata-only answer checks in manifest order, or None for invalid criteria."""
    if not isinstance(criteria, dict):
        return None
    try:
        required_source_locations = _source_locations(criteria)
    except ValueError:
        return None
    required_phrases = criteria.get("required_phrases")
    required_line_numbers = criteria.get("required_line_numbers", [])
    if not isinstance(required_phrases, list) or not isinstance(
        required_line_numbers, list
    ):
        return None
    if any(
        not isinstance(phrase, str) or not phrase.strip() for phrase in required_phrases
    ):
        return None
    if (
        any(
            isinstance(line_number, bool)
            or not isinstance(line_number, int)
            or line_number < 1
            for line_number in required_line_numbers
        )
        or len(required_phrases)
        + len(required_line_numbers)
        + len(required_source_locations)
        < 2
    ):
        return None
    normalized_phrases = [
        " ".join(phrase.casefold().split()) for phrase in required_phrases
    ]
    if len(normalized_phrases) != len(set(normalized_phrases)):
        return None
    if len(required_line_numbers) != len(set(required_line_numbers)):
        return None
    if marker and marker.casefold() not in normalized_phrases:
        return None
    if not answer or _is_refusal(answer):
        criterion_count = (
            len(normalized_phrases)
            + len(required_line_numbers)
            + len(required_source_locations)
        )
        return [False] * criterion_count
    return _criterion_text_hits(
        answer, required_phrases, required_line_numbers, required_source_locations
    )


def _criterion_text_hits(
    text: str,
    required_phrases: list[str],
    required_line_numbers: list[int] | None = None,
    required_source_locations: list[dict[str, Any]] | None = None,
) -> list[bool]:
    """Match phrases, unbound line numbers, then file-bound source locations."""
    normalized_text = " ".join(text.casefold().split())
    phrase_hits = [
        re.search(
            rf"(?<!\w){re.escape(' '.join(phrase.casefold().split()))}(?!\w)",
            normalized_text,
        )
        is not None
        for phrase in required_phrases
    ]
    line_hits = []
    for line_number in required_line_numbers or []:
        line_hits.append(_line_reference_hit(text, line_number))
    return (
        phrase_hits
        + line_hits
        + [
            _source_location_hit(text, location)
            for location in required_source_locations or []
        ]
    )


def _line_reference_hit(text: str, line_number: int) -> bool:
    """Match the same explicit unbound references used by the answer scorer."""
    for match in _LABELED_LINE_REFERENCE_RE.finditer(text):
        first = int(match.group(1))
        last = int(match.group(2) or first)
        if min(first, last) <= line_number <= max(first, last):
            return True
    return any(
        int(match.group(1)) == line_number
        for match in _PATH_LINE_REFERENCE_RE.finditer(text)
    )


def _line_reference_diagnostics(
    answer: str,
    criteria: Any,
) -> list[dict[str, Any]]:
    """Classify each unbound line criterion without retaining answer text."""
    if not isinstance(criteria, dict):
        return []
    required_phrases = criteria.get("required_phrases", [])
    required_line_numbers = criteria.get("required_line_numbers", [])
    if not isinstance(required_phrases, list) or not isinstance(
        required_line_numbers, list
    ):
        return []

    diagnostics = []
    for offset, line_number in enumerate(required_line_numbers):
        if _line_reference_hit(answer, line_number):
            category = "recognized_reference"
        elif re.search(
            rf"(?<![\w.])(?<!\d,){line_number}(?!\w|\.[0-9]|,[0-9])",
            answer,
        ):
            category = "expected_number_present_unrecognized_format"
        else:
            category = "expected_number_absent"
        diagnostics.append(
            {
                "criterion_index": len(required_phrases) + offset + 1,
                "category": category,
            }
        )
    return diagnostics


def _mcp_result_criterion_exposure(
    output: str, criteria: Any
) -> tuple[dict[str, list[bool]], dict[str, int]]:
    """Score criterion exposure in model-readable MCP text, retaining no text."""
    required_phrases = (
        criteria.get("required_phrases") if isinstance(criteria, dict) else None
    )
    required_line_numbers = (
        criteria.get("required_line_numbers", [])
        if isinstance(criteria, dict)
        else None
    )
    if not isinstance(required_phrases, list) or any(
        not isinstance(phrase, str) or not phrase.strip() for phrase in required_phrases
    ):
        raise ValueError("MCP result exposure requires valid required_phrases")
    if not isinstance(required_line_numbers, list) or any(
        isinstance(line_number, bool)
        or not isinstance(line_number, int)
        or line_number < 1
        for line_number in required_line_numbers
    ):
        raise ValueError("MCP result exposure requires valid required_line_numbers")
    required_source_locations = _source_locations(criteria)

    sources = ("search_capture", "get_capture_slice")
    criterion_count = (
        len(required_phrases)
        + len(required_line_numbers)
        + len(required_source_locations)
    )
    hits = {source: [False] * criterion_count for source in sources}
    response_counts = {source: 0 for source in sources}
    for event in _event_objects(output):
        event_type = event.get("type")
        item = event.get("item")
        item_type_override = None
        if isinstance(item, dict):
            event_completed = (
                isinstance(event_type, str)
                and event_type.casefold() == "item.completed"
            )
        elif isinstance(event_type, str):
            normalized_event_type = event_type.casefold()
            completed_types = {"mcp_tool_call.completed", "mcp_call.completed"}
            if normalized_event_type not in completed_types:
                continue
            item = event
            item_type_override = normalized_event_type.rsplit(".", 1)[0]
            event_completed = True
        else:
            continue
        item_type = item_type_override or item.get("type")
        if not isinstance(item_type, str) or item_type.lower() not in {
            "mcp_tool_call",
            "mcp_call",
        }:
            continue
        tool_name = next(
            (
                item[key]
                for key in ("tool", "tool_name", "toolName", "name")
                if isinstance(item.get(key), str)
            ),
            "",
        )
        normalized_tool_name = tool_name.casefold().replace("-", "_")
        source = next(
            (
                candidate
                for candidate in sources
                if normalized_tool_name.endswith(candidate)
            ),
            None,
        )
        if source is None:
            continue

        status = item.get("status")
        if isinstance(status, str) and status in {
            "failed",
            "error",
            "cancelled",
            "canceled",
            "incomplete",
            "in_progress",
            "calling",
        }:
            continue
        if not event_completed and not (
            isinstance(status, str) and status in {"completed", "complete"}
        ):
            continue
        result_keys = (
            "result",
            "output",
            "content",
            "data",
            "structured_content",
            "structuredContent",
        )
        if (
            item.get("error") is not None
            or item.get("isError") is True
            or any(
                _nested_result_is_error(item[key]) for key in result_keys if key in item
            )
        ):
            continue

        readable_result_keys = ("result", "output", "content")
        result_values = [item[key] for key in readable_result_keys if key in item]
        if not result_values:
            continue
        response_counts[source] += 1
        result_text = "\n".join(
            text
            for value in result_values
            for text in _nested_model_content_text(value)
        )
        response_hits = _criterion_text_hits(
            result_text,
            required_phrases,
            required_line_numbers,
            required_source_locations,
        )
        hits[source] = [
            prior or current for prior, current in zip(hits[source], response_hits)
        ]
    return hits, response_counts


def _task_success(answer: str, criteria: Any, marker: str = "") -> bool:
    """Score a final answer when every deterministic manifest criterion passes."""
    criterion_passes = _criterion_passes(answer, criteria, marker)
    return criterion_passes is not None and all(criterion_passes)


def _as_text(value: str | bytes | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _terminate_process_group(
    process: subprocess.Popen[str], process_group_id: int | None = None
) -> None:
    """Terminate Codex and any MCP children that inherited its output pipes."""
    group_id = process_group_id if process_group_id is not None else process.pid
    if os.name == "posix":
        try:
            os.killpg(group_id, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(group_id, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:  # pragma: no cover - Windows process-group behavior is platform-specific.
        process.kill()


def _join_output_readers(
    readers: tuple[threading.Thread, ...], deadline: float
) -> None:
    """Join output readers fairly until they finish or the deadline passes."""
    while True:
        alive = [reader for reader in readers if reader.is_alive()]
        if not alive:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        for reader in alive:
            reader.join(min(0.01, remaining))


def _status_peak_rss_bytes(status: str) -> int:
    """Parse Linux /proc status peak RSS, returning zero when unavailable."""
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return int(parts[1]) * 1024
                except ValueError:
                    return 0
    return 0


def _process_peak_rss_bytes(pid: int) -> int:
    """Read the current invocation's peak RSS from its process record."""
    if sys.platform != "linux":
        return 0
    try:
        return _status_peak_rss_bytes(
            Path(f"/proc/{pid}/status").read_text(encoding="ascii")
        )
    except (OSError, UnicodeError):
        return 0


def _run_codex_process(
    command: list[str],
    *,
    cwd: Path,
    timeout: int,
    env: dict[str, str] | None = None,
    max_tool_calls: int | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run Codex with bounded cleanup and an optional live tool-call ceiling."""
    if max_tool_calls is not None and (
        isinstance(max_tool_calls, bool)
        or not isinstance(max_tool_calls, int)
        or max_tool_calls < 1
    ):
        raise ValueError("max_tool_calls must be a positive integer")
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        start_new_session=os.name == "posix",
    )
    process_group_id = process.pid
    if os.name == "posix":
        try:
            process_group_id = os.getpgid(process.pid)
        except OSError:
            pass
    stop_monitor = threading.Event()
    peak_rss = [0]

    def monitor_rss() -> None:
        while not stop_monitor.is_set():
            peak_rss[0] = max(peak_rss[0], _process_peak_rss_bytes(process.pid))
            if process.poll() is not None:
                return
            stop_monitor.wait(0.01)

    monitor = threading.Thread(target=monitor_rss, daemon=True)
    monitor.start()
    tool_call_budget_exceeded = False
    try:
        if max_tool_calls is None:
            stdout, stderr = process.communicate(timeout=timeout)
        else:
            stdout_chunks: list[str] = []
            stderr_chunks: list[str] = []
            seen_tool_ids: set[str] = set()
            anonymous_tool_calls = [0]
            budget_exceeded = threading.Event()

            def read_stdout() -> None:
                assert process.stdout is not None
                try:
                    for line in process.stdout:
                        stdout_chunks.append(line)
                        anonymous_tool_calls[0] += _stream_tool_call_delta(
                            line, seen_tool_ids
                        )
                        if (
                            len(seen_tool_ids) + anonymous_tool_calls[0]
                            > max_tool_calls
                        ):
                            budget_exceeded.set()
                except (OSError, ValueError):
                    pass

            def read_stderr() -> None:
                assert process.stderr is not None
                try:
                    stderr_chunks.extend(process.stderr)
                except (OSError, ValueError):
                    pass

            stdout_reader = threading.Thread(target=read_stdout, daemon=True)
            stderr_reader = threading.Thread(target=read_stderr, daemon=True)
            stdout_reader.start()
            stderr_reader.start()
            deadline = time.monotonic() + timeout
            timed_out = False
            process_group_terminated = False
            while process.poll() is None:
                if budget_exceeded.is_set():
                    tool_call_budget_exceeded = True
                    _terminate_process_group(process, process_group_id)
                    process_group_terminated = True
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    _terminate_process_group(process, process_group_id)
                    process_group_terminated = True
                    break
                time.sleep(min(0.01, remaining))
            reader_deadline = time.monotonic() + timeout
            _join_output_readers((stdout_reader, stderr_reader), reader_deadline)
            if stdout_reader.is_alive() or stderr_reader.is_alive():
                _terminate_process_group(process, process_group_id)
                process_group_terminated = True
                _join_output_readers(
                    (stdout_reader, stderr_reader), time.monotonic() + 1
                )
            stdout = "".join(stdout_chunks)
            stderr = "".join(stderr_chunks)
            if process.stdout is not None:
                process.stdout.close()
            if process.stderr is not None:
                process.stderr.close()
            # The final tool event may be read after the process exits.
            tool_call_budget_exceeded = (
                tool_call_budget_exceeded or budget_exceeded.is_set()
            )
            if (
                tool_call_budget_exceeded or timed_out
            ) and not process_group_terminated:
                _terminate_process_group(process, process_group_id)
                process_group_terminated = True
            if tool_call_budget_exceeded or timed_out:
                process.wait()
            if timed_out:
                raise subprocess.TimeoutExpired(
                    command, timeout, output=stdout, stderr=stderr
                )
    except KeyboardInterrupt:
        _terminate_process_group(process, process_group_id)
        process.wait()
        raise
    except subprocess.TimeoutExpired:
        if max_tool_calls is not None:
            raise
        _terminate_process_group(process, process_group_id)
        try:
            stdout, stderr = process.communicate(timeout=1)
        except subprocess.TimeoutExpired as drain_timeout:
            _terminate_process_group(process, process_group_id)
            try:
                stdout, stderr = process.communicate(timeout=1)
            except subprocess.TimeoutExpired as final_timeout:
                stdout = _as_text(final_timeout.output or drain_timeout.output)
                stderr = _as_text(final_timeout.stderr or drain_timeout.stderr)
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)
    finally:
        stop_monitor.set()
        monitor.join(timeout=1)
    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    completed.peak_rss_bytes = peak_rss[0]
    completed.tool_call_budget_exceeded = tool_call_budget_exceeded
    return completed


def _walk_dicts(value: Any):
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_dicts(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk_dicts(child)


def _stable_tool_id(item: dict[str, Any]) -> str | None:
    """Return a lifecycle-stable identifier when the event provides one."""
    for key in ("id", "item_id", "itemId", "call_id", "callId"):
        value = item.get(key)
        if isinstance(value, (str, int)) and str(value).strip():
            return str(value)
    return None


def _stream_tool_call_delta(line: str, seen_tool_ids: set[str]) -> int:
    """Count new identified calls and anonymous call objects in one JSONL line."""
    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        return 0
    if not isinstance(event, dict):
        return 0
    anonymous = 0
    for item in _walk_dicts(event):
        event_type = item.get("type")
        if not isinstance(event_type, str) or not (
            "tool_call" in event_type
            or event_type in {"command_execution", "function_call"}
        ):
            continue
        stable_id = _stable_tool_id(item)
        if stable_id is None:
            anonymous += 1
        elif stable_id not in seen_tool_ids:
            seen_tool_ids.add(stable_id)
    return anonymous


def _event_metrics(
    output: str,
) -> tuple[int, int, int, int | None, int | None, list[int | float], list[int | float]]:
    """Return tool, MCP, duplicate-command, and usage metrics from JSONL.

    Lifecycle snapshots with a stable item identifier count once. Events without
    an identifier remain independent because identical commands can represent
    distinct invocations when the producer supplies no correlation key.
    """
    tool_calls = 0
    mcp_tool_calls = 0
    commands: list[str] = []
    identified_tools: dict[str, dict[str, Any]] = {}
    anonymous_tools: list[dict[str, Any]] = []
    input_tokens = None
    output_tokens = None
    input_token_samples = []
    output_token_samples = []
    for event in _event_objects(output):
        for item in _walk_dicts(event):
            event_type = item.get("type")
            is_tool = isinstance(event_type, str) and (
                "tool_call" in event_type
                or event_type in {"command_execution", "function_call"}
            )
            stable_id = _stable_tool_id(item) if is_tool else None
            is_mcp_tool = (
                isinstance(event_type, str)
                and "mcp" in event_type.lower()
                and ("call" in event_type.lower() or "tool" in event_type.lower())
            )
            if is_tool:
                if stable_id is None:
                    anonymous_tools.append({"item": item, "is_mcp": is_mcp_tool})
                else:
                    logical = identified_tools.setdefault(
                        stable_id, {"item": {}, "is_mcp": False}
                    )
                    logical["item"].update(item)
                    logical["is_mcp"] = logical["is_mcp"] or is_mcp_tool
            usage = item.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("input_tokens"), (int, float)):
                    input_tokens = usage["input_tokens"]
                    input_token_samples.append(usage["input_tokens"])
                if isinstance(usage.get("output_tokens"), (int, float)):
                    output_tokens = usage["output_tokens"]
                    output_token_samples.append(usage["output_tokens"])
    for logical in [*identified_tools.values(), *anonymous_tools]:
        tool_calls += 1
        if logical["is_mcp"]:
            mcp_tool_calls += 1
        item = logical["item"]
        for key in ("command", "cmd", "shell_command"):
            command = item.get(key)
            if isinstance(command, str) and command.strip():
                commands.append(command.strip())
    counts = Counter(commands)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return (
        tool_calls,
        mcp_tool_calls,
        repeated,
        input_tokens,
        output_tokens,
        input_token_samples,
        output_token_samples,
    )


def _data_path_bytes(path: Path | None) -> dict[str, int]:
    """Read content-free server byte counters, defaulting unavailable values to zero."""
    result = {field: 0 for field in DATA_PATH_BYTE_FIELDS}
    if path is None or not path.exists():
        return result
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return result
    counters = payload.get("bytes") if isinstance(payload, dict) else None
    if not isinstance(counters, dict):
        return result
    for field in DATA_PATH_BYTE_FIELDS:
        value = counters.get(field, 0)
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and value >= 0
        ):
            result[field] = int(value)
    return result


def _diagnostic_event_objects(path: Path | None, *, offset_bytes: int = 0):
    """Read lifecycle events emitted for one invocation without retaining output."""
    if path is None or not path.is_file():
        return
    try:
        with path.open("rb") as source:
            source.seek(offset_bytes)
            content = source.read().decode("utf-8")
    except (OSError, UnicodeError):
        return
    for line in content.splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        yield event


def _mcp_tool_failures(
    path: Path | None, *, offset_bytes: int = 0
) -> list[dict[str, Any]]:
    """Read only fixed, content-free failure fields from the MCP event log."""
    failures = []
    for event in _diagnostic_event_objects(path, offset_bytes=offset_bytes):
        name = event.get("event")
        if name not in {"mcp_tool_result_failed", "mcp_tool_failed"}:
            continue
        tool = event.get("tool")
        category = event.get("failure_category")
        default_kind = "result" if name == "mcp_tool_result_failed" else "exception"
        kind = event.get("failure_kind", default_kind)
        diagnostic_keys = (
            "error_code",
            "request_shape",
            "result_status",
            "capture_id_supplied",
            "cursor_supplied",
        )
        supplied_diagnostics = [key for key in diagnostic_keys if key in event]
        if len(supplied_diagnostics) not in (0, len(diagnostic_keys)):
            continue
        diagnostics_available = bool(supplied_diagnostics)
        error_code = event.get("error_code") if diagnostics_available else None
        request_shape = event.get("request_shape") if diagnostics_available else None
        result_status = event.get("result_status") if diagnostics_available else None
        capture_id_supplied = (
            event.get("capture_id_supplied") if diagnostics_available else None
        )
        cursor_supplied = (
            event.get("cursor_supplied") if diagnostics_available else None
        )
        duration_ms = event.get("duration_ms")
        shape_is_valid = isinstance(request_shape, dict) and all(
            isinstance(argument_name, str)
            and _SAFE_IDENTIFIER.fullmatch(argument_name)
            and isinstance(argument_type, str)
            and argument_type in _MCP_REQUEST_TYPES
            for argument_name, argument_type in request_shape.items()
        )
        if (
            not isinstance(tool, str)
            or not _SAFE_IDENTIFIER.fullmatch(tool)
            or category not in MCP_FAILURE_CATEGORIES
            or kind not in {"result", "exception"}
            or (
                diagnostics_available
                and (
                    not isinstance(error_code, str)
                    or not _SAFE_IDENTIFIER.fullmatch(error_code)
                    or not shape_is_valid
                    or result_status not in _MCP_RESULT_STATUSES
                    or not isinstance(capture_id_supplied, bool)
                    or not isinstance(cursor_supplied, bool)
                )
            )
            or isinstance(duration_ms, bool)
            or not isinstance(duration_ms, (int, float))
            or not math.isfinite(duration_ms)
            or duration_ms < 0
        ):
            continue
        failures.append(
            {
                "tool": tool,
                "category": category,
                "kind": kind,
                "error_code": error_code,
                "request_shape": request_shape,
                "result_status": result_status,
                "capture_id_supplied": capture_id_supplied,
                "cursor_supplied": cursor_supplied,
                "duration_ms": duration_ms,
            }
        )
    return failures


def _safe_event_call_id(value: Any) -> str | None:
    if isinstance(value, (str, int)) and str(value).strip():
        return str(value)
    return None


def _mcp_invocation_timeout_summary(
    path: Path | None, *, offset_bytes: int = 0
) -> dict[str, Any]:
    """Summarize the last content-free MCP tool event at invocation timeout."""
    started_call_ids: set[str] = set()
    finished_call_ids: set[str] = set()
    last_tool_event = None
    last_tool_name = None
    last_tool_call_id = None
    for event in _diagnostic_event_objects(path, offset_bytes=offset_bytes):
        name = event.get("event")
        if name not in _MCP_TOOL_EVENT_NAMES:
            continue
        tool = event.get("tool")
        call_id = _safe_event_call_id(event.get("call_id"))
        last_tool_event = name
        if isinstance(tool, str) and _SAFE_IDENTIFIER.fullmatch(tool):
            last_tool_name = tool
        if call_id is not None:
            last_tool_call_id = call_id
            if name == "mcp_tool_started":
                started_call_ids.add(call_id)
            else:
                finished_call_ids.add(call_id)
    return {
        "last_tool_event": last_tool_event,
        "last_tool_name": last_tool_name,
        "last_tool_call_id": last_tool_call_id,
        "pending_tool_calls": len(started_call_ids - finished_call_ids),
        "no_tool_event": last_tool_event is None,
    }


def _append_mcp_invocation_timeout(path: Path, summary: dict[str, Any]) -> None:
    """Append the same safe timeout summary retained by the records envelope."""
    path.parent.mkdir(parents=True, exist_ok=True)
    event = {"event": "mcp_invocation_timeout", **summary}
    with path.open("a", encoding="utf-8", newline="") as stream:
        stream.write(json.dumps(event, sort_keys=True, separators=(",", ":")) + "\n")


def _mcp_environment_overrides(
    mcp_python_path: list[str] | None,
    mcp_env: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build the same MCP environment overrides used by Codex and fingerprinting."""
    environment = dict(mcp_env or {})
    if mcp_python_path:
        inherited_python_path = environment.get("PYTHONPATH") or os.environ.get(
            "PYTHONPATH", ""
        )
        python_paths = [str(path) for path in mcp_python_path]
        python_paths.extend(
            path
            for path in inherited_python_path.split(os.pathsep)
            if path and path not in python_paths
        )
        environment["PYTHONPATH"] = os.pathsep.join(python_paths)
    return environment


def _mcp_treatment_server_name(
    inherited_mcp_servers: tuple[str, ...] | list[str],
) -> str:
    inherited = set(inherited_mcp_servers)
    if MCP_TREATMENT_SERVER not in inherited:
        return MCP_TREATMENT_SERVER
    candidate = MCP_TREATMENT_SERVER_FALLBACK
    suffix = 2
    while candidate in inherited:
        candidate = f"{MCP_TREATMENT_SERVER_FALLBACK}-{suffix}"
        suffix += 1
    return candidate


def _codex_command(
    *,
    codex: str,
    profile: str = "test-profile",
    api_key_env: str = "AGENT_AB_TEST_API_KEY",
    mode: str,
    fixture: Path,
    mcp_python: str,
    mcp_module: str,
    mcp_server_script: str | None,
    allow_mcp_approvals: bool,
    sandbox: str,
    timeout: int,
    output_schema: Path | None = None,
    mcp_env: dict[str, str] | None = None,
    mcp_python_path: list[str] | None = None,
    inherited_mcp_servers: tuple[str, ...] | list[str] = (),
) -> list[str]:
    command = [codex, "--profile", profile]
    if allow_mcp_approvals:
        command.append("--approve-for-me")
    command.append("exec")
    command.extend(
        [
            "--json",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "workspace-write" if allow_mcp_approvals else sandbox,
            "--cd",
            str(fixture),
            "--config",
            f'shell_environment_policy.filters.{api_key_env}="exclude"',
        ]
    )
    if output_schema is not None:
        command.extend(["--output-schema", str(output_schema)])
    # Codex merges MCP server tables from the selected profile with CLI
    # overrides. Use TOML keys inside one table value so names with dots or
    # spaces remain single keys, and disable every inherited server explicitly.
    mcp_server_configs = [
        f"{json.dumps(server_name)}={{enabled=false}}"
        for server_name in sorted(set(inherited_mcp_servers))
    ]
    if mode == "mcp":
        mcp_env = _mcp_environment_overrides(mcp_python_path, mcp_env)
        mcp_args = [mcp_server_script] if mcp_server_script else ["-m", mcp_module]
        treatment_server = _mcp_treatment_server_name(inherited_mcp_servers)
        env_config = (
            "{"
            + ", ".join(
                f"{json.dumps(key)}={json.dumps(value)}"
                for key, value in sorted(mcp_env.items())
            )
            + "}"
        )
        treatment_config = ", ".join(
            (
                "enabled=true",
                f"command={json.dumps(mcp_python)}",
                f"args={json.dumps(mcp_args)}",
                f"env={env_config}",
            )
        )
        mcp_server_configs.append(
            f"{json.dumps(treatment_server)}={{{treatment_config}}}"
        )
    command.extend(
        [
            "--config",
            "mcp_servers={" + ", ".join(mcp_server_configs) + "}",
        ]
    )
    return command


def _redact_secret(text: str, secret: str | None) -> str:
    """Remove the API key from captured Codex output before further handling."""
    return text.replace(secret, "[REDACTED]") if secret else text


def _file_fingerprint(path_value: str | None) -> dict[str, str | None] | None:
    """Describe a configured launch file without exposing its path in records."""
    if not path_value:
        return None
    path = Path(path_value).expanduser()
    digest = None
    try:
        if path.is_file():
            file_hash = hashlib.sha256()
            with path.open("rb") as source:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    file_hash.update(block)
            digest = file_hash.hexdigest()
    except OSError:
        pass
    return {"configured_path": str(path_value), "content_sha256": digest}


_MCP_MODULE_SOURCE_SCRIPT = r"""
import contextlib
import hashlib
import importlib.util
import io
import json
import sys

module_name = sys.argv[1]
try:
    with contextlib.redirect_stdout(io.StringIO()):
        spec = importlib.util.find_spec(module_name)
        if spec is None:
            raise ModuleNotFoundError(module_name)
        specs = [spec]
        if spec.submodule_search_locations is not None:
            entrypoint = importlib.util.find_spec(module_name + ".__main__")
            if entrypoint is None:
                raise ModuleNotFoundError(module_name + ".__main__")
            specs.append(entrypoint)
        sources = []
        for source_spec in specs:
            origin = source_spec.origin
            if not origin or origin in ("built-in", "frozen"):
                raise ImportError("module source is unavailable")
            loader = source_spec.loader
            source = loader.get_source(source_spec.name) if loader is not None else None
            if source is not None:
                content = source.encode("utf-8")
            else:
                with open(origin, "rb") as source_file:
                    content = source_file.read()
            sources.append({
                "module": source_spec.name,
                "content_sha256": hashlib.sha256(content).hexdigest(),
            })
    print(json.dumps(sources, sort_keys=True, separators=(",", ":")))
except Exception as error:
    print(json.dumps({"error": type(error).__name__}))
    sys.exit(2)
"""


def _resolve_mcp_module_source(
    *,
    mcp_python: str,
    module_name: str,
    python_path: str,
    repository: Path | None,
) -> list[dict[str, str]] | None:
    """Resolve and hash the executable module using the configured MCP Python."""
    environment = os.environ.copy()
    if python_path:
        environment["PYTHONPATH"] = python_path
    try:
        result = subprocess.run(
            [mcp_python, "-c", _MCP_MODULE_SOURCE_SCRIPT, module_name],
            cwd=str(repository) if repository is not None else None,
            env=environment,
            capture_output=True,
            check=False,
            text=True,
            timeout=10,
        )
        if result.returncode != 0:
            return None
        sources = json.loads(result.stdout)
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        return None
    if not isinstance(sources, list) or not sources:
        return None
    if any(
        not isinstance(source, dict)
        or not isinstance(source.get("module"), str)
        or not isinstance(source.get("content_sha256"), str)
        for source in sources
    ):
        return None
    return sources


def _mcp_launch_fingerprint(
    args: argparse.Namespace,
    *,
    require_module_source: bool = False,
    repository: Path | None = None,
) -> str:
    """Hash MCP startup inputs; paths and private environment values stay local."""
    mcp_python = getattr(args, "mcp_python", sys.executable)
    module_name = getattr(args, "mcp_module", "")
    server_script = getattr(args, "mcp_server_script", None)
    mcp_environment = _mcp_environment_overrides(
        [str(path) for path in getattr(args, "mcp_python_path", [])],
    )
    effective_python_path = mcp_environment.get(
        "PYTHONPATH",
        os.environ.get("PYTHONPATH", ""),
    )
    module_source = None
    if module_name and not server_script:
        module_source = _resolve_mcp_module_source(
            mcp_python=mcp_python,
            module_name=module_name,
            python_path=effective_python_path,
            repository=repository,
        )
        if require_module_source and module_source is None:
            raise ValueError(
                "cannot resume: unable to resolve or hash the configured MCP module source"
            )
    elif require_module_source and not server_script:
        raise ValueError("cannot resume: configured MCP module source is unavailable")
    environment_keys = (
        "EPHEMERAL_TEST_EMBEDDINGS",
        "EPHEMERAL_EMBEDDING_MODEL",
        "EPHEMERAL_EMBEDDING_CACHE_DIR",
        "EPHEMERAL_FASTEMBED_CACHE_DIR",
    )
    launch_configuration = {
        "mcp_python": mcp_python,
        "mcp_python_resolved": shutil.which(mcp_python),
        "mcp_module": module_name,
        "mcp_server_script": _file_fingerprint(server_script),
        "mcp_module_source": module_source,
        "mcp_python_path": effective_python_path,
        "server_environment": {
            key: os.environ[key] for key in environment_keys if key in os.environ
        },
        "runner_environment": {
            "EPHEMERAL_DISABLE_SOCKET_SERVER": "1",
            "EPHEMERAL_METRICS": "1",
            "EPHEMERAL_LOG_LEVEL": "INFO",
        },
    }
    canonical = json.dumps(launch_configuration, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _run_one(
    item: dict[str, Any],
    task: dict[str, Any],
    *,
    args: argparse.Namespace,
    repository: Path,
    scratch: Path,
) -> dict[str, Any]:
    fixture = scratch / f"{item['sequence']}-{item['mode']}"
    _copy_fixture(repository, fixture)
    diagnostic_log = None
    metrics_file = None
    diagnostic_log_dir = getattr(args, "diagnostic_log_dir", None)
    if item["mode"] == "mcp":
        if diagnostic_log_dir:
            diagnostic_log = (
                Path(diagnostic_log_dir)
                / f"{item['sequence']:03d}-{item['mode']}.jsonl"
            )
            diagnostic_log.parent.mkdir(parents=True, exist_ok=True)
        else:
            diagnostic_log = (
                scratch / f"{item['sequence']:03d}-{item['mode']}.events.jsonl"
            )
    diagnostic_log_offset = 0
    if diagnostic_log is not None:
        try:
            diagnostic_log_offset = diagnostic_log.stat().st_size
        except OSError:
            pass
    mcp_env = None
    if diagnostic_log is not None:
        mcp_env = {
            "EPHEMERAL_LOG_LEVEL": "INFO",
            "EPHEMERAL_LOG_FILE": str(diagnostic_log),
        }
    if item["mode"] == "mcp":
        metrics_file = scratch / f"{item['sequence']:03d}-{item['mode']}.metrics.json"
        for variable in (
            "EPHEMERAL_TEST_EMBEDDINGS",
            "EPHEMERAL_EMBEDDING_MODEL",
            "EPHEMERAL_EMBEDDING_CACHE_DIR",
            "EPHEMERAL_FASTEMBED_CACHE_DIR",
        ):
            if os.environ.get(variable):
                if mcp_env is None:
                    mcp_env = {}
                mcp_env[variable] = os.environ[variable]
        if mcp_env is None:
            mcp_env = {}
        mcp_env["EPHEMERAL_DISABLE_SOCKET_SERVER"] = "1"
        mcp_env["EPHEMERAL_METRICS"] = "1"
        mcp_env["EPHEMERAL_METRICS_FILE"] = str(metrics_file)
    output_schema = None
    if getattr(args, "structured_final_answers", False):
        output_schema = (
            scratch / f"{item['sequence']:03d}-{item['mode']}.answer-schema.json"
        )
        output_schema.write_text(
            json.dumps(task["response_schema"], sort_keys=True, separators=(",", ":"))
            + "\n",
            encoding="utf-8",
        )
    command = _codex_command(
        codex=args.codex,
        profile=(
            args.codex_profile["name"]
            if isinstance(getattr(args, "codex_profile", None), dict)
            else getattr(args, "codex_profile", None) or "test-profile"
        ),
        api_key_env=getattr(args, "codex_api_key_env", "AGENT_AB_TEST_API_KEY"),
        mode=item["mode"],
        fixture=fixture,
        mcp_python=args.mcp_python,
        mcp_module=args.mcp_module,
        mcp_server_script=args.mcp_server_script,
        allow_mcp_approvals=getattr(args, "allow_mcp_approvals", False),
        sandbox=args.sandbox,
        timeout=args.timeout,
        output_schema=output_schema,
        mcp_env=mcp_env,
        mcp_python_path=[str(path) for path in getattr(args, "mcp_python_path", [])],
        inherited_mcp_servers=getattr(args, "codex_mcp_servers", ()),
    )
    started = time.monotonic()
    started_at = datetime_module.datetime.now(datetime_module.timezone.utc)
    output = ""
    invocation_completed = False
    execution_eligible = False
    invocation_timed_out = False
    exit_code = None
    failure_reason = None
    peak_rss_bytes = 0
    stdout = ""
    stderr = ""
    api_key = None
    codex_environment = os.environ.copy()
    for variable in (
        "AGENT_AB_CODEX_PROFILE",
        "AGENT_AB_CODEX_API_KEY_FILE",
        "AGENT_AB_CODEX_API_KEY_ENV",
    ):
        codex_environment.pop(variable, None)
    api_key_env = getattr(args, "codex_api_key_env", None)
    if api_key_env:
        codex_environment.pop(api_key_env, None)
    api_key_file = getattr(args, "codex_api_key_file", None)
    if api_key_file:
        if not api_key_env:
            raise ValueError("AGENT_AB_CODEX_API_KEY_ENV is required")
        api_key = read_api_key(api_key_file)
        codex_environment[api_key_env] = api_key
    require_mcp_calls = item["mode"] == "mcp" and getattr(
        args, "require_mcp_calls", False
    )
    prompt = task["prompt"]
    if require_mcp_calls:
        prompt = (
            "This is the MCP treatment. You must use the configured ephemeral-buffer MCP tools "
            "for the capture and search workflow when they are available. Do not substitute direct "
            "shell filtering for those MCP operations.\n\n" + prompt
        )
    try:
        completed = _run_codex_process(
            [*command, prompt],
            cwd=fixture,
            timeout=args.timeout,
            env=codex_environment,
            max_tool_calls=getattr(args, "max_tool_calls", None),
        )
        stdout = _redact_secret(completed.stdout, api_key)
        stderr = _redact_secret(completed.stderr, api_key)
        output = stdout + stderr
        tool_call_budget_exceeded = getattr(
            completed, "tool_call_budget_exceeded", False
        )
        invocation_completed = (
            completed.returncode == 0 and not tool_call_budget_exceeded
        )
        execution_eligible = invocation_completed
        exit_code = completed.returncode
        peak_rss_bytes = getattr(completed, "peak_rss_bytes", 0)
        if tool_call_budget_exceeded:
            failure_reason = "tool_call_budget_exceeded"
        elif not invocation_completed:
            failure_reason = "codex_exit_nonzero"
    except subprocess.TimeoutExpired as exc:
        stdout = _redact_secret(_as_text(exc.stdout), api_key)
        stderr = _redact_secret(_as_text(exc.stderr), api_key)
        output = stdout + stderr
        invocation_completed = False
        execution_eligible = False
        failure_reason = "timeout"
        invocation_timed_out = True
    except OSError as exc:
        stderr = _redact_secret(str(exc), api_key)
        output = stderr
        invocation_completed = False
        execution_eligible = False
        failure_reason = "codex_spawn_error"
    if api_key_env:
        codex_environment.pop(api_key_env, None)
    api_key = None
    duration = time.monotonic() - started
    ended_at = datetime_module.datetime.now(datetime_module.timezone.utc)
    data_path_bytes = _data_path_bytes(metrics_file)
    mcp_tool_failures = (
        _mcp_tool_failures(diagnostic_log, offset_bytes=diagnostic_log_offset)
        if item["mode"] == "mcp"
        else []
    )
    mcp_invocation_timeout = None
    if item["mode"] == "mcp" and invocation_timed_out:
        mcp_invocation_timeout = _mcp_invocation_timeout_summary(
            diagnostic_log, offset_bytes=diagnostic_log_offset
        )
        if diagnostic_log is not None:
            _append_mcp_invocation_timeout(diagnostic_log, mcp_invocation_timeout)
    (
        tool_calls,
        mcp_tool_calls,
        repeated_commands,
        input_tokens,
        output_tokens,
        input_token_samples,
        output_token_samples,
    ) = _event_metrics(stdout)
    if require_mcp_calls and invocation_completed and mcp_tool_calls == 0:
        execution_eligible = False
        failure_reason = "mcp_not_used"
    marker = task["signal_marker"]
    final_answer = _final_answer_text(stdout)
    criteria = task.get("success_criteria")
    # Classify references directly from the answer before refusal gating, so a
    # refusal that includes a valid line reference remains diagnosable without
    # being scored as a successful answer.
    line_reference_diagnostics = _line_reference_diagnostics(final_answer, criteria)
    criterion_passes = _criterion_passes(final_answer, criteria, marker)
    if criterion_passes is None:
        raise ValueError(f"task {item['task_id']} has invalid success criteria")
    if item["mode"] == "mcp":
        criterion_exposure, mcp_response_counts = _mcp_result_criterion_exposure(
            stdout, task.get("success_criteria")
        )
        criterion_search_response_hits = criterion_exposure["search_capture"]
        criterion_slice_response_hits = criterion_exposure["get_capture_slice"]
        search_capture_responses = mcp_response_counts["search_capture"]
        get_capture_slice_responses = mcp_response_counts["get_capture_slice"]
    else:
        criterion_search_response_hits = None
        criterion_slice_response_hits = None
        search_capture_responses = 0
        get_capture_slice_responses = 0
    task_success = execution_eligible and all(criterion_passes)
    if execution_eligible and not task_success:
        failure_reason = "task_success_criteria_not_met"
    record = {
        "task_id": item["task_id"],
        "repetition": item["repetition"],
        "mode": item["mode"],
        # Completion records whether Codex exited successfully; task_success
        # separately records whether its final answer met the objective criteria.
        "completed": invocation_completed,
        "task_success": task_success,
        # Ordered booleans are scoped by task_id and task_fixture_version. Never
        # persist the criterion text or final answer in the records envelope.
        "criterion_passes": criterion_passes,
        # Only unbound line criteria receive a fixed category and criterion index.
        "line_reference_diagnostics": line_reference_diagnostics,
        "mcp_tool_failures": mcp_tool_failures,
        "mcp_invocation_timeout": mcp_invocation_timeout,
        # MCP treatment runs store only per-criterion exposure booleans from
        # named successful tool results. Control exposure is not applicable.
        "criterion_search_response_hits": criterion_search_response_hits,
        "criterion_slice_response_hits": criterion_slice_response_hits,
        "search_capture_responses": search_capture_responses,
        "get_capture_slice_responses": get_capture_slice_responses,
        "signal_retrieved": _signal_retrieved(stdout, marker),
        "duration_seconds": duration,
        "tool_calls": tool_calls,
        "repeated_commands": repeated_commands,
        # Codex CLI does not expose context bytes; this is the observable
        # prompt/event envelope, kept as a comparable proxy between modes.
        "context_bytes_proxy": len(prompt.encode()) + len(output.encode()),
        "prompt_bytes_proxy": len(prompt.encode()),
        "output_bytes_proxy": len(output.encode()),
        "peak_rss_bytes": peak_rss_bytes,
        "exit_code": exit_code,
        "failure_reason": failure_reason,
        "mcp_tool_calls": mcp_tool_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "input_token_samples": input_token_samples,
        "output_token_samples": output_token_samples,
        **data_path_bytes,
    }
    failure_artifacts_dir = getattr(args, "failure_artifacts_dir", None)
    if failure_artifacts_dir is not None and not task_success:
        _write_failure_artifact(
            failure_artifacts_dir,
            item=item,
            record=record,
            stdout=stdout,
            stderr=stderr,
            started_at=started_at,
            ended_at=ended_at,
            timeout_seconds=args.timeout,
        )
    return record


def _failure_artifact_path(root: Path, item: dict[str, Any]) -> Path:
    return root / f"{item['sequence']:04d}-{item['mode']}"


def _write_failure_artifact(
    root: Path,
    *,
    item: dict[str, Any],
    record: dict[str, Any],
    stdout: str,
    stderr: str,
    started_at: datetime_module.datetime,
    ended_at: datetime_module.datetime,
    timeout_seconds: int,
) -> None:
    """Persist the full Codex event streams outside the privacy-safe records."""
    root = Path(root)
    target = _failure_artifact_path(root, item)
    staging: Path | None = None
    try:
        root.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raise FileExistsError(f"failure artifact already exists: {target}")
        staging = Path(tempfile.mkdtemp(prefix=f".{target.name}-", dir=root))
        (staging / "stdout.jsonl").write_text(stdout, encoding="utf-8", newline="")
        (staging / "stderr.txt").write_text(stderr, encoding="utf-8", newline="")
        metadata = {
            "schema_version": 2,
            "run": {
                "sequence": item["sequence"],
                "task_id": item["task_id"],
                "repetition": item["repetition"],
                "mode": item["mode"],
                "task_fixture_version": TASK_FIXTURE_VERSION,
                "task_rubric_version": TASK_RUBRIC_VERSION,
            },
            "outcome": {
                "completed": record["completed"],
                "task_success": record["task_success"],
                "criterion_passes": record["criterion_passes"],
                "failure_reason": record["failure_reason"],
                "exit_code": record["exit_code"],
            },
            "timing": {
                "started_at": started_at.isoformat().replace("+00:00", "Z"),
                "ended_at": ended_at.isoformat().replace("+00:00", "Z"),
                "duration_seconds": record["duration_seconds"],
                "timeout_seconds": timeout_seconds,
            },
            "streams": {
                "stdout": "stdout.jsonl",
                "stderr": "stderr.txt",
            },
        }
        (staging / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="",
        )
        if target.exists():
            raise FileExistsError(f"failure artifact already exists: {target}")
        staging.rename(target)
    except OSError as exc:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        print(
            f"warning: unable to save failure trace for run {item['sequence']}: {exc}",
            file=sys.stderr,
        )


def _warn_missing_resumed_failure_artifacts(
    records: list[dict[str, Any]],
    schedule: dict[str, Any],
    artifact_root: Path,
) -> None:
    sequence_by_key = {
        (item["repetition"], item["task_id"], item["mode"]): item["sequence"]
        for item in schedule.get("schedule", [])
    }
    missing = 0
    for record in records:
        if record.get("task_success"):
            continue
        key = (record["repetition"], record["task_id"], record["mode"])
        sequence = sequence_by_key.get(key)
        if sequence is None:
            continue
        item = {"sequence": sequence, "mode": record["mode"]}
        if not (
            _failure_artifact_path(artifact_root, item) / "metadata.json"
        ).is_file():
            missing += 1
    if missing:
        print(
            f"warning: {missing} resumed unsuccessful run(s) have no saved trace; "
            "completed runs are not rerun to backfill failure artifacts",
            file=sys.stderr,
        )


def run_schedule(
    schedule: dict[str, Any],
    manifest: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    if schedule.get("benchmark") != "agent-ab":
        raise ValueError("schedule benchmark must be agent-ab")
    if schedule.get("task_fixture_version") != TASK_FIXTURE_VERSION:
        raise ValueError(
            f"schedule task_fixture_version must be {TASK_FIXTURE_VERSION}"
        )
    if schedule.get("task_rubric_version") != TASK_RUBRIC_VERSION:
        raise ValueError(f"schedule task_rubric_version must be {TASK_RUBRIC_VERSION}")
    if schedule.get("model_config") and schedule["model_config"] != args.model:
        raise ValueError("schedule model_config does not match runner model")
    codex_profile = getattr(args, "codex_profile", None)
    if getattr(args, "require_codex_profile", False):
        if not isinstance(codex_profile, dict):
            raise ValueError("Codex profile configuration is required")
        if schedule.get("codex_profile") != codex_profile:
            raise ValueError(
                "schedule Codex profile configuration does not match runner"
            )
        if schedule.get("model_config") != codex_profile["model_id"]:
            raise ValueError("schedule model_config does not match Codex profile model")
    if (
        schedule.get("repository_fixture")
        and schedule["repository_fixture"] != args.repository_fixture
    ):
        raise ValueError("schedule repository_fixture does not match runner fixture")
    max_tool_calls = getattr(args, "max_tool_calls", None)
    if max_tool_calls is not None and (
        isinstance(max_tool_calls, bool)
        or not isinstance(max_tool_calls, int)
        or max_tool_calls < 1
    ):
        raise ValueError("max_tool_calls must be a positive integer")
    if getattr(args, "structured_final_answers", False) and any(
        not isinstance(task.get("response_schema"), dict) for task in manifest.values()
    ):
        raise ValueError(
            "structured final answers require a response_schema for every task"
        )
    repository = Path(args.repository).resolve()
    if not repository.is_dir():
        raise ValueError(f"repository fixture is not a directory: {repository}")
    _validate_failure_artifacts_dir(
        Path(args.repository),
        repository,
        getattr(args, "failure_artifacts_dir", None),
    )

    test_embeddings = os.environ.get("EPHEMERAL_TEST_EMBEDDINGS") == "1"
    protocol = {
        "model_config": args.model,
        "codex_profile": codex_profile,
        "repository_fixture": args.repository_fixture,
        "environment": args.environment,
        "reset_policy": "fresh-copy-per-run",
        "agent_adapter": "codex-cli",
        "mcp_server_policy": MCP_SERVER_POLICY,
        "approval_policy": (
            "automatic-review-matched-sandbox"
            if getattr(args, "allow_mcp_approvals", False)
            else "read-only-sandbox"
        ),
        "mcp_usage_policy": "required"
        if getattr(args, "require_mcp_calls", False)
        else "opportunistic",
        "structured_final_answers": bool(
            getattr(args, "structured_final_answers", False)
        ),
        "answer_schema_sha256": _answer_schema_fingerprint(manifest),
        "task_manifest_sha256": _task_manifest_fingerprint(manifest),
        "max_tool_calls": max_tool_calls,
        "timeout_seconds": args.timeout,
        "effective_sandbox": (
            "workspace-write"
            if getattr(args, "allow_mcp_approvals", False)
            else args.sandbox
        ),
        "mcp_launch_fingerprint": _mcp_launch_fingerprint(
            args,
            require_module_source=getattr(args, "resume", False),
            repository=repository,
        ),
        "embedding_mode": "test" if test_embeddings else "onnx",
        "embedding_model": "deterministic-test"
        if test_embeddings
        else os.environ.get("EPHEMERAL_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        "embedding_cache": "not-applicable"
        if test_embeddings
        else (
            "custom"
            if (
                os.environ.get("EPHEMERAL_EMBEDDING_CACHE_DIR")
                or os.environ.get("EPHEMERAL_FASTEMBED_CACHE_DIR")
            )
            else "default"
        ),
    }

    requested_cap = getattr(args, "max_repetitions", None)
    cap = schedule.get("repetitions") if requested_cap is None else requested_cap
    if (
        isinstance(cap, bool)
        or not isinstance(cap, int)
        or cap < 1
        or cap > schedule.get("repetitions", 0)
    ):
        raise ValueError("max_repetitions must be within the planned schedule")
    planned_looks = _stage_repetition_counts(schedule) or [schedule.get("repetitions")]
    if cap not in planned_looks:
        raise ValueError("max_repetitions must match a planned stage look")
    existing_payload = None
    runs = []
    if getattr(args, "resume", False):
        output_path = Path(args.output)
        if not output_path.is_file():
            raise ValueError("--resume requires an existing records output")
        existing_payload = _read_json(output_path)
        previous_schedule = existing_payload.get("schedule")
        if not isinstance(previous_schedule, dict):
            raise ValueError("existing records do not embed a schedule")
        validate_schedule_extension(previous_schedule, schedule)
        if existing_payload.get("records_schema_version") != RECORDS_SCHEMA_VERSION:
            raise ValueError(
                "cannot extend records written with a different records schema"
            )
        if existing_payload.get("task_rubric_version") != TASK_RUBRIC_VERSION:
            raise ValueError(
                "cannot extend records from a different or unknown rubric version"
            )
        if existing_payload.get("protocol") != protocol:
            raise ValueError(
                "cannot extend records with a different model/configuration protocol"
            )
        validate_records(
            existing_payload,
            previous_schedule,
            allow_staged_prefix=schedule_uses_staged_looks(previous_schedule),
        )
        runs.extend(existing_payload.get("runs", []))
    existing_keys = {
        (record["repetition"], record["task_id"], record["mode"]) for record in runs
    }
    completed_repetitions = max((record["repetition"] for record in runs), default=0)
    if completed_repetitions > cap:
        raise ValueError("max_repetitions cannot be below completed records")
    with tempfile.TemporaryDirectory(prefix="codex-agent-ab-") as temporary:
        scratch = Path(temporary)
        for item in schedule.get("schedule", []):
            if item["mode"] not in MODES or item["task_id"] not in manifest:
                raise ValueError(
                    f"schedule item is not covered by task manifest: {item}"
                )
            if item["repetition"] > cap:
                continue
            key = (item["repetition"], item["task_id"], item["mode"])
            if key in existing_keys:
                continue
            if args.dry_run:
                print(
                    json.dumps(
                        {
                            "sequence": item["sequence"],
                            "mode": item["mode"],
                            "task_id": item["task_id"],
                        }
                    )
                )
                continue
            runs.append(
                _run_one(
                    item,
                    manifest[item["task_id"]],
                    args=args,
                    repository=repository,
                    scratch=scratch,
                )
            )
    if args.dry_run:
        return {}
    failure_artifacts_dir = getattr(args, "failure_artifacts_dir", None)
    if existing_payload is not None and failure_artifacts_dir is not None:
        _warn_missing_resumed_failure_artifacts(
            existing_payload.get("runs", []),
            schedule,
            Path(failure_artifacts_dir),
        )
    payload = {
        "schema_version": schedule["schema_version"],
        "benchmark": "agent-ab",
        "records_schema_version": RECORDS_SCHEMA_VERSION,
        "task_fixture_version": schedule["task_fixture_version"],
        "task_rubric_version": schedule["task_rubric_version"],
        "protocol": protocol,
        "schedule": schedule,
        "runs": runs,
        "privacy": "records contain metadata, task-scoped criterion pass and MCP response exposure booleans, fixed line-reference and MCP failure categories, tool identifiers, timings, and response counts only; prompts, criterion text, tool responses, transcripts, commands, captures, and user content are excluded",
    }
    validate_records(
        payload,
        schedule,
        allow_staged_prefix=schedule_uses_staged_looks(schedule),
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument(
        "--tasks",
        type=Path,
        required=True,
        help="Private local task prompt manifest; never commit it",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path.cwd())
    parser.add_argument("--repository-fixture", default="local-fixture")
    parser.add_argument("--environment", default="local")
    parser.add_argument("--codex", default="codex")
    parser.add_argument("--mcp-python", default=sys.executable)
    parser.add_argument("--mcp-module", default="ephemeral_buffer_mcp.server")
    parser.add_argument(
        "--mcp-server-script",
        help="Absolute server script when the fixture does not provide the MCP module",
    )
    parser.add_argument(
        "--mcp-python-path",
        type=Path,
        action="append",
        default=[],
        help="Add a source path to the MCP server process PYTHONPATH (repeatable)",
    )
    parser.add_argument(
        "--allow-mcp-approvals",
        action="store_true",
        help=(
            "Use automatic review and workspace-write isolation for both arms; "
            "only the MCP arm receives the server"
        ),
    )
    parser.add_argument(
        "--require-mcp-calls",
        action="store_true",
        help="Require at least one MCP tool call in every MCP run",
    )
    parser.add_argument(
        "--structured-final-answers",
        action="store_true",
        help="Constrain both arms to the task-specific strict JSON answer schema",
    )
    parser.add_argument(
        "--sandbox", choices=("read-only", "workspace-write"), default="read-only"
    )
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--max-tool-calls",
        type=int,
        help="Optional live per-invocation tool-call ceiling applied equally to both arms",
    )
    parser.add_argument(
        "--diagnostic-log-dir",
        type=Path,
        help="Optional directory for content-free MCP lifecycle logs",
    )
    parser.add_argument(
        "--failure-artifacts-dir",
        type=Path,
        help=(
            "Optional local directory for full Codex stdout/stderr traces from "
            "unsuccessful runs; traces may contain private prompts and tool output"
        ),
    )
    parser.add_argument(
        "--max-repetitions",
        type=int,
        help="Run only the first N scheduled repetitions for a staged look",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume a compatible staged run without rerunning completed pairs",
    )
    parser.add_argument("--dry-run", action="store_true")
    wr.add_result_argument(parser)
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    if args.max_tool_calls is not None and args.max_tool_calls < 1:
        parser.error("--max-tool-calls must be positive")
    try:
        args.codex_profile, args.codex_mcp_servers = (
            validate_codex_profile_and_mcp_servers()
        )
    except ValueError as exc:
        parser.error(str(exc))
    os.environ["CODEX_HOME"] = str(
        Path(os.environ["CODEX_HOME"]).expanduser().resolve()
    )
    args.model = args.codex_profile["model_id"]
    args.codex_api_key_file = os.environ.get("AGENT_AB_CODEX_API_KEY_FILE")
    args.codex_api_key_env = os.environ.get("AGENT_AB_CODEX_API_KEY_ENV")
    args.require_codex_profile = True
    schedule = _read_json(args.schedule)
    manifest = _load_manifest(args.tasks)
    payload = run_schedule(schedule, manifest, args)
    if args.dry_run:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(args.output, payload)
    print(
        json.dumps({"runs": len(payload["runs"]), "output": str(args.output)}),
        file=wr.report_stream(args.result),
    )
    if args.result:
        wr.write_result(
            records_workload_result(payload, producer="run_codex_agent_ab.py"),
            args.result,
            experiment=wr.experiment_from_args(args),
        )


if __name__ == "__main__":
    main()
