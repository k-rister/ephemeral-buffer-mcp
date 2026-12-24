"""Transport-neutral registry for the service's callable tool handlers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

TOOL_CATEGORIES = (
    "capture",
    "configuration",
    "diagnostics",
    "execution",
    "lifecycle",
    "retrieval",
    "search",
)


@dataclass(frozen=True)
class ToolRegistration:
    """Metadata needed by transports to expose one domain-level tool."""

    function: Callable[..., Any]
    name: str
    category: str
    result_policy: Literal["structured_envelope", "legacy_text"]
    text_policy: Literal["compact", "preserve"] = "compact"
    structured_result_factory: Callable[..., Any] | None = None
    payload_model: Any = None
    payload_schema_version: int | None = None
    background_execution: bool = False


_REGISTRATIONS: list[ToolRegistration] = []
_REGISTRATIONS_BY_NAME: dict[str, ToolRegistration] = {}


def register_tool(
    name: str,
    category: str,
    *,
    result_policy: Literal["structured_envelope", "legacy_text"],
    text_policy: Literal["compact", "preserve"] = "compact",
    structured_result_factory: Callable[..., Any] | None = None,
    payload_model: Any = None,
    payload_schema_version: int | None = None,
    background_execution: bool = False,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a transport-neutral handler and retain its public metadata."""
    if category not in TOOL_CATEGORIES:
        raise ValueError(f"unknown tool category: {category}")
    if result_policy not in {"structured_envelope", "legacy_text"}:
        raise ValueError(f"unknown tool result policy: {result_policy}")
    if text_policy not in {"compact", "preserve"}:
        raise ValueError(f"unknown tool text policy: {text_policy}")
    if (payload_model is None) != (payload_schema_version is None):
        raise ValueError(
            "payload model and payload schema version must be registered together"
        )
    if payload_schema_version is not None and (
        type(payload_schema_version) is not int or payload_schema_version < 1
    ):
        raise ValueError("payload schema version must be a positive integer")
    if payload_model is not None and result_policy != "structured_envelope":
        raise ValueError(
            "payload contracts require the structured_envelope result policy"
        )
    if structured_result_factory is not None and result_policy != "structured_envelope":
        raise ValueError(
            "structured result factories require the structured_envelope result policy"
        )

    def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
        current = _REGISTRATIONS_BY_NAME.get(name)
        registration = ToolRegistration(
            function=function,
            name=name,
            category=category,
            result_policy=result_policy,
            text_policy=text_policy,
            structured_result_factory=structured_result_factory,
            payload_model=payload_model,
            payload_schema_version=payload_schema_version,
            background_execution=background_execution,
        )
        if current is not None:
            if current != registration:
                raise ValueError(f"duplicate tool registration: {name}")
            return function
        _REGISTRATIONS.append(registration)
        _REGISTRATIONS_BY_NAME[name] = registration
        return function

    return decorator


def get_tool_registration(name: str) -> ToolRegistration:
    return _REGISTRATIONS_BY_NAME[name]


def get_tool_registrations() -> tuple[ToolRegistration, ...]:
    return tuple(_REGISTRATIONS)


def get_tool_names() -> list[str]:
    return [registration.name for registration in _REGISTRATIONS]


def get_tool_categories() -> dict[str, str]:
    return {registration.name: registration.category for registration in _REGISTRATIONS}
