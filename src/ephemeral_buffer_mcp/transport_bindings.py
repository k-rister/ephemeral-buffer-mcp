"""Transport-specific bindings kept separately from neutral tool metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class MCPToolBinding:
    """MCP-only dispatch metadata for one registered tool."""

    name: str = ""
    admission_lane: str = "mcp"
    response_fitter: Callable[..., Any] | None = None
    legacy_error_code: str | None = None


@dataclass(frozen=True)
class SocketToolBinding:
    """Socket-only dispatch metadata for one registered tool."""

    name: str = ""
    admission_lane: str = "socket"
    function: Callable[..., Any] | None = None
    request_adapter: Callable[..., Any] | None = None
    response_adapter: Callable[..., Any] | None = None


_MCP_BINDINGS: dict[str, MCPToolBinding] = {}
_SOCKET_BINDINGS: dict[str, SocketToolBinding] = {}


def register_mcp_tool_binding(name: str, binding: MCPToolBinding) -> None:
    if not name:
        raise ValueError("tool binding name must not be empty")
    if binding.name != name:
        raise ValueError("tool binding name must match its registry key")
    existing = _MCP_BINDINGS.get(name)
    if existing is not None and existing != binding:
        raise ValueError(f"tool binding conflict: {name}")
    _MCP_BINDINGS[name] = binding


def register_socket_tool_binding(name: str, binding: SocketToolBinding) -> None:
    if not name:
        raise ValueError("tool binding name must not be empty")
    if (binding.request_adapter is None) != (binding.response_adapter is None):
        raise ValueError(
            "socket request and response adapters must be registered together"
        )
    if not callable(binding.function):
        raise ValueError("socket tool binding function must be callable")
    if not callable(binding.request_adapter):
        raise ValueError("socket request adapter must be callable")
    if not callable(binding.response_adapter):
        raise ValueError("socket response adapter must be callable")
    if binding.name != name:
        raise ValueError("tool binding name must match its registry key")
    existing = _SOCKET_BINDINGS.get(name)
    if existing is not None and existing != binding:
        raise ValueError(f"tool binding conflict: {name}")
    _SOCKET_BINDINGS[name] = binding


def get_mcp_tool_binding(name: str) -> MCPToolBinding:
    return _MCP_BINDINGS.get(name, MCPToolBinding())


def get_socket_tool_binding(name: str | None = None) -> SocketToolBinding:
    if name is not None:
        return _SOCKET_BINDINGS[name]
    bindings = tuple(_SOCKET_BINDINGS.values())
    if len(bindings) != 1:
        raise RuntimeError(
            "the socket transport requires exactly one registered socket entrypoint"
        )
    return bindings[0]


def bind_mcp_tool(
    name: str,
    *,
    admission_lane: str = "mcp",
    response_fitter: Callable[..., Any] | None = None,
    legacy_error_code: str | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(function: Callable[..., Any]) -> Callable[..., Any]:
        register_mcp_tool_binding(
            name,
            MCPToolBinding(
                name=name,
                admission_lane=admission_lane,
                response_fitter=response_fitter,
                legacy_error_code=legacy_error_code,
            ),
        )
        return function

    return decorator


def bind_socket_tool(
    name: str,
    *,
    admission_lane: str = "socket",
    function: Callable[..., Any] | None = None,
    request_adapter: Callable[..., Any] | None = None,
    response_adapter: Callable[..., Any] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def decorator(bound_function: Callable[..., Any]) -> Callable[..., Any]:
        register_socket_tool_binding(
            name,
            SocketToolBinding(
                name=name,
                admission_lane=admission_lane,
                function=function or bound_function,
                request_adapter=request_adapter,
                response_adapter=response_adapter,
            ),
        )
        return bound_function

    return decorator
