"""Shared helpers for the split server contract test modules."""

import asyncio
import json
import os
from pathlib import Path
from unittest.mock import AsyncMock


from ephemeral_buffer_mcp.config import load_settings
from ephemeral_buffer_mcp.socket_protocol import (
    FRAME_HEADER_SIZE,
    decode_header,
    decode_socket_response,
    encode_frame,
)

os.environ.setdefault("EPHEMERAL_DISABLE_SOCKET_SERVER", "1")
import ephemeral_buffer_mcp.socket_transport as socket_transport


def settings_with_environment(**overrides):
    environment = os.environ.copy()
    environment.update(overrides)
    return load_settings(environment, warn_on_legacy_state_transition=False)


CAPTURE_SUMMARY_BASE_KEYS = {
    "schema_version",
    "capture_id",
    "label",
    "label_truncated",
    "source",
    "status",
    "partial",
    "content_type",
    "timestamp",
    "duration_ms",
    "exit_code",
    "timed_out",
    "total_lines",
    "byte_size",
    "original_byte_size",
    "estimated_tokens",
    "original_estimated_tokens",
    "truncated",
    "signals",
    "errors",
    "warnings",
    "structured_metrics",
    "evicted_captures",
    "evicted_captures_omitted",
    "retrieval",
}


class FakeReader:
    def __init__(self, payload):
        self.payload = bytearray(payload)

    async def read(self, limit):
        chunk = bytes(self.payload[:limit])
        del self.payload[:limit]
        return chunk


class ChunkedReader:
    def __init__(self, *chunks):
        self.chunks = iter(chunks)
        self.pending = bytearray()

    async def read(self, limit):
        while not self.pending:
            try:
                self.pending.extend(next(self.chunks))
            except StopIteration:
                return b""
        chunk = bytes(self.pending[:limit])
        del self.pending[:limit]
        return chunk


class StalledReader:
    def __init__(self, payload=b""):
        self.payload = bytearray(payload)
        self.stalled = asyncio.Event()

    async def read(self, limit):
        if self.payload:
            chunk = bytes(self.payload[:limit])
            del self.payload[:limit]
            return chunk
        await self.stalled.wait()


class FakeWriter:
    def __init__(self):
        self.writes = []
        self.closed = False

    def write(self, payload):
        self.writes.append(payload)

    async def drain(self):
        return None

    def close(self):
        self.closed = True

    async def wait_closed(self):
        return None

    def get_extra_info(self, _name, default=None):
        return default


class FakeBoundSocket:
    def fileno(self):
        return 41

    def getsockname(self):
        return socket_transport.SOCKET_PATH


class FakeProbeSocket:
    def __init__(self):
        self.address = None

    def setblocking(self, _blocking):
        pass

    def bind(self, address):
        self.address = address

    def getsockname(self):
        return self.address

    def close(self):
        pass


class FakeStartupProbeReader:
    def __init__(self, response_payload=None):
        self.response_payload = response_payload
        self.payload = bytearray()

    async def read(self, limit):
        if not self.payload:
            payload = (
                socket_transport._SOCKET_STARTUP_PROBE_TOKEN
                if self.response_payload is None
                else self.response_payload
            )
            self.payload.extend(encode_frame(payload))
        chunk = bytes(self.payload[:limit])
        del self.payload[:limit]
        return chunk


FAKE_BOUND_SOCKET = FakeBoundSocket()


def successful_socket_probe_connector(response_payload=None):
    return AsyncMock(
        return_value=(FakeStartupProbeReader(response_payload), FakeWriter())
    )


def mock_startup_server(listener, before=None):
    class BoundSocketWithPath:
        def __init__(self, path):
            self.path = path

        def fileno(self):
            return 41

        def getsockname(self):
            return self.path

    async def start_server(*_args, **kwargs):
        if before is not None:
            await before()
        Path(kwargs["path"]).touch()
        if listener.sockets:
            listener.sockets = (BoundSocketWithPath(kwargs["path"]),)
        return listener

    return AsyncMock(side_effect=start_server)


def response_json(writer):
    framed = writer.writes[0]
    length = decode_header(framed[:FRAME_HEADER_SIZE])
    return decode_socket_response(
        framed[FRAME_HEADER_SIZE : FRAME_HEADER_SIZE + length]
    )


def mcp_result_text(result):
    if hasattr(result, "content"):
        content = result.content
    else:
        content = result[0] if isinstance(result, tuple) else result
    if isinstance(content, str):
        return content
    return content[0].text


def mcp_result_payload(result):
    """Read structured MCP data when available, retaining JSON-text fallbacks."""
    structured = getattr(result, "structured_content", None)
    if isinstance(structured, dict):
        if set(structured) == {"result"} and isinstance(structured["result"], str):
            try:
                return json.loads(structured["result"])
            except json.JSONDecodeError:
                pass
        return structured
    return json.loads(mcp_result_text(result))
