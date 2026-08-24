"""The "client side" of technical-mcp — what technical_agent actually
talks to. Bridges its synchronous callers into the REAL MCP protocol
(mcp_client.py — a genuine stdio subprocess, genuine client-server round
trip), one asyncio.run() call per operation — same sync-bridge pattern
already proven live in bedrock/gateway.py::fetch_reference_docs() for
knowledge-mcp, and now billing_mcp/client.py. list_tools() and
call_tool()'s shape is unchanged — every caller in technical_agent/ keeps
working without modification.

TODO(production): each call below spawns technical-mcp as a fresh
subprocess (see mcp_client.py's own TODO) — a real deployment would run
it as a long-lived shared service with connection pooling instead of
paying spawn cost per call.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from technical_mcp import mcp_client, server
from mcp_common import tool_result_text, tool_schemas


def list_tools() -> list[dict]:
    async def _list():
        async with mcp_client.connect() as session:
            return tool_schemas(await session.list_tools())

    return asyncio.run(_list())


def is_destructive(tool_name: str) -> bool:
    return tool_name in server.DESTRUCTIVE_TOOL_NAMES


def call_tool(name: str, arguments: dict) -> Any:
    async def _call():
        async with mcp_client.connect() as session:
            result = await session.call_tool(name, arguments)
            # A genuinely unknown tool name (or any other protocol-level
            # failure) comes back as result.is_error=True with a plain
            # English message — not valid JSON, not a raised exception.
            # Business-logic errors (e.g. "no account found") are a
            # different case — those are a normal, successful,
            # JSON-serialized {"error": ...} dict, handled by json.loads()
            # below on its own.
            if result.is_error:
                return None, tool_result_text(result)
            return tool_result_text(result), None

    started = time.perf_counter()
    try:
        text, protocol_error = asyncio.run(_call())
    except Exception as exc:
        return {"error": f"technical-mcp call failed: {exc}"}
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"  [technical-mcp] {name} — {elapsed_ms:.1f}ms")

    if protocol_error is not None:
        return {"error": f"technical-mcp: {protocol_error}"}
    return json.loads(text)
