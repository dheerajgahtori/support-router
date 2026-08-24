"""The "client side" of billing-mcp — what billing_agent actually talks
to. Bridges its synchronous callers (billing_agent/agent.py,
billing_agent/graph.py) into the REAL MCP protocol (mcp_client.py — a
genuine stdio subprocess, genuine client-server round trip), one
asyncio.run() call per operation. This used to be an in-process function
call standing in for the real transport; now it IS the real transport,
using the exact same sync-bridge pattern already proven live in
bedrock/gateway.py::fetch_reference_docs() for knowledge-mcp. list_tools()
and call_tool()'s shape is unchanged — every caller in billing_agent/
keeps working without modification, only what's inside these two
functions changed.

reverse_credit is the one deliberate exception: it's system-initiated
only, never exposed to the LLM as a bindable tool — and mcp_server.py
doesn't register it as an @mcp.tool() at all, so it was never a real
protocol operation to begin with. Called directly, in-process, bypassing
the protocol entirely, same as before.

TODO(production): each call below spawns billing-mcp as a fresh
subprocess (see mcp_client.py's own TODO) — a real deployment would run
it as a long-lived shared service with connection pooling instead of
paying spawn cost per call. Kept simple here, same trade already
accepted for knowledge-mcp's fetch_reference_docs.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from billing_mcp import mcp_client, server
from mcp_common import tool_result_text, tool_schemas


def list_tools() -> list[dict]:
    async def _list():
        async with mcp_client.connect() as session:
            return tool_schemas(await session.list_tools())

    return asyncio.run(_list())


def is_destructive(tool_name: str) -> bool:
    return tool_name in server.DESTRUCTIVE_TOOL_NAMES


def call_tool(name: str, arguments: dict) -> Any:
    if name == "reverse_credit":
        # System-initiated only — never exposed to the LLM as a bindable
        # tool, and not registered on the real MCP server either (see
        # mcp_server.py). Called directly, in-process, bypassing the
        # protocol on purpose — there's no protocol round trip to make
        # for an operation the protocol was never meant to carry.
        return server.reverse_credit(**arguments)

    async def _call():
        async with mcp_client.connect() as session:
            result = await session.call_tool(name, arguments)
            # A genuinely unknown tool name (or any other protocol-level
            # failure) comes back as result.is_error=True with a plain
            # English message, e.g. "Unknown tool: xyz" — NOT valid JSON
            # and NOT a raised exception. Found live: json.loads() on that
            # text crashed with JSONDecodeError instead of returning the
            # same {"error": ...} shape every caller already handles.
            # Business-logic errors (e.g. "no invoice found") are a
            # different case — those come back as a normal, successful,
            # JSON-serialized {"error": ...} dict, which json.loads()
            # below handles correctly on its own.
            if result.is_error:
                return None, tool_result_text(result)
            return tool_result_text(result), None

    started = time.perf_counter()
    try:
        text, protocol_error = asyncio.run(_call())
    except Exception as exc:
        return {"error": f"billing-mcp call failed: {exc}"}
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"  [billing-mcp] {name} — {elapsed_ms:.1f}ms")

    if protocol_error is not None:
        return {"error": f"billing-mcp: {protocol_error}"}
    return json.loads(text)
