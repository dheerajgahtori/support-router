"""The "client side" of escalation-mcp. Bridges its synchronous caller
(escalation_agent/agent.py) into the REAL MCP protocol (mcp_client.py —
a genuine stdio subprocess, genuine client-server round trip), one
asyncio.run() call per operation — same sync-bridge pattern already
proven live in bedrock/gateway.py::fetch_reference_docs() for
knowledge-mcp, and now every other domain's client. list_tools() and
call_tool()'s shape is unchanged.

Still no is_destructive() here, same as before — there's only one tool,
and nothing is "destructive" in the confirm-before-executing sense the
other MCPs have: creating a ticket doesn't need customer confirmation,
it's the system doing its job, not an irreversible account mutation the
customer has to approve. See escalation_agent/agent.py for how it calls
this without that gate.

TODO(production): spawns escalation-mcp as a fresh subprocess per call
(see mcp_client.py's own TODO) — a real deployment would run it as a
long-lived shared service with connection pooling instead.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from escalation_mcp import mcp_client
from mcp_common import tool_result_text, tool_schemas


def list_tools() -> list[dict]:
    async def _list():
        async with mcp_client.connect() as session:
            return tool_schemas(await session.list_tools())

    return asyncio.run(_list())


def call_tool(name: str, arguments: dict) -> Any:
    async def _call():
        async with mcp_client.connect() as session:
            result = await session.call_tool(name, arguments)
            # A genuinely unknown tool name (or any other protocol-level
            # failure) comes back as result.is_error=True with a plain
            # English message — not valid JSON, not a raised exception.
            if result.is_error:
                return None, tool_result_text(result)
            return tool_result_text(result), None

    started = time.perf_counter()
    try:
        text, protocol_error = asyncio.run(_call())
    except Exception as exc:
        return {"error": f"escalation-mcp call failed: {exc}"}
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"  [escalation-mcp] {name} — {elapsed_ms:.1f}ms")

    if protocol_error is not None:
        return {"error": f"escalation-mcp: {protocol_error}"}
    return json.loads(text)
