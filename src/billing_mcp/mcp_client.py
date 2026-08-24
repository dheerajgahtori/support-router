"""The real MCP client for billing-mcp — connects to the actual server
(mcp_server.py) via stdio for the graph-integrated billing flow. One
session per conversation turn: connect once, discover once, call
multiple tools within that same session — not a fresh subprocess per
call, which would be both slow and not how a real MCP client is used.

Async, since the real MCP SDK is async-native (stdio transport runs over
asyncio streams) — the billing agent node calling this needs to be async
too, and the graph invoked with `ainvoke()` rather than `invoke()`.

TODO(production): this spawns billing-mcp as a local subprocess per
conversation turn. A real deployment would run it as a long-lived,
separately deployed service (a real network transport — SSE or
streamable-http — instead of stdio), with connection pooling rather than
spawn-per-turn. Kept simple here; the calling code (list_tools/call_tool
shape) doesn't change when that happens, only this file does.
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from mcp_common import tool_result_text, tool_schemas  # noqa: F401  (re-exported)

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@asynccontextmanager
async def connect():
    """Usage:
        async with billing_mcp.mcp_client.connect() as session:
            tools = await session.list_tools()
            result = await session.call_tool(name, arguments)
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = _SRC_DIR
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "billing_mcp.mcp_server"],
        env=env,
        cwd=_SRC_DIR,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session
