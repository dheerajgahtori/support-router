"""The real MCP client for knowledge-mcp — same connect-once,
call-many-times pattern as billing_mcp/mcp_client.py. This is the
"common MCP for groundedness" every specialist agent looks at, so it
lives at the top level rather than inside any one domain's package.

Async, since the real MCP SDK is async-native — callers must be async.

TODO(production): same as billing_mcp/mcp_client.py — spawns
knowledge-mcp as a local subprocess per call site. A real deployment
would run it as a long-lived shared service instead.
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
        async with knowledge_mcp.mcp_client.connect() as session:
            tools = await session.list_tools()
            result = await session.call_tool("search_policy", {"query": "..."})
    """
    env = os.environ.copy()
    env["PYTHONPATH"] = _SRC_DIR
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "knowledge_mcp.mcp_server"],
        env=env,
        cwd=_SRC_DIR,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session
