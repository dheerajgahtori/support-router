"""The real MCP client for escalation-mcp — same connect-once,
call-many-times pattern as the other *_mcp/mcp_client.py files.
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
    env = os.environ.copy()
    env["PYTHONPATH"] = _SRC_DIR
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "escalation_mcp.mcp_server"],
        env=env,
        cwd=_SRC_DIR,
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session
