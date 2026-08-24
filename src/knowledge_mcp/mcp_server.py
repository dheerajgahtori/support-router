"""The real knowledge-mcp server — actual MCP protocol, shared across
every specialist agent for groundedness (policy/precedent lookup), not
scoped to one domain the way billing_mcp is. Wraps server.py's mocked
hybrid-search function; swapping in real OpenSearch later only changes
server.py, not this file.

Run standalone for testing:  python -m knowledge_mcp.mcp_server
"""

from __future__ import annotations

from typing import Optional

from mcp.server.mcpserver import MCPServer

from knowledge_mcp import server

mcp = MCPServer("knowledge-mcp")


@mcp.tool()
def search_policy(query: str, doc_type: Optional[str] = None, category: Optional[str] = None) -> list[dict]:
    """Search policy and historical-precedent documents for groundedness
    context relevant to a customer request. Read-only.
    doc_type optionally narrows to "policy" or "precedent".
    category optionally narrows to the specialist domain — "billing",
    "account", "technical", or "escalation" — if the caller knows it."""
    return server.search(query, doc_type=doc_type, category=category)


if __name__ == "__main__":
    mcp.run(transport="stdio")
