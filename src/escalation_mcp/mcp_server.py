"""The real escalation-mcp server — actual MCP protocol, same pattern as
billing_mcp/mcp_server.py and the others.

Run standalone for testing:  python -m escalation_mcp.mcp_server
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from escalation_mcp import server

mcp = MCPServer("escalation-mcp")


@mcp.tool()
def create_ticket(category: str, urgency: str, safety_flag: bool, customer_message: str, summary: str) -> dict:
    """Create a ticket for a human agent to pick up an escalated case."""
    return server.create_ticket(category, urgency, safety_flag, customer_message, summary)


if __name__ == "__main__":
    mcp.run(transport="stdio")
