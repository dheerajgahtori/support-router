"""The real account-mcp server — actual MCP protocol, same pattern as
billing_mcp/mcp_server.py and technical_mcp/mcp_server.py. Wraps server.py's
functions directly.

Run standalone for testing:  python -m account_mcp.mcp_server
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from account_mcp import server

mcp = MCPServer("account-mcp")


@mcp.tool()
def check_account_details(account_id: str) -> dict:
    """Check the current plan, price, tenure, and billing cycle for an
    account. Read-only."""
    return server.check_account_details(account_id)


@mcp.tool()
def change_plan(account_id: str, new_plan: str, reason: str) -> dict:
    """Change the account's plan. DESTRUCTIVE — mutates the account's plan
    and price immediately. The system pauses for explicit customer
    confirmation before it actually executes."""
    return server.change_plan(account_id, new_plan, reason)


@mcp.tool()
def cancel_account(account_id: str, reason: str) -> dict:
    """Schedule the account for cancellation, effective at the end of the
    current billing cycle. DESTRUCTIVE. The system pauses for explicit
    customer confirmation before it actually executes."""
    return server.cancel_account(account_id, reason)


if __name__ == "__main__":
    mcp.run(transport="stdio")
