"""The real billing-mcp server — actual MCP protocol (list_tools/call_tool
over stdio), not an in-process simulation. Wraps server.py's functions
directly; the mock transaction data there is the swappable part — this
file doesn't change when server.py's dict-backed lookups become real DB
calls, since it only ever calls server.py's functions, never touches the
data itself.

Run standalone for testing:  python -m billing_mcp.mcp_server
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from billing_mcp import server

mcp = MCPServer("billing-mcp")


@mcp.tool()
def lookup_invoice(invoice_id: str) -> dict:
    """Look up a single invoice by id. Read-only."""
    return server.lookup_invoice(invoice_id)


@mcp.tool()
def calculate_refund(invoice_id: str, reason: str) -> dict:
    """Compute the refund/credit owed for an invoice given a reason.
    Read-only — does not touch the account balance."""
    return server.calculate_refund(invoice_id, reason)


@mcp.tool()
def issue_credit(account_id: str, amount: float, reason: str) -> dict:
    """Issue a billing credit to a customer's account. DESTRUCTIVE —
    mutates the account balance. Call this once calculate_refund has
    confirmed eligibility; the system pauses for explicit customer
    confirmation before it actually executes."""
    return server.issue_credit(account_id, amount, reason)


if __name__ == "__main__":
    mcp.run(transport="stdio")
