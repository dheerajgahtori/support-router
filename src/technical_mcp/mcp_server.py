"""The real technical-mcp server — actual MCP protocol, same pattern as
billing_mcp/mcp_server.py. Wraps server.py's functions directly.

Run standalone for testing:  python -m technical_mcp.mcp_server
"""

from __future__ import annotations

from mcp.server.mcpserver import MCPServer

from technical_mcp import server

mcp = MCPServer("technical-mcp")


@mcp.tool()
def check_service_status(account_id: str) -> dict:
    """Check the current connectivity status and equipment on an
    account's service line. Read-only."""
    return server.check_service_status(account_id)


@mcp.tool()
def check_area_outage(account_id: str) -> dict:
    """Check whether there's a known active outage affecting this
    account's service area. Read-only."""
    return server.check_area_outage(account_id)


@mcp.tool()
def run_line_diagnostic(account_id: str) -> dict:
    """Run a remote diagnostic on the account's line (signal strength,
    packet loss). Read-only — use after ruling out a known area outage."""
    return server.run_line_diagnostic(account_id)


@mcp.tool()
def schedule_technician_visit(account_id: str, preferred_date: str, issue_summary: str) -> dict:
    """Schedule a technician dispatch. DESTRUCTIVE — creates a real
    appointment. Call once diagnostics indicate a truck roll is needed;
    the system pauses for explicit customer confirmation before it
    actually executes."""
    return server.schedule_technician_visit(account_id, preferred_date, issue_summary)


if __name__ == "__main__":
    mcp.run(transport="stdio")
