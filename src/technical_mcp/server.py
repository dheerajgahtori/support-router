"""The "server side" of the mocked technical-mcp — owns service-line and
outage data, exposes plain functions. Same separation as billing_mcp's
server.py: no LangChain imports, no tool schemas, just business logic.

TODO(production): replace these in-memory dicts with real calls — a
network monitoring system for SERVICE_LINES/OUTAGES, a dispatch system
for scheduling. Also missing the same authorization check billing_mcp
flags: nothing here verifies the authenticated caller owns account_id.
"""

from __future__ import annotations

SERVICE_LINES: dict[str, dict] = {
    "acc-1001": {
        "account_id": "acc-1001",
        "equipment": "ONT-Gen3 / Router-AX6000",
        "status": "degraded",
        "last_reboot": "2026-08-15",
    },
    "acc-2002": {
        "account_id": "acc-2002",
        "equipment": "ONT-Gen2 / Router-AC1900",
        "status": "degraded",
        "last_reboot": "2026-07-01",
    },
}

OUTAGES: dict[str, dict] = {
    "acc-1001": {
        "active": True,
        "area": "Zone-14",
        "cause": "fiber cut",
        "started": "2026-08-21T09:00:00",
        "eta": "2026-08-22T18:00:00",
    },
    # acc-2002 deliberately has no outage entry: it's the reachable path to
    # schedule_technician_visit — degraded line, no area outage to blame it
    # on, so diagnostics should actually recommend a truck roll. acc-1001
    # is the opposite case on purpose: degraded, but with a known outage
    # that should make the agent explain the outage instead of scheduling.
}

TICKETS: list[dict] = []


def check_service_status(account_id: str) -> dict:
    line = SERVICE_LINES.get(account_id)
    return line or {"error": f"no service line found for account {account_id}"}


def check_area_outage(account_id: str) -> dict:
    outage = OUTAGES.get(account_id)
    if not outage or not outage.get("active"):
        return {"active": False}
    return outage


def run_line_diagnostic(account_id: str) -> dict:
    line = SERVICE_LINES.get(account_id)
    if not line:
        return {"error": f"no service line found for account {account_id}"}
    if line["status"] == "degraded":
        return {"signal_strength": "weak", "packet_loss_pct": 4.2, "recommendation": "technician visit likely required"}
    return {"signal_strength": "normal", "packet_loss_pct": 0.1, "recommendation": "no issue detected"}


def schedule_technician_visit(account_id: str, preferred_date: str, issue_summary: str) -> dict:
    line = SERVICE_LINES.get(account_id)
    if not line:
        return {"error": f"no service line found for account {account_id}"}
    entry = {
        "ticket_id": f"tkt-{len(TICKETS) + 1001}",
        "account_id": account_id,
        "preferred_date": preferred_date,
        "issue_summary": issue_summary,
    }
    TICKETS.append(entry)
    return {"status": "scheduled", **entry}


DESTRUCTIVE_TOOL_NAMES = {"schedule_technician_visit"}
