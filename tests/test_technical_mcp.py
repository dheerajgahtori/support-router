"""Pure logic against technical_mcp's in-process client — the simulated
MCP layer technical_agent.agent talks to directly. No LLM, no
subprocess."""

from technical_mcp.client import call_tool, is_destructive, list_tools


def test_list_tools_returns_all_four_schemas():
    names = {t["name"] for t in list_tools()}
    assert names == {"check_service_status", "check_area_outage", "run_line_diagnostic", "schedule_technician_visit"}


def test_schedule_technician_visit_is_destructive():
    assert is_destructive("schedule_technician_visit") is True
    assert is_destructive("check_service_status") is False


def test_check_area_outage_for_known_outage():
    result = call_tool("check_area_outage", {"account_id": "acc-1001"})
    assert result["active"] is True
    assert result["cause"] == "fiber cut"


def test_schedule_technician_visit_creates_a_ticket():
    result = call_tool(
        "schedule_technician_visit",
        {"account_id": "acc-1001", "preferred_date": "2026-08-25", "issue_summary": "no connectivity"},
    )
    assert result["status"] == "scheduled"
    assert result["ticket_id"].startswith("tkt-")


def test_call_tool_unknown_name_returns_error():
    result = call_tool("delete_account", {})
    assert "error" in result
