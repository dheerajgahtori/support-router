"""Pure logic against escalation_mcp's in-process client. No LLM, no
subprocess."""

from escalation_mcp.client import call_tool, list_tools


def test_list_tools_returns_the_one_schema():
    names = {t["name"] for t in list_tools()}
    assert names == {"create_ticket"}


def test_create_ticket_returns_a_queued_ticket():
    result = call_tool(
        "create_ticket",
        {
            "category": "billing",
            "urgency": "high",
            "safety_flag": True,
            "customer_message": "someone is threatening me over a billing dispute",
            "summary": "Safety concern tied to a billing dispute — needs immediate human review.",
        },
    )
    assert result["status"] == "queued_for_human_agent"
    assert result["ticket_id"].startswith("esc-")
    assert result["safety_flag"] is True


def test_call_tool_unknown_name_returns_error():
    result = call_tool("delete_ticket", {})
    assert "error" in result
