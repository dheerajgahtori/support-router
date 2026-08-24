"""Pure logic against account_mcp's in-process client — mirrors
test_technical_mcp.py. No LLM, no subprocess."""

from account_mcp.client import call_tool, is_destructive, list_tools


def test_list_tools_returns_all_three_schemas():
    names = {t["name"] for t in list_tools()}
    assert names == {"check_account_details", "change_plan", "cancel_account"}


def test_both_mutating_tools_are_destructive():
    assert is_destructive("change_plan") is True
    assert is_destructive("cancel_account") is True
    assert is_destructive("check_account_details") is False


def test_check_account_details_for_known_account():
    result = call_tool("check_account_details", {"account_id": "acc-1001"})
    assert result["plan"] == "Fiber 500"


def test_change_plan_updates_the_account():
    result = call_tool("change_plan", {"account_id": "acc-2002", "new_plan": "Fiber 500", "reason": "downgrade"})
    assert result["status"] == "changed"
    assert result["new_plan"] == "Fiber 500"
    assert call_tool("check_account_details", {"account_id": "acc-2002"})["plan"] == "Fiber 500"


def test_change_plan_rejects_unknown_plan():
    result = call_tool("change_plan", {"account_id": "acc-1001", "new_plan": "Fiber 9000", "reason": "x"})
    assert "error" in result


def test_cancel_account_schedules_cancellation():
    result = call_tool("cancel_account", {"account_id": "acc-1001", "reason": "moving"})
    assert result["status"] == "cancellation_scheduled"


def test_call_tool_unknown_name_returns_error():
    result = call_tool("delete_everything", {})
    assert "error" in result
