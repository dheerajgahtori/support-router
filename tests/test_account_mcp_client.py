"""Real MCP client-server round trip against account-mcp. Mirrors
test_billing_mcp_client.py and test_technical_mcp_client.py."""

import asyncio

from account_mcp import mcp_client


def test_list_tools_discovers_all_three():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.list_tools()
            return mcp_client.tool_schemas(result)

    tools = asyncio.run(_run())
    names = {t["name"] for t in tools}
    assert names == {"check_account_details", "change_plan", "cancel_account"}
    details = next(t for t in tools if t["name"] == "check_account_details")
    assert details["input_schema"]["required"] == ["account_id"]


def test_call_tool_check_account_details_returns_real_mock_data():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool("check_account_details", {"account_id": "acc-1001"})
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert "Fiber 500" in text


def test_multiple_calls_within_one_session():
    async def _run():
        async with mcp_client.connect() as session:
            r1 = await session.call_tool("check_account_details", {"account_id": "acc-2002"})
            r2 = await session.call_tool("change_plan", {"account_id": "acc-2002", "new_plan": "Fiber 300", "reason": "cost"})
            return mcp_client.tool_result_text(r1), mcp_client.tool_result_text(r2)

    text1, text2 = asyncio.run(_run())
    assert "Fiber 1000" in text1
    assert "changed" in text2
