"""Real MCP client-server round trip against technical-mcp. Mirrors
test_billing_mcp_client.py."""

import asyncio

from technical_mcp import mcp_client


def test_list_tools_discovers_all_four():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.list_tools()
            return mcp_client.tool_schemas(result)

    tools = asyncio.run(_run())
    names = {t["name"] for t in tools}
    assert names == {"check_service_status", "check_area_outage", "run_line_diagnostic", "schedule_technician_visit"}
    status = next(t for t in tools if t["name"] == "check_service_status")
    assert status["input_schema"]["required"] == ["account_id"]


def test_call_tool_check_area_outage_returns_real_mock_data():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool("check_area_outage", {"account_id": "acc-1001"})
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert "Zone-14" in text
    assert "fiber cut" in text


def test_call_tool_check_area_outage_reports_inactive_for_unaffected_account():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool("check_area_outage", {"account_id": "acc-2002"})
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert '"active": false' in text.lower() or '"active":false' in text.lower()


def test_multiple_calls_within_one_session():
    async def _run():
        async with mcp_client.connect() as session:
            r1 = await session.call_tool("check_service_status", {"account_id": "acc-1001"})
            r2 = await session.call_tool("run_line_diagnostic", {"account_id": "acc-1001"})
            return mcp_client.tool_result_text(r1), mcp_client.tool_result_text(r2)

    text1, text2 = asyncio.run(_run())
    assert "degraded" in text1
    assert "packet_loss_pct" in text2
