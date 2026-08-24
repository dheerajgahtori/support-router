"""Real MCP client-server round trip against billing-mcp. Slower than
the rest of the suite (spawns an actual subprocess per test) but
genuinely exercises the protocol, not a simulation of it."""

import asyncio

from billing_mcp import mcp_client


def test_list_tools_discovers_all_three():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.list_tools()
            return mcp_client.tool_schemas(result)

    tools = asyncio.run(_run())
    names = {t["name"] for t in tools}
    assert names == {"lookup_invoice", "calculate_refund", "issue_credit"}
    lookup = next(t for t in tools if t["name"] == "lookup_invoice")
    assert lookup["input_schema"]["required"] == ["invoice_id"]


def test_call_tool_lookup_invoice_returns_real_mock_data():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool("lookup_invoice", {"invoice_id": "inv-5002"})
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert "inv-5002" in text
    assert "44.99" in text


def test_multiple_calls_within_one_session():
    """Proves one session handles multiple tool calls, not a fresh
    subprocess spawned per call."""

    async def _run():
        async with mcp_client.connect() as session:
            r1 = await session.call_tool("lookup_invoice", {"invoice_id": "inv-5002"})
            r2 = await session.call_tool("calculate_refund", {"invoice_id": "inv-5002", "reason": "duplicate"})
            return mcp_client.tool_result_text(r1), mcp_client.tool_result_text(r2)

    text1, text2 = asyncio.run(_run())
    assert "duplicate_of" in text1
    assert "eligible" in text2
