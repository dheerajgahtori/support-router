"""Real MCP client-server round trip against escalation-mcp. Mirrors the
other *_mcp_client test files."""

import asyncio

from escalation_mcp import mcp_client


def test_list_tools_discovers_create_ticket():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.list_tools()
            return mcp_client.tool_schemas(result)

    tools = asyncio.run(_run())
    names = {t["name"] for t in tools}
    assert names == {"create_ticket"}
    schema = tools[0]
    assert set(schema["input_schema"]["required"]) == {
        "category",
        "urgency",
        "safety_flag",
        "customer_message",
        "summary",
    }


def test_call_tool_create_ticket_returns_real_mock_data():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool(
                "create_ticket",
                {
                    "category": "escalation",
                    "urgency": "high",
                    "safety_flag": True,
                    "customer_message": "test",
                    "summary": "test summary",
                },
            )
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert "queued_for_human_agent" in text
