"""Real MCP client-server round trip against knowledge-mcp — the shared
groundedness server any specialist agent queries. Same pattern as
test_billing_mcp_client.py."""

import asyncio

from knowledge_mcp import mcp_client


def test_list_tools_discovers_search_policy():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.list_tools()
            return mcp_client.tool_schemas(result)

    tools = asyncio.run(_run())
    names = {t["name"] for t in tools}
    assert names == {"search_policy"}
    search = tools[0]
    assert search["input_schema"]["required"] == ["query"]


def test_search_policy_filters_by_category_and_ranks_by_relevance():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool(
                "search_policy", {"query": "duplicate charge credit", "category": "billing"}
            )
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert "policy-billing-duplicate-charge" in text
    # category filter must exclude documents from other domains
    assert "policy-account-cancellation" not in text
    assert "policy-escalation-safety" not in text


def test_search_policy_with_zero_matches_does_not_crash():
    """Regression test: this MCP SDK version serializes an empty list
    return as zero content blocks, not a block containing "[]" — found
    live via a real nondeterministic query that matched nothing, which
    crashed tool_result_text() with an IndexError before the fix."""

    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool("search_policy", {"query": "zzz nonsense with no overlap at all"})
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert text == "[]"


def test_search_policy_doc_type_filter():
    async def _run():
        async with mcp_client.connect() as session:
            result = await session.call_tool(
                "search_policy", {"query": "billing proration cycle", "doc_type": "precedent"}
            )
            return mcp_client.tool_result_text(result)

    text = asyncio.run(_run())
    assert "precedent-billing-partial-month" in text
    # doc_type filter must exclude policy docs even if they'd otherwise match
    assert "policy-billing-refund-timeline" not in text
