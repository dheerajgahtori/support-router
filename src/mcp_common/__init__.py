"""Shared helpers for normalizing real MCP SDK responses — used by every
domain's mcp_client.py (billing_mcp, knowledge_mcp, and future ones) so
this isn't copy-pasted per domain."""

from __future__ import annotations


def tool_schemas(list_tools_result) -> list[dict]:
    """Normalizes a session.list_tools() result into plain dicts —
    {"name", "description", "input_schema"} — the shape callers actually
    want to hand to an LLM, rather than the SDK's own Tool model."""
    return [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in list_tools_result.tools]


def tool_result_text(call_tool_result) -> str:
    """Every tool in this project returns exactly one TextContent block
    containing a JSON string — this unwraps it. A tool that returns an
    empty list (e.g. knowledge_mcp's search_policy finding no matches)
    serializes to *zero* content blocks in this MCP SDK version, not a
    block containing "[]" — found live when a real (nondeterministic)
    query returned no matches and crashed the groundedness lookup.
    Handled explicitly rather than indexing into an empty list.
    """
    if not call_tool_result.content:
        return "[]"
    return call_tool_result.content[0].text
