"""billing-mcp — the mocked MCP server fronting billing's transaction
data (see ARCHITECTURE.md's MCP server boundaries table). server.py is
the "server side": owns the data, knows nothing about LangChain or the
LLM. client.py is what billing_agent actually calls — the boundary the
agent talks through, never touching server.py's data directly.
"""
