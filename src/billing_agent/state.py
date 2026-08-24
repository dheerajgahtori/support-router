"""State for the billing agent's inner reasoning subgraph — the reason
<-> tool-dispatch cycle. Deliberately separate from and unrelated to
orchestrator/state.py's ConversationState (the outer graph's state): this
is the inner of the two layers — a conversation transcript with the LLM
and how many tool-call rounds have run, nothing the outer graph needs to
know about. The outer graph invokes this subgraph via
orchestrator/graph.py's billing_node, which only ever sees this
subgraph's *result* (a BillingResult), never this state shape directly.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class BillingReasoningState(TypedDict):
    system: str
    messages: list[BaseMessage]
    tools: list[dict]  # MCP-shaped schemas (billing_mcp.client.list_tools()) — explicit
    # per-run state rather than a module-level constant the graph nodes close
    # over, so the graph's control flow stays agnostic to which tools exist.
    # Also the natural landing spot for real per-connection MCP discovery
    # later: a "discover_tools" node populating this once at the start,
    # instead of a synchronous call baked in at import time.
    destructive_calls: list[dict]  # {"tool": str, "args": dict, "result": dict} — full
    # details, not just the tool name, so a rejected verdict can actually
    # be reversed (needs the exact amount/account) and the supervisor can
    # apply deterministic rules over the args (e.g. a credit-amount cap).
    tool_round: int
    final_response: Optional[str]  # set once a node decides the loop is done
    groundedness_score: Optional[float]  # captured from the final answer's additional_kwargs; None until then
    groundedness_sources: list[str]
    # See account_agent/state.py's field of the same name — the Gateway-
    # authenticated caller's own account_id, checked against every tool
    # call's own account_id in dispatch_tools_node before it executes.
    authenticated_account_id: str
