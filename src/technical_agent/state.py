"""State for the technical agent's inner reasoning subgraph. Mirrors
billing_agent/state.py exactly — see that file's docstring for why tools
live in state rather than as a module-level constant, and why this is
deliberately unrelated to orchestrator/state.py's ConversationState.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class TechnicalReasoningState(TypedDict):
    system: str
    messages: list[BaseMessage]
    tools: list[dict]
    destructive_calls: list[dict]  # {"tool": str, "args": dict, "result": dict}
    tool_round: int
    final_response: Optional[str]
    groundedness_score: Optional[float]
    groundedness_sources: list[str]
    # See account_agent/state.py's field of the same name — the Gateway-
    # authenticated caller's own account_id, checked against every tool
    # call's own account_id in dispatch_tools_node before it executes.
    authenticated_account_id: str
