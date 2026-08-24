"""State for the account agent's inner reasoning subgraph. Mirrors
billing_agent/state.py and technical_agent/state.py exactly — see
billing_agent/state.py's docstring for why tools live in state rather
than as a module-level constant, and why this is deliberately unrelated
to orchestrator/state.py's ConversationState.
"""

from __future__ import annotations

from typing import Optional

from langchain_core.messages import BaseMessage
from typing_extensions import TypedDict


class AccountReasoningState(TypedDict):
    system: str
    messages: list[BaseMessage]
    tools: list[dict]
    destructive_calls: list[dict]  # {"tool": str, "args": dict, "result": dict}
    tool_round: int
    final_response: Optional[str]
    groundedness_score: Optional[float]
    groundedness_sources: list[str]
    # The Gateway-authenticated caller's own account_id (from their token,
    # via ConversationState.account_id) — NOT whatever the LLM's tool call
    # happens to put in call["args"]["account_id"]. dispatch_tools_node
    # checks every tool call's account_id against this before executing;
    # nothing upstream of this state enforced that, so this is the only
    # place in the call path that actually can.
    authenticated_account_id: str
