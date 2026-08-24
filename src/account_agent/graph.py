"""The account agent's inner reasoning subgraph — mirrors
billing_agent/graph.py and technical_agent/graph.py exactly (same reason
<-> tool-dispatch shape, same two-layer state-management pattern); see
billing_agent/graph.py's docstring for the full explanation.

One real difference from billing/technical: account has *two* destructive
tools (change_plan, cancel_account) instead of one, so dispatch_tools_node
picks the wrapup message by which tool was actually called rather than
having only one to hardcode.
"""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from account_mcp.client import call_tool, is_destructive
from account_agent.state import AccountReasoningState
from bedrock.gateway import BedrockRuntimeGateway, extract_text

MAX_TOOL_ROUNDS = 4

# See billing_agent/graph.py's _checkpointer for the reasoning — same
# in-memory, this-process-only, module-level-singleton shape.
_checkpointer = InMemorySaver()


def _destructive_wrapup(name: str, result: dict) -> str:
    if "error" in result:
        return f"Something went wrong: {result['error']}"
    if name == "change_plan":
        return (
            f"Done — I've changed your plan to {result.get('new_plan')}. Your new monthly price is "
            f"${result.get('new_monthly_price')}."
        )
    if name == "cancel_account":
        return f"Done — your account is scheduled for cancellation, effective {result.get('effective_date')}."
    return f"Done — {result}"


def build_graph(ask: Callable[[str], str]):
    gateway = BedrockRuntimeGateway()

    def reason_node(state: AccountReasoningState) -> dict:
        ai_msg = gateway.converse_with_tools(
            system=state["system"], messages=state["messages"], tools=state["tools"], category="account"
        )
        return {"messages": state["messages"] + [ai_msg], "tool_round": state["tool_round"] + 1}

    def route_after_reason(state: AccountReasoningState) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return "finalize_answer"
        if state["tool_round"] >= MAX_TOOL_ROUNDS:
            return "finalize_budget_exhausted"
        return "dispatch_tools"

    def finalize_answer_node(state: AccountReasoningState) -> dict:
        last = state["messages"][-1]
        return {
            "final_response": extract_text(last.content),
            "groundedness_score": last.additional_kwargs.get("groundedness_score"),
            "groundedness_sources": last.additional_kwargs.get("groundedness_sources", []),
        }

    def finalize_budget_exhausted_node(state: AccountReasoningState) -> dict:
        return {"final_response": "I wasn't able to finish resolving this within my tool-call budget — escalating to a human agent."}

    def dispatch_tools_node(state: AccountReasoningState) -> dict:
        last = state["messages"][-1]
        new_messages = list(state["messages"])
        destructive_calls = list(state["destructive_calls"])
        known_tool_names = {t["name"] for t in state["tools"]}
        final_response = None

        for call in last.tool_calls:
            if call["name"] not in known_tool_names:
                new_messages.append(ToolMessage(content=f"error: no such tool {call['name']}", tool_call_id=call["id"]))
                continue

            # Every account-scoped tool here takes account_id as a free
            # parameter the LLM itself fills in from the conversation --
            # nothing about the MCP server enforces that it matches who's
            # actually authenticated (see account_mcp/server.py's own TODO).
            # This is the one place in the call path that can check it
            # before a tool call executes, for read AND destructive calls
            # alike -- a prompt-injected "also check account acc-2002"
            # should never reach call_tool() at all, not just get a
            # softer confirmation prompt.
            call_account_id = call["args"].get("account_id")
            if call_account_id is not None and call_account_id != state["authenticated_account_id"]:
                new_messages.append(
                    ToolMessage(
                        content="error: account_id does not match the authenticated caller — request refused",
                        tool_call_id=call["id"],
                    )
                )
                continue

            if is_destructive(call["name"]):
                confirm = ask(
                    f"This will {call['name'].replace('_', ' ')} ({call['args']}) — "
                    f"this changes your account. Confirm? (yes/no) "
                )
                if not confirm.strip().lower().startswith("y"):
                    new_messages.append(
                        ToolMessage(content="Customer declined — do not repeat this action.", tool_call_id=call["id"])
                    )
                    continue

                result = call_tool(call["name"], call["args"])
                destructive_calls.append({"tool": call["name"], "args": call["args"], "result": result})
                final_response = _destructive_wrapup(call["name"], result)
                break

            result = call_tool(call["name"], call["args"])
            new_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

        updates: dict = {"messages": new_messages, "destructive_calls": destructive_calls}
        if final_response is not None:
            updates["final_response"] = final_response
        return updates

    def route_after_dispatch(state: AccountReasoningState) -> str:
        return "end" if state.get("final_response") is not None else "reason"

    builder = StateGraph(AccountReasoningState)
    builder.add_node("reason", reason_node)
    builder.add_node("dispatch_tools", dispatch_tools_node)
    builder.add_node("finalize_answer", finalize_answer_node)
    builder.add_node("finalize_budget_exhausted", finalize_budget_exhausted_node)

    builder.add_edge(START, "reason")
    builder.add_conditional_edges(
        "reason",
        route_after_reason,
        {
            "dispatch_tools": "dispatch_tools",
            "finalize_answer": "finalize_answer",
            "finalize_budget_exhausted": "finalize_budget_exhausted",
        },
    )
    builder.add_conditional_edges("dispatch_tools", route_after_dispatch, {"reason": "reason", "end": END})
    builder.add_edge("finalize_answer", END)
    builder.add_edge("finalize_budget_exhausted", END)

    return builder.compile(checkpointer=_checkpointer)
