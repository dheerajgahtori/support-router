"""The billing agent's inner reasoning subgraph — reason <-> tool-dispatch,
replacing what used to be a plain Python `for` loop in agent.py. Same
job, same tools, same destructive-confirmation behavior; the difference
is the loop is now real LangGraph nodes/edges instead of a bare `for`,
with `messages` (the conversation with the LLM) as the state LangGraph
carries between rounds — that's the "preserve conversation state, call
the tool, go back to the LLM" cycle, built as an actual graph.

    reason --(no tool_calls)--> finalize_answer --> END
    reason --(tool_calls, under budget)--> dispatch_tools --> reason
    reason --(tool_calls, budget exhausted)--> finalize_budget_exhausted --> END
    dispatch_tools --(destructive call confirmed+executed)--> END directly
      (skips back to reason — same "don't loop back after a destructive
      call" rule the old plain loop enforced, to avoid double-execution)

build_graph(ask) is a factory, not a module-level singleton: `ask` (the
destructive-confirmation callback) varies per call and gets closed over
by the node functions, same as agent.py building a fresh
BedrockRuntimeGateway() per handle() call today.

Tool schemas live in state (state["tools"]), not as a module-level
constant closed over by the nodes — see state.py for why: it keeps this
graph's control flow agnostic to which tools exist, and is the natural
landing spot for real per-connection MCP discovery later.

TODO(production): compiling a fresh graph per call has real overhead
(small, but real) that a per-request `config={"configurable": {"ask":
...}}` injection into a graph compiled once would avoid — not done here
to keep this first slice's diff small. This is wired into the outer
graph now (orchestrator/graph.py's billing_node), so this overhead is
paid on every real conversation turn, not just in isolation — worth
revisiting if per-call graph-build latency ever actually matters.
"""

from __future__ import annotations

from typing import Callable

from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from bedrock.gateway import BedrockRuntimeGateway, extract_text
from billing_agent.state import BillingReasoningState
from billing_mcp.client import call_tool, is_destructive

MAX_TOOL_ROUNDS = 4

# In-memory, this process's lifetime only — same reasoning as the outer
# graph's checkpointer (orchestrator/graph.py): protects a reason<->
# dispatch_tools round already in flight from a mid-loop crash, not
# meant to survive a restart. A module-level singleton, not built fresh
# per build_graph(ask) call, for the same reason it wouldn't help
# otherwise — a new saver every call is a new empty store every call.
_checkpointer = InMemorySaver()


def build_graph(ask: Callable[[str], str]):
    gateway = BedrockRuntimeGateway()

    def reason_node(state: BillingReasoningState) -> dict:
        ai_msg = gateway.converse_with_tools(
            system=state["system"], messages=state["messages"], tools=state["tools"], category="billing"
        )
        return {"messages": state["messages"] + [ai_msg], "tool_round": state["tool_round"] + 1}

    def route_after_reason(state: BillingReasoningState) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return "finalize_answer"
        if state["tool_round"] >= MAX_TOOL_ROUNDS:
            return "finalize_budget_exhausted"
        return "dispatch_tools"

    def finalize_answer_node(state: BillingReasoningState) -> dict:
        last = state["messages"][-1]
        # converse_with_tools attaches these to additional_kwargs (see
        # bedrock/gateway.py) — captured here so the outer graph's
        # supervisor gate can actually see them; previously dropped
        # entirely once this became a subgraph, since nothing read
        # additional_kwargs off the final message.
        return {
            "final_response": extract_text(last.content),
            "groundedness_score": last.additional_kwargs.get("groundedness_score"),
            "groundedness_sources": last.additional_kwargs.get("groundedness_sources", []),
        }

    def finalize_budget_exhausted_node(state: BillingReasoningState) -> dict:
        return {"final_response": "I wasn't able to finish resolving this within my tool-call budget — escalating to a human agent."}

    def dispatch_tools_node(state: BillingReasoningState) -> dict:
        last = state["messages"][-1]
        new_messages = list(state["messages"])
        destructive_calls = list(state["destructive_calls"])
        known_tool_names = {t["name"] for t in state["tools"]}
        final_response = None

        for call in last.tool_calls:
            if call["name"] not in known_tool_names:
                new_messages.append(ToolMessage(content=f"error: no such tool {call['name']}", tool_call_id=call["id"]))
                continue

            # See account_agent/graph.py's equivalent check for the full
            # reasoning -- issue_credit/reverse_credit both take account_id
            # as an LLM-filled parameter with nothing else in the call path
            # enforcing it matches who's actually authenticated.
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
                # Same stop-here rule as the old plain loop: a real bug
                # once let the model re-investigate and re-attempt the
                # SAME destructive action in one turn when this looped
                # back to `reason` instead. Setting final_response here
                # routes straight to END, same effect as the old `return`.
                if "error" in result:
                    final_response = f"Something went wrong issuing that: {result['error']}"
                else:
                    # Deliberately doesn't restate account_id here — the
                    # customer is already talking about their own account;
                    # see resolution_node's masking pass for why any
                    # account_id that DOES end up in response text gets
                    # replaced before this reaches them either way.
                    final_response = (
                        f"Done — I've issued a credit of ${result.get('amount')} to your account. "
                        f"Your new balance due is ${result.get('new_balance_due')}."
                    )
                break

            result = call_tool(call["name"], call["args"])
            new_messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

        updates: dict = {"messages": new_messages, "destructive_calls": destructive_calls}
        if final_response is not None:
            updates["final_response"] = final_response
        return updates

    def route_after_dispatch(state: BillingReasoningState) -> str:
        return "end" if state.get("final_response") is not None else "reason"

    builder = StateGraph(BillingReasoningState)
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
