"""Shared factory for building a specialist's outer-graph node — used by
billing_agent/node.py, technical_agent/node.py, and account_agent/node.py.
Lives in its own module rather than inside orchestrator/ or any one agent
module: every agent's node.py imports this (agent -> agent_common), and
orchestrator/graph.py imports every agent's node.py (orchestrator ->
agent) — putting this inside orchestrator would point that first arrow
backwards for no reason, and putting it inside one agent module would
make the others import a sibling that has nothing to do with them. Same
shared-utility shape as mcp_common.

escalation_agent/node.py does NOT use this factory — escalation has no
reasoning loop to retry (see escalation_agent/agent.py), so its node shape
is genuinely different: no ask/collected_fields/retry, just a straight
call.

Reads and writes state["in_flight"][name] rather than flat top-level
state fields — see orchestrator/state.py's docstring for why: once more
than one specialist can be in flight in parallel (secondary_category),
two nodes writing the same flat key in the same superstep is a collision
LangGraph refuses outright. This node's return is a *complete* new
SpecialistAttempt for its own key, never a partial update — the
in_flight reducer replaces that key's value wholesale (a shallow merge
keyed by specialist name, not a deep merge within one specialist's own
entry), so every SpecialistAttempt field must be set on every return.
"""

from __future__ import annotations

from typing import Callable, Optional

from langchain_core.runnables import RunnableConfig

from orchestrator.state import ConversationState
from orchestrator.trace import tracer


def ask_from_config(config: Optional[RunnableConfig]):
    """`ask` (the destructive-confirmation / follow-up-question callback)
    comes from graph.invoke(state, config={"configurable": {"ask": ...}}),
    defaulting to input() when no config is given (demo_graph.py's own
    default). Threading it through config rather than hardcoding input()
    is what makes these nodes testable at all: a non-interactive test run
    (pytest, no stdin) hits a real OSError the moment a node calls input()
    directly. config-based injection is also the right shape for the
    eventual real interrupt()/Command(resume=...) replacement — still not
    built, but this is a step toward the seam it'll need.
    """
    if config is None:
        return input
    return config.get("configurable", {}).get("ask", input)


def build_specialist_node(name: str, handle_fn: Callable, required_fields: list[str]) -> Callable:
    """Builds a node function for a specialist that calls its agent's
    handle() directly — one attempt in, one unvalidated draft out, judged
    by that specialist's own dedicated supervisor node (see
    orchestrator/graph.py's make_supervisor_node). (An earlier version had
    each specialist's own client.py wrapping handle() in a second,
    independent retry+Supervisor loop, for a now-removed plain-Python
    entrypoint with no outer graph of its own. That's gone — the outer
    graph is the only caller now, and it already owns retry+validation.)

    account_id is seeded from state["account_id"] — the Gateway-
    authenticated caller's own account, known from their token — merged
    under whatever's already in this specialist's own prior
    collected_fields (a retry's own prior extraction wins if it somehow
    differs). Without this, the agent would ask the customer to restate
    an account ID the system already knows, just because it isn't in the
    message text.
    """

    def node(state: ConversationState, config: Optional[RunnableConfig] = None) -> dict:
        prior = state.get("in_flight", {}).get(name, {})
        attempt_number = prior.get("attempt_count", 0) + 1
        feedback = prior.get("supervisor_feedback")
        tracer.record(
            "node", name, f"attempt {attempt_number}" + (f" — retrying with feedback: {feedback}" if feedback else " (first attempt)")
        )
        collected_fields = {"account_id": state.get("account_id"), **(prior.get("collected_fields") or {})}
        result = handle_fn(
            customer_message=state["customer_message"],
            ask=ask_from_config(config),
            supervisor_feedback=feedback,
            collected_fields=collected_fields,
        )
        return {
            "in_flight": {
                name: {
                    "response": result.response,
                    "collected_fields": result.collected_fields,
                    "required_fields": required_fields,
                    "destructive_calls": result.destructive_calls,
                    "groundedness_score": result.groundedness_score,
                    "supervisor_feedback": None,  # cleared on every fresh attempt; set again only if THIS one is rejected
                    "supervisor_verdict": None,  # set next, by this specialist's own supervisor node
                    "attempt_count": prior.get("attempt_count", 0),  # NOT incremented here — only on rejection, by supervisor
                    "terminal": False,  # this specialist's own supervisor node decides that next
                }
            }
        }

    return node
