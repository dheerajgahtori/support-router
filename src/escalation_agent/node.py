"""escalation's node for the outer orchestrator graph. Doesn't use
agent_common.build_specialist_node — escalation has no reasoning loop to
retry (see escalation_agent/agent.py for why), so its node shape is
genuinely different: no ask/collected_fields/retry, just a straight call.

Writes into state["in_flight"]["escalation"] like every other specialist
now (see orchestrator/state.py) — its own dedicated supervisor node
(make_supervisor_node("escalation") in orchestrator/graph.py) still
special-cases escalation to auto-approve without an LLM call, same as
before; only the state shape it reads/writes changed.
"""

from __future__ import annotations

from escalation_agent.agent import handle
from orchestrator.state import ConversationState
from orchestrator.trace import tracer


def node(state: ConversationState) -> dict:
    c = state["classification"]
    # c.categories[0] — escalation only ever runs alone (safety_flag/low
    # confidence forces escalation-ONLY in route_after_intake, overriding
    # the rest of the list), so the primary/first entry is the one
    # original category this safety concern was actually about.
    tracer.record("node", "escalation", f"category={c.categories[0]} urgency={c.urgency} safety_flag={c.safety_flag}")
    result = handle(
        customer_message=state["customer_message"],
        category=c.categories[0],
        urgency=c.urgency,
        safety_flag=c.safety_flag,
    )
    return {
        "in_flight": {
            "escalation": {
                "response": result.response,
                "collected_fields": {},
                "required_fields": [],
                "destructive_calls": [],
                "groundedness_score": None,
                "supervisor_feedback": None,
                "supervisor_verdict": None,
                "attempt_count": 0,
                "terminal": False,  # supervisor_escalation sets this True next (always auto-approved)
            }
        }
    }
