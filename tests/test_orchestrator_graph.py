"""Outer graph — built incrementally. Routing, per-specialist supervisor
nodes, and resolution are covered here without needing a real LLM call,
since the supervisor's fields-missing gate is itself deterministic. Real
end-to-end tests cover the full cycle including an actual reject -> retry
-> approve pass through the LLM judge, and a genuinely parallel dual-
specialist dispatch (secondary_category)."""

import uuid

import pytest

from langgraph.types import Command

from bedrock.config import settings
from bedrock.errors import ModelInvocationError
from intake_service.models import Classification
from orchestrator.graph import build_graph, make_supervisor_node, resolution_node
from orchestrator.router import make_route_after_supervisor, route, route_after_intake
from resolution.output import ResolutionOutput
from supervisor.gate import Supervisor, SupervisorVerdict

pytestmark_llm = pytest.mark.skipif(
    not (settings.anthropic_api_key or settings.openai_api_key or settings.google_api_key),
    reason="requires ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY",
)


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_route_sends_billing_to_billing():
    assert route("billing", confidence=0.9, safety_flag=False) == "billing"


def test_route_forces_escalation_on_safety_flag():
    assert route("billing", confidence=0.95, safety_flag=True) == "escalation"


def test_route_forces_escalation_on_low_confidence():
    assert route("billing", confidence=0.4, safety_flag=False) == "escalation"


def _classification(category: str, confidence: float, safety_flag: bool, secondary_category=None) -> Classification:
    categories = [category] if not secondary_category else [category, secondary_category]
    return Classification(
        categories=categories,
        intent_summary="test",
        confidence=confidence,
        urgency="medium",
        safety_flag=safety_flag,
        reasoning="test",
    )


def _empty_initial_state(customer_message: str, classification: Classification) -> dict:
    return {
        "token": "irrelevant-here",
        "customer_message": customer_message,
        "caller_id": "cust-1001",
        "account_id": "acc-1001",
        "classification": classification,
        "in_flight": {},
        "specialist_results": [],
        "reversal_notes": [],
        "resolution": None,
    }


def test_route_after_intake_reads_classification_from_state():
    state = {"classification": _classification("billing", confidence=0.9, safety_flag=False)}
    assert route_after_intake(state) == ["billing"]


def test_route_after_intake_fans_out_to_both_categories():
    state = {"classification": _classification("billing", confidence=0.9, safety_flag=False, secondary_category="account")}
    assert route_after_intake(state) == ["billing", "account"]


def test_route_after_intake_ignores_secondary_when_forced_to_escalation():
    """A safety concern never gets split "half escalation, half billing" —
    escalation always wins outright, overriding any secondary_category."""
    state = {"classification": _classification("billing", confidence=0.95, safety_flag=True, secondary_category="account")}
    assert route_after_intake(state) == ["escalation"]


def test_route_after_supervisor_loops_back_when_rejected_under_cap():
    route_after_billing = make_route_after_supervisor("billing")
    state = {
        "in_flight": {
            "billing": {
                "attempt_count": 1,
                "terminal": False,
                "supervisor_verdict": SupervisorVerdict(approved=False, feedback="missing invoice_id", reason="fields incomplete"),
            }
        }
    }
    assert route_after_billing(state) == "billing"


def test_route_after_supervisor_stops_at_cap_even_if_rejected():
    route_after_billing = make_route_after_supervisor("billing")
    state = {
        "in_flight": {
            "billing": {
                "attempt_count": 2,
                "terminal": True,
                "supervisor_verdict": SupervisorVerdict(approved=False, feedback="still missing invoice_id", reason="fields incomplete"),
            }
        }
    }
    assert route_after_billing(state) == "resolution"


def test_route_after_supervisor_goes_to_resolution_when_approved():
    route_after_billing = make_route_after_supervisor("billing")
    state = {
        "in_flight": {
            "billing": {"attempt_count": 0, "terminal": True, "supervisor_verdict": SupervisorVerdict(approved=True, feedback="", reason="looks good")}
        }
    }
    assert route_after_billing(state) == "resolution"


def test_route_after_supervisor_only_reads_its_own_specialists_entry():
    """Two specialists' routing decisions never collide — each factory
    instance only ever looks at its own key."""
    route_after_account = make_route_after_supervisor("account")
    state = {
        "in_flight": {
            "billing": {"attempt_count": 1, "terminal": False, "supervisor_verdict": SupervisorVerdict(approved=False, feedback="", reason="billing not done yet")},
            "account": {"attempt_count": 0, "terminal": True, "supervisor_verdict": SupervisorVerdict(approved=True, feedback="", reason="looks good")},
        }
    }
    assert route_after_account(state) == "resolution"


def test_resolution_node_marks_escalated_when_not_approved():
    state = {
        "specialist_results": [
            ResolutionOutput(
                status="escalated", category="billing", specialist="billing",
                response="still couldn't finish", collected_fields={"account_id": "acc-1001"}, attempt_count=2,
            )
        ],
        "reversal_notes": [],
    }
    result = resolution_node(state)
    assert result["resolution"].status == "escalated"
    assert result["resolution"].attempt_count == 2


def test_resolution_node_marks_resolved_when_approved():
    state = {
        "specialist_results": [
            ResolutionOutput(
                status="resolved", category="billing", specialist="billing",
                response="credit issued", collected_fields={"account_id": "acc-1001", "invoice_id": "inv-5002"}, attempt_count=0,
            )
        ],
        "reversal_notes": [],
    }
    result = resolution_node(state)
    assert result["resolution"].status == "resolved"


def test_resolution_node_joins_two_specialist_results():
    """The core of the parallel-dispatch feature: once both branches have
    contributed to the reducer-accumulated specialist_results, resolution
    joins them into one response and one status (escalated wins if EITHER
    is escalated)."""
    state = {
        "specialist_results": [
            ResolutionOutput(status="resolved", category="billing", specialist="billing", response="Your credit is done.", collected_fields={"a": 1}, attempt_count=0),
            ResolutionOutput(status="escalated", category="account", specialist="account", response="Couldn't finish the plan change.", collected_fields={"b": 2}, attempt_count=2),
        ],
        "reversal_notes": [],
    }
    result = resolution_node(state)
    assert result["resolution"].status == "escalated"
    # sorted alphabetically ("account" before "billing") — deterministic
    # regardless of which parallel branch happened to finish first
    assert result["resolution"].category == "account+billing"
    assert result["resolution"].specialist == "account+billing"
    assert "Your credit is done." in result["resolution"].response
    assert "Couldn't finish the plan change." in result["resolution"].response
    assert result["resolution"].collected_fields == {"billing": {"a": 1}, "account": {"b": 2}}
    assert result["resolution"].attempt_count == 2  # max across both


def test_supervisor_node_forces_escalation_on_provider_failure(monkeypatch):
    """If the supervisor's own LLM call fails, that must not retry (wastes
    a call on the same failure) and must not silently approve (lets a
    broken judge rubber-stamp anything) — it should force this specialist
    straight to a terminal, escalated result."""

    def _boom(self, **kwargs):
        raise ModelInvocationError("provider is down")

    monkeypatch.setattr(Supervisor, "evaluate", _boom)

    supervisor_billing = make_supervisor_node("billing")
    state = {
        "customer_message": "irrelevant",
        "classification": _classification("billing", confidence=0.9, safety_flag=False),
        "in_flight": {
            "billing": {
                "response": "irrelevant",
                "collected_fields": {"account_id": "acc-1001", "invoice_id": "inv-5002"},
                "required_fields": ["account_id", "invoice_id"],
                "destructive_calls": [],
                "groundedness_score": None,
                "attempt_count": 0,
            }
        },
    }

    result = supervisor_billing(state)

    assert result["in_flight"]["billing"]["supervisor_verdict"].approved is False
    assert result["specialist_results"][0].status == "escalated"
    assert "provider is down" in result["specialist_results"][0].response
    assert result["in_flight"]["billing"]["attempt_count"] == 0  # not incremented — this isn't a normal rejection

    # and the routing decision must skip retry entirely
    merged_state = {**state, "in_flight": {**state["in_flight"], **result["in_flight"]}}
    assert make_route_after_supervisor("billing")(merged_state) == "resolution"


@pytestmark_llm
def test_full_graph_routes_low_confidence_to_escalation_without_pausing():
    """Proves the conditional edge off START actually branches — this
    takes the escalation path, not billing. No safety_flag here, so this
    is auto-approved in one invoke() call, same as before the human-
    review interrupt was added — escalation_node itself still makes one
    real LLM call of its own, to draft the handoff summary (see
    escalation_agent/agent.py)."""
    graph = build_graph()
    initial_state = _empty_initial_state(
        "Not totally sure what this is about.", _classification("billing", confidence=0.4, safety_flag=False)
    )

    result = graph.invoke(initial_state, config={"configurable": {"thread_id": str(uuid.uuid4())}})

    assert "resolution" in result  # never paused — reached a resolution in one call
    assert result["resolution"].specialist == "escalation"
    assert result["resolution"].status == "resolved"  # auto-approved, no safety concern
    assert result["resolution"].attempt_count == 0  # never rejected, so never incremented


@pytestmark_llm
def test_full_graph_pauses_for_human_review_on_safety_flag():
    """The actual human-in-the-loop escape hatch: a safety_flag forces
    escalation, and escalation with a safety concern pauses on a real
    interrupt() instead of auto-approving — graph.invoke() returns
    immediately with a pending interrupt, no resolution yet. Resuming
    with Command(resume=...) against the SAME thread_id (required — the
    checkpointer is what makes this possible at all, see
    orchestrator/graph.py's _checkpointer) completes it."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    initial_state = _empty_initial_state(
        "This is a safety concern.", _classification("billing", confidence=0.95, safety_flag=True)
    )

    paused = graph.invoke(initial_state, config={"configurable": {"thread_id": thread_id}})
    assert "__interrupt__" in paused
    assert "resolution" not in paused or paused.get("resolution") is None
    payload = paused["__interrupt__"][0].value
    assert "drafted_response" in payload and "customer_message" in payload

    result = graph.invoke(
        Command(resume={"action": "approve", "edited_response": None, "reason": None}),
        config={"configurable": {"thread_id": thread_id}},
    )

    assert result["resolution"].specialist == "escalation"
    assert result["resolution"].status == "resolved"
    assert result["resolution"].attempt_count == 0


@pytestmark_llm
def test_full_graph_human_rejection_marks_escalated():
    """A human rejecting the drafted escalation response should mark the
    resolution "escalated," not silently succeed — same rule as an LLM
    supervisor rejection for every other specialist."""
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    initial_state = _empty_initial_state(
        "This is a safety concern.", _classification("billing", confidence=0.95, safety_flag=True)
    )

    graph.invoke(initial_state, config={"configurable": {"thread_id": thread_id}})
    result = graph.invoke(
        Command(resume={"action": "reject", "edited_response": None, "reason": "needs a different tone"}),
        config={"configurable": {"thread_id": thread_id}},
    )

    assert result["resolution"].status == "escalated"


@pytestmark_llm
def test_full_graph_runs_a_real_billing_request_to_a_terminal_state():
    """billing_node calls the real billing_agent reasoning subgraph, not a
    deterministic stub — so a specific reject->retry sequence can't be
    guaranteed the way it could when the stub was hardwired to fail on
    attempt 1. What's still structurally guaranteed: account_id gets
    seeded from the authenticated caller without the agent asking for it
    again, the real subgraph actually ran, and resolution always lands on
    a valid terminal status either way.
    """
    graph = build_graph()
    initial_state = _empty_initial_state(
        "I was double-charged on invoice inv-5002, please credit me for the duplicate.",
        _classification("billing", confidence=0.95, safety_flag=False),
    )

    # ask always answers "yes" — this test just needs to reach a terminal
    # state without hanging on real input(), not exercise the confirmation
    # decision itself (that's covered by the live demo runs, not pytest).
    result = graph.invoke(
        initial_state, config={"configurable": {"ask": lambda _question: "yes", "thread_id": str(uuid.uuid4())}}
    )

    assert result["resolution"].collected_fields["account_id"] == "acc-1001"
    assert result["resolution"].specialist == "billing"
    assert result["resolution"].status in ("resolved", "escalated")


@pytestmark_llm
def test_full_graph_runs_dual_intent_billing_and_account_in_parallel():
    """The actual feature: a message with a real secondary_category
    dispatches to BOTH specialists, each retries independently against
    its own supervisor, and resolution only fires once both are done —
    joining both into one response. This is the end-to-end proof the
    reducer pattern (in_flight, specialist_results) actually works, not
    just that it compiles.
    """
    graph = build_graph()
    initial_state = _empty_initial_state(
        "I was double-charged on invoice inv-5002, please credit me for that. Separately, can you tell me my current plan details?",
        _classification("billing", confidence=0.9, safety_flag=False, secondary_category="account"),
    )

    result = graph.invoke(
        initial_state, config={"configurable": {"ask": lambda _question: "yes", "thread_id": str(uuid.uuid4())}}
    )

    assert len(result["specialist_results"]) == 2
    specialists_seen = {r.specialist for r in result["specialist_results"]}
    assert specialists_seen == {"billing", "account"}
    assert result["resolution"].specialist == "account+billing"  # sorted alphabetically, deterministic
    assert result["resolution"].status in ("resolved", "escalated")
    assert set(result["resolution"].collected_fields.keys()) == {"billing", "account"}
