"""orchestrator/trace.py's DecisionTrace, plus proof that the router and
node layers actually record into it — no LLM calls needed for any of
these, since the trace calls sit alongside deterministic routing/gating
logic that's already covered without a real model.
"""

import pytest

from intake_service.models import Classification
from orchestrator.graph import make_supervisor_node, resolution_node
from orchestrator.router import make_route_after_supervisor, route_after_intake
from orchestrator.trace import tracer
from resolution.output import ResolutionOutput
from supervisor.gate import SupervisorVerdict


@pytest.fixture(autouse=True)
def _reset_tracer():
    tracer.reset()
    yield
    tracer.reset()


def _classification(category: str, confidence: float, safety_flag: bool) -> Classification:
    return Classification(
        categories=[category],
        intent_summary="test",
        confidence=confidence,
        urgency="medium",
        safety_flag=safety_flag,
        reasoning="test",
    )


def test_decision_trace_records_and_summarizes():
    tracer.record("route", "billing", "category=billing confidence=0.90")
    tracer.record("node", "billing", "attempt 1 (first attempt)")
    assert len(tracer.events) == 2
    summary = tracer.summary()
    assert "billing" in summary
    assert "category=billing confidence=0.90" in summary


def test_decision_trace_summary_when_empty():
    assert tracer.summary() == "  (no trace events recorded)"


def test_route_after_intake_records_why_it_routed_there():
    state = {"classification": _classification("billing", confidence=0.9, safety_flag=False)}
    route_after_intake(state)
    assert len(tracer.events) == 1
    event = tracer.events[0]
    assert event.step == "route"
    assert event.name == "billing"
    assert "confidence=0.90" in event.reason


def test_route_after_intake_records_the_forced_escalation_reason():
    state = {"classification": _classification("billing", confidence=0.4, safety_flag=False)}
    route_after_intake(state)
    event = tracer.events[0]
    assert event.name == "escalation"
    assert "forced to escalation" in event.reason


def test_route_after_supervisor_records_retry_reason():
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
    route_after_billing(state)
    event = tracer.events[0]
    assert event.step == "route"
    assert event.name == "billing"
    assert "retrying (attempt 1/2)" in event.reason


def test_route_after_supervisor_records_cap_reached_reason():
    route_after_billing = make_route_after_supervisor("billing")
    state = {
        "in_flight": {
            "billing": {
                "attempt_count": 2,
                "terminal": True,
                "supervisor_verdict": SupervisorVerdict(approved=False, feedback="", reason="fields incomplete"),
            }
        }
    }
    route_after_billing(state)
    event = tracer.events[0]
    assert event.name == "resolution"
    assert "terminal" in event.reason


def test_supervisor_node_records_auto_approval_for_escalation():
    supervisor_escalation = make_supervisor_node("escalation")
    state = {
        "classification": _classification("billing", confidence=0.4, safety_flag=False),
        "in_flight": {"escalation": {"response": "queued for a human agent", "collected_fields": {}, "attempt_count": 0}},
    }
    supervisor_escalation(state)
    event = tracer.events[0]
    assert event.step == "node"
    assert event.name == "supervisor_escalation"
    assert "auto-approved" in event.reason


def test_resolution_node_records_final_status():
    state = {
        "specialist_results": [
            ResolutionOutput(status="resolved", category="billing", specialist="billing", response="credit issued", collected_fields={"account_id": "acc-1001"}, attempt_count=0)
        ],
        "reversal_notes": [],
    }
    resolution_node(state)
    event = tracer.events[0]
    assert event.step == "node"
    assert event.name == "resolution"
    assert "status=resolved" in event.reason


def test_resolution_node_records_joined_status_for_two_results():
    state = {
        "specialist_results": [
            ResolutionOutput(status="resolved", category="billing", specialist="billing", response="a", collected_fields={}, attempt_count=0),
            ResolutionOutput(status="resolved", category="account", specialist="account", response="b", collected_fields={}, attempt_count=0),
        ],
        "reversal_notes": [],
    }
    resolution_node(state)
    event = tracer.events[0]
    assert event.name == "resolution"
    assert "joined 2 specialist results" in event.reason
