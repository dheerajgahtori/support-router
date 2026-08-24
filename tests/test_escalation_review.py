"""escalation_review is the one surface a human uses to see and act on
paused escalations — covered against the real graph/checkpointer (not a
toy graph) since list_pending_reviews() reads build_graph()'s actual
checkpointer, and submit_review_decision() resumes the actual graph.
"""

import uuid

import pytest

from bedrock.config import settings
from escalation_review.service import list_pending_reviews, submit_review_decision
from intake_service.models import Classification
from orchestrator.graph import build_graph

pytestmark = pytest.mark.skipif(
    not (settings.anthropic_api_key or settings.openai_api_key or settings.google_api_key),
    reason="requires ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY",
)


def _classification(safety_flag: bool) -> Classification:
    return Classification(
        categories=["billing"],
        intent_summary="test",
        confidence=0.95,
        urgency="high",
        safety_flag=safety_flag,
        reasoning="test",
    )


def _initial_state(customer_message: str, classification: Classification) -> dict:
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


def test_list_pending_reviews_finds_a_paused_thread_and_submit_resolves_it():
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    graph.invoke(
        _initial_state("This is a safety concern.", _classification(safety_flag=True)),
        config={"configurable": {"thread_id": thread_id}},
    )

    pending = list_pending_reviews()
    assert thread_id in {p.thread_id for p in pending}
    match = next(p for p in pending if p.thread_id == thread_id)
    assert "drafted_response" in match.payload

    result = submit_review_decision(thread_id, action="approve")
    assert result.specialist == "escalation"
    assert result.status == "resolved"

    # Resumed — no longer pending.
    still_pending = list_pending_reviews()
    assert thread_id not in {p.thread_id for p in still_pending}
