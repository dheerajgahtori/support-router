"""Supervisor's deterministic gates — no LLM call needed for any of these,
since they all return before ever reaching self._gateway.converse_structured()
— except the one test explicitly marked as needing a real LLM call."""

import pytest

from bedrock.config import settings
from supervisor.gate import Supervisor

pytestmark_llm = pytest.mark.skipif(
    not (settings.anthropic_api_key or settings.openai_api_key or settings.google_api_key),
    reason="requires ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY",
)


def test_evaluate_rejects_on_low_groundedness_without_calling_the_llm():
    supervisor = Supervisor()
    verdict = supervisor.evaluate(
        customer_message="Can you credit my duplicate charge?",
        specialist_response="Sure, I'll also waive your account for the next five years.",
        collected_fields={"account_id": "acc-1001", "invoice_id": "inv-5002"},
        required_fields=["account_id", "invoice_id"],
        destructive_calls=[],
        target_specialist="billing",
        groundedness_score=0.0,
    )
    assert verdict.approved is False
    assert verdict.reason == "groundedness below threshold"


def test_evaluate_rejects_credit_over_the_auto_approval_limit_without_calling_the_llm():
    supervisor = Supervisor()
    verdict = supervisor.evaluate(
        customer_message="Please credit my duplicate charge.",
        specialist_response="Done — I've issued a credit of $649.99 to account acc-2002.",
        collected_fields={"account_id": "acc-2002", "invoice_id": "inv-5003"},
        required_fields=["account_id", "invoice_id"],
        destructive_calls=[
            {
                "tool": "issue_credit",
                "args": {"account_id": "acc-2002", "amount": 649.99, "reason": "duplicate charge"},
                "result": {"status": "credited"},
            }
        ],
        target_specialist="billing",
        groundedness_score=None,
    )
    assert verdict.approved is False
    assert verdict.reason == "credit amount $649.99 exceeds $100.0 auto-approval limit"


@pytestmark_llm
def test_evaluate_does_not_reject_credit_under_the_auto_approval_limit_on_this_gate():
    """Doesn't assert approved=True — that would depend on the LLM judge
    below, a real judgment call. Only asserts this specific deterministic
    gate doesn't fire for an in-policy amount. Needs a real LLM call since
    an in-policy amount falls through every deterministic gate."""
    supervisor = Supervisor()
    verdict = supervisor.evaluate(
        customer_message="Please credit my duplicate charge.",
        specialist_response="Done — I've issued a credit of $44.99 to account acc-1001.",
        collected_fields={"account_id": "acc-1001", "invoice_id": "inv-5002"},
        required_fields=["account_id", "invoice_id"],
        destructive_calls=[
            {
                "tool": "issue_credit",
                "args": {"account_id": "acc-1001", "amount": 44.99, "reason": "duplicate charge"},
                "result": {"status": "credited"},
            }
        ],
        target_specialist="billing",
        groundedness_score=0.5,  # clears the groundedness gate too, so this reaches the LLM judge
    )
    assert verdict.reason != "credit amount $44.99 exceeds $100.0 auto-approval limit"


def test_evaluate_skips_groundedness_gate_when_score_is_none():
    """None means "not available" (bedrock couldn't reach knowledge-mcp, or
    the specialist hasn't gone through converse_with_tools at all) — must
    not be treated as a failure, or the fields-only stub flow would always
    get rejected once this gate exists."""
    supervisor = Supervisor()
    missing_fields_verdict = supervisor.evaluate(
        customer_message="irrelevant",
        specialist_response="irrelevant",
        collected_fields={},
        required_fields=["account_id"],
        destructive_calls=[],
        target_specialist="billing",
        groundedness_score=None,
    )
    # falls through to the fields gate, not silently approved
    assert missing_fields_verdict.reason == "required fields incomplete"
