"""Intake Service edge cases. The blank-message and bad-token cases are
pure logic — no LLM call, no API key required, and importantly no cost is
spent reaching the LLM in either case. The happy-path classification test
needs a real ANTHROPIC_API_KEY or OPENAI_API_KEY and is skipped otherwise,
matching tests/test_graph_smoke.py's convention."""

import pytest

import intake_service.service as intake_service_module
from bedrock.config import settings
from gateway.identity_token import issue_token
from intake_service.errors import IntakeServiceError
from intake_service.models import IntakeRequest
from intake_service.service import classify


def test_blank_message_is_rejected_before_touching_the_token():
    request = IntakeRequest(token="garbage-token", customer_message="   ")
    with pytest.raises(IntakeServiceError) as exc_info:
        classify(request)
    assert exc_info.value.status == "bad_request"


def test_invalid_token_is_rejected():
    request = IntakeRequest(token="not-a-real-token", customer_message="my bill is wrong")
    with pytest.raises(IntakeServiceError) as exc_info:
        classify(request)
    assert exc_info.value.status == "unauthenticated"


def test_unexpected_exception_surfaces_as_internal_error(monkeypatch):
    """classify()'s guarantee: callers only ever need to catch
    IntakeServiceError, never a raw/arbitrary exception. Simulates a bug
    somewhere unrelated to the cases already handled explicitly."""

    def _boom(token):
        raise RuntimeError("something nobody anticipated")

    monkeypatch.setattr(intake_service_module, "verify_token", _boom)

    request = IntakeRequest(token=issue_token(caller_id="cust-1", account_id="acc-1"), customer_message="hello")
    with pytest.raises(IntakeServiceError) as exc_info:
        classify(request)
    assert exc_info.value.status == "internal_error"


def test_classification_prompt_is_grounded_with_retrieved_policy_docs(monkeypatch):
    """Intake now fetches knowledge-mcp context before classifying (no
    real LLM or MCP subprocess needed here — both are stubbed to check
    the prompt actually gets augmented, not just that fetch_reference_docs
    is called)."""
    captured = {}

    def _fake_fetch(query, category=None):
        assert category is None  # category isn't known yet at classification time
        return [{"id": "policy-billing-duplicate-charge", "title": "Duplicate charge credit policy", "text": "full credit"}]

    def _fake_converse_structured(output_model, system, user_text):
        captured["user_text"] = user_text
        return output_model(
            categories=["billing"], intent_summary="x", confidence=0.9, urgency="low", safety_flag=False, reasoning="x"
        )

    monkeypatch.setattr(intake_service_module, "fetch_reference_docs", _fake_fetch)
    monkeypatch.setattr(intake_service_module._gateway, "converse_structured", _fake_converse_structured)

    token = issue_token(caller_id="cust-1001", account_id="acc-1001")
    classify(IntakeRequest(token=token, customer_message="I was double-charged"))

    assert "Duplicate charge credit policy" in captured["user_text"]
    assert "I was double-charged" in captured["user_text"]


def test_classification_prompt_is_unmodified_when_no_docs_found(monkeypatch):
    def _fake_fetch(query, category=None):
        return []

    def _fake_converse_structured(output_model, system, user_text):
        captured_text.append(user_text)
        return output_model(
            categories=["billing"], intent_summary="x", confidence=0.9, urgency="low", safety_flag=False, reasoning="x"
        )

    captured_text: list[str] = []
    monkeypatch.setattr(intake_service_module, "fetch_reference_docs", _fake_fetch)
    monkeypatch.setattr(intake_service_module._gateway, "converse_structured", _fake_converse_structured)

    token = issue_token(caller_id="cust-1001", account_id="acc-1001")
    classify(IntakeRequest(token=token, customer_message="hello there"))

    assert captured_text[0] == "hello there"


pytestmark_llm = pytest.mark.skipif(
    not (settings.anthropic_api_key or settings.openai_api_key),
    reason="requires ANTHROPIC_API_KEY or OPENAI_API_KEY",
)


@pytestmark_llm
def test_valid_request_classifies_successfully():
    token = issue_token(caller_id="cust-1001", account_id="acc-1001")
    request = IntakeRequest(
        token=token,
        customer_message="I was double-charged on my last bill, can you help?",
    )
    response = classify(request)
    assert response.classification.categories == ["billing"]
    assert response.caller_id == "cust-1001"
    assert response.account_id == "acc-1001"
