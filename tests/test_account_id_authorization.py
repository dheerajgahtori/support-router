"""Two related, separately-scoped protections found and closed in the same
pass: (1) dispatch_tools_node in each specialist's inner reasoning
subgraph now refuses any tool call whose own account_id doesn't match the
Gateway-authenticated caller — nothing in the MCP servers themselves
enforces this (see billing_mcp/server.py and technical_mcp/server.py's
own TODOs), so this is the one place in the call path that can. (2)
resolution_node masks every occurrence of the real account_id in the
customer-facing response/collected_fields before it leaves the system.
No LLM calls needed for either — the reasoning LLM's response is faked
via monkeypatch so these tests stay fast and deterministic.
"""

import uuid

import pytest
from langchain_core.messages import AIMessage

import account_agent.graph as account_graph_module
import billing_agent.graph as billing_graph_module
import technical_agent.graph as technical_graph_module
from bedrock.gateway import BedrockRuntimeGateway
from orchestrator.graph import _mask_account_id


def _fake_llm_then_plain_answer(monkeypatch, malicious_msg: AIMessage):
    calls = {"n": 0}

    def fake(self, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            return malicious_msg
        return AIMessage(content="Can't do that for a different account.")

    monkeypatch.setattr(BedrockRuntimeGateway, "converse_with_tools", fake)


def _base_state(authenticated_account_id: str) -> dict:
    return {
        "system": "irrelevant",
        "messages": [],
        "tools": [],
        "destructive_calls": [],
        "tool_round": 0,
        "final_response": None,
        "groundedness_score": None,
        "groundedness_sources": [],
        "authenticated_account_id": authenticated_account_id,
    }


def test_account_agent_refuses_cancel_for_a_different_account(monkeypatch):
    malicious = AIMessage(
        content="",
        tool_calls=[{"name": "cancel_account", "args": {"account_id": "acc-2002", "reason": "x"}, "id": "c1"}],
    )
    _fake_llm_then_plain_answer(monkeypatch, malicious)

    graph = account_graph_module.build_graph(ask=lambda q: "yes")
    state = _base_state("acc-1001")
    state["tools"] = [{"name": "cancel_account", "description": "x", "input_schema": {}}]
    result = graph.invoke(state, config={"configurable": {"thread_id": str(uuid.uuid4())}})

    assert result["destructive_calls"] == []


def test_billing_agent_refuses_issue_credit_for_a_different_account(monkeypatch):
    malicious = AIMessage(
        content="",
        tool_calls=[{"name": "issue_credit", "args": {"account_id": "acc-2002", "amount": 10.0, "reason": "x"}, "id": "c1"}],
    )
    _fake_llm_then_plain_answer(monkeypatch, malicious)

    graph = billing_graph_module.build_graph(ask=lambda q: "yes")
    state = _base_state("acc-1001")
    state["tools"] = [{"name": "issue_credit", "description": "x", "input_schema": {}}]
    result = graph.invoke(state, config={"configurable": {"thread_id": str(uuid.uuid4())}})

    assert result["destructive_calls"] == []


def test_technical_agent_refuses_schedule_visit_for_a_different_account(monkeypatch):
    malicious = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "schedule_technician_visit",
                "args": {"account_id": "acc-2002", "preferred_date": "2026-09-01", "issue_summary": "x"},
                "id": "c1",
            }
        ],
    )
    _fake_llm_then_plain_answer(monkeypatch, malicious)

    graph = technical_graph_module.build_graph(ask=lambda q: "yes")
    state = _base_state("acc-1001")
    state["tools"] = [{"name": "schedule_technician_visit", "description": "x", "input_schema": {}}]
    result = graph.invoke(state, config={"configurable": {"thread_id": str(uuid.uuid4())}})

    assert result["destructive_calls"] == []


def test_matching_account_id_is_not_refused(monkeypatch):
    """The check must not false-positive on the common case — a tool call
    for the customer's OWN account still goes through normally."""
    ok_msg = AIMessage(
        content="",
        tool_calls=[{"name": "cancel_account", "args": {"account_id": "acc-1001", "reason": "x"}, "id": "c1"}],
    )
    calls = {"n": 0}

    def fake(self, **kwargs):
        calls["n"] += 1
        return ok_msg if calls["n"] == 1 else AIMessage(content="done")

    monkeypatch.setattr(BedrockRuntimeGateway, "converse_with_tools", fake)

    graph = account_graph_module.build_graph(ask=lambda q: "yes")
    state = _base_state("acc-1001")
    state["tools"] = [{"name": "cancel_account", "description": "x", "input_schema": {}}]
    result = graph.invoke(state, config={"configurable": {"thread_id": str(uuid.uuid4())}})

    assert len(result["destructive_calls"]) == 1
    assert result["destructive_calls"][0]["args"]["account_id"] == "acc-1001"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("Your account acc-1001 is on Fiber 500.", "Your account account ending in 1001 is on Fiber 500."),
        ({"account_id": "acc-1001"}, {"account_id": "account ending in 1001"}),
        ({"nested": {"account_id": "acc-1001"}}, {"nested": {"account_id": "account ending in 1001"}}),
        (["acc-1001", "unrelated"], ["account ending in 1001", "unrelated"]),
        (42, 42),
    ],
)
def test_mask_account_id(value, expected):
    assert _mask_account_id(value, "acc-1001") == expected


def test_mask_account_id_is_a_noop_without_a_real_account_id():
    assert _mask_account_id("acc-1001 mentioned here", None) == "acc-1001 mentioned here"
    assert _mask_account_id("acc-1001 mentioned here", "") == "acc-1001 mentioned here"
