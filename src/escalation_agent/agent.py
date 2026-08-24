"""Escalation Specialist — safety concerns, legal issues, multi-system
failures, or anything intake wasn't confident enough to route cleanly
(see router.py's confidence threshold). No investigation, no branching
decision — the action is always the same: draft a summary, create a
ticket, hand off to a human. So unlike billing_agent/technical_agent/
account_agent, there's deliberately no graph.py/state.py here — a
reason<->tool-dispatch subgraph would add nodes and edges around a
control flow that never actually branches, which is ceremony without
behavior. One quick converse_structured() call drafts a human-readable
summary; the ticket-creation call itself is deterministic, same
"don't spend an LLM call on something with only one possible outcome"
principle the deterministic pre-fetches in the other three agents use.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from bedrock.gateway import BedrockRuntimeGateway
from escalation_mcp.client import call_tool

SUMMARY_SYSTEM_PROMPT = (
    "You write concise handoff summaries for a human support agent picking up an "
    "escalated case. In 2-3 sentences, summarize what the customer needs and why "
    "this was escalated, so the human agent can act without re-reading everything."
)


class EscalationSummary(BaseModel):
    summary: str = Field(description="2-3 sentence handoff summary for the human agent.")


class EscalationResult:
    def __init__(self, response: str, ticket_id: str):
        self.response = response
        self.ticket_id = ticket_id


def handle(customer_message: str, category: str, urgency: str, safety_flag: bool) -> EscalationResult:
    gateway = BedrockRuntimeGateway()
    drafted = gateway.converse_structured(
        output_model=EscalationSummary,
        system=SUMMARY_SYSTEM_PROMPT,
        user_text=(
            f"Category: {category}\nUrgency: {urgency}\nSafety flag: {safety_flag}\n"
            f"Customer message: {customer_message}"
        ),
    )
    ticket = call_tool(
        "create_ticket",
        {
            "category": category,
            "urgency": urgency,
            "safety_flag": safety_flag,
            "customer_message": customer_message,
            "summary": drafted.summary,
        },
    )
    response = (
        f"This has been escalated to a human agent (ticket {ticket['ticket_id']}), who will follow up "
        f"shortly. Handoff summary: {drafted.summary}"
    )
    return EscalationResult(response=response, ticket_id=ticket["ticket_id"])
