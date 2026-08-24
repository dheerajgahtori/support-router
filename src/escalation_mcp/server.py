"""The "server side" of the mocked escalation-mcp — owns the human-agent
ticket queue. Same separation as the other *_mcp servers: no LangChain
imports, no tool schemas, just business logic.

TODO(production): replace TICKETS with a real ticketing/paging system
(e.g. PagerDuty, Zendesk, an internal queue) — and this is the one MCP in
the project where the "notify a human" side effect is real and
irreversible in a way none of the others are (a credit can be reversed by
another credit; paging someone can't be un-paged), so it's the strongest
candidate for genuine at-least-once delivery guarantees in a real
deployment, not just a best-effort in-memory append.
"""

from __future__ import annotations

TICKETS: list[dict] = []


def create_ticket(category: str, urgency: str, safety_flag: bool, customer_message: str, summary: str) -> dict:
    ticket = {
        "ticket_id": f"esc-{len(TICKETS) + 1001}",
        "category": category,
        "urgency": urgency,
        "safety_flag": safety_flag,
        "customer_message": customer_message,
        "summary": summary,
        "status": "queued_for_human_agent",
    }
    TICKETS.append(ticket)
    return ticket
