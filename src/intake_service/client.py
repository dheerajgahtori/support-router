"""The interface Gateway forwards an authenticated request through — not
something any other caller reaches directly. classify()s the request,
then hands off to the Router (the outer orchestrator graph): same
authenticate-then-forward shape as Gateway's own handle(), one layer
down. Intake's job ends once it's forwarded; what comes back up the
chain is the Router's final ResolutionOutput — or, if the escalation
branch paused on a human-review interrupt, a PendingHumanReview carrying
the thread_id needed to resume it later — never an intermediate
classification the caller has to do anything else with.

TODO(production): this would be a real HTTP client (e.g. httpx) calling
Intake Service's actual network address, wrapped in retry-with-backoff and
a circuit breaker — a genuinely unhealthy Intake Service should stop being
hammered, not retried forever — plus a request-level timeout distinct from
the LLM call's own timeout inside Intake. Here it's a direct in-process
function call for demo simplicity: the request/response shapes in
models.py are already what an HTTP boundary would carry, so swapping this
for a real network call later changes this one function, not any caller.
"""

from __future__ import annotations

import uuid

from intake_service.models import IntakeRequest
from intake_service.service import classify
from orchestrator.graph import build_graph
from resolution.output import PendingHumanReview, ResolutionOutput


def call_intake(request: IntakeRequest) -> ResolutionOutput | PendingHumanReview:
    intake_response = classify(request)
    c = intake_response.classification
    print(f"  categories={c.categories} confidence={c.confidence:.2f} urgency={c.urgency} safety_flag={c.safety_flag}")

    print("\n> Orchestrator graph: invoking...")
    graph = build_graph()
    # A fresh thread_id per request — one customer message is one
    # conversation. Required once the graph has a checkpointer attached
    # (see orchestrator/graph.py): every completed node's state gets
    # persisted under this id, so a crash mid-graph could resume from the
    # last checkpoint via graph.invoke(None, config={...same thread_id})
    # instead of redoing already-completed LLM/tool calls from scratch.
    thread_id = str(uuid.uuid4())
    initial_state = {
        "token": request.token,
        "customer_message": request.customer_message,
        "caller_id": intake_response.caller_id,
        "account_id": intake_response.account_id,
        "classification": c,
        "in_flight": {},
        "specialist_results": [],
        "reversal_notes": [],
        "resolution": None,
    }
    result = graph.invoke(initial_state, config={"configurable": {"thread_id": thread_id}})
    if result.get("__interrupt__"):
        # The escalation branch paused on interrupt() — no resolution yet.
        # thread_id is the only way back into this exact conversation;
        # see escalation_review/service.py for how a human resumes it.
        return PendingHumanReview(thread_id=thread_id, payload=result["__interrupt__"][0].value)
    return result["resolution"]
