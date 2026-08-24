"""The one surface a human uses to see and act on paused escalations.
Nothing else in the system reaches into orchestrator/graph.py's
checkpointer directly — this module is the sole caller of
build_graph()/get_state()/Command(resume=...) outside the graph's own
request path (intake_service/client.py). Verified directly, not assumed:
list_pending_reviews()'s enumeration approach — walking every thread the
checkpointer has ever seen, then checking snapshot.next per thread to
tell "still paused" from "already resumed" — against a real
interrupt/resume sequence. See verify_list_pending.py in this session's
scratchpad.
"""

from __future__ import annotations

from langgraph.types import Command

from orchestrator.graph import build_graph
from resolution.output import PendingHumanReview, ResolutionOutput


def list_pending_reviews() -> list[PendingHumanReview]:
    """Every thread currently paused on a human-review interrupt. Safe to
    call repeatedly — a thread drops out of this list the moment
    submit_review_decision() resumes it, since snapshot.next goes empty."""
    graph = build_graph()
    checkpointer = graph.checkpointer

    thread_ids = {tup.config["configurable"]["thread_id"] for tup in checkpointer.list(None)}

    pending = []
    for thread_id in thread_ids:
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.next:
            continue  # already resumed, or never paused — nothing to review
        for task in snapshot.tasks:
            for i in task.interrupts:
                pending.append(PendingHumanReview(thread_id=thread_id, payload=i.value))
    return pending


def submit_review_decision(
    thread_id: str, action: str, edited_response: str | None = None, reason: str | None = None
) -> ResolutionOutput:
    """A human's decision on ONE paused escalation. Resumes that exact
    conversation from where make_supervisor_node's escalation branch
    paused it — action must be "approve" or "reject"; edited_response
    overrides the drafted response verbatim when the human corrects it,
    reason is only used to explain a rejection."""
    graph = build_graph()
    result = graph.invoke(
        Command(resume={"action": action, "edited_response": edited_response, "reason": reason}),
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["resolution"]
