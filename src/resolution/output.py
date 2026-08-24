from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ResolutionOutput(BaseModel):
    status: Literal["resolved", "escalated"]
    category: str
    specialist: str
    response: str
    collected_fields: dict
    attempt_count: int


class PendingHumanReview(BaseModel):
    """Returned instead of a ResolutionOutput when the graph paused on a
    human-in-the-loop interrupt (currently: the escalation hand-off).
    thread_id is what a later call must pass back — via
    escalation_review.service.submit_review_decision() — to resume this
    exact conversation from where it paused, not start a new one."""

    thread_id: str
    payload: dict
