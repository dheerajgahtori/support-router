from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Category = Literal["billing", "technical", "account", "escalation"]


class Classification(BaseModel):
    """Intake's structured read of a customer message. categories[0] is
    the primary/most-central category — call sites that only ever cared
    about "the" category (escalation's handoff, trace lines, low-
    confidence gating) read that; orchestrator/router.py's
    route_after_intake dispatches to every entry in the list."""

    categories: list[Category] = Field(
        min_length=1,
        description=(
            "Every category this message genuinely touches, in order of how central they are to "
            "the request. Almost always exactly one — only include more than one when the "
            "message contains genuinely distinct requests belonging to different categories "
            "(e.g. a billing question AND an account question in the same message), all of which "
            "get dispatched and handled in parallel. An ambiguous or vague message is not "
            "multiple requests, it's one low-confidence one — do not pad this list as a hedge."
        ),
    )
    intent_summary: str = Field(description="One-sentence summary of what the customer wants.")
    confidence: float = Field(ge=0.0, le=1.0)
    urgency: Literal["low", "medium", "high"]
    safety_flag: bool = Field(
        description="True for safety, legal, or multi-system-failure signals — forces escalation."
    )
    reasoning: str = Field(description="Short justification for the category and confidence.")


class IntakeRequest(BaseModel):
    token: str = Field(description="Signed identity token issued by the Gateway.")
    customer_message: str


class IntakeResponse(BaseModel):
    classification: Classification
    caller_id: str
    account_id: str
