"""Supervisor — deterministic checks first, cheapest and most
reproducible; the LLM judge only runs if those pass.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from bedrock import guardrails
from bedrock.gateway import BedrockRuntimeGateway
from intake_service.models import Category

# TODO(production): a single flat cap regardless of specialist, account
# tenure, or history is a blunt instrument — a real policy would vary this
# by risk signal. Deliberately simple here so the rule is easy to reason
# about and reliably demoable, same spirit as the other deterministic
# gates below.
MAX_CREDIT_AMOUNT = 100.0

SYSTEM_PROMPT = (
    "You are the quality-gate supervisor for a telecom support platform. "
    "Review a specialist's proposed response before it reaches the customer. "
    "Approve only if it directly addresses the request, is professional, and "
    "does not promise anything unverified. Reject with specific, actionable feedback.\n\n"
    "Separately: if the customer's underlying problem clearly belongs to a "
    "different specialist (billing, technical, or account) than the one "
    "handling it now, set suggested_specialist to that category. This should "
    "be rare — only when the problem itself is the wrong domain, not because "
    "the response just needs improvement. Leave it unset otherwise.\n\n"
    "The prompt may say this request is being handled by other specialists "
    "in parallel, each responsible only for their own part. When that's the "
    "case, 'directly addresses the request' means the part belonging to THIS "
    "specialist's domain — not the customer's entire multi-part message. A "
    "response that correctly declines the parts outside its own domain, and "
    "says those are being handled separately, is complete, not incomplete — "
    "do not reject it for failing to also solve the other specialists' parts."
)


class SupervisorVerdict(BaseModel):
    approved: bool
    feedback: str = Field(description="Actionable feedback if rejected, else empty.")
    reason: str
    suggested_specialist: Optional[Category] = Field(
        default=None,
        description=(
            "Set only if this problem clearly belongs to a different specialist than the one "
            "currently handling it — not for ordinary response-quality issues. Not yet acted on "
            "by any routing logic; captured here so the signal exists for a future extension."
        ),
    )


class Supervisor:
    """orchestrator/graph.py's supervisor_node creates its own instance per
    call — this class holds no shared state, so per-instance vs. shared
    makes no functional difference today, but keeps the door open for
    per-agent config (e.g. a stricter system prompt for a higher-risk
    specialist) without touching a shared
    singleton other agents also depend on.
    """

    def __init__(self):
        self._gateway = BedrockRuntimeGateway()

    def evaluate(
        self,
        customer_message: str,
        specialist_response: str,
        collected_fields: dict,
        required_fields: list[str],
        destructive_calls: list[dict],
        target_specialist: str,
        groundedness_score: Optional[float] = None,
        other_specialists: Optional[list[str]] = None,
    ) -> SupervisorVerdict:
        missing = [f for f in required_fields if not collected_fields.get(f)]
        if missing:
            return SupervisorVerdict(
                approved=False,
                feedback=f"Collect these required fields before responding: {', '.join(missing)}.",
                reason="required fields incomplete",
            )

        # Second deterministic gate, same reasoning as the fields check:
        # cheap, reproducible, no LLM call needed. groundedness_score is
        # None when bedrock couldn't reach knowledge-mcp (fails open there)
        # or when the specialist's final answer never went through
        # converse_with_tools at all (e.g. a destructive-tool wrapup
        # message, which is deterministic by construction) — in either
        # case there's nothing reliable to gate on, so this is skipped
        # rather than treated as a failure.
        if groundedness_score is not None and groundedness_score < guardrails.GROUNDEDNESS_THRESHOLD:
            return SupervisorVerdict(
                approved=False,
                feedback=(
                    f"Response isn't supported by retrieved policy/precedent (groundedness score "
                    f"{groundedness_score:.2f}, below {guardrails.GROUNDEDNESS_THRESHOLD}). "
                    "Ground the response in the retrieved context or say what's unverified."
                ),
                reason="groundedness below threshold",
            )

        # Destructive-confirmation gate intentionally omitted: the calling
        # agent (see billing_agent/agent.py) only ever adds to
        # destructive_calls after the customer has already confirmed —
        # that invariant is structurally guaranteed there, not re-checked
        # here. Re-add this gate if a future specialist doesn't enforce
        # confirmation the same way.

        # Third deterministic gate: a destructive action already executed
        # (e.g. issue_credit) but violates a hard policy limit gets
        # rejected here — no LLM call needed to know $650 > $100. This is
        # billing-specific for now (only issue_credit has an "amount");
        # the same pattern extends to technical/account's destructive
        # tools once they have comparable policy limits worth checking.
        # Whatever this returns, orchestrator/graph.py's supervisor_node
        # reverses every call in destructive_calls when approved=False —
        # not just for this reason, for ANY rejection reason (including
        # the LLM judge below) — a rejected response can't leave an
        # unreversed action behind just because the *response text* was
        # the problem rather than the action itself.
        for call in destructive_calls:
            if call["tool"] == "issue_credit":
                amount = call["args"].get("amount", 0)
                if amount > MAX_CREDIT_AMOUNT:
                    return SupervisorVerdict(
                        approved=False,
                        feedback=(
                            f"${amount} exceeds the ${MAX_CREDIT_AMOUNT} auto-approval limit for a single "
                            f"credit — this requires human review. The credit has been reversed; tell the "
                            f"customer it's being escalated rather than confirming it as final."
                        ),
                        reason=f"credit amount ${amount} exceeds ${MAX_CREDIT_AMOUNT} auto-approval limit",
                    )

        scope_note = (
            f" This request is also being handled by {', '.join(other_specialists)} in "
            f"parallel, each for their own part — you're only grading the {target_specialist} part."
            if other_specialists
            else ""
        )
        prompt = (
            f"This request is currently being handled by the {target_specialist} specialist.{scope_note}\n\n"
            f"Customer's request: {customer_message}\n\n"
            f"Specialist's proposed response:\n{specialist_response}\n\n"
            f"Fields collected: {collected_fields}"
        )
        return self._gateway.converse_structured(output_model=SupervisorVerdict, system=SYSTEM_PROMPT, user_text=prompt)
