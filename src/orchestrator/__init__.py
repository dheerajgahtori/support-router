"""Orchestrator App — the router. Specialist agents (billing_agent/, ...),
supervisor/, and resolution/ each live as their own top-level modules now,
not nested here — only genuinely orchestration-level logic (dispatch by
category, no LLM call) stays in this package. Separate deployable from
Gateway and Intake Service in Approach A; see gateway/ and
intake_service/ for those.
"""
