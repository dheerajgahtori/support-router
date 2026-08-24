"""Deterministic routing decisions for the outer graph — pure functions,
no LLM calls, independently testable without the graph. route() decides
where intake's classification sends a request; route_after_intake fans
out to every specialist a message actually needs — however many entries
Classification.categories lists, almost always one, occasionally more
(see orchestrator/state.py's docstring for why that requires the graph's
in_flight/specialist_results fields to carry real reducers).
make_route_after_supervisor builds one retry-routing function per
specialist, closed over its name, so two specialists' retry loops never
share a routing decision.

route() itself stays pure/side-effect-free (it's the one tested directly
with plain args in test_orchestrator_graph.py). The state-adapters below
already take `state` and are the layer actually wired into the graph via
add_conditional_edges — that's where the trace record() calls sit, since
they're the functions that know *why* a decision was made, not just what
it was (see orchestrator/trace.py).
"""

from __future__ import annotations

from orchestrator.state import ConversationState
from orchestrator.trace import tracer

CONFIDENCE_THRESHOLD = 0.6
MAX_ATTEMPTS = 2


def route(category: str, confidence: float, safety_flag: bool) -> str:
    if safety_flag or confidence < CONFIDENCE_THRESHOLD:
        return "escalation"
    return category


def route_after_intake(state: ConversationState) -> list[str]:
    """Returns the list of specialist node names to fan out to — however
    many entries Classification.categories lists (almost always one). A
    safety_flag or low-confidence classification still forces
    escalation-ONLY, overriding the whole list — a safety concern never
    gets split "half escalation, half billing"."""
    c = state["classification"]
    primary = route(c.categories[0], c.confidence, c.safety_flag)

    if primary == "escalation":
        reason = f"forced to escalation — safety_flag={c.safety_flag}, confidence={c.confidence:.2f} < {CONFIDENCE_THRESHOLD}"
        tracer.record("route", "escalation", reason)
        return ["escalation"]

    # Dedupe while preserving order — the model could in principle repeat
    # a category, and "billing, billing" isn't two specialists.
    targets = list(dict.fromkeys(c.categories))

    reason = f"categories={targets} confidence={c.confidence:.2f} safety_flag={c.safety_flag}"
    if len(targets) > 1:
        reason += " — dispatching to all in parallel"
    tracer.record("route", "+".join(targets), reason)
    return targets


def make_route_after_supervisor(specialist: str):
    """Factory: one dedicated retry-routing function per specialist,
    reading and looping back to ONLY that specialist's own
    state["in_flight"][specialist] entry. orchestrator/graph.py registers
    one of these per specialist (route_after_billing, route_after_account,
    ...) via a distinct conditional edge on that specialist's own
    dedicated supervisor node — never a shared routing decision two
    specialists could collide on.
    """

    def route_after_supervisor(state: ConversationState) -> str:
        attempt = state["in_flight"][specialist]
        verdict = attempt["supervisor_verdict"]

        # terminal (not attempt_count/verdict.approved directly) is the
        # source of truth — supervisor_node already decided approved, cap
        # reached, AND structural-failure-forced-rejection all count as
        # terminal, and only it knows which. attempt_count alone would
        # misread a structural failure (deliberately not incremented) as
        # "still under cap" and retry the same failure.
        if attempt.get("terminal"):
            tracer.record("route", "resolution", f"[{specialist}] terminal: {verdict.reason}")
            return "resolution"
        tracer.record(
            "route",
            specialist,
            f"[{specialist}] rejected, retrying (attempt {attempt['attempt_count']}/{MAX_ATTEMPTS}): {verdict.reason}",
        )
        return specialist  # loop back to this same specialist, with feedback set

    return route_after_supervisor
