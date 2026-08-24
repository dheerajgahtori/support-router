"""Outer graph state — what flows through intake -> router -> specialist
subgraph(s) -> supervisor -> resolution. Built incrementally.

Supports dispatching to more than one specialist in parallel (see
Classification.categories) — a message can genuinely be both a billing
request and an account request at once. That's why the in-flight,
per-attempt fields below (response, collected_fields, destructive_calls,
etc.) live nested under `in_flight`, keyed by specialist name, instead of
as flat top-level scalars the way they used to: once billing_node and
account_node can run in the SAME superstep, two nodes writing to the same
flat key is a real collision LangGraph refuses outright (verified live:
InvalidUpdateError, "Can receive only one value per step"), not something
a plain TypedDict field silently tolerates. `in_flight` and
`specialist_results` are the two fields that need a real reducer for that
reason — see their Annotated types below.
"""

from __future__ import annotations

import operator
from typing import Optional

from typing_extensions import Annotated, TypedDict

from intake_service.models import Classification
from resolution.output import ResolutionOutput
from supervisor.gate import SupervisorVerdict


class SpecialistAttempt(TypedDict):
    """One specialist's own in-progress attempt — everything its node and
    its dedicated supervisor need, and nothing another specialist's
    parallel attempt ever touches. Keyed by specialist name inside
    ConversationState.in_flight, never accessed by any specialist other
    than the one whose key it lives under.
    """

    response: Optional[str]
    collected_fields: dict
    required_fields: list[str]
    destructive_calls: list[dict]  # {"tool": str, "args": dict, "result": dict} for whatever
    # THIS attempt did — overwritten fresh each attempt, not accumulated (each
    # specialist call starts its own inner destructive_calls at [])
    groundedness_score: Optional[float]  # set by bedrock.gateway.converse_with_tools; None if not yet available
    supervisor_feedback: Optional[str]
    supervisor_verdict: Optional[SupervisorVerdict]  # this specialist's OWN latest verdict
    attempt_count: int
    terminal: bool  # True once this specialist has written its result into
    # specialist_results (approved, its own attempt cap, or a structural
    # supervisor failure) — route_after_<name>() checks this FIRST, not
    # attempt_count/verdict.approved directly. Needed specifically because
    # a structural-failure-forced rejection deliberately does NOT
    # increment attempt_count (retrying the same provider outage burns a
    # call for nothing) — without this flag the router would misread that
    # as "rejected but still under cap" and loop back into the same
    # failure. Found live: the first version of this file didn't have it
    # and a forced-rejection test caught the router retrying anyway.


def merge_in_flight(current: dict[str, SpecialistAttempt], update: dict[str, SpecialistAttempt]) -> dict:
    """Reducer for `in_flight` — a shallow merge keyed by specialist name.
    Each specialist's nodes only ever return an update for their OWN key
    (e.g. {"billing": {...}}), so shallow-merging is exactly right: when
    billing and account both update in the same superstep, both keys land
    in the result instead of one overwriting the other; when billing
    retries in a LATER superstep, its updated key replaces only its own
    entry, leaving account's untouched. Verified live with a real
    StateGraph before relying on it here — LangGraph doesn't merge
    concurrent writes to a plain (non-Annotated) key at all, it raises.
    """
    return {**current, **update}


class ConversationState(TypedDict):
    token: str  # Gateway-issued; Gateway itself stays outside the graph
    customer_message: str
    caller_id: Optional[str]
    # TODO(production): stored in plain text for the demo. A real
    # deployment should encrypt this at rest (and in the checkpointer's
    # persisted state — see orchestrator/graph.py's SqliteSaver) the same
    # way any other PII would be; kept plain here to keep the demo's data
    # flow easy to read straight out of a JSON dump. What actually
    # protects the customer today is that this raw value never reaches
    # them unmasked — see resolution_node's masking pass.
    account_id: Optional[str]
    classification: Optional[Classification]  # 1 or more specialists actually get dispatched — see
    # classification.categories — but which ones isn't tracked as a separate state field:
    # route_after_intake() decides it from classification alone, and resolution_node reads it back
    # from specialist_results itself (whichever specialists actually contributed), so a redundant
    # target_specialists field would just be a second, easy-to-desync copy of the same fact.

    in_flight: Annotated[dict[str, SpecialistAttempt], merge_in_flight]  # keyed by specialist name

    # Every specialist's OWN dedicated supervisor writes its terminal
    # result here exactly once, when ITS OWN retry loop reaches approved
    # or its own attempt cap — never mid-loop. operator.add concatenates
    # each specialist's single-item contribution; resolution_node (built
    # with defer=True, see orchestrator/graph.py) only runs once every
    # target_specialist has contributed, however many retries each took.
    specialist_results: Annotated[list[ResolutionOutput], operator.add]

    # Any rejected attempt's reversal notes, from any specialist's
    # supervisor — genuinely multi-writer now (two specialists' rejections
    # could land in the same superstep), so this needs operator.add rather
    # than the manual list(...) + [...] accumulation an earlier, single-
    # specialist version of this file used.
    reversal_notes: Annotated[list[str], operator.add]

    resolution: Optional[ResolutionOutput]
