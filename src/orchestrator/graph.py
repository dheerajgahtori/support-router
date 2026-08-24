"""The LangGraph-based orchestrator — the "Orchestrator App" from
Approach A. Intake (like Gateway) sits outside this graph entirely and is
called before it: the graph's initial state already carries the
classification, same as it already carries the Gateway-issued token.

Current shape: START fans out — via route_after_intake — to however many
of billing/technical/account/escalation intake's Classification.categories
actually lists (almost always one; more than one only on a genuinely
dual-intent message — see orchestrator/state.py's docstring for why
running specialists in parallel required real reducers, not just a list
field). Each
specialist has its OWN dedicated supervisor node (make_supervisor_node
below) and its OWN retry loop, closed over that specialist's name — two
specialists in flight never share a routing decision or a state key.
Each specialist's supervisor writes its OWN terminal ResolutionOutput
into the reducer-accumulated specialist_results the moment its own loop
finishes (approved or its own attempt cap) — never mid-retry.
resolution_node is registered with defer=True so it only runs once every
target specialist has reached its own terminal outcome, however many
retries each took (verified live before relying on it: without defer,
LangGraph fires a shared downstream node once per arriving branch, not
once after all of them — a real trap for this exact fan-in shape).

Node implementations for the specialist's OWN reasoning still live one
per agent module (billing_agent/node.py, technical_agent/node.py,
account_agent/node.py, escalation_agent/node.py) — billing/technical/
account share a node-building factory (agent_common/) since they're all
the same one-attempt-in/one-draft-out shape; escalation's node is
hand-written since it has no reasoning loop to retry. Routing *decisions*
stay in router.py — pure, independently testable, no LLM/agent calls.

Escalation's supervisor is the one exception to "every specialist's
quality gate is an LLM judge": when the classification carries a real
safety_flag, make_supervisor_node's escalation branch pauses on
interrupt() for a human to approve/edit/reject the drafted hand-off
before it goes out — see that branch's own comment for how, and
escalation_review/service.py for how a human actually resumes it. A
low-confidence-only escalation (no safety_flag) still auto-approves in
one call, same as before this existed.
"""

from __future__ import annotations

import sqlite3

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from account_agent.node import node as account_node
from bedrock.errors import BedrockError
from billing_agent.node import node as billing_node
from escalation_agent.node import node as escalation_node
from intake_service.models import Classification
from orchestrator.router import MAX_ATTEMPTS, make_route_after_supervisor, route_after_intake
from orchestrator.state import ConversationState
from orchestrator.trace import tracer
from resolution.output import ResolutionOutput
from supervisor.gate import Supervisor, SupervisorVerdict
from technical_agent.node import node as technical_node


def _reverse_issue_credit(call: dict, reason: str) -> str:
    from billing_mcp.client import call_tool

    args = call["args"]
    call_tool(
        "reverse_credit",
        {"account_id": args["account_id"], "amount": args["amount"], "reason": f"reversed — rejected: {reason}"},
    )
    return f"The ${args['amount']} credit to {args['account_id']} has been reversed. Reason: {reason}"


# (specialist, tool_name) -> a function that reverses that specific
# destructive call and returns a customer-facing note about it. Only
# billing/issue_credit is wired up — technical's schedule_technician_visit
# (cancel the ticket) and account's change_plan/cancel_account (revert to
# the prior state, which change_plan's own result already captures as
# old_plan) are the same pattern, not yet built.
_REVERSAL_HANDLERS = {
    ("billing", "issue_credit"): _reverse_issue_credit,
}


def _reverse_destructive_calls(specialist: str, destructive_calls: list[dict], reason: str) -> list[str]:
    """Called on ANY rejected verdict for this specialist, not just the
    ones caused by a policy-limit check — a destructive action that
    already executed can't be allowed to stand just because the
    *response text* was the problem. Reverses every destructive call this
    attempt made that has a known reversal handler; calls with no handler
    (not yet built for that specialist/tool) are silently skipped — a
    real gap, not invisible, since destructive_calls is still in the
    resolution's audit trail either way.
    """
    notes = []
    for call in destructive_calls:
        handler = _REVERSAL_HANDLERS.get((specialist, call["tool"]))
        if handler:
            notes.append(handler(call, reason))
    return notes


def make_supervisor_node(specialist: str):
    """Factory: one dedicated supervisor node per specialist, closed over
    its name — so two specialists running in parallel never share a
    routing decision, never read or write each other's
    state["in_flight"] entry, and each writes exactly one entry into the
    reducer-accumulated specialist_results, only when ITS OWN retry loop
    reaches a terminal outcome (approved, its own attempt cap, or a
    structural failure) — never mid-loop.
    """

    def supervisor_node(state: ConversationState) -> dict:
        attempt = state["in_flight"][specialist]

        if specialist == "escalation":
            # route_after_intake forces escalation for two different
            # reasons — a real safety_flag, or plain low confidence — and
            # they don't deserve the same treatment. Low confidence just
            # means "the model wasn't sure," not that anything risky is
            # being said; pausing a human for that would burn their
            # attention on cases that don't need it. safety_flag is the
            # one signal that actually warrants a human looking at the
            # drafted response before it goes out — that's the only case
            # that pauses below.
            if state["classification"].safety_flag:
                # interrupt() pauses execution right here and persists
                # state via the checkpointer; graph.invoke() returns
                # immediately with a "__interrupt__" key instead of a
                # resolution (see gateway/service.py and
                # escalation_review/service.py for the two call shapes
                # this creates). Verified directly, not assumed: a
                # parallel sibling specialist branch still runs to
                # completion in this same invoke() call — only THIS
                # branch pauses — and resolution_node (defer=True)
                # correctly waits for the resumed branch too. See
                # verify_interrupt.py in this session's scratchpad.
                #
                # On resume, this node re-executes from the top —
                # everything above this line runs again — so nothing
                # destructive or side-effecting belongs before the
                # interrupt() call in this branch. There is none today.
                human_decision = interrupt(
                    {
                        "drafted_response": attempt["response"],
                        "customer_message": state["customer_message"],
                        "collected_fields": attempt["collected_fields"],
                    }
                )
                approved = human_decision["action"] == "approve"
                verdict = SupervisorVerdict(
                    approved=approved,
                    feedback=human_decision.get("reason") or "",
                    reason=f"human {human_decision['action']}",
                )
                tracer.record("node", "supervisor_escalation", f"human {human_decision['action']}")
                response = human_decision.get("edited_response") or attempt["response"]
            else:
                # No safety concern — just a low-confidence hand-off.
                # Auto-approved, same as before: spending a human's
                # attention here wouldn't change anything, and a rejected
                # escalation could in principle loop back to itself and
                # never terminate.
                verdict = SupervisorVerdict(
                    approved=True, feedback="", reason="low-confidence hand-off, no safety concern — auto-approved"
                )
                tracer.record("node", "supervisor_escalation", "auto-approved: no safety concern")
                response = attempt["response"]

            result = ResolutionOutput(
                status="resolved" if verdict.approved else "escalated",
                category=specialist,
                specialist=specialist,
                response=response,
                collected_fields=attempt["collected_fields"],
                attempt_count=attempt["attempt_count"],
            )
            return {
                "in_flight": {specialist: {**attempt, "supervisor_verdict": verdict, "terminal": True}},
                "specialist_results": [result],
            }

        # Escalation is forced-alone (route_after_intake overrides the
        # whole list the moment safety_flag/low-confidence fires), so
        # reaching this non-escalation branch at all guarantees no
        # override happened — classification.categories (deduped) is the
        # accurate, complete dispatch list, safe to derive "who else is
        # handling this" from directly, no separate state field needed.
        other_specialists = [
            c for c in dict.fromkeys(state["classification"].categories) if c != specialist
        ]

        supervisor = Supervisor()  # this node's own instance, not shared across nodes
        try:
            verdict = supervisor.evaluate(
                customer_message=state["customer_message"],
                specialist_response=attempt["response"],
                collected_fields=attempt["collected_fields"],
                required_fields=attempt["required_fields"],
                destructive_calls=attempt["destructive_calls"],
                target_specialist=specialist,
                groundedness_score=attempt.get("groundedness_score"),
                other_specialists=other_specialists,
            )
        except BedrockError as exc:
            # Fail safe, not fail silent and not fail loud: the quality gate
            # itself couldn't run (provider outage, a guardrail intervention
            # on the judge's own call). Don't default to approved — that
            # would let a broken judge rubber-stamp anything — and don't
            # retry, since retrying the same failure just burns another call
            # for nothing. Force this specialist straight to a terminal,
            # escalated state instead, same "never guess when unsure"
            # principle intake already uses for low confidence. A
            # destructive action still gets reversed here too — the judge
            # failing to run is not a reason to leave one standing.
            reversal_notes = _reverse_destructive_calls(
                specialist, attempt["destructive_calls"], f"supervisor check failed: {exc}"
            )
            verdict = SupervisorVerdict(approved=False, feedback="", reason=f"supervisor check failed: {exc}")
            tracer.record("node", f"supervisor_{specialist}", f"forced rejection — supervisor check failed: {exc}")
            result = ResolutionOutput(
                status="escalated",
                category=specialist,
                specialist=specialist,
                response=f"{attempt['response']} [Escalated due to a system error: {exc}]",
                collected_fields=attempt["collected_fields"],
                attempt_count=attempt["attempt_count"],
            )
            return {
                "in_flight": {specialist: {**attempt, "supervisor_verdict": verdict, "terminal": True}},
                "specialist_results": [result],
                "reversal_notes": reversal_notes,
            }

        tracer.record(
            "node", f"supervisor_{specialist}", f"{'approved' if verdict.approved else 'rejected'}: {verdict.reason}"
        )

        if verdict.approved:
            result = ResolutionOutput(
                status="resolved",
                category=specialist,
                specialist=specialist,
                response=attempt["response"],
                collected_fields=attempt["collected_fields"],
                attempt_count=attempt["attempt_count"],
            )
            return {
                "in_flight": {specialist: {**attempt, "supervisor_verdict": verdict, "terminal": True}},
                "specialist_results": [result],
            }

        # Rejected — reverse whatever THIS attempt already did, same rule
        # regardless of why it was rejected (see supervisor/gate.py's own
        # comment on the credit-cap gate for the full reasoning).
        reversal_notes = _reverse_destructive_calls(specialist, attempt["destructive_calls"], verdict.reason)
        new_attempt_count = attempt["attempt_count"] + 1

        if new_attempt_count >= MAX_ATTEMPTS:
            result = ResolutionOutput(
                status="escalated",
                category=specialist,
                specialist=specialist,
                response=attempt["response"],
                collected_fields=attempt["collected_fields"],
                attempt_count=new_attempt_count,
            )
            return {
                "in_flight": {
                    specialist: {
                        **attempt,
                        "supervisor_verdict": verdict,
                        "attempt_count": new_attempt_count,
                        "terminal": True,
                    }
                },
                "specialist_results": [result],
                "reversal_notes": reversal_notes,
            }

        return {
            "in_flight": {
                specialist: {
                    **attempt,
                    "supervisor_verdict": verdict,
                    "attempt_count": new_attempt_count,
                    "supervisor_feedback": verdict.feedback,
                    "terminal": False,
                }
            },
            "reversal_notes": reversal_notes,
        }

    return supervisor_node


def _mask_account_id(value, real_account_id: str):
    """Replaces every occurrence of the real account_id with a masked
    form, recursively through strings/dicts/lists — applied once here,
    at the very end of resolution_node, rather than upstream in each
    specialist's own response text or the reversal-note strings (see
    orchestrator/graph.py's _reverse_issue_credit) or the destructive-
    tool wrapup messages (see billing_agent/graph.py, technical_agent/
    graph.py). One choke point that every customer-facing field passes
    through is easier to trust than remembering to mask at every place
    account_id might get written into text — and it's the one spot that
    already sees both the fully-assembled response string and
    collected_fields together, for every specialist and the joined
    multi-specialist case alike.

    Safe to run unconditionally now that dispatch_tools_node in each
    specialist's reasoning subgraph refuses any tool call whose own
    account_id doesn't match state["account_id"] — the only account_id
    that can ever appear in a terminal result is the authenticated one.
    """
    if not real_account_id:
        return value
    masked = f"account ending in {real_account_id[-4:]}"
    if isinstance(value, str):
        return value.replace(real_account_id, masked)
    if isinstance(value, dict):
        return {k: _mask_account_id(v, real_account_id) for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_account_id(v, real_account_id) for v in value]
    return value


def resolution_node(state: ConversationState) -> dict:
    """Registered with defer=True in build_graph() — only runs once every
    target specialist has reached its own terminal outcome. Joins each
    specialist's individually-graded ResolutionOutput into one
    customer-facing response; the single-specialist case (still the
    overwhelming majority of requests) passes its one result through
    essentially unchanged, so this doesn't add complexity to the common
    path — only a genuinely dual-intent message ever reaches the join
    branch below.
    """
    # Sorted, not left in arrival order — two parallel branches can finish
    # in either order depending on which superstep happens to process
    # first, and the customer-facing response shouldn't be non-
    # deterministic about which specialist's answer appears first.
    results = sorted(state["specialist_results"], key=lambda r: r.specialist)
    reversal_text = "\n\n".join(state.get("reversal_notes") or [])

    if len(results) == 1:
        r = results[0]
        response = r.response + (f"\n\n{reversal_text}" if reversal_text else "")
        resolution = r.model_copy(update={"response": response})
        tracer.record("node", "resolution", f"status={resolution.status} after {resolution.attempt_count} attempt(s)")
    else:
        status = "resolved" if all(r.status == "resolved" for r in results) else "escalated"
        response = "\n\n".join(f"**{r.specialist.title()}:**\n{r.response}" for r in results)
        if reversal_text:
            response += f"\n\n{reversal_text}"
        resolution = ResolutionOutput(
            status=status,
            category="+".join(r.category for r in results),
            specialist="+".join(r.specialist for r in results),
            response=response,
            collected_fields={r.specialist: r.collected_fields for r in results},
            attempt_count=max(r.attempt_count for r in results),
        )
        tracer.record(
            "node",
            "resolution",
            f"joined {len(results)} specialist results -> status={status} ({resolution.specialist})",
        )

    account_id = state.get("account_id")
    resolution = resolution.model_copy(
        update={
            "response": _mask_account_id(resolution.response, account_id),
            "collected_fields": _mask_account_id(resolution.collected_fields, account_id),
        }
    )
    return {"resolution": resolution}


# The single source of truth for every specialist: which category maps to
# which node, and which function actually runs there. Node registration,
# the supervisor edges, and the fan-out path map are all derived from
# this one dict below — adding a specialist is one entry here plus its
# own agent module, nothing else in this file changes.
SPECIALIST_HANDLERS = {
    "billing": billing_node,
    "technical": technical_node,
    "account": account_node,
    "escalation": escalation_node,
}

# File-backed, not in-memory: the escalation hand-off now pauses on a
# real interrupt() (see make_supervisor_node's escalation branch below),
# possibly for as long as a human takes to act on it — an in-memory
# checkpointer would lose that paused state on the next process restart,
# stranding the conversation. Verified directly (not assumed) that a
# single SqliteSaver built once here, not inside a `with` block, is safe
# to reuse across many later build_graph() calls/thread_ids — see
# verify_sqlite_checkpointer.py in this session's scratchpad.
#
# The custom serde below isn't optional cleanup — without it, persisting
# state to disk hits the default serializer's fallback path for any
# pydantic type it doesn't recognize (Classification, ResolutionOutput,
# SupervisorVerdict all flow through ConversationState) and logs "will be
# blocked in a future version" on every request. Explicitly allow-listing
# these three, found live on the first real interrupt/resume run, is what
# InMemorySaver never had to deal with — it kept live Python objects, never
# serialized anything.
_conn = sqlite3.connect("support_router.db", check_same_thread=False)
_serde = JsonPlusSerializer(allowed_msgpack_modules=[Classification, ResolutionOutput, SupervisorVerdict])
_checkpointer = SqliteSaver(_conn, serde=_serde)
_checkpointer.setup()


def build_graph():
    builder = StateGraph(ConversationState)

    for name, node_fn in SPECIALIST_HANDLERS.items():
        supervisor_name = f"supervisor_{name}"
        builder.add_node(name, node_fn)
        builder.add_node(supervisor_name, make_supervisor_node(name))
        builder.add_edge(name, supervisor_name)
        builder.add_conditional_edges(
            supervisor_name, make_route_after_supervisor(name), {"resolution": "resolution", name: name}
        )

    # defer=True: wait for every specialist branch to reach its own
    # terminal outcome before running this — verified live first (see
    # this file's docstring): without it, LangGraph fires a shared
    # downstream node once per arriving branch, not once after all of
    # them, so resolution_node would run prematurely on whichever
    # specialist finishes first.
    builder.add_node("resolution", resolution_node, defer=True)

    path_map = {name: name for name in SPECIALIST_HANDLERS}
    builder.add_conditional_edges(START, route_after_intake, path_map)
    builder.add_edge("resolution", END)

    return builder.compile(checkpointer=_checkpointer)
