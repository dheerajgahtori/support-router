"""Billing Specialist Agent — the real work: collect required fields,
then hand off to graph.py's reason<->tool-dispatch subgraph, then ask for
confirmation before a destructive action (handled inside that subgraph).

TODO(production): field collection below is still a plain bounded loop,
not a graph — no per-question checkpointing. The reasoning/tool-dispatch
part *is* a real LangGraph subgraph now (see graph.py); field collection
wasn't in scope for that change and stays as-is. Destructive confirmation
uses a direct `ask()` callback (defaults to terminal input()) since
there's no graph interrupt() mechanism wired up yet — a real
implementation would use LangGraph's interrupt()/Command(resume=...)
instead. See client.py for why that callback is also a real blocker to
this becoming an actual separate service, not just a code-organization
detail.

Talks to billing_mcp.client directly — no LangChain @tool wrapper layer
(billing_agent/tools.py used to exist for that and was removed: it just
re-declared schemas and re-implemented dispatch billing_mcp.client already
had).
"""

from __future__ import annotations

import uuid
from typing import Callable, Optional

from langchain_core.messages import HumanMessage
from pydantic import Field, create_model

from bedrock.gateway import BedrockRuntimeGateway
from billing_agent.graph import build_graph
from billing_mcp.client import call_tool, list_tools

SYSTEM_PROMPT = (
    "You are a billing support specialist for an internet/telecom provider. "
    "Handle billing disputes, duplicate charges, credits, and payment issues. "
    "The invoice has already been looked up for you — its details are in the "
    "system context below; use them directly, there's no need to look it up "
    "again. Use calculate_refund to determine refund eligibility before "
    "proposing a resolution. Never call issue_credit without first calling "
    "calculate_refund and confirming eligibility. Be concrete about amounts."
)

REQUIRED_FIELDS = ["account_id", "invoice_id"]
FIELD_PROMPTS = {"account_id": "your account ID", "invoice_id": "the invoice or charge number in question"}
MAX_FOLLOWUP_ROUNDS = 3


class BillingResult:
    def __init__(
        self,
        response: str,
        collected_fields: dict,
        destructive_calls: list[str],
        groundedness_score: Optional[float] = None,
    ):
        self.response = response
        self.collected_fields = collected_fields
        self.destructive_calls = destructive_calls
        self.groundedness_score = groundedness_score


def _missing(collected: dict) -> list[str]:
    return [f for f in REQUIRED_FIELDS if not collected.get(f)]


def _extract_fields(gateway: BedrockRuntimeGateway, missing: list[str], text: str) -> dict:
    fields = {f: (Optional[str], Field(default=None)) for f in missing}
    extraction_model = create_model("Extraction", **fields)
    result = gateway.converse_structured(
        output_model=extraction_model,
        system="Extract the requested fields from the customer's text if present. Leave a field null if it isn't mentioned.",
        user_text=text,
    )
    return {k: v for k, v in result.model_dump().items() if v}


def handle(
    customer_message: str,
    ask: Callable[[str], str] = input,
    supervisor_feedback: Optional[str] = None,
    collected_fields: Optional[dict] = None,
) -> BillingResult:
    """`collected_fields` seeds fields already known from a prior attempt
    (e.g. the outer graph's retry loop calling this again with
    supervisor_feedback set) — without it, every retry would re-run field
    extraction and re-ask the customer questions they already answered."""
    gateway = BedrockRuntimeGateway()
    collected: dict = dict(collected_fields or {})

    missing = _missing(collected)
    if missing:
        collected.update(_extract_fields(gateway, missing, customer_message))
        missing = _missing(collected)

    for _ in range(MAX_FOLLOWUP_ROUNDS):
        if not missing:
            break
        question = f"To help with that, could you share {', '.join(FIELD_PROMPTS[f] for f in missing)}? "
        answer = ask(question)
        collected.update(_extract_fields(gateway, missing, answer))
        missing = _missing(collected)

    if missing:
        return BillingResult(
            response=f"I still don't have {', '.join(missing)} after asking — escalating to a human agent.",
            collected_fields=collected,
            destructive_calls=[],
        )

    # Deterministic pre-fetch + existence check, before spending any
    # reasoning LLM call: invoice_id is fully known at this point (either
    # from the message or a follow-up answer), so there's no judgment
    # involved in whether to look it up — only whether it exists. A bad
    # invoice_id fails here for free; a real one gets fed to the LLM as
    # already-verified context instead of something it has to remember to
    # go fetch itself (a real failure mode seen live: responses asserting
    # invoice details as fact without ever having called lookup_invoice).
    invoice_lookup = call_tool("lookup_invoice", {"invoice_id": collected["invoice_id"]})
    if "error" in invoice_lookup:
        return BillingResult(
            response=(
                f"I couldn't find that — {invoice_lookup['error']}. Could you double-check the invoice "
                f"number, or I can escalate this to a human agent."
            ),
            collected_fields=collected,
            destructive_calls=[],
        )

    # Folded into `collected` (not just the system prompt below) so it
    # reaches the supervisor too — collected_fields is the only channel
    # Supervisor.evaluate() sees beyond the response text itself. Found
    # live: without this, the judge had no way to tell "verified via a
    # real lookup" from "asserted with no evidence" and was rejecting
    # completely accurate responses for looking unverifiable, twice, on
    # every single request — not an LLM being strict, a real visibility
    # gap in how the pre-fetch above actually reaches the judge.
    collected["invoice_details"] = invoice_lookup

    system = (
        SYSTEM_PROMPT
        + f"\n\nInformation collected so far: {collected}"
        + f"\n\nInvoice details (already looked up, verified to exist): {invoice_lookup}"
    )
    if supervisor_feedback:
        system += (
            f"\n\nYour previous response was rejected by the quality supervisor. "
            f"Feedback: {supervisor_feedback}\nRevise your approach accordingly."
        )

    # lookup_invoice excluded from what the LLM can call — not just told
    # not to bother (a prompt instruction), actually removed from the
    # bound tool list, so it structurally can't re-call something already
    # resolved deterministically above.
    tools_for_llm = [t for t in list_tools() if t["name"] != "lookup_invoice"]

    reasoning_graph = build_graph(ask)
    # Fresh thread_id per attempt, not per conversation — each supervisor
    # retry already starts this subgraph from scratch (see the module
    # docstring), so there's nothing from a prior attempt worth resuming
    # into. This only protects THIS attempt's own reason<->dispatch_tools
    # rounds from a mid-loop crash.
    result = reasoning_graph.invoke(
        {
            "system": system,
            "messages": [HumanMessage(customer_message)],
            "tools": tools_for_llm,
            "destructive_calls": [],
            "tool_round": 0,
            "final_response": None,
            "groundedness_score": None,
            "groundedness_sources": [],
            # The trusted value, not whatever the LLM's own tool calls
            # might later claim -- collected["account_id"] was seeded
            # from the authenticated caller's token (agent_common's node
            # factory) and never overwritten by text extraction, since
            # extraction only fills fields that are still missing.
            "authenticated_account_id": collected["account_id"],
        },
        config={"configurable": {"thread_id": str(uuid.uuid4())}},
    )

    return BillingResult(
        response=result["final_response"],
        collected_fields=collected,
        destructive_calls=result["destructive_calls"],
        groundedness_score=result.get("groundedness_score"),
    )
