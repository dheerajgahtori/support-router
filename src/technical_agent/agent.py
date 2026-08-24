"""Technical Specialist Agent — service outages, connectivity, equipment
troubleshooting. Mirrors billing_agent/agent.py's shape exactly: collect
required fields (plain bounded loop), then hand off to graph.py's
reason<->tool-dispatch subgraph. See billing_agent/agent.py's docstring
for the same TODOs and reasoning (field collection isn't a graph yet,
destructive confirmation still uses a blocking ask() callback, not a real
interrupt()).
"""

from __future__ import annotations

import uuid
from typing import Callable, Optional

from langchain_core.messages import HumanMessage
from pydantic import Field, create_model

from bedrock.gateway import BedrockRuntimeGateway
from technical_agent.graph import build_graph
from technical_mcp.client import call_tool, list_tools

SYSTEM_PROMPT = (
    "You are a technical support specialist for an internet/telecom provider. "
    "Handle service outages, connectivity problems, and equipment issues. "
    "The account's service status, area-outage check, and line diagnostic have "
    "all already been run for you — their results are in the system context "
    "below; use them directly, there's no need to run them again. If there's "
    "already a known outage affecting the account, tell the customer the cause "
    "and ETA instead of dispatching a technician for something already being "
    "fixed. Only call schedule_technician_visit once the diagnostic already "
    "provided actually indicates one is needed."
)

REQUIRED_FIELDS = ["account_id"]
FIELD_PROMPTS = {"account_id": "your account ID"}
MAX_FOLLOWUP_ROUNDS = 3


class TechnicalResult:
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
) -> TechnicalResult:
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
        return TechnicalResult(
            response=f"I still don't have {', '.join(missing)} after asking — escalating to a human agent.",
            collected_fields=collected,
            destructive_calls=[],
        )

    # Deterministic pre-fetch + existence check, before spending any
    # reasoning LLM call: account_id is fully known at this point (either
    # extracted from the message or seeded from the authenticated caller),
    # and all three read-only tools take only account_id — no judgment
    # involved in whether to call them, only whether the account exists.
    # check_service_status is the authoritative existence check (it errors
    # on an unknown account; check_area_outage never does, it just reports
    # "no active outage" for any account, known or not).
    service_status = call_tool("check_service_status", {"account_id": collected["account_id"]})
    if "error" in service_status:
        return TechnicalResult(
            response=(
                f"I couldn't find that — {service_status['error']}. Could you double-check the account "
                f"ID, or I can escalate this to a human agent."
            ),
            collected_fields=collected,
            destructive_calls=[],
        )
    area_outage = call_tool("check_area_outage", {"account_id": collected["account_id"]})
    line_diagnostic = call_tool("run_line_diagnostic", {"account_id": collected["account_id"]})

    # Folded into `collected` so it reaches the supervisor too, not just
    # the system prompt below — see billing_agent/agent.py's comment at
    # the equivalent spot for why this matters (a real bug found live:
    # the judge couldn't tell "verified via a real lookup" from
    # "asserted with no evidence" without this).
    collected["service_status"] = service_status
    collected["area_outage"] = area_outage
    collected["line_diagnostic"] = line_diagnostic

    system = (
        SYSTEM_PROMPT
        + f"\n\nInformation collected so far: {collected}"
        + f"\n\nService status (already checked): {service_status}"
        + f"\n\nArea outage check (already run): {area_outage}"
        + f"\n\nLine diagnostic (already run): {line_diagnostic}"
    )
    if supervisor_feedback:
        system += (
            f"\n\nYour previous response was rejected by the quality supervisor. "
            f"Feedback: {supervisor_feedback}\nRevise your approach accordingly."
        )

    # Same structural enforcement as billing_agent: these three are
    # excluded from what the LLM can call, not just told not to bother —
    # only the destructive tool remains bindable.
    prefetched = {"check_service_status", "check_area_outage", "run_line_diagnostic"}
    tools_for_llm = [t for t in list_tools() if t["name"] not in prefetched]

    reasoning_graph = build_graph(ask)
    # See billing_agent/agent.py's equivalent call for why this is a
    # fresh thread_id per attempt, not per conversation.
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

    return TechnicalResult(
        response=result["final_response"],
        collected_fields=collected,
        destructive_calls=result["destructive_calls"],
        groundedness_score=result.get("groundedness_score"),
    )
