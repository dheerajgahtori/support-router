"""Account Specialist Agent — plan changes, upgrades, cancellations,
profile updates. Mirrors billing_agent/agent.py and
technical_agent/agent.py's shape exactly: collect required fields (plain
bounded loop), deterministically pre-fetch + validate the account exists
before spending any reasoning LLM call, then hand off to graph.py's
reason<->tool-dispatch subgraph. See billing_agent/agent.py's docstring
for the same TODOs (field collection isn't a graph yet, destructive
confirmation uses ask() from config, not a real interrupt()).
"""

from __future__ import annotations

import uuid
from typing import Callable, Optional

from langchain_core.messages import HumanMessage
from pydantic import Field, create_model

from account_agent.graph import build_graph
from account_mcp.client import call_tool, list_tools
from bedrock.gateway import BedrockRuntimeGateway

SYSTEM_PROMPT = (
    "You are an account support specialist for an internet/telecom provider. "
    "Handle plan changes, upgrades, downgrades, cancellations, and profile questions. "
    "The account's current plan and details have already been looked up for you — "
    "they're in the system context below; use them directly, there's no need to look "
    "them up again. Use change_plan for upgrades/downgrades and cancel_account for "
    "cancellation requests. Confirm the customer's intent is clear before calling "
    "either — both are irreversible without another support interaction."
)

REQUIRED_FIELDS = ["account_id"]
FIELD_PROMPTS = {"account_id": "your account ID"}
MAX_FOLLOWUP_ROUNDS = 3


class AccountResult:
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
) -> AccountResult:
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
        return AccountResult(
            response=f"I still don't have {', '.join(missing)} after asking — escalating to a human agent.",
            collected_fields=collected,
            destructive_calls=[],
        )

    # Deterministic pre-fetch + existence check, before spending any
    # reasoning LLM call: account_id is fully known at this point, and
    # check_account_details takes only account_id — no judgment involved
    # in whether to call it, only whether the account exists.
    account_details = call_tool("check_account_details", {"account_id": collected["account_id"]})
    if "error" in account_details:
        return AccountResult(
            response=(
                f"I couldn't find that — {account_details['error']}. Could you double-check the account "
                f"ID, or I can escalate this to a human agent."
            ),
            collected_fields=collected,
            destructive_calls=[],
        )

    # Folded into `collected` so it reaches the supervisor too — see
    # billing_agent/agent.py's comment at the equivalent spot for why
    # (a real bug found live: the judge couldn't tell "verified via a
    # real lookup" from "asserted with no evidence" without this).
    collected["account_details"] = account_details

    system = (
        SYSTEM_PROMPT
        + f"\n\nInformation collected so far: {collected}"
        + f"\n\nAccount details (already looked up, verified to exist): {account_details}"
    )
    if supervisor_feedback:
        system += (
            f"\n\nYour previous response was rejected by the quality supervisor. "
            f"Feedback: {supervisor_feedback}\nRevise your approach accordingly."
        )

    # check_account_details excluded from what the LLM can call — not just
    # told not to bother, actually removed from the bound tool list.
    tools_for_llm = [t for t in list_tools() if t["name"] != "check_account_details"]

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

    return AccountResult(
        response=result["final_response"],
        collected_fields=collected,
        destructive_calls=result["destructive_calls"],
        groundedness_score=result.get("groundedness_score"),
    )
