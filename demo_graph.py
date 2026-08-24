#!/usr/bin/env python
"""Terminal demo. A customer message enters through Gateway — the
system's single enforced entry point (see gateway/service.py::handle())
— and everything downstream (Intake, Router, specialists, Supervisor,
resolution) runs from there as one call chain, not something this script
sequences itself.

This script is intentionally thin: parse args, call gateway.service.handle()
once, print what comes back. It deliberately does NOT import
intake_service or orchestrator directly — every customer message has to
pass through Gateway's authenticate_and_authorize() first, and importing
those modules here would open a second, unchecked way to reach them. The
one exception is escalation_review — resuming a paused, safety-flagged
escalation is a human operator acting, not a customer message, so it's
not something Gateway's authenticate_and_authorize() applies to in the
first place; see escalation_review/service.py's own docstring.

    python demo_graph.py "I was double-charged on my last bill"
    python demo_graph.py --list-keys
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Windows' console defaults to a legacy codepage (cp1252) that can't
# encode characters an LLM response may genuinely contain (e.g. a real
# Unicode minus sign, U+2212, vs. a plain hyphen) — found live when a
# resolution's response text crashed print() mid-run. UTF-8 is what
# model_dump_json() actually produces; the terminal should be told to
# match it, not the other way around.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

sys.path.insert(0, str(Path(__file__).parent / "src"))

from account_mcp.server import reset_ledger as reset_account_ledger  # noqa: E402
from bedrock.config import settings  # noqa: E402
from bedrock.usage import tracker  # noqa: E402
from billing_mcp.server import reset_ledger as reset_billing_ledger  # noqa: E402
from escalation_review.service import submit_review_decision  # noqa: E402
from gateway.entitlements import _CALLERS  # noqa: E402
from gateway.errors import GatewayError  # noqa: E402
from gateway.service import handle  # noqa: E402
from intake_service.errors import IntakeServiceError  # noqa: E402
from orchestrator.trace import tracer as decision_trace  # noqa: E402
from resolution.output import PendingHumanReview  # noqa: E402


def _review_live(pending):
    # This is the one place in the demo that plays a human, not the
    # customer — a safety-flagged escalation paused inside the graph
    # itself (see orchestrator/graph.py's escalation branch) and stayed
    # paused across gateway.service.handle() returning. Resuming it goes
    # through escalation_review.service, never back through Gateway —
    # a human operator isn't the authenticated customer this ran for.
    print("\n=== PAUSED for human review (safety_flag) ===")
    print(f"  thread_id: {pending.thread_id}")
    print(f"  customer said: {pending.payload['customer_message']}")
    print(f"  drafted response: {pending.payload['drafted_response']}")
    decision = input("  approve this response? [y/N]: ").strip().lower()
    action = "approve" if decision == "y" else "reject"
    reason = "" if action == "approve" else input("  reason for rejecting: ").strip()
    print(f"  -> {action}, resuming thread {pending.thread_id}...")
    return submit_review_decision(pending.thread_id, action=action, reason=reason)


def run(api_key: str, customer_message: str) -> None:
    # Demo-only concern, not a real request-boundary one: the mock
    # ledgers now persist to a file across process runs (see
    # billing_mcp/server.py's reset_ledger() for why that had to change),
    # so running the same scenario twice in a row would otherwise show a
    # different result the second time. Reset here, not in
    # gateway.service.handle() — a real ledger SHOULD persist across
    # requests; only the demo needs "every run starts pristine."
    reset_billing_ledger()
    reset_account_ledger()

    if settings.langsmith_api_key:
        print(f"> LangSmith tracing ON — project '{settings.langsmith_project}' (smith.langchain.com)")
    else:
        print("> LangSmith tracing OFF — set LANGSMITH_API_KEY in .env to enable")

    try:
        result = handle(api_key, customer_message)
        if isinstance(result, PendingHumanReview):
            result = _review_live(result)
        print("\n=== Resolution ===")
        print(result.model_dump_json(indent=2))
    except GatewayError as exc:
        print(f"\nREJECTED at Gateway [{exc.status}]: {exc.reason}")
    except IntakeServiceError as exc:
        print(f"\nREJECTED at Intake [{exc.status}]: {exc.reason}")
    finally:
        print("\n=== Decision trace ===")
        print(decision_trace.summary())
        print("\n=== Token usage ===")
        print(tracker.summary())


def main() -> None:
    parser = argparse.ArgumentParser(description="Gateway -> Intake -> Router demo")
    parser.add_argument("message", nargs="?", help="Customer message (omit to be prompted)")
    parser.add_argument("--key", default="demo-key-acc-1001", help="Demo API key (see --list-keys)")
    parser.add_argument("--list-keys", action="store_true", help="List available demo API keys and exit")
    args = parser.parse_args()

    if args.list_keys:
        for key, record in _CALLERS.items():
            print(f"{key:24s} -> {record}")
        return

    message = args.message or input("Customer message: ")
    run(args.key, message)


if __name__ == "__main__":
    main()
