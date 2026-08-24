"""The "server side" of the mocked billing-mcp — owns the transaction
data, exposes plain functions. Deliberately has no idea an LLM exists:
no LangChain imports, no tool schemas here, just business logic — the
same separation a real MCP server would have from whatever's calling it.

TODO(production): replace this in-memory dict with a real transaction DB
call, and give this its own scoped DB credential (see ARCHITECTURE.md —
credential scope, not physical DB separation, is the actual isolation
boundary). Also missing: the authorization check that should live here
(does the authenticated caller actually own this account_id?) — nothing
enforces that yet.
"""

from __future__ import annotations

import json
from pathlib import Path

# ACCOUNTS' balance_due is the one thing this mock ledger actually
# mutates (issue_credit/reverse_credit) — and since every real tool call
# now runs in its OWN subprocess (see billing_mcp/client.py's real-MCP
# bridge), a plain module-level dict wouldn't survive between calls: one
# subprocess's issue_credit would mutate its own throwaway copy,
# invisible to the next call. Found live: reverse_credit computed the
# wrong balance ($149.99 instead of $0.0) specifically because of this —
# the subprocess that ran issue_credit exited before reverse_credit
# (called in-process, not through a subprocess) ever ran, so it saw the
# original, never-credited balance. A JSON file is the simplest fix that
# survives process boundaries — the same problem a real deployment would
# solve with a real database (see this file's own TODO above), just
# without standing one up for a demo.
_LEDGER_FILE = Path(__file__).parent / "_ledger.json"

_DEFAULT_ACCOUNTS: dict[str, dict] = {
    "acc-1001": {"account_id": "acc-1001", "customer_name": "Jordan Lee", "plan": "Fiber 500", "balance_due": 89.98},
    "acc-2002": {"account_id": "acc-2002", "customer_name": "Priya Nair", "plan": "Fiber 1000", "balance_due": 0.0},
}


def _load_accounts() -> dict[str, dict]:
    if _LEDGER_FILE.exists():
        return json.loads(_LEDGER_FILE.read_text())
    return {k: dict(v) for k, v in _DEFAULT_ACCOUNTS.items()}


def _save_accounts(accounts: dict[str, dict]) -> None:
    _LEDGER_FILE.write_text(json.dumps(accounts, indent=2))


def reset_ledger() -> None:
    """Called once per conversation (see gateway/service.py::handle(),
    alongside the token-usage and decision-trace resets already there) —
    otherwise a credit issued in one demo run would silently still be
    applied the next time the exact same scenario is run, since the file
    now survives process exit on purpose (that's the fix above). One
    conversation should always start from the same pristine balances,
    same as today's token/trace resets already guarantee for those.
    """
    if _LEDGER_FILE.exists():
        _LEDGER_FILE.unlink()


INVOICES: dict[str, dict] = {
    "inv-5001": {
        "invoice_id": "inv-5001",
        "account_id": "acc-1001",
        "amount": 44.99,
        "date": "2026-07-15",
        "description": "Monthly service — Fiber 500",
        "duplicate_of": None,
    },
    "inv-5002": {
        "invoice_id": "inv-5002",
        "account_id": "acc-1001",
        "amount": 44.99,
        "date": "2026-07-16",
        "description": "Monthly service — Fiber 500 (duplicate charge)",
        "duplicate_of": "inv-5001",
    },
    "inv-5003": {
        "invoice_id": "inv-5003",
        "account_id": "acc-2002",
        "amount": 149.99,
        "date": "2026-06-01",
        "description": "Equipment install — Fiber 1000 (duplicate charge)",
        "duplicate_of": "inv-5004",
    },
    "inv-5004": {
        "invoice_id": "inv-5004",
        "account_id": "acc-2002",
        "amount": 149.99,
        "date": "2026-05-31",
        "description": "Equipment install — Fiber 1000",
        "duplicate_of": None,
    },
}

ACTION_LOG: list[dict] = []


def lookup_invoice(invoice_id: str) -> dict:
    return INVOICES.get(invoice_id) or {"error": f"no invoice found with id {invoice_id}"}


def calculate_refund(invoice_id: str, reason: str) -> dict:
    invoice = INVOICES.get(invoice_id)
    if not invoice:
        return {"error": f"no invoice found with id {invoice_id}"}
    if invoice.get("duplicate_of"):
        return {"eligible": True, "amount": invoice["amount"], "reason": reason}
    return {"eligible": False, "amount": 0.0, "reason": "not a duplicate charge"}


def issue_credit(account_id: str, amount: float, reason: str) -> dict:
    accounts = _load_accounts()
    account = accounts.get(account_id)
    if not account:
        return {"error": f"no account found with id {account_id}"}
    account["balance_due"] = round(account["balance_due"] - amount, 2)
    _save_accounts(accounts)
    entry = {"action": "issue_credit", "account_id": account_id, "amount": amount, "reason": reason}
    ACTION_LOG.append(entry)
    return {"status": "credited", **entry, "new_balance_due": account["balance_due"]}


def reverse_credit(account_id: str, amount: float, reason: str) -> dict:
    """System-initiated only — never exposed to the LLM as a bindable
    tool (see billing_mcp/client.py: it's in _HANDLERS but not
    TOOL_SCHEMAS). Called by the outer graph's supervisor_node when a
    response that already issued a credit gets rejected — the credit
    shouldn't stand just because the *explanation* of it wasn't good
    enough, or because it violated a policy check like the max-credit
    auto-approval limit.
    """
    accounts = _load_accounts()
    account = accounts.get(account_id)
    if not account:
        return {"error": f"no account found with id {account_id}"}
    account["balance_due"] = round(account["balance_due"] + amount, 2)
    _save_accounts(accounts)
    entry = {"action": "reverse_credit", "account_id": account_id, "amount": amount, "reason": reason}
    ACTION_LOG.append(entry)
    return {"status": "reversed", **entry, "new_balance_due": account["balance_due"]}


DESTRUCTIVE_TOOL_NAMES = {"issue_credit"}
