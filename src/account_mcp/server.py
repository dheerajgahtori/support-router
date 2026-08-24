"""The "server side" of the mocked account-mcp — owns plan/account data,
exposes plain functions. Same separation as billing_mcp/technical_mcp's
server.py: no LangChain imports, no tool schemas, just business logic.

TODO(production): replace these in-memory dicts with real calls to a
subscription/billing-plan system. Same missing authorization check flagged
in billing_mcp/technical_mcp: nothing here verifies the authenticated
caller owns account_id.
"""

from __future__ import annotations

import json
from pathlib import Path

# Same reasoning as billing_mcp/server.py's _load_accounts/_save_accounts:
# every real tool call now runs in its OWN subprocess (see
# account_mcp/client.py's real-MCP bridge), so a plain module-level dict
# wouldn't survive between calls — one subprocess's change_plan would
# mutate its own throwaway copy, invisible to anything that reads the
# account afterward. A JSON file makes mutations durable across process
# boundaries, same fix, same file-per-domain shape.
_LEDGER_FILE = Path(__file__).parent / "_ledger.json"

_DEFAULT_ACCOUNTS: dict[str, dict] = {
    "acc-1001": {"account_id": "acc-1001", "plan": "Fiber 500", "monthly_price": 79.99, "tenure_months": 14, "billing_cycle_day": 15},
    "acc-2002": {"account_id": "acc-2002", "plan": "Fiber 1000", "monthly_price": 99.99, "tenure_months": 3, "billing_cycle_day": 1},
}


def _load_accounts() -> dict[str, dict]:
    if _LEDGER_FILE.exists():
        return json.loads(_LEDGER_FILE.read_text())
    return {k: dict(v) for k, v in _DEFAULT_ACCOUNTS.items()}


def _save_accounts(accounts: dict[str, dict]) -> None:
    _LEDGER_FILE.write_text(json.dumps(accounts, indent=2))


def reset_ledger() -> None:
    """Called once per conversation (see gateway/service.py::handle()) —
    same reasoning as billing_mcp/server.py's reset_ledger()."""
    if _LEDGER_FILE.exists():
        _LEDGER_FILE.unlink()

PLAN_CATALOG: dict[str, dict] = {
    "Fiber 300": {"monthly_price": 59.99},
    "Fiber 500": {"monthly_price": 79.99},
    "Fiber 1000": {"monthly_price": 99.99},
}

CHANGE_LOG: list[dict] = []
CANCELLATIONS: list[dict] = []


def check_account_details(account_id: str) -> dict:
    account = _load_accounts().get(account_id)
    return account or {"error": f"no account found with id {account_id}"}


def change_plan(account_id: str, new_plan: str, reason: str) -> dict:
    accounts = _load_accounts()
    account = accounts.get(account_id)
    if not account:
        return {"error": f"no account found with id {account_id}"}
    if new_plan not in PLAN_CATALOG:
        return {"error": f"no such plan: {new_plan}"}
    old_plan = account["plan"]
    account["plan"] = new_plan
    account["monthly_price"] = PLAN_CATALOG[new_plan]["monthly_price"]
    _save_accounts(accounts)
    entry = {"account_id": account_id, "old_plan": old_plan, "new_plan": new_plan, "reason": reason}
    CHANGE_LOG.append(entry)
    return {"status": "changed", **entry, "new_monthly_price": account["monthly_price"]}


def cancel_account(account_id: str, reason: str) -> dict:
    account = _load_accounts().get(account_id)
    if not account:
        return {"error": f"no account found with id {account_id}"}
    entry = {"account_id": account_id, "reason": reason, "effective_date": "end of current billing cycle"}
    CANCELLATIONS.append(entry)
    return {"status": "cancellation_scheduled", **entry}


DESTRUCTIVE_TOOL_NAMES = {"change_plan", "cancel_account"}
