"""In-memory mock of a real identity/entitlement provider (e.g. an IdP for
authentication plus a separate customer-entitlement service for account
status). Demo data only.

TODO(production): replace with real calls to an IAM/identity provider and
an entitlement service. Both are external dependencies the Gateway would
need to call over the network — wrap them in retry-with-backoff and a
circuit breaker so an unhealthy identity provider degrades gracefully
(e.g. fail closed with a clear 503, not hang or crash) instead of taking
the whole edge down with it.
"""

from __future__ import annotations

from typing import Literal, Optional, TypedDict


class CallerRecord(TypedDict):
    caller_id: str
    account_id: str
    status: Literal["active", "suspended"]


_CALLERS: dict[str, CallerRecord] = {
    "demo-key-acc-1001": {"caller_id": "cust-1001", "account_id": "acc-1001", "status": "active"},
    "demo-key-acc-2002": {"caller_id": "cust-2002", "account_id": "acc-2002", "status": "active"},
    "demo-key-suspended": {"caller_id": "cust-9999", "account_id": "acc-9999", "status": "suspended"},
}


def look_up_caller(api_key: str) -> Optional[CallerRecord]:
    return _CALLERS.get(api_key)
