"""Gateway — the system's single enforced entry point for a customer
message. Nothing else (Intake, the Router, any specialist) is reachable
except by Gateway forwarding to it after authenticate_and_authorize()
succeeds; nothing calls Gateway back or reaches around it. That's the
whole point of a gatekeeper: allow or stop, and only a caller that's
already been allowed ever reaches what's behind it.

authenticate_and_authorize() edge cases, in order:

1. Missing/blank api_key -> unauthenticated (never reaches the caller
   directory).
2. Unknown api_key -> unauthenticated. Deliberately the same error shape
   as (1) so a caller can't distinguish "you're not registered" from
   "you typed it wrong" — don't leak which api keys exist.
3. Known but suspended account -> forbidden.
4. Rate limit exceeded -> rate_limited. Checked last, after identity is
   established, so limits are enforced per caller, not per raw request.

Only a caller that clears all four gets a signed token.
"""

from __future__ import annotations

from bedrock.usage import tracker
from gateway.entitlements import look_up_caller
from gateway.errors import GatewayError
from gateway.identity_token import issue_token
from gateway.rate_limit import RateLimiter
from intake_service.client import call_intake
from intake_service.models import IntakeRequest
from orchestrator.trace import tracer as decision_trace
from resolution.output import PendingHumanReview, ResolutionOutput

_rate_limiter = RateLimiter(max_requests=10, window_seconds=60.0)


def authenticate_and_authorize(api_key: str) -> str:
    """Returns a signed identity token, or raises GatewayError."""
    if not api_key or not api_key.strip():
        raise GatewayError("missing api key", status="unauthenticated")

    caller = look_up_caller(api_key)
    if caller is None:
        raise GatewayError("unknown api key", status="unauthenticated")

    if caller["status"] != "active":
        raise GatewayError(f"caller account is {caller['status']}", status="forbidden")

    if not _rate_limiter.allow(caller["caller_id"]):
        raise GatewayError("rate limit exceeded", status="rate_limited")

    return issue_token(caller_id=caller["caller_id"], account_id=caller["account_id"])


def handle(api_key: str, customer_message: str) -> ResolutionOutput | PendingHumanReview:
    """The only way a customer message enters this system. If
    authenticate_and_authorize() raises, execution stops right here —
    call_intake() below never runs, so an unauthorized caller never
    reaches Intake, the Router, a specialist, or any tool, destructive or
    not. Once auth passes, Gateway's job is done; it forwards the
    request to Intake and returns whatever comes back up the chain
    (Intake classifies, then forwards to the Router itself — see
    intake_service/client.py — so what comes back here is the Router's
    final resolution, or a PendingHumanReview if a safety-flagged
    escalation paused for a human — not an intermediate classification).

    Deliberately does NOT grow a "resume" path of its own — a human
    resuming a paused escalation isn't a customer message and isn't
    authenticated the way one is; that's a different caller with a
    different trust boundary, so it lives in its own module
    (escalation_review/service.py), not bolted onto this function's
    signature. Gateway's scope stays exactly "authenticate a customer
    message, then forward it."

    Resets the per-conversation usage/trace singletons here rather than
    in whatever calls handle() — this is the actual request boundary now
    (one handle() call is one customer interaction), not the CLI script.
    """
    tracker.reset()
    decision_trace.reset()

    print("> Gateway: authenticating caller...")
    token = authenticate_and_authorize(api_key)
    print(f"  OK — issued a signed identity token ({len(token)} chars)")

    print("\n> Intake Service: classifying...")
    return call_intake(IntakeRequest(token=token, customer_message=customer_message))
