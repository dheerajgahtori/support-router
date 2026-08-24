"""Gateway edge cases. Pure logic — no LLM call, no API key required."""

import time

import pytest

from gateway.entitlements import look_up_caller
from gateway.errors import GatewayError
from gateway.identity_token import TokenError, issue_token, verify_token
from gateway.rate_limit import RateLimiter
from gateway.service import authenticate_and_authorize


def test_valid_active_caller_gets_a_token():
    token = authenticate_and_authorize("demo-key-acc-1001")
    claims = verify_token(token)
    assert claims["caller_id"] == "cust-1001"
    assert claims["account_id"] == "acc-1001"


def test_missing_api_key_is_unauthenticated():
    with pytest.raises(GatewayError) as exc_info:
        authenticate_and_authorize("")
    assert exc_info.value.status == "unauthenticated"


def test_unknown_api_key_is_unauthenticated():
    with pytest.raises(GatewayError) as exc_info:
        authenticate_and_authorize("not-a-real-key")
    assert exc_info.value.status == "unauthenticated"


def test_suspended_account_is_forbidden():
    with pytest.raises(GatewayError) as exc_info:
        authenticate_and_authorize("demo-key-suspended")
    assert exc_info.value.status == "forbidden"


def test_rate_limit_trips_after_repeated_calls():
    # Dedicated key so this test's call volume can't be affected by, or
    # affect, other tests sharing the module-level rate limiter.
    with pytest.raises(GatewayError) as exc_info:
        for _ in range(15):
            authenticate_and_authorize("demo-key-acc-2002")
    assert exc_info.value.status == "rate_limited"


def test_entitlements_lookup_unknown_key_returns_none():
    assert look_up_caller("nonexistent") is None


def test_token_round_trips():
    token = issue_token(caller_id="cust-1", account_id="acc-1")
    claims = verify_token(token)
    assert claims == {"caller_id": "cust-1", "account_id": "acc-1", "exp": claims["exp"]}


def test_token_rejects_tampered_signature():
    token = issue_token(caller_id="cust-1", account_id="acc-1")
    body_hex, _sig = token.split(".", 1)
    tampered = f"{body_hex}.deadbeef"
    with pytest.raises(TokenError):
        verify_token(tampered)


def test_token_rejects_malformed_input():
    with pytest.raises(TokenError):
        verify_token("not-a-real-token")


def test_token_rejects_expired():
    # Issue a token, then rewrite its exp into the past and re-sign it the
    # same way issue_token would — simulates time passing without sleeping.
    import hashlib
    import hmac
    import json

    from gateway.identity_token import _SECRET

    payload = {"caller_id": "cust-1", "account_id": "acc-1", "exp": time.time() - 1}
    body = json.dumps(payload, separators=(",", ":")).encode()
    sig = hmac.new(_SECRET, body, hashlib.sha256).hexdigest()
    expired_token = f"{body.hex()}.{sig}"

    with pytest.raises(TokenError):
        verify_token(expired_token)


def test_rate_limiter_allows_up_to_max_then_blocks():
    limiter = RateLimiter(max_requests=3, window_seconds=60.0)
    assert limiter.allow("caller-x") is True
    assert limiter.allow("caller-x") is True
    assert limiter.allow("caller-x") is True
    assert limiter.allow("caller-x") is False


def test_rate_limiter_tracks_callers_independently():
    limiter = RateLimiter(max_requests=1, window_seconds=60.0)
    assert limiter.allow("caller-a") is True
    assert limiter.allow("caller-b") is True
    assert limiter.allow("caller-a") is False
