"""Signs and verifies a short-lived identity token asserting caller
identity + account, so downstream services (Intake, the Orchestrator App)
never need to re-authenticate — they just verify this token's signature.

TODO(production): this is HMAC with one static shared secret, no key
rotation, and no revocation mechanism — anyone holding the secret can mint
tokens, and a compromised secret invalidates the whole scheme until it's
rotated everywhere at once. A real deployment should use asymmetric
signing (downstream services hold only a public key, never the signing
key) with rotation, e.g. short-lived JWTs from a proper identity provider
(Cognito, Auth0, an internal STS). TTL is also fixed and short (see
below) with no refresh flow — a conversation that runs long could see its
token expire mid-conversation; a real implementation needs either a
longer TTL sized to expected conversation length, or a refresh path.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from typing import TypedDict

_SECRET = b"demo-shared-secret-do-not-use-in-production"
_TOKEN_TTL_SECONDS = 120


class TokenError(Exception):
    pass


class TokenClaims(TypedDict):
    caller_id: str
    account_id: str
    exp: float


def issue_token(caller_id: str, account_id: str) -> str:
    payload: TokenClaims = {"caller_id": caller_id, "account_id": account_id, "exp": time.time() + _TOKEN_TTL_SECONDS}
    body = json.dumps(payload, separators=(",", ":")).encode()
    sig = hmac.new(_SECRET, body, hashlib.sha256).hexdigest()
    return f"{body.hex()}.{sig}"


def verify_token(token: str) -> TokenClaims:
    try:
        body_hex, sig = token.split(".", 1)
        body = bytes.fromhex(body_hex)
    except (ValueError, TypeError) as exc:
        raise TokenError("malformed token") from exc

    expected_sig = hmac.new(_SECRET, body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        raise TokenError("invalid signature")

    payload = json.loads(body)
    if payload["exp"] < time.time():
        raise TokenError("token expired")
    return payload
