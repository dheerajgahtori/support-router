from __future__ import annotations


class GatewayError(Exception):
    """status is one of: unauthenticated, forbidden, rate_limited."""

    def __init__(self, reason: str, status: str):
        self.reason = reason
        self.status = status
        super().__init__(reason)
