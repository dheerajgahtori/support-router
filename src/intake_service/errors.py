from __future__ import annotations


class IntakeServiceError(Exception):
    """status is one of: bad_request, unauthenticated, upstream_error."""

    def __init__(self, reason: str, status: str):
        self.reason = reason
        self.status = status
        super().__init__(reason)
