"""Fixed-window rate limiter, per caller.

TODO(production): this state is per-process and in-memory — it resets on
restart and isn't shared across replicas, so a caller could get
`max_requests` per instance rather than per deployment. A real deployment
needs a distributed limiter (Redis INCR + TTL, or a managed API Gateway
throttling feature) so every instance enforces the same limit.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque


class RateLimiter:
    def __init__(self, max_requests: int = 10, window_seconds: float = 60.0):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque] = defaultdict(deque)

    def allow(self, caller_id: str) -> bool:
        now = time.monotonic()
        hits = self._hits[caller_id]
        while hits and now - hits[0] > self.window_seconds:
            hits.popleft()
        if len(hits) >= self.max_requests:
            return False
        hits.append(now)
        return True
