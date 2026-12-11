"""In-process sliding-window rate limiting for a single-node deployment."""

from __future__ import annotations

import asyncio
import time
from collections import deque


class SlidingWindowRateLimiter:
    """Allow at most ``max_requests`` per client inside ``window_seconds``."""

    def __init__(self, max_requests: int = 30, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = asyncio.Lock()

    async def check(self, key: str) -> tuple[bool, float]:
        """Record a hit for ``key``; return (allowed, seconds_until_retry)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        async with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] < cutoff:
                hits.popleft()
            if len(hits) >= self.max_requests:
                retry_after = max(self.window_seconds - (now - hits[0]), 0.0)
                return False, round(retry_after, 1)
            hits.append(now)
            return True, 0.0
