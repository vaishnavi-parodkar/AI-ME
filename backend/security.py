"""Client-IP resolution, per-IP rate limiting and a global daily cap.

State is in-memory: correct for a single Render instance (the free tier is
single-instance). For multiple instances move the counters to Redis.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone

from fastapi import HTTPException, Request

RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))
DAILY_REQUEST_CAP = int(os.getenv("DAILY_REQUEST_CAP", "800"))
TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "1"))
WINDOW_SECONDS = 60


def client_ip(request: Request) -> str:
    """Real client IP behind a reverse proxy.

    A proxy *appends* the address it saw to X-Forwarded-For, so the left side
    can be forged by the client. We therefore count TRUSTED_PROXY_HOPS entries
    from the RIGHT (the entry added by our own proxy), instead of trusting the
    first value.
    """
    xff = request.headers.get("x-forwarded-for", "")
    parts = [p.strip() for p in xff.split(",") if p.strip()]
    if parts and TRUSTED_PROXY_HOPS > 0:
        idx = max(len(parts) - TRUSTED_PROXY_HOPS, 0)
        return parts[idx]
    return request.client.host if request.client else "unknown"


class SlidingWindowLimiter:
    def __init__(self, limit: int, window: int = WINDOW_SECONDS):
        self.limit, self.window = limit, window
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_sweep = time.monotonic()

    def check(self, key: str) -> int | None:
        """Return None if allowed, else seconds until the next slot."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return max(1, int(self.window - (now - q[0])) + 1)
            q.append(now)
            if now - self._last_sweep > 300:  # drop idle keys so memory can't grow forever
                for k in [k for k, v in self._hits.items() if not v or now - v[-1] >= self.window]:
                    self._hits.pop(k, None)
                self._last_sweep = now
            return None


class DailyCap:
    def __init__(self, cap: int):
        self.cap = cap
        self._day = self._today()
        self._count = 0
        self._lock = threading.Lock()

    @staticmethod
    def _today() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def take(self) -> bool:
        with self._lock:
            today = self._today()
            if today != self._day:
                self._day, self._count = today, 0
            if self._count >= self.cap:
                return False
            self._count += 1
            return True

    @property
    def used(self) -> int:
        return self._count


limiter = SlidingWindowLimiter(RATE_LIMIT_PER_MINUTE)
daily_cap = DailyCap(DAILY_REQUEST_CAP)


async def guard(request: Request) -> None:
    """FastAPI dependency for every LLM-backed endpoint."""
    wait = limiter.check(client_ip(request))
    if wait is not None:
        raise HTTPException(
            status_code=429,
            detail="You're sending messages too quickly. Please wait a moment and try again.",
            headers={"Retry-After": str(wait)},
        )
    if not daily_cap.take():
        raise HTTPException(
            status_code=429,
            detail="This demo has reached its daily usage limit. Please come back tomorrow.",
            headers={"Retry-After": "3600"},
        )


async def rate_only(request: Request) -> None:
    """Per-IP limit without spending the daily LLM cap (for cheap, non-LLM endpoints)."""
    wait = limiter.check(client_ip(request))
    if wait is not None:
        raise HTTPException(429, "Too many requests. Please wait a moment.", headers={"Retry-After": str(wait)})
