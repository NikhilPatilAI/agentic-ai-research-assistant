"""Request rate limiting shared by every replica, with a per-process fallback.

The old limiter kept timestamps in a Python dict, so with N pods the real limit was N times the
setting and it reset on every restart. It also never saw WebSocket traffic.

This limiter keeps a sliding-window log per client in Redis (a sorted set of request times).
One Lua script trims old entries, counts, and records the new request atomically, so two pods
cannot both admit the request that crosses the limit. If Redis is unreachable it falls back to
an in-process window (per pod, like before), logs it, and says so in the result.

Settings:
    RATE_LIMIT_PER_MINUTE   requests per client per 60 s (default 60)
    REDIS_URL               shared with the semantic cache
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass

logger = logging.getLogger("rate_limit")

WINDOW_MS = 60_000
KEY_PREFIX = "ratelimit:"

# KEYS[1] client key; ARGV: now_ms, window_ms, limit, unique member
SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', key, '-inf', now - window)
local count = redis.call('ZCARD', key)
if count >= limit then
  local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
  local retry = window
  if oldest[2] then retry = tonumber(oldest[2]) + window - now end
  return {0, count, retry}
end
redis.call('ZADD', key, now, ARGV[4])
redis.call('PEXPIRE', key, window)
return {1, count + 1, 0}
"""


@dataclass(frozen=True)
class RateDecision:
    allowed: bool
    count: int
    limit: int
    retry_after_seconds: float
    backend: str  # "redis" or "memory"


class InMemoryWindow:
    """Per-process sliding window; used when Redis is down. Idle clients are evicted."""

    def __init__(self) -> None:
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._last_sweep = 0.0

    def hit(self, client: str, limit: int, now_ms: float) -> RateDecision:
        with self._lock:
            window = self._hits[client]
            while window and window[0] <= now_ms - WINDOW_MS:
                window.popleft()
            if len(window) >= limit:
                retry = (window[0] + WINDOW_MS - now_ms) / 1000
                return RateDecision(False, len(window), limit, round(retry, 3), "memory")
            window.append(now_ms)
            if now_ms - self._last_sweep > WINDOW_MS:
                for key in [key for key, hits in self._hits.items() if not hits or hits[-1] <= now_ms - WINDOW_MS]:
                    del self._hits[key]
                self._last_sweep = now_ms
            return RateDecision(True, len(window), limit, 0.0, "memory")


class RateLimiter:
    def __init__(self, redis_client=None, limit: int | None = None):
        self._redis = redis_client
        self._limit = limit
        self._script = None
        self._memory = InMemoryWindow()
        self._redis_down_logged = False

    @property
    def limit(self) -> int:
        return self._limit if self._limit is not None else int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

    def _client(self):
        if self._redis is None:
            from cache.redis_cache import cache

            self._redis = cache.client
        return self._redis

    def hit(self, client_id: str, now_ms: float | None = None) -> RateDecision:
        now_ms = now_ms if now_ms is not None else time.time() * 1000
        limit = self.limit
        try:
            redis_client = self._client()
            if self._script is None:
                self._script = redis_client.register_script(SLIDING_WINDOW_LUA)
            allowed, count, retry_ms = self._script(
                keys=[KEY_PREFIX + client_id], args=[int(now_ms), WINDOW_MS, limit, f"{now_ms}-{uuid.uuid4().hex}"]
            )
            self._redis_down_logged = False
            return RateDecision(bool(allowed), int(count), limit, round(max(0, int(retry_ms)) / 1000, 3), "redis")
        except Exception as exc:
            if not self._redis_down_logged:
                logger.warning("Redis unavailable for rate limiting (%s); using per-process limits", type(exc).__name__)
                self._redis_down_logged = True
            self._script = None
            return self._memory.hit(client_id, limit, now_ms)


limiter = RateLimiter()
