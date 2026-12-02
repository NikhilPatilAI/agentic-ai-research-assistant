"""Shared rate limiting: one limit across replicas, sliding window, Redis-down fallback, WebSockets."""

import fakeredis
import pytest
from fastapi.testclient import TestClient

from api.rate_limit import WINDOW_MS, InMemoryWindow, RateLimiter


def _pods(limit):
    server = fakeredis.FakeServer()
    return RateLimiter(fakeredis.FakeRedis(server=server), limit=limit), RateLimiter(fakeredis.FakeRedis(server=server), limit=limit)


def test_two_replicas_share_one_limit():
    pod_a, pod_b = _pods(limit=3)
    now = 1_000_000.0
    assert pod_a.hit("1.2.3.4", now).allowed
    assert pod_b.hit("1.2.3.4", now + 1).allowed
    assert pod_a.hit("1.2.3.4", now + 2).allowed
    blocked = pod_b.hit("1.2.3.4", now + 3)  # the old per-pod dict would have allowed this
    assert not blocked.allowed and blocked.backend == "redis" and blocked.count == 3
    assert pod_a.hit("5.6.7.8", now + 4).allowed  # other clients are independent


def test_window_slides_and_reports_retry_after():
    pod, _ = _pods(limit=2)
    start = 5_000_000.0
    pod.hit("c", start)
    pod.hit("c", start + 20_000)
    blocked = pod.hit("c", start + 30_000)
    assert not blocked.allowed
    assert blocked.retry_after_seconds == pytest.approx(30.0)  # oldest request leaves the window in 30 s
    assert pod.hit("c", start + WINDOW_MS + 1).allowed  # first request has aged out


def test_redis_outage_falls_back_to_per_process_limits(caplog):
    class Down:
        def register_script(self, script):
            raise ConnectionError("redis is down")

    limiter = RateLimiter(Down(), limit=1)
    with caplog.at_level("WARNING", logger="rate_limit"):
        first = limiter.hit("c", 1.0)
        second = limiter.hit("c", 2.0)
        limiter.hit("c", 3.0)
    assert first.allowed and first.backend == "memory"
    assert not second.allowed
    assert sum("Redis unavailable" in record.message for record in caplog.records) == 1  # logged once


def test_in_memory_window_evicts_idle_clients():
    window = InMemoryWindow()
    window.hit("idle", 5, 0.0)
    window.hit("active", 5, WINDOW_MS * 2)
    assert "idle" not in window._hits and "active" in window._hits


def test_http_requests_over_the_limit_get_429_with_retry_after(monkeypatch):
    import api.middleware as middleware
    from api.main import app

    monkeypatch.setattr(middleware, "limiter", RateLimiter(fakeredis.FakeRedis(server=fakeredis.FakeServer()), limit=2))
    client = TestClient(app)
    codes = [client.get("/api/v1/metrics").status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    response = client.get("/api/v1/metrics")
    assert int(response.headers["Retry-After"]) >= 1


def test_websocket_queries_are_rate_limited_too(monkeypatch):
    import api.routes as routes
    from api.main import app
    from core.guardrails import GuardrailVerdict

    async def allow(query):
        return GuardrailVerdict(True, "passed", None, 1.0, "closed")

    async def stream(*args, **kwargs):
        yield {"type": "stage", "stage": "router", "status": "started"}

    monkeypatch.setattr(routes, "limiter", RateLimiter(fakeredis.FakeRedis(server=fakeredis.FakeServer()), limit=1))
    monkeypatch.setattr(routes, "check_input", allow)
    monkeypatch.setattr(routes, "stream_pipeline", stream)
    monkeypatch.setattr(routes.cache, "get", lambda key: None)
    with TestClient(app).websocket_connect("/api/v1/ws/query") as websocket:
        websocket.send_json({"query": "A sufficiently long research query"})
        first = [websocket.receive_json() for _ in range(2)]
        websocket.send_json({"query": "A second sufficiently long research query"})
        second = websocket.receive_json()
    assert [event["type"] for event in first] == ["stage", "stage"]
    assert second["type"] == "error" and second["code"] == "rate_limited"


@pytest.mark.skipif(not __import__("os").getenv("REDIS_TEST_URL"), reason="needs a real Redis (REDIS_TEST_URL); CI provides one")
def test_limit_is_atomic_under_concurrency_on_real_redis():
    import os
    import time
    import uuid
    from concurrent.futures import ThreadPoolExecutor

    import redis

    url = os.environ["REDIS_TEST_URL"]
    pod_a = RateLimiter(redis.Redis.from_url(url), limit=30)
    pod_b = RateLimiter(redis.Redis.from_url(url), limit=30)
    client, now = f"test-{uuid.uuid4().hex}", time.time() * 1000
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda i: (pod_a if i % 2 else pod_b).hit(client, now + i * 0.01), range(100)))
    assert sum(result.allowed for result in results) == 30
    assert {result.backend for result in results} == {"redis"}
