from fastapi.testclient import TestClient

from api.main import app


def test_health_check():
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_live_and_ready_health_contract(monkeypatch):
    client = TestClient(app)
    live = client.get("/health/live")
    ready = client.get("/health/ready")

    assert live.status_code == 200
    assert live.json()["status"] == "alive"
    assert ready.status_code in {200, 503}
    assert {item["criticality"] for item in ready.json()["dependencies"]} <= {
        "critical", "degradable", "optional"
    }


def test_websocket_forwards_real_stream_events_before_complete(monkeypatch):
    import api.routes as routes

    from core.guardrails import GuardrailVerdict

    async def safe_guardrail(query):
        return GuardrailVerdict(True, "passed", None, 1.0, "closed")

    async def fake_stream(*args, **kwargs):
        yield {"type": "stage", "stage": "retrieval", "status": "started"}
        yield {"type": "token", "delta": "first"}
        yield {
            "type": "complete",
            "answer": "first",
            "timings": {"time_to_first_token_ms": 1.0, "total_request_ms": 2.0},
            "state": {
                "query_type": "factual",
                "answer_style": "concise",
                "subquestions": [],
                "web_results": [],
                "retrieved_chunks": [],
                "final_answer": "first",
                "confidence_score": 0.5,
                "source_quality": 0.0,
                "cache_hit": False,
                "latency_ms": 2.0,
                "warnings": [],
                "citations": [],
                "key_facts": [],
                "follow_up_questions": [],
                "is_grounded": False,
                "agent_timings": {},
                "agent_statuses": {},
            },
        }

    monkeypatch.setattr(routes, "check_input", safe_guardrail)
    monkeypatch.setattr(routes, "stream_pipeline", fake_stream, raising=False)
    monkeypatch.setattr(routes.cache, "get", lambda key: None)
    monkeypatch.setattr(routes.cache, "set", lambda key, value: None)
    monkeypatch.setattr(routes, "add_turn", lambda *args: None)
    monkeypatch.setattr(routes, "record_query", lambda *args: None)
    client = TestClient(app)
    with client.websocket_connect("/api/v1/ws/query") as websocket:
        websocket.send_json({"query": "A sufficiently long research query"})
        events = [websocket.receive_json() for _ in range(4)]

    assert [event["type"] for event in events] == ["stage", "stage", "token", "complete"]
    assert events[0]["stage"] == "guardrails" and events[0]["status"] == "passed"
    assert events[2]["delta"] == "first"


def test_cache_stats_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/cache/stats")

    assert response.status_code == 200
    assert "total_cached_queries" in response.json()


def test_evaluate_endpoint_uses_safe_fallback(monkeypatch):
    monkeypatch.delenv("EVALUATION_BACKEND", raising=False)
    client = TestClient(app)
    response = client.get("/api/v1/evaluate")

    assert response.status_code == 200
    body = response.json()
    assert body["evaluation_method"] == "heuristic_fallback"
    assert body["sample_count"] == 10
