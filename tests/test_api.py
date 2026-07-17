from fastapi.testclient import TestClient

from api.main import app


def test_health_check():
    client = TestClient(app)
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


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
