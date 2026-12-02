from agents.factcheck_agent import run_factcheck_agent
from agents.synthesis_agent import run_synthesis_agent


def test_factcheck_marks_available_sources_grounded(monkeypatch):
    monkeypatch.delenv("AZURE_FOUNDRY_API_KEY", raising=False)
    state = {
        "query": "What is RAG?",
        "web_results": [{"title": "RAG", "url": "https://example.com", "content": "RAG uses retrieval."}],
        "retrieved_chunks": [],
        "confidence_score": 0.0,
        "grounding_sources": [],
        "is_grounded": False,
    }

    result = run_factcheck_agent(state)

    assert result["is_grounded"] is True
    assert result["confidence_score"] > 0


def test_synthesis_fallback_without_model_credentials(monkeypatch):
    monkeypatch.delenv("AZURE_FOUNDRY_API_KEY", raising=False)
    state = {
        "query": "What is RAG?",
        "web_results": [],
        "retrieved_chunks": [],
        "grounding_sources": [],
        "confidence_score": 0.0,
    }

    result = run_synthesis_agent(state)

    assert "final_answer" in result
    assert result["confidence_score"] == 0.0
