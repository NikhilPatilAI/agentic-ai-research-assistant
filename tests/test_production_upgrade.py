import asyncio
import json
import time

import numpy as np
import pytest


class DeterministicEmbeddings:
    dimension = 3

    def _embed(self, text: str) -> list[float]:
        lowered = text.lower()
        vector = np.array(
            [
                lowered.count("apple") + 0.01,
                lowered.count("banana") + 0.01,
                lowered.count("car") + 0.01,
            ],
            dtype="float32",
        )
        vector /= np.linalg.norm(vector)
        return vector.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_model_registry_routes_roles_and_validates(monkeypatch):
    from core.model_provider import ModelProviderRegistry

    monkeypatch.setenv("AZURE_FOUNDRY_ENDPOINT", "https://example-resource.openai.azure.com/")
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "test-key")
    monkeypatch.setenv("PRIMARY_MODEL", "gpt-primary")
    monkeypatch.setenv("RESEARCH_MODEL", "gpt-research")
    monkeypatch.setenv("SYNTHESIS_REASONING_EFFORT", "low")
    registry = ModelProviderRegistry.from_env()

    assert registry.for_role("research").model == "gpt-research"
    assert registry.for_role("synthesis").model == "gpt-primary"
    assert registry.for_role("research").base_url == "https://example-resource.openai.azure.com/openai/v1/"
    # A reasoning deployment gets reasoning_effort and no temperature.
    params = registry.for_role("synthesis")._chat()._default_params
    assert params["reasoning_effort"] == "low" and "temperature" not in params
    assert registry.for_role("research")._chat()._default_params["temperature"] == 0.1

    monkeypatch.setenv("MODEL_TIMEOUT_SECONDS", "0")
    with pytest.raises(ValueError, match="MODEL_TIMEOUT_SECONDS"):
        ModelProviderRegistry.from_env()


def test_model_credentials_need_endpoint_key_and_deployment(monkeypatch):
    from core.model_provider import has_model_credentials

    for name in ("AZURE_FOUNDRY_ENDPOINT", "AZURE_FOUNDRY_BASE_URL", "AZURE_FOUNDRY_API_KEY", "PRIMARY_MODEL"):
        monkeypatch.delenv(name, raising=False)
    assert has_model_credentials() is False
    monkeypatch.setenv("AZURE_FOUNDRY_ENDPOINT", "https://example-resource.services.ai.azure.com")
    monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "test-key")
    assert has_model_credentials() is False  # no deployment yet
    monkeypatch.setenv("PRIMARY_MODEL", "gpt-primary")
    assert has_model_credentials() is True


def test_faiss_persists_documents_metadata_and_deletion(tmp_path):
    pytest.importorskip("faiss")
    from retrieval.backends import FaissVectorStore

    store = FaissVectorStore(tmp_path, DeterministicEmbeddings())
    store.add_documents(
        ["apple orchard", "banana bread", "car engine"],
        metadatas=[{"source": "fruit-a"}, {"source": "fruit-b"}, {"source": "vehicle"}],
        ids=["a", "b", "c"],
    )
    first = store.similarity_search_with_score("apple", k=1)
    assert first[0][0].metadata["source"] == "fruit-a"

    reloaded = FaissVectorStore(tmp_path, DeterministicEmbeddings())
    assert reloaded.count() == 3
    assert reloaded.similarity_search("banana", k=1)[0].metadata["source"] == "fruit-b"

    reloaded.delete_documents(["b"])
    assert reloaded.count() == 2
    assert all(item.metadata["source"] != "fruit-b" for item in reloaded.similarity_search("banana", k=2))


def test_vector_backend_selection(monkeypatch, tmp_path):
    pytest.importorskip("faiss")
    from retrieval.backends import FaissVectorStore, get_vector_store

    monkeypatch.setenv("VECTOR_BACKEND", "faiss")
    monkeypatch.setenv("FAISS_PERSIST_DIR", str(tmp_path))
    selected = get_vector_store(embeddings=DeterministicEmbeddings(), reset=True)
    assert isinstance(selected, FaissVectorStore)

    monkeypatch.setenv("VECTOR_BACKEND", "invalid")
    with pytest.raises(ValueError, match="VECTOR_BACKEND"):
        get_vector_store(embeddings=DeterministicEmbeddings(), reset=True)


@pytest.mark.asyncio
async def test_research_and_local_retrieval_run_concurrently():
    from core.graph import gather_evidence

    async def delayed_web(state):
        await asyncio.sleep(0.08)
        return {**state, "web_results": [{"title": "web"}]}

    async def delayed_local(state):
        await asyncio.sleep(0.08)
        return {**state, "retrieved_chunks": [{"content": "local"}]}

    started = time.perf_counter()
    result = await gather_evidence(
        {"query": "test", "web_results": [], "retrieved_chunks": []},
        research_fn=delayed_web,
        retrieval_fn=delayed_local,
    )
    elapsed = time.perf_counter() - started

    assert elapsed < 0.14
    assert result["web_results"] and result["retrieved_chunks"]


@pytest.mark.asyncio
async def test_stream_pipeline_emits_provider_chunks_before_completion(monkeypatch):
    from core.graph import stream_pipeline

    class StreamingProvider:
        model = "test-stream-model"
        provider_name = "test"

        async def astream(self, messages, **kwargs):
            yield "real "
            await asyncio.sleep(0)
            yield "stream"

    async def evidence(state, **kwargs):
        state["web_results"] = [{"title": "source", "url": "https://example.com", "content": "evidence"}]
        state["retrieved_chunks"] = []
        state["is_grounded"] = True
        state["confidence_score"] = 0.8
        return state

    events = []
    async for event in stream_pipeline(
        "A sufficiently long research question?",
        provider=StreamingProvider(),
        evidence_fn=evidence,
    ):
        events.append(event)

    types = [event["type"] for event in events]
    assert types.count("token") == 2
    assert types.index("token") < types.index("complete")
    assert events[-1]["answer"] == "real stream"
    assert events[-1]["timings"]["time_to_first_token_ms"] >= 0


def test_cache_fingerprint_separates_years_entities_and_model():
    from cache.redis_cache import cache_fingerprint

    base = cache_fingerprint("Microsoft revenue in 2025", model="model-a", knowledge_base_version="v1")
    assert base != cache_fingerprint("Microsoft revenue in 2026", model="model-a", knowledge_base_version="v1")
    assert base != cache_fingerprint("Google revenue in 2025", model="model-a", knowledge_base_version="v1")
    assert base != cache_fingerprint("Microsoft revenue in 2025", model="model-b", knowledge_base_version="v1")


def test_external_call_counter_tracks_provider_categories():
    from evaluation.call_counter import ExternalCallCounter

    counter = ExternalCallCounter()
    counter.increment("llm", model="a")
    counter.increment("tavily")
    counter.increment("cohere")
    assert counter.snapshot()["total_provider_calls"] == 3
    assert counter.snapshot()["llm_calls"] == 1


@pytest.mark.eval
def test_mlflow_tracker_creates_local_run(tmp_path):
    from observability.mlflow_tracker import MLflowTracker

    tracker = MLflowTracker(
        tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}",
        artifact_location=(tmp_path / "artifacts").as_uri(),
        experiment_name="upgrade-tests",
        enabled=True,
    )
    run_id = tracker.log_run(
        run_name="smoke",
        params={"model": "mock"},
        metrics={"latency_ms": 12.5},
        artifacts={"result.json": json.dumps({"ok": True})},
    )
    assert run_id
    assert tracker.get_run(run_id).data.metrics["latency_ms"] == 12.5


def test_results_never_name_the_foundry_resource():
    from core.model_provider import public_base_url

    assert public_base_url("https://acme-123-resource.services.ai.azure.com/openai/v1/") == "https://<resource>.services.ai.azure.com/openai/v1/"
    assert public_base_url("https://acme.openai.azure.com/openai/v1/") == "https://<resource>.openai.azure.com/openai/v1/"
