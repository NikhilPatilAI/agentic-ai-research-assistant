"""Rerank retrieved chunks.

A bi-encoder (the embedding model) scores the query and each chunk separately, which is fast
but coarse. A cross-encoder reads the query and one chunk together and scores how well that
chunk answers the query. It is more accurate and much slower, so it only reranks a short
candidate list (for example the top 20 or 50).

Providers, chosen with RERANKER:
    none            keep the retrieval order (default when nothing is configured)
    cross_encoder   local model, RERANKER_MODEL (default cross-encoder/ms-marco-MiniLM-L-6-v2)
    cohere          Cohere's hosted rerank API, needs COHERE_API_KEY

A reranker failure never throws the candidates away: the original order is kept and the
error is returned so the caller can record a warning.
"""

from __future__ import annotations

import functools
import os
import threading
import time

from evaluation.call_counter import external_calls

DEFAULT_CROSS_ENCODER = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def reranker_name() -> str:
    configured = os.getenv("RERANKER", "").strip().casefold()
    if configured:
        return configured
    # Backward compatible: RERANK_POLICY=auto with a Cohere key used Cohere.
    policy = os.getenv("RERANK_POLICY", "auto").casefold()
    if policy in {"auto", "always"} and os.getenv("COHERE_API_KEY"):
        return "cohere"
    return "none"


@functools.lru_cache(maxsize=2)
def _cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device="cpu", max_length=512)


_predict_lock = threading.Lock()


def cross_encoder_scores(query: str, texts: list[str], model_name: str | None = None) -> list[float]:
    model = _cross_encoder(model_name or os.getenv("RERANKER_MODEL", DEFAULT_CROSS_ENCODER))
    with _predict_lock:
        scores = model.predict([(query, text) for text in texts], batch_size=32, show_progress_bar=False)
    return [float(score) for score in scores]


def _cohere_scores(query: str, texts: list[str], top_k: int) -> list[tuple[int, float]]:
    import cohere

    client = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))
    external_calls.increment("cohere")
    response = client.rerank(
        model=os.getenv("COHERE_RERANK_MODEL", "rerank-english-v3.0"),
        query=query,
        documents=texts,
        top_n=min(top_k, len(texts)),
    )
    return [(result.index, float(result.relevance_score)) for result in response.results]


def rerank(query: str, chunks: list[dict], top_k: int = 5, provider: str | None = None) -> tuple[list[dict], dict]:
    """Return (top_k chunks, info). info has provider, applied, latency_ms and error."""
    provider = (provider or reranker_name()).casefold()
    info = {"provider": provider, "applied": False, "latency_ms": 0.0, "error": None, "candidates": len(chunks)}
    if provider == "none" or len(chunks) <= 1:
        return chunks[:top_k], info
    started = time.perf_counter()
    texts = [chunk.get("content", "") for chunk in chunks]
    try:
        if provider == "cross_encoder":
            scored = list(enumerate(cross_encoder_scores(query, texts)))
        elif provider == "cohere":
            if not os.getenv("COHERE_API_KEY"):
                raise RuntimeError("COHERE_API_KEY is not set")
            scored = _cohere_scores(query, texts, top_k)
        else:
            raise ValueError(f"unknown RERANKER {provider!r}")
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return chunks[:top_k], info
    scored.sort(key=lambda pair: pair[1], reverse=True)
    reranked = []
    for index, score in scored[:top_k]:
        chunk = dict(chunks[index])
        chunk["rerank_score"] = score
        reranked.append(chunk)
    info.update(applied=True, latency_ms=round((time.perf_counter() - started) * 1000, 2))
    return reranked, info


def rerank_results(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Backward-compatible helper: reranked chunks only."""
    return rerank(query, chunks, top_k)[0]
