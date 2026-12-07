"""Local corpus search: dense, or hybrid (dense + BM25 fused by RRF), with optional reranking.

Used by the research agent's ``search_local_corpus`` tool and by the MCP server.

Settings (environment):
    RETRIEVAL_MODE     dense | hybrid            (default dense)
    RERANKER           none | cross_encoder | cohere (see retrieval/reranker.py)
    RERANK_CANDIDATES  how many first-stage results the reranker sees (default 20)
    BM25_INDEX_DIR     where the BM25 index lives (default <FAISS_PERSIST_DIR>/bm25)
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from retrieval.backends import get_vector_store
from retrieval.hybrid import BM25Retriever, reciprocal_rank_fusion
from retrieval.reranker import rerank, reranker_name

FIRST_STAGE_K = 50

_bm25: BM25Retriever | None = None
_bm25_signature: tuple | None = None
_bm25_lock = threading.Lock()


def retrieval_mode() -> str:
    mode = os.getenv("RETRIEVAL_MODE", "dense").strip().casefold()
    if mode not in {"dense", "hybrid"}:
        raise ValueError("RETRIEVAL_MODE must be 'dense' or 'hybrid'")
    return mode


def _bm25_dir() -> Path:
    return Path(os.getenv("BM25_INDEX_DIR") or Path(os.getenv("FAISS_PERSIST_DIR", "./faiss_db")) / "bm25")


def get_bm25(reset: bool = False) -> BM25Retriever:
    """Load the BM25 index built over the same chunks as the vector store, or build it."""
    global _bm25, _bm25_signature
    store = get_vector_store()
    signature = (id(store), store.count())
    with _bm25_lock:
        if _bm25 is not None and not reset and _bm25_signature == signature:
            return _bm25
        directory = _bm25_dir()
        loaded = None
        if (directory / "chunk_ids.json").exists():
            loaded = BM25Retriever.load(directory)
            if len(loaded) != store.count():
                loaded = None  # stale index: rebuild
        if loaded is None:
            records = store.all_records()
            loaded = BM25Retriever.build([r["id"] for r in records], [r["content"] for r in records])
            if os.getenv("READ_ONLY_KNOWLEDGE_BASE", "false").casefold() != "true":
                loaded.save(directory)
        _bm25, _bm25_signature = loaded, signature
        return _bm25


def search_local_corpus(
    query: str,
    k: int = 5,
    *,
    mode: str | None = None,
    reranker: str | None = None,
    candidates: int | None = None,
) -> tuple[list[dict], dict]:
    """Return (chunks, info). Each chunk: id, content, metadata, similarity_score, retrieval_mode."""
    mode = (mode or retrieval_mode()).casefold()
    reranker = (reranker or reranker_name()).casefold()
    candidates = int(candidates or os.getenv("RERANK_CANDIDATES", "20"))
    pool_size = max(k, candidates if reranker != "none" else k)
    store = get_vector_store()
    timings: dict[str, float] = {}

    started = time.perf_counter()
    dense = store.search_ids(query, FIRST_STAGE_K if mode == "hybrid" else pool_size)
    timings["dense_ms"] = round((time.perf_counter() - started) * 1000, 2)
    dense_scores = dict(dense)

    if mode == "hybrid":
        started = time.perf_counter()
        sparse = get_bm25().search(query, k=FIRST_STAGE_K)
        timings["bm25_ms"] = round((time.perf_counter() - started) * 1000, 2)
        started = time.perf_counter()
        fused = reciprocal_rank_fusion([[item for item, _ in dense], [item for item, _ in sparse]], k=60, limit=pool_size)
        timings["rrf_ms"] = round((time.perf_counter() - started) * 1000, 2)
        ranked = [(item, score) for item, score in fused]
    else:
        ranked = dense[:pool_size]

    records = {record["id"]: record for record in store.get_records([item for item, _ in ranked])}
    chunks = [
        {
            "id": item,
            "content": records[item]["content"],
            "metadata": records[item].get("metadata", {}),
            "similarity_score": dense_scores.get(item, 0.0),
            "fusion_score": score if mode == "hybrid" else None,
            "retrieval_mode": mode,
        }
        for item, score in ranked
        if item in records
    ]

    top, rerank_info = rerank(query, chunks, top_k=k, provider=reranker)
    timings["rerank_ms"] = rerank_info["latency_ms"]
    info = {
        "mode": mode,
        "reranker": reranker,
        "reranker_applied": rerank_info["applied"],
        "reranker_error": rerank_info["error"],
        "candidates": len(chunks),
        "timings": timings,
    }
    return top, info
