"""
Retrieval Agent: Queries ChromaDB and reranks local knowledge base chunks.
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor

from core.state import AgentState
from retrieval.reranker import rerank_results
from retrieval.vectorstore import query_keywordstore, query_vectorstore


def run_retrieval_agent(state: AgentState) -> AgentState:
    """Retrieve and rerank relevant local knowledge base chunks."""
    state["retrieval_attempts"] = state.get("retrieval_attempts", 0) + 1
    if not state.get("include_vector_search", True):
        state["retrieved_chunks"] = []
        state.setdefault("warnings", []).append("Vector search disabled for this request.")
        return state

    n_results = int(os.getenv("MAX_RETRIEVAL_RESULTS", 10))
    top_k = int(os.getenv("RERANK_TOP_K", 5))

    try:
        timings = state.setdefault("timings", {})
        def vector_search():
            started = time.perf_counter()
            value = query_vectorstore(state["query"], n_results=n_results)
            return value, (time.perf_counter() - started) * 1000

        def keyword_search():
            started = time.perf_counter()
            value = query_keywordstore(state["query"], n_results=n_results)
            return value, (time.perf_counter() - started) * 1000

        with ThreadPoolExecutor(max_workers=2) as executor:
            vector_future = executor.submit(vector_search)
            keyword_future = executor.submit(keyword_search)
            chunks, vector_ms = vector_future.result()
            keywords, keyword_ms = keyword_future.result()
        timings["vector_search_ms"] = round(vector_ms, 2)
        timings["keyword_search_ms"] = round(keyword_ms, 2)
        seen = {chunk.get("content") for chunk in chunks}
        chunks.extend(chunk for chunk in keywords if chunk.get("content") not in seen)
        rerank_started = time.perf_counter()
        policy = os.getenv("RERANK_POLICY", "auto").lower()
        should_rerank = policy == "always" or (
            policy == "auto" and bool(os.getenv("COHERE_API_KEY")) and len(chunks) > 1
        )
        reranked = rerank_results(state["query"], chunks, top_k=top_k) if should_rerank else chunks[:top_k]
        timings["rerank_ms"] = round((time.perf_counter() - rerank_started) * 1000, 2)
        timings["reranker_applied"] = should_rerank
    except Exception as exc:
        state.setdefault("agent_errors", {})["retrieval_provider"] = (
            f"{type(exc).__name__}: {exc}"
        )
        state.setdefault("warnings", []).append(
            "Local retrieval failed; an error sentinel was returned."
        )
        reranked = [
            {
                "content": f"Vector retrieval unavailable: {exc}",
                "metadata": {"source": "local_vectorstore"},
                "similarity_score": 0.0,
                "rerank_score": 0.0,
            }
        ]

    state["retrieved_chunks"] = reranked[:top_k]
    state["total_tokens_used"] = state.get("total_tokens_used", 0)
    return state
