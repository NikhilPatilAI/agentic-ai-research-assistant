"""
Retrieval Agent: Queries ChromaDB and reranks local knowledge base chunks.
"""

import os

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
        chunks = query_vectorstore(state["query"], n_results=n_results)
        keywords = query_keywordstore(state["query"], n_results=n_results)
        seen = {chunk.get("content") for chunk in chunks}
        chunks.extend(chunk for chunk in keywords if chunk.get("content") not in seen)
        reranked = rerank_results(state["query"], chunks, top_k=top_k)
    except Exception as exc:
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
