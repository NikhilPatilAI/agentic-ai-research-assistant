"""
Cohere cross-encoder reranking for precision retrieval.
Takes top-N semantic search results and reranks them for relevance.
"""

import os

import cohere

from evaluation.call_counter import external_calls


def rerank_results(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """
    Rerank ChromaDB results using Cohere cross-encoder.

    Why reranking matters:
    - Vector similarity finds semantically similar chunks
    - Cross-encoder reranking scores actual query-document relevance
    - Significantly improves precision for complex queries
    """
    if not chunks:
        return chunks

    if not os.getenv("COHERE_API_KEY"):
        return chunks[:top_k]

    co = cohere.Client(api_key=os.getenv("COHERE_API_KEY"))
    documents = [chunk["content"] for chunk in chunks]

    external_calls.increment("cohere")
    response = co.rerank(
        model="rerank-english-v3.0",
        query=query,
        documents=documents,
        top_n=min(top_k, len(documents)),
        return_documents=True,
    )

    reranked = []
    for result in response.results:
        original_chunk = chunks[result.index]
        original_chunk["rerank_score"] = result.relevance_score
        reranked.append(original_chunk)

    reranked.sort(key=lambda item: item["rerank_score"], reverse=True)
    return reranked
