"""Retrieval-quality and cross-backend overlap metrics."""

from __future__ import annotations


def retrieval_metrics(rankings: list[list[str]], relevant: list[set[str]], ks=(1, 5, 10)) -> dict:
    if len(rankings) != len(relevant) or not rankings:
        raise ValueError("rankings and relevant labels must be non-empty and aligned")
    result = {}
    for k in ks:
        retrieved_relevant = [set(items[:k]) & labels for items, labels in zip(rankings, relevant)]
        recalls = [len(matches) / len(labels) if labels else 0.0 for matches, labels in zip(retrieved_relevant, relevant)]
        result[f"recall_at_{k}"] = sum(recalls) / len(recalls)
        result[f"hit_rate_at_{k}"] = sum(bool(matches) for matches in retrieved_relevant) / len(retrieved_relevant)
    reciprocal_ranks = []
    for items, labels in zip(rankings, relevant):
        rank = next((index for index, item in enumerate(items, start=1) if item in labels), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
    result["mrr"] = sum(reciprocal_ranks) / len(reciprocal_ranks)
    return result


def top_k_overlap(left: list[list[str]], right: list[list[str]], k: int) -> float:
    if len(left) != len(right) or not left:
        raise ValueError("rankings must be non-empty and aligned")
    values = []
    for left_items, right_items in zip(left, right):
        a, b = set(left_items[:k]), set(right_items[:k])
        values.append(len(a & b) / max(len(a | b), 1))
    return sum(values) / len(values)


def graded_retrieval_metrics(
    rankings: list[list[str]],
    relevance: list[dict[str, int]],
    target: list[set[str]],
    ks=(1, 5, 10, 20),
    ndcg_k: int = 10,
    mrr_k: int = 10,
) -> dict:
    """Retrieval metrics with graded relevance.

    rankings   ranked chunk ids per query
    relevance  per query, chunk id -> grade (0 = not relevant). Any grade > 0 counts as an
               article-level hit.
    target     per query, the chunks that count for Recall@k and MRR (for generated questions:
               the single source chunk; for title queries: every chunk of the article)

    Recall@k   share of target chunks found in the top k, averaged over queries
    Hit@k      share of queries with any relevant chunk (grade > 0) in the top k
    MRR@10     mean of 1 / rank of the first target chunk within the top 10 (0 if absent)
    nDCG@10    graded: gain (2^grade - 1), log2 position discount, normalised by the ideal order
    """
    import math

    if not (len(rankings) == len(relevance) == len(target)) or not rankings:
        raise ValueError("rankings, relevance and target must be non-empty and aligned")
    result: dict[str, float] = {}
    for k in ks:
        recalls, hits = [], []
        for ranked, grades, wanted in zip(rankings, relevance, target):
            top = ranked[:k]
            recalls.append(len(set(top) & wanted) / len(wanted) if wanted else 0.0)
            hits.append(any(grades.get(item, 0) > 0 for item in top))
        result[f"recall_at_{k}"] = round(sum(recalls) / len(recalls), 4)
        result[f"hit_at_{k}"] = round(sum(hits) / len(hits), 4)
    reciprocal, ndcgs = [], []
    for ranked, grades, wanted in zip(rankings, relevance, target):
        rank = next((i for i, item in enumerate(ranked[:mrr_k], start=1) if item in wanted), None)
        reciprocal.append(1.0 / rank if rank else 0.0)
        dcg = sum((2 ** grades.get(item, 0) - 1) / math.log2(i + 1) for i, item in enumerate(ranked[:ndcg_k], start=1))
        ideal = sorted(grades.values(), reverse=True)[:ndcg_k]
        idcg = sum((2 ** grade - 1) / math.log2(i + 1) for i, grade in enumerate(ideal, start=1))
        ndcgs.append(dcg / idcg if idcg else 0.0)
    result[f"mrr_at_{mrr_k}"] = round(sum(reciprocal) / len(reciprocal), 4)
    result[f"ndcg_at_{ndcg_k}"] = round(sum(ndcgs) / len(ndcgs), 4)
    return result
