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
