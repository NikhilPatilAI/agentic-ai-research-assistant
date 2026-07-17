"""
RAGAS evaluation framework integration.
Evaluates RAG pipeline quality across 4 metrics:
- Faithfulness: Is the answer grounded in retrieved context?
- Answer Relevance: Does the answer address the question?
- Context Precision: Are retrieved chunks relevant to the question?
- Context Recall: Does retrieval cover all necessary information?
"""

import json
import os
import re
from statistics import mean


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(token) > 2
    }


def _overlap(left: str, right: str) -> float:
    left_tokens = _tokens(left)
    right_tokens = _tokens(right)
    if not left_tokens or not right_tokens:
        return 0.0
    return len(left_tokens & right_tokens) / len(left_tokens)


def _heuristic_evaluation(test_data: list[dict], warning: str | None = None) -> dict:
    """Deterministic fallback so /evaluate is useful without external evaluator setup."""
    faithfulness = []
    answer_relevancy = []
    context_precision = []
    context_recall = []
    warnings = []
    if warning:
        warnings.append(warning)

    for item in test_data:
        answer = item.get("generated_answer", "")
        contexts = " ".join(item.get("retrieved_contexts", []))
        ground_truth = item.get("ground_truth", "")
        question = item.get("question", "")

        if not answer:
            warnings.append(f"Missing generated_answer for: {question}")

        faithfulness.append(_overlap(answer, contexts or ground_truth))
        answer_relevancy.append(max(_overlap(question, answer), _overlap(ground_truth, answer)))
        context_precision.append(_overlap(question, contexts))
        context_recall.append(_overlap(ground_truth, contexts or answer))

    scores = {
        "faithfulness": round(mean(faithfulness) if faithfulness else 0.0, 4),
        "answer_relevancy": round(mean(answer_relevancy) if answer_relevancy else 0.0, 4),
        "context_precision": round(mean(context_precision) if context_precision else 0.0, 4),
        "context_recall": round(mean(context_recall) if context_recall else 0.0, 4),
        "evaluation_method": "heuristic_fallback",
        "sample_count": len(test_data),
        "warnings": warnings[:20],
    }
    scores["mean_score"] = round(
        sum(
            [
                scores["faithfulness"],
                scores["answer_relevancy"],
                scores["context_precision"],
                scores["context_recall"],
            ]
        )
        / 4,
        4,
    )
    return scores


def run_ragas_evaluation(test_queries_path: str = "evaluation/test_queries.json") -> dict:
    """
    Run full RAGAS evaluation suite on test query set.
    Returns evaluation scores per metric.
    """
    with open(test_queries_path, "r", encoding="utf-8") as file:
        test_data = json.load(file)

    if os.getenv("EVALUATION_BACKEND", "heuristic").lower() != "ragas":
        return _heuristic_evaluation(
            test_data,
            "Using local heuristic evaluator. Set EVALUATION_BACKEND=ragas to run RAGAS.",
        )

    eval_data = {
        "question": [item["question"] for item in test_data],
        "answer": [item["generated_answer"] for item in test_data],
        "contexts": [item["retrieved_contexts"] for item in test_data],
        "ground_truth": [item["ground_truth"] for item in test_data],
    }

    import pandas as pd
    from datasets import Dataset
    dataset = Dataset.from_dict(eval_data)

    try:
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness

        results = evaluate(
            dataset=dataset,
            metrics=[
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            ],
            raise_exceptions=False,
        )
    except Exception as exc:
        return _heuristic_evaluation(test_data, f"RAGAS unavailable: {type(exc).__name__}: {exc}")

    scores = {
        "faithfulness": round(results["faithfulness"], 4),
        "answer_relevancy": round(results["answer_relevancy"], 4),
        "context_precision": round(results["context_precision"], 4),
        "context_recall": round(results["context_recall"], 4),
        "mean_score": round(
            sum(
                [
                    results["faithfulness"],
                    results["answer_relevancy"],
                    results["context_precision"],
                    results["context_recall"],
                ]
            )
            / 4,
            4,
        ),
        "evaluation_method": "ragas",
        "sample_count": len(test_data),
        "warnings": [],
    }

    pd.DataFrame([scores]).to_csv("evaluation/ragas_results.csv", index=False)
    print("\nRAGAS Evaluation Results:")
    for metric, score in scores.items():
        print(f"   {metric}: {score}")

    return scores


def evaluate_single_query(
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str,
) -> dict:
    """Evaluate a single query for quick testing."""
    if os.getenv("EVALUATION_BACKEND", "heuristic").lower() != "ragas":
        scores = _heuristic_evaluation(
            [
                {
                    "question": question,
                    "generated_answer": answer,
                    "retrieved_contexts": contexts,
                    "ground_truth": ground_truth,
                }
            ]
        )
        return {
            "faithfulness": scores["faithfulness"],
            "answer_relevancy": scores["answer_relevancy"],
            "context_precision": scores["context_precision"],
        }

    from datasets import Dataset
    try:
        from ragas import evaluate
        from ragas.metrics import answer_relevancy, context_precision, faithfulness

        dataset = Dataset.from_dict(
            {
                "question": [question],
                "answer": [answer],
                "contexts": [contexts],
                "ground_truth": [ground_truth],
            }
        )

        results = evaluate(
            dataset=dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
            raise_exceptions=False,
        )
    except Exception:
        scores = _heuristic_evaluation(
            [
                {
                    "question": question,
                    "generated_answer": answer,
                    "retrieved_contexts": contexts,
                    "ground_truth": ground_truth,
                }
            ]
        )
        return {
            "faithfulness": scores["faithfulness"],
            "answer_relevancy": scores["answer_relevancy"],
            "context_precision": scores["context_precision"],
        }

    return {
        "faithfulness": round(results["faithfulness"], 4),
        "answer_relevancy": round(results["answer_relevancy"], 4),
        "context_precision": round(results["context_precision"], 4),
    }
