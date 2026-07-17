import json

from evaluation.ragas_eval import evaluate_single_query, run_ragas_evaluation


def test_test_queries_shape():
    with open("evaluation/test_queries.json", "r", encoding="utf-8") as file:
        data = json.load(file)

    assert len(data) == 10
    assert {"question", "generated_answer", "retrieved_contexts", "ground_truth"} <= set(data[0])


def test_evaluation_heuristic_fallback(tmp_path, monkeypatch):
    monkeypatch.delenv("EVALUATION_BACKEND", raising=False)
    test_file = tmp_path / "queries.json"
    test_file.write_text(
        json.dumps(
            [
                {
                    "question": "What is RAG?",
                    "generated_answer": "RAG uses retrieved context to answer questions.",
                    "retrieved_contexts": ["RAG retrieves context before answering."],
                    "ground_truth": "RAG retrieves context and uses it for answers.",
                }
            ]
        ),
        encoding="utf-8",
    )

    result = run_ragas_evaluation(str(test_file))

    assert result["evaluation_method"] == "heuristic_fallback"
    assert result["sample_count"] == 1
    assert 0.0 <= result["mean_score"] <= 1.0


def test_single_query_evaluation_fallback(monkeypatch):
    monkeypatch.delenv("EVALUATION_BACKEND", raising=False)
    result = evaluate_single_query(
        "What is RAG?",
        "RAG retrieves context before answering.",
        ["RAG systems retrieve context."],
        "RAG retrieves context and uses it to answer.",
    )

    assert {"faithfulness", "answer_relevancy", "context_precision"} <= set(result)
