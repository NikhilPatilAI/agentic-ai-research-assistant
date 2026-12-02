import pytest


def test_model_ab_capability_blocks_missing_model_b():
    from evaluation.model_ab import capability_report

    report = capability_report(
        ["llama-3.3-70b-versatile"],
        model_a="llama-3.3-70b-versatile",
        model_b="meta-llama/llama-4-scout-17b-16e-instruct",
    )
    assert report["can_run"] is False
    assert report["model_a_available"] is True
    assert report["model_b_available"] is False


def test_model_ab_summary_reports_distribution_without_fake_significance():
    from evaluation.model_ab import summarize_samples

    summary = summarize_samples([100.0, 200.0, 300.0])
    assert summary["mean"] == pytest.approx(200.0)
    assert summary["median"] == 200.0
    assert summary["p95"] >= 200.0
    assert summary["sample_count"] == 3


def test_cache_reduction_metrics_keep_llm_and_total_calls_separate():
    from evaluation.semantic_cache_benchmark import reduction_metrics

    result = reduction_metrics(
        {"llm_calls": 10, "tavily_calls": 8, "cohere_calls": 2, "embedding_calls": 0, "total_provider_calls": 20},
        {"llm_calls": 6, "tavily_calls": 5, "cohere_calls": 2, "embedding_calls": 0, "total_provider_calls": 13},
    )
    assert result["external_call_reduction_pct"] == 35.0
    assert result["llm_call_reduction_pct"] == 40.0


def test_latency_summary_has_required_percentiles():
    from evaluation.latency_benchmark import summarize_latencies

    result = summarize_latencies([10, 20, 30, 40, 50])
    assert {"min", "mean", "median", "p50", "p90", "p95", "p99"} <= set(result)
    assert result["p50"] == 30.0


def test_question_generator_rejects_copied_and_unanswerable_questions():
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen", "scripts/generate_retrieval_questions.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    passage = "The Eiffel Tower was completed in 1889 for the Exposition Universelle in Paris."
    # "completed in 1889 for" is a 4-word run from the passage.
    copied = "Why was the Eiffel Tower completed in 1889 for visitors?"
    assert gen.shares_ngram(copied, passage) == "completed in 1889 for"
    assert gen.validate({"question": copied, "answer": "1889"}, passage, set()).startswith("copies 4")

    good = "In which year did the famous iron landmark in Paris open?"
    assert gen.shares_ngram(good, passage) is None
    assert gen.validate({"question": good, "answer": "1889"}, passage, set()) is None
    assert gen.validate({"question": good, "answer": "1901"}, passage, set()) == "answer not stated in the passage"
    assert gen.validate({"question": good, "answer": "1889"}, passage, {good.casefold()}) == "duplicate question"
    assert gen.validate({"question": "What does the passage say about the landmark?", "answer": "1889"}, passage, set()) == "question refers to the passage"
    assert gen.validate({"question": "Opening year?", "answer": "1889"}, passage, set()).startswith("question has")
    vague = "In which year did this famous iron landmark open to the public?"
    assert gen.validate({"question": vague, "answer": "1889"}, passage, set()).startswith("vague reference")
    circular = "Which Paris exposition was the Exposition Universelle landmark built for?"
    assert gen.validate({"question": circular, "answer": "Exposition Universelle"}, passage, set()) == "answer appears in the question"


def test_top_up_never_retries_a_chunk_dropped_in_any_earlier_round(tmp_path):
    import importlib.util
    import json

    spec = importlib.util.spec_from_file_location("gen", "scripts/generate_retrieval_questions.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)

    draft = tmp_path / "draft.jsonl"
    rows = [{"qid": f"q{i:03d}", "question": f"Q{i}?", "source_row_index": i, "document_id": f"d{i}"} for i in (1, 2, 3)]
    draft.write_text("".join(json.dumps(r) + "\n" for r in rows))
    earlier = {"qid": "q004", "question": "old?", "source_row_index": 40, "document_id": "d40", "drop_reason": "vague"}
    draft.with_suffix(".meta.json").write_text(json.dumps({"rejections": [{"row_index": 50, "reason": "copies"}], "dropped_after_review": [earlier]}))

    state = gen.load_previous(draft, {"q002"}, "vague subject")
    assert [r["qid"] for r in state["accepted"]] == ["q001", "q003"]
    assert {d["qid"] for d in state["dropped"]} == {"q002", "q004"}  # earlier drops are kept
    assert {1, 2, 3, 40, 50} <= state["attempted_rows"]  # dropped rows count as tried
    assert {"d2", "d40"} <= state["used_documents"]
    assert state["next_qid"] == 5
