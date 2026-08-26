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
