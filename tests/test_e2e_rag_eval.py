import json
import math

import pytest

from agents.factcheck_agent import _parse_factcheck_json
from core.model_provider import ModelProviderRegistry, has_model_credentials
from evaluation.e2e_rag_eval import (
    EvaluationValidationError,
    _config_fingerprint,
    _append_checkpoint,
    calculate_summary,
    load_checkpoint,
    load_gold_dataset,
    merge_token_usage,
    map_pipeline_state,
    pipeline_state_to_contexts,
    provider_fallback_detected,
    validate_pipeline_output,
    validate_ragas_scores,
)


def config():
    return {
        "vector_backend": "faiss",
        "generation_model": "model-a",
        "evaluator_model": "model-b",
        "seed": 42,
        "dataset_sha256": "abc",
        "git_commit": "123",
    }


def successful_row(case_id="case-1", category="factual"):
    return {
        "case_id": case_id,
        "category": category,
        "status": "success",
        "faithfulness": 0.8,
        "answer_relevancy": 0.7,
        "context_precision": 0.6,
        "context_recall": 0.5,
        "evaluation_method": "ragas",
        "real_pipeline": True,
        "ragas_contexts": ["real context"],
        "provider_fallback_detected": False,
        "final_answer": "answer",
        "citations": ["source"],
        "citation_context_coverage": 1.0,
        "grounding_status": True,
        "agent_errors": {},
        "latency_ms": 100.0,
    }


def test_strict_mode_rejects_heuristic_fallback():
    with pytest.raises(EvaluationValidationError, match="requires ragas"):
        validate_ragas_scores({metric: 0.5 for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}, "heuristic_fallback")


def test_dataset_schema_validation(tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps([{"id": "only-id"}]), encoding="utf-8")
    with pytest.raises(EvaluationValidationError, match="missing"):
        load_gold_dataset(path)


def test_mapping_pipeline_state_to_actual_contexts():
    state = {
        "retrieved_chunks": [{"content": "local fact", "metadata": {"source": "doc"}}],
        "web_results": [{"title": "web", "url": "https://example.test", "content": "web fact"}],
    }
    local, web, combined = pipeline_state_to_contexts(state)
    assert local == ["doc\nlocal fact"]
    assert web == ["web https://example.test\nweb fact"]
    assert combined == local + web


def test_error_sentinels_are_not_contexts():
    state = {"retrieved_chunks": [{"content": "Vector retrieval unavailable: broken", "metadata": {"source": "local"}}], "web_results": [{"title": "Web search unavailable", "content": "could not run for query"}]}
    assert pipeline_state_to_contexts(state) == ([], [], [])


def test_empty_answer_rejected():
    with pytest.raises(EvaluationValidationError, match="empty generated answer"):
        validate_pipeline_output("", ["context"], False)


def test_empty_context_rejected():
    with pytest.raises(EvaluationValidationError, match="empty real contexts"):
        validate_pipeline_output("answer", [], False)


def test_nan_rejected():
    scores = {metric: 0.5 for metric in ("faithfulness", "answer_relevancy", "context_precision", "context_recall")}
    scores["faithfulness"] = math.nan
    with pytest.raises(EvaluationValidationError, match="NaN"):
        validate_ragas_scores(scores)


def test_nested_groq_token_usage_merges_for_ragas_batching():
    assert merge_token_usage(
        {"completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 4}},
        {"completion_tokens": 7, "completion_tokens_details": {"reasoning_tokens": 3}},
    ) == {"completion_tokens": 17, "completion_tokens_details": {"reasoning_tokens": 7}}


def test_openrouter_provider_selection_preserves_groq_default(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.setenv("PRIMARY_MODEL", "vendor/model:free")
    registry = ModelProviderRegistry.from_env()
    assert registry.for_role("synthesis").provider_name == "openrouter"
    assert registry.for_role("synthesis").model == "vendor/model:free"
    assert has_model_credentials() is True


def test_openrouter_credentials_do_not_fall_back_to_groq(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "groq-only")
    assert has_model_credentials() is False


def test_orcarouter_provider_matches_opencode_free_model(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "orcarouter")
    monkeypatch.setenv("ORCAROUTER_API_KEY", "test-only")
    monkeypatch.delenv("PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("ORCAROUTER_MODEL", raising=False)
    registry = ModelProviderRegistry.from_env()
    provider = registry.for_role("synthesis")
    assert provider.provider_name == "orcarouter"
    assert provider.model == "deepseek/deepseek-v4-pro-free"
    assert has_model_credentials() is True


def test_opencode_provider_uses_installed_free_model_without_api_key(monkeypatch):
    monkeypatch.setenv("MODEL_PROVIDER", "opencode")
    monkeypatch.delenv("PRIMARY_MODEL", raising=False)
    monkeypatch.delenv("OPENCODE_MODEL", raising=False)
    registry = ModelProviderRegistry.from_env()
    provider = registry.for_role("research")
    assert provider.provider_name == "opencode"
    assert provider.model == "opencode/nemotron-3.5-lightning-free"


def test_provider_fallback_detection():
    assert provider_fallback_detected({"final_answer": "I found source material, but the synthesis LLM is not configured or did not return valid structured output."})
    assert provider_fallback_detected({"final_answer": "answer", "warnings": ["Fact-check provider failed; deterministic source-presence fallback was used."]})


def test_factcheck_parser_accepts_reasoning_prefixed_json():
    parsed = _parse_factcheck_json(
        'analysis text\n```json\n{"is_grounded": true, "confidence_score": 0.8, "grounding_sources": ["doc"]}\n```'
    )
    assert parsed["is_grounded"] is True


def test_output_mapping_schema():
    case = {"id": "wiki-1", "category": "factual", "question": "Q", "ground_truth": "G", "source": "doc", "source_chunk_id": "chunk"}
    state = {"final_answer": "A", "retrieved_chunks": [{"content": "C", "metadata": {"source": "doc"}}], "web_results": [], "citations": ["doc"], "is_grounded": True, "warnings": [], "agent_errors": {}, "agent_timings": {}, "timings": {}, "latency_ms": 12.0}
    row = map_pipeline_state(case, state, config())
    assert {"case_id", "final_answer", "ragas_contexts", "generation_model", "evaluator_model", "status"} <= set(row)
    assert row["citation_context_coverage"] == 1.0


def test_resume_safety_gate_requires_twenty_and_tests():
    rows = [successful_row(f"case-{index}") for index in range(19)]
    summary = calculate_summary(rows, config(), tests_passed=True)
    assert summary["methodologically_valid"] is True
    assert summary["valid_for_resume_claim"] is False
    assert "20 required" in " ".join(summary["invalid_reasons"])
    rows.append(successful_row("case-20"))
    assert calculate_summary(rows, config(), tests_passed=True)["valid_for_resume_claim"] is True
    assert calculate_summary(rows, config(), tests_passed=False)["valid_for_resume_claim"] is False


def test_checkpoint_resume_keeps_latest_row(tmp_path):
    path = tmp_path / "checkpoint.jsonl"
    first = {"case_id": "case-1", "status": "failed", "config_fingerprint": "fingerprint"}
    second = {"case_id": "case-1", "status": "success", "config_fingerprint": "fingerprint"}
    _append_checkpoint(path, first)
    _append_checkpoint(path, second)
    assert load_checkpoint(path, "fingerprint")["case-1"]["status"] == "success"
    with pytest.raises(EvaluationValidationError, match="mismatch"):
        load_checkpoint(path, "different")


def test_checkpoint_fingerprint_is_stable_across_safe_limit_expansion():
    one_case = {**config(), "dataset_size": 1, "category_distribution": {"factual": 1}}
    full = {
        **config(),
        "dataset_size": 20,
        "category_distribution": {"factual": 16, "long_context": 4},
    }
    assert _config_fingerprint(one_case) == _config_fingerprint(full)


def test_aggregate_metrics_reproduce_per_case_values():
    rows = [successful_row("a"), successful_row("b")]
    rows[1]["faithfulness"] = 0.4
    summary = calculate_summary(rows, config(), tests_passed=True)
    assert summary["ragas_metrics"]["faithfulness"]["mean"] == pytest.approx(0.6)
    assert summary["ragas_metrics"]["faithfulness"]["min"] == 0.4
    assert summary["nan_score_count"] == 0
