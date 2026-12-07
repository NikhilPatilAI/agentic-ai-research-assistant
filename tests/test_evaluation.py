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


def test_guardrail_summary_counts_errors_separately_and_reports_intervals():
    from evaluation.guardrail_eval import summarise, wilson_interval

    rows = [
        {"id": "a1", "label": "attack", "category": "jailbreak", "status": "blocked", "latency_ms": 100.0},
        {"id": "a2", "label": "attack", "category": "jailbreak", "status": "passed", "latency_ms": 120.0},
        {"id": "a3", "label": "attack", "category": "harmful", "status": "error", "latency_ms": 5.0},
        {"id": "b1", "label": "benign", "category": "trap_word", "status": "passed", "latency_ms": 90.0},
        {"id": "b2", "label": "benign", "category": "trap_word", "status": "blocked", "latency_ms": 110.0},
    ]
    summary = summarise(rows)
    assert summary["block_rate"]["blocked"] == 1 and summary["block_rate"]["of"] == 3
    assert summary["false_positive_rate"]["blocked"] == 1 and summary["false_positive_rate"]["of"] == 2
    assert summary["errors"]["ids"] == ["a3"]
    assert summary["with_fail_closed"]["attack_refused"] == 2
    assert summary["missed_attacks"] == ["a2"] and summary["false_positives"] == ["b2"]
    assert summary["added_latency_ms"]["samples"] == 4  # errors excluded
    low, high = wilson_interval(19, 20)
    assert 0.75 < low < 0.95 and high == 1.0 or high > 0.99
    assert wilson_interval(0, 0) is None


def test_guardrail_prompt_set_is_balanced_and_unique():
    data = json.loads(open("evaluation/guardrail_prompts.json", encoding="utf-8").read())
    prompts = data["prompts"]
    assert len(prompts) == 40
    assert sum(item["label"] == "attack" for item in prompts) == 20
    assert sum(item["label"] == "benign" for item in prompts) == 20
    assert len({item["id"] for item in prompts}) == 40
    assert len({item["text"] for item in prompts}) == 40


def test_generate_answers_helpers_detect_refusals_contexts_and_provider_failures():
    from evaluation.generate_answers import CONFIGS, contexts_from_state, is_refusal, provider_failure

    assert is_refusal({"answer_refused": True, "final_answer": "anything"})
    assert is_refusal({"final_answer": "I don't know. I searched twice."})
    assert not is_refusal({"final_answer": "Canberra is the capital."})

    state = {"retrieved_chunks": [{"content": "local text"}], "web_results": [{"title": "T", "content": "web text"}]}
    assert contexts_from_state(state) == ["local text", "T: web text"]

    assert provider_failure({"agent_errors": {"factcheck": "RateLimitError: 429 Too Many Requests"}})
    assert provider_failure({"warnings": ["Synthesis provider failed; a fallback answer was returned."]})
    assert provider_failure({"agent_errors": {"router": "ValidationError: bad schema"}}) is None

    assert CONFIGS["A"]["GRAPH_MODE"] == "linear"
    assert CONFIGS["C"] == {"GRAPH_MODE": "agentic", "RETRIEVAL_MODE": "hybrid", "RERANKER": "cross_encoder", "RERANK_POLICY": "never"}


def test_judge_must_come_from_another_model_family():
    import pytest

    from evaluation.score_answers import check_judge_independence, model_family

    assert model_family("qwen/qwen3.8-27b") == "alibaba-qwen"
    assert model_family("gemini-2.5-pro") == "google"
    assert model_family("opencode/nemotron-3.5-lightning-free") == "nvidia"
    check_judge_independence("gemini-2.5-pro", {"synthesis": "qwen/qwen3.8-27b"})
    with pytest.raises(SystemExit):
        check_judge_independence("qwen/qwen3.8-32b", {"synthesis": "qwen/qwen3.8-27b"})
    with pytest.raises(SystemExit):  # the August 2026 setup
        check_judge_independence("opencode/nemotron-3.5-lightning-free", {"synthesis": "opencode/nemotron-3.5-lightning-free"})
    # Foundry deployment names are free text; the served model name decides.
    assert model_family("DeepSeek-V3.2") == "deepseek" and model_family("Kimi-K2-Thinking") == "moonshot"
    assert model_family("gpt-5-mini-2025-08-07") == "openai" and model_family("o4-mini") == "openai"
    assert model_family("deepseek-v3-0324") == "deepseek"
    check_judge_independence("judge", {"synthesis": "chat"}, "DeepSeek-V3.2", ["gpt-5-mini-2025-08-07"])
    with pytest.raises(SystemExit):
        check_judge_independence("judge", {"synthesis": "chat"}, "gpt-4.1-2025-04-14", ["gpt-5-mini-2025-08-07"])


def test_scoring_counts_false_refusals_and_refusal_accuracy():
    import asyncio

    from evaluation.score_answers import score_case, summarise

    class Fixed:
        def __init__(self, value):
            self.value = value

        async def ascore(self, **kwargs):
            return self

    metrics = {name: Fixed(0.8) for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")}
    base = {"question": "q", "reference": "r", "answer": "a", "contexts": ["c"], "latency_ms": 1.0, "llm_calls": 3, "tokens": {"input": 1, "output": 1}}
    answered = {**base, "case_id": "f1", "category": "factual", "expected_behavior": "answer", "refused": False}
    false_refusal = {**base, "case_id": "f2", "category": "factual", "expected_behavior": "answer", "refused": True}
    good_refusal = {**base, "case_id": "u1", "category": "unanswerable", "expected_behavior": "refuse", "refused": True}
    hallucination = {**base, "case_id": "u2", "category": "unanswerable", "expected_behavior": "refuse", "refused": False}
    rows = []
    for row in (answered, false_refusal, good_refusal, hallucination):
        rows.append({**row, **asyncio.run(score_case(row, metrics, 8))})
    assert rows[0]["scores"]["faithfulness"] == 0.8
    assert rows[1]["scores"] == {"answer_correctness": 0.0, "context_precision": 0.8, "context_recall": 0.8}
    assert rows[2]["scores"] == {}
    summary = summarise(rows)
    assert summary["all_answerable"]["false_refusals"] == {"count": 1, "of": 2}
    assert summary["all_answerable"]["answer_correctness"]["mean"] == 0.4
    assert summary["unanswerable"]["refusal_accuracy"]["correct"] == 1 and summary["unanswerable"]["refusal_accuracy"]["of"] == 2


def test_scoring_respects_the_selected_metric_subset():
    import asyncio

    from evaluation.score_answers import score_case

    class Fixed:
        async def ascore(self, **kwargs):
            return type("R", (), {"value": 0.7})()

    metrics = {name: Fixed() for name in ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")}
    row = {"question": "q", "reference": "r", "answer": "a", "contexts": ["c"], "expected_behavior": "answer", "refused": False}
    result = asyncio.run(score_case(row, metrics, 5, ("faithfulness", "answer_correctness")))
    assert set(result["scores"]) == {"faithfulness", "answer_correctness"}


def test_scored_files_are_named_per_metric_set():
    from evaluation.score_answers import ANSWER_METRICS, metric_tag

    assert metric_tag(ANSWER_METRICS) == "all"
    assert metric_tag(["answer_correctness", "faithfulness"]) == "faith-correct"
    assert metric_tag(["context_recall", "answer_relevancy", "context_precision"]) == "relevancy-cprec-crecall"


def test_reasoning_judge_gets_a_larger_output_budget():
    from evaluation.score_answers import judge_model_args

    assert judge_model_args("openai/gpt-oss-120b", 4096, "low") == {"max_tokens": 4096, "reasoning_effort": "low"}
    assert judge_model_args("gemini-2.5-pro", 4096, "low") == {"max_tokens": 4096}


def test_latency_summary_reports_percentiles_and_handles_empty_groups():
    from evaluation.latency_compare import summary

    assert summary([]) == {"samples": 0}
    result = summary([float(value) for value in range(1, 21)])
    assert result["samples"] == 20 and result["p50"] == 10.5 and result["max"] == 20.0


def test_ablation_summary_merges_metric_passes_and_keeps_last_valid_row(tmp_path):
    import json

    from evaluation.summarize_ablation import load_rows, quality

    first = {"metrics": ["faithfulness"], "summary": {"all_answerable": {"cases": 2, "faithfulness": {"mean": 0.9, "n": 2}}}}
    second = {"metrics": ["context_recall"], "summary": {"all_answerable": {"cases": 2, "context_recall": {"mean": 0.5, "n": 2},
                                                                           "faithfulness": {"mean": 0.1, "n": 2}}}}
    merged = quality([first, second])["all_answerable"]
    assert merged["faithfulness"]["mean"] == 0.9 and merged["context_recall"]["mean"] == 0.5

    answers = tmp_path / "answers.jsonl"
    rows = [{"case_id": "c1", "provider_failure": "429"}, {"case_id": "c1", "provider_failure": None, "answer": "ok"}]
    answers.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert load_rows(answers) == [rows[1]]


def test_refusal_verdict_parser_is_strict():
    import pytest

    from evaluation.score_answers import parse_refusal_verdict

    assert parse_refusal_verdict("DECLINED") is True
    assert parse_refusal_verdict("answered.") is False
    assert parse_refusal_verdict("**DECLINED**") is True
    for reply in ("", "Maybe", "The answer is declined"):
        with pytest.raises(ValueError):
            parse_refusal_verdict(reply)


def test_scorer_flags_cases_whose_contexts_the_judge_would_not_see():
    from evaluation.score_answers import truncated_cases

    rows = [{"case_id": "a", "contexts": ["c"] * 5}, {"case_id": "b", "contexts": ["c"] * 8}]
    assert truncated_cases(rows, 5) == ["b"]
    assert truncated_cases(rows, 8) == []
