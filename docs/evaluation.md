# Evaluation

> **History, August 2026.** This page describes the earlier evaluation harnesses and their
> results. Current results and their files are listed in the [README](../README.md#measured-results)
> and [claims and evidence](CLAIMS_AND_EVIDENCE.md). The models named below (LLaMA 3.3 70B,
> LLaMA 4 Scout) are not served by Groq as of 2026-12-01.

`evaluation/model_ab_dataset.json` contains ten curated cases across factual research, multi-hop reasoning, freshness, local RAG, conflicting evidence, insufficient evidence, citations, long context, reasoning, and failure handling. References are explicitly marked as curated from supplied context or derived from the implemented architecture.

The A/B harness first lists models from the configured Groq account and never guesses a Scout identifier. On 2026-08-12, LLaMA 3.3 70B was present and no model ID containing both `llama-4` and `scout` was present. Result status is `blocked_missing_model`; no quality or latency comparison was generated. MLflow run: `0000b15572d24b66b12a1dd6c65eea0d`.

When both models are available, the harness uses identical cases, context, prompts, and decoding settings. It records success, heuristic faithfulness/relevancy/context precision, citation validity, approximate output tokens, latency, and TTFT. It reports mean, median, standard deviation, p50, and p95. Ten cases are too few for a strong significance claim; none is made.

The semantic-cache dataset contains exact repeats, paraphrases, date/entity-sensitive variants, and unrelated questions. Primary metric:

```text
(baseline external calls - cached external calls) / baseline external calls * 100
```

The 2026-08-12 live run observed 44 baseline versus 29 cached external call attempts (34.09%), 30% fewer LLM calls, 42.86% fewer Tavily calls, 30% cache hits, three true-positive hits, zero false positives, and one false-negative miss. Mean latency improved only 0.28% because rate-limit delays dominated. Groq daily rate-limit failures occurred, so the run failed the strict reporting gate (`valid_for_resume_claim=false` in that file, now named `valid_for_reporting`); it is diagnostic evidence, not a result. MLflow run: `175d5d667c154ca5b360971bb72d29b3`.
