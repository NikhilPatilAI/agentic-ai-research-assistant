# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider openrouter --generation-model nvidia/nemotron-3.5-lightning:free --evaluator-model nvidia/nemotron-3.5-lightning:free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --limit 2 --output-dir evaluation/results/openrouter_smoke --pipeline-retries 1 --ragas-max-retries 0 --evaluator-min-interval 3 --evaluator-timeout 180 --evaluator-max-tokens 1024 --generation-max-tokens 1024`
- Mode: `local`
- Dataset: `evaluation\e2e_rag_dataset.json` (2 cases)
- Generation model: `nvidia/nemotron-3.5-lightning:free`
- Evaluator model: `nvidia/nemotron-3.5-lightning:free`
- Embeddings: `all-MiniLM-L6-v2`
- Vector backend: `faiss`
- RAGAS: `0.1.21`
- MLflow run ID: `not recorded`

## Aggregate RAGAS metrics

| Metric | Mean | Median | Stddev | Min | Max | P95 |
|---|---:|---:|---:|---:|---:|---:|
| faithfulness | n/a | n/a | n/a | n/a | n/a | n/a |
| answer_relevancy | n/a | n/a | n/a | n/a | n/a | n/a |
| context_precision | n/a | n/a | n/a | n/a | n/a | n/a |
| context_recall | n/a | n/a | n/a | n/a | n/a | n/a |

## Per-case results

| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|
| wiki-001 | factual_retrieval | failed | n/a | n/a | n/a | n/a | 20683.36 |

## Validity

- methodologically_valid: `false`
- valid_for_resume_claim: `false`
- Invalid reasons:
  - 1 case(s) failed or were invalid
  - case wiki-001: ragas:LengthFinishReasonError: Could not parse response content as the length limit was reached - CompletionUsage(completion_tokens=1024, prompt_tokens=1981, total_tokens=3005, completion_tokens_details=CompletionTokensDetails(accepted_prediction_tokens=None, audio_tokens=0, reasoning_tokens=0, rejected_prediction_tokens=None, image_tokens=0), prompt_tokens_details=PromptTokensDetails(audio_tokens=0, cached_tokens=0, cache_write_tokens=0, video_tokens=0), cost=0, is_byok=False, cost_details={'upstream_inference_cost': 0, 'upstream_inference_prompt_cost': 0, 'upstream_inference_completions_cost': 0})
  - only 0 defensible cases completed; 20 required
  - test suite was not verified by this evaluation command
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
