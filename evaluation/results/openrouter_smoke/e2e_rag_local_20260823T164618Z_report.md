# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider openrouter --generation-model nvidia/nemotron-3.5-lightning:free --evaluator-model nvidia/nemotron-3.5-lightning:free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --limit 2 --output-dir evaluation/results/openrouter_smoke --pipeline-retries 1 --ragas-max-retries 0 --evaluator-min-interval 3 --evaluator-timeout 300 --evaluator-max-tokens 4096 --generation-max-tokens 1024`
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
| wiki-001 | factual_retrieval | failed | n/a | n/a | n/a | n/a | 22059.88 |

## Validity

- methodologically_valid: `false`
- valid_for_resume_claim: `false`
- Invalid reasons:
  - 1 case(s) failed or were invalid
  - case wiki-001: ragas:RateLimitError: Error code: 429 - {'error': {'message': 'Rate limit exceeded: free-models-per-day. Add 10 credits to unlock 1000 free model requests per day', 'code': 429, 'metadata': {'headers': {'X-RateLimit-Limit': '50', 'X-RateLimit-Remaining': '0', 'X-RateLimit-Reset': '1787529600000'}, 'limit_source': 'openrouter_free_tier_daily', 'remedy_hint': 'Wait for the daily reset (see X-RateLimit-Reset), or purchase credits to raise your free-model daily limit.', 'provider_name': None}}, 'user_id': 'user_2vXr4SeNnDqowBLWaBysMGxKbxg'}
  - only 0 defensible cases completed; 20 required
  - test suite was not verified by this evaluation command
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
