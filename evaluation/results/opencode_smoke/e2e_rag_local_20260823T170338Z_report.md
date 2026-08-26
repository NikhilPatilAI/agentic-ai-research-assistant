# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider orcarouter --generation-model deepseek/deepseek-v4-pro-free --evaluator-model deepseek/deepseek-v4-pro-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --limit 1 --output-dir evaluation/results/opencode_smoke --pipeline-retries 1 --ragas-max-retries 1 --evaluator-min-interval 2 --evaluator-timeout 300 --evaluator-max-tokens 4096 --generation-max-tokens 1024`
- Mode: `local`
- Dataset: `evaluation\e2e_rag_dataset.json` (1 cases)
- Generation model: `deepseek/deepseek-v4-pro-free`
- Evaluator model: `deepseek/deepseek-v4-pro-free`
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
| wiki-001 | factual_retrieval | failed | n/a | n/a | n/a | n/a | 17043.58 |

## Validity

- methodologically_valid: `false`
- valid_for_resume_claim: `false`
- Invalid reasons:
  - 1 case(s) failed or were invalid
  - case wiki-001: ragas:RateLimitError: Error code: 429 - {'error': {'code': 'free_rate_limited', 'message': 'free model capacity is limited right now — upgrade or top up to get higher, more stable limits: https://www.orcarouter.ai/console/billing | Recharging will increase your access frequency. (request id: 202608231704548965796428268d9d6ICrwQyNU)', 'type': 'orcarouter_api_error'}}
  - only 0 defensible cases completed; 20 required
  - test suite was not verified by this evaluation command
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
