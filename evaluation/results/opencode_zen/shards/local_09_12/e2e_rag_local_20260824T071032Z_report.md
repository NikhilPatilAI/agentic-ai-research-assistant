# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --start-index 8 --limit 4 --output-dir evaluation/results/opencode_shard_09_12 --pipeline-retries 1 --ragas-max-retries 1 --ragas-workers 2 --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048`
- Mode: `local`
- Dataset: `evaluation\e2e_rag_dataset.json` (4 cases)
- Generation model: `opencode/nemotron-3.5-lightning-free`
- Evaluator model: `opencode/nemotron-3.5-lightning-free`
- Embeddings: `all-MiniLM-L6-v2`
- Vector backend: `faiss`
- RAGAS: `0.1.21`
- MLflow run ID: `not recorded`

## Aggregate RAGAS metrics

| Metric | Mean | Median | Stddev | Min | Max | P95 |
|---|---:|---:|---:|---:|---:|---:|
| faithfulness | 0.7917 | 1.0000 | 0.3608 | 0.1667 | 1.0000 | 1.0000 |
| answer_relevancy | 0.7991 | 0.8518 | 0.1134 | 0.6050 | 0.8879 | 0.8845 |
| context_precision | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| context_recall | 0.7500 | 1.0000 | 0.4330 | 0.0000 | 1.0000 | 1.0000 |

## Per-case results

| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|
| wiki-009 | factual_retrieval | success | 1.0000 | 0.8388 | 1.0000 | 1.0000 | 73949.72 |
| wiki-010 | factual_retrieval | success | 1.0000 | 0.8879 | 1.0000 | 1.0000 | 72508.21 |
| wiki-011 | long_context | success | 1.0000 | 0.8649 | 1.0000 | 1.0000 | 56828.68 |
| wiki-012 | factual_retrieval | success | 0.1667 | 0.6050 | 1.0000 | 0.0000 | 87205.03 |

## Validity

- methodologically_valid: `true`
- valid_for_resume_claim: `false`
- Invalid reasons:
  - only 4 defensible cases completed; 20 required
  - test suite was not verified by this evaluation command
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
