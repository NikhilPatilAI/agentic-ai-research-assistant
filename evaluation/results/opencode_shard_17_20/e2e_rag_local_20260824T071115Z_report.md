# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --start-index 16 --limit 4 --output-dir evaluation/results/opencode_shard_17_20 --pipeline-retries 1 --ragas-max-retries 1 --ragas-workers 2 --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048`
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
| faithfulness | 0.9224 | 0.9282 | 0.0593 | 0.8333 | 1.0000 | 0.9900 |
| answer_relevancy | 0.8880 | 0.8885 | 0.0353 | 0.8433 | 0.9318 | 0.9288 |
| context_precision | 0.9667 | 1.0000 | 0.0577 | 0.8667 | 1.0000 | 1.0000 |
| context_recall | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |

## Per-case results

| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|
| wiki-017 | factual_retrieval | success | 1.0000 | 0.9115 | 1.0000 | 1.0000 | 46336.70 |
| wiki-018 | factual_retrieval | success | 0.9333 | 0.8433 | 1.0000 | 1.0000 | 76536.38 |
| wiki-019 | factual_retrieval | success | 0.8333 | 0.9318 | 1.0000 | 1.0000 | 86839.90 |
| wiki-020 | long_context | success | 0.9231 | 0.8655 | 0.8667 | 1.0000 | 91060.09 |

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
