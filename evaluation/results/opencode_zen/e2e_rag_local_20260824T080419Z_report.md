# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --output-dir evaluation/results/opencode_zen --pipeline-retries 1 --ragas-max-retries 1 --ragas-workers 4 --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048 --verify-tests --resume --resume-from evaluation/results/opencode_shard_05_08/e2e_rag_checkpoint_local.jsonl --resume-from evaluation/results/opencode_shard_09_12/e2e_rag_checkpoint_local.jsonl --resume-from evaluation/results/opencode_shard_13_16/e2e_rag_checkpoint_local.jsonl --resume-from evaluation/results/opencode_shard_17_20/e2e_rag_checkpoint_local.jsonl`
- Mode: `local`
- Dataset: `evaluation\e2e_rag_dataset.json` (20 cases)
- Generation model: `opencode/nemotron-3.5-lightning-free`
- Evaluator model: `opencode/nemotron-3.5-lightning-free`
- Embeddings: `all-MiniLM-L6-v2`
- Vector backend: `faiss`
- RAGAS: `0.1.21`
- MLflow run ID: `not recorded`

## Aggregate RAGAS metrics

| Metric | Mean | Median | Stddev | Min | Max | P95 |
|---|---:|---:|---:|---:|---:|---:|
| faithfulness | 0.9295 | 1.0000 | 0.1819 | 0.1667 | 1.0000 | 1.0000 |
| answer_relevancy | 0.8214 | 0.8596 | 0.1242 | 0.4399 | 0.9360 | 0.9320 |
| context_precision | 0.9850 | 1.0000 | 0.0453 | 0.8333 | 1.0000 | 1.0000 |
| context_recall | 0.9500 | 1.0000 | 0.2179 | 0.0000 | 1.0000 | 1.0000 |

## Per-case results

| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|
| wiki-001 | factual_retrieval | success | 0.9524 | 0.4399 | 1.0000 | 1.0000 | 61613.09 |
| wiki-002 | factual_retrieval | success | 1.0000 | 0.6920 | 1.0000 | 1.0000 | 54015.03 |
| wiki-003 | long_context | success | 1.0000 | 0.8532 | 1.0000 | 1.0000 | 85327.17 |
| wiki-004 | factual_retrieval | success | 1.0000 | 0.9360 | 1.0000 | 1.0000 | 33683.52 |
| wiki-005 | factual_retrieval | success | 0.8571 | 0.8864 | 1.0000 | 1.0000 | 36557.71 |
| wiki-006 | factual_retrieval | success | 1.0000 | 0.6855 | 1.0000 | 1.0000 | 56930.95 |
| wiki-007 | factual_retrieval | success | 0.9231 | 0.9287 | 1.0000 | 1.0000 | 31563.38 |
| wiki-008 | factual_retrieval | success | 1.0000 | 0.8086 | 1.0000 | 1.0000 | 35545.55 |
| wiki-009 | factual_retrieval | success | 1.0000 | 0.8388 | 1.0000 | 1.0000 | 73949.72 |
| wiki-010 | factual_retrieval | success | 1.0000 | 0.8879 | 1.0000 | 1.0000 | 72508.21 |
| wiki-011 | long_context | success | 1.0000 | 0.8649 | 1.0000 | 1.0000 | 56828.68 |
| wiki-012 | factual_retrieval | success | 0.1667 | 0.6050 | 1.0000 | 0.0000 | 87205.03 |
| wiki-013 | long_context | success | 1.0000 | 0.9067 | 1.0000 | 1.0000 | 99587.18 |
| wiki-014 | factual_retrieval | success | 1.0000 | 0.8544 | 1.0000 | 1.0000 | 108147.84 |
| wiki-015 | factual_retrieval | success | 1.0000 | 0.9216 | 1.0000 | 1.0000 | 51923.66 |
| wiki-016 | factual_retrieval | success | 1.0000 | 0.7660 | 0.8333 | 1.0000 | 39060.00 |
| wiki-017 | factual_retrieval | success | 1.0000 | 0.9115 | 1.0000 | 1.0000 | 46336.70 |
| wiki-018 | factual_retrieval | success | 0.9333 | 0.8433 | 1.0000 | 1.0000 | 76536.38 |
| wiki-019 | factual_retrieval | success | 0.8333 | 0.9318 | 1.0000 | 1.0000 | 86839.90 |
| wiki-020 | long_context | success | 0.9231 | 0.8655 | 0.8667 | 1.0000 | 91060.09 |

## Validity

- methodologically_valid: `true`
- valid_for_resume_claim: `true`
- Invalid reasons:
  - none
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
