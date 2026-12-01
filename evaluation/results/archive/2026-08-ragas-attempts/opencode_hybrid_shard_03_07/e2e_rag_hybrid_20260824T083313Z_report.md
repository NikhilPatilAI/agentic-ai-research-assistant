# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode hybrid --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --start-index 2 --limit 5 --output-dir evaluation/results/opencode_hybrid_shard_03_07 --pipeline-retries 1 --ragas-max-retries 1 --ragas-workers 2 --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048`
- Mode: `hybrid`
- Dataset: `evaluation\e2e_rag_dataset.json` (5 cases)
- Generation model: `opencode/nemotron-3.5-lightning-free`
- Evaluator model: `opencode/nemotron-3.5-lightning-free`
- Embeddings: `all-MiniLM-L6-v2`
- Vector backend: `faiss`
- RAGAS: `0.1.21`
- MLflow run ID: `not recorded`

## Aggregate RAGAS metrics

| Metric | Mean | Median | Stddev | Min | Max | P95 |
|---|---:|---:|---:|---:|---:|---:|
| faithfulness | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| answer_relevancy | 0.8157 | 0.8157 | 0.0000 | 0.8157 | 0.8157 | 0.8157 |
| context_precision | 0.8556 | 0.8556 | 0.0000 | 0.8556 | 0.8556 | 0.8556 |
| context_recall | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |

## Per-case results

| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|
| wiki-003 | long_context | success | 1.0000 | 0.8157 | 0.8556 | 1.0000 | 78868.35 |
| wiki-004 | factual_retrieval | failed | n/a | n/a | n/a | n/a | 101376.31 |

## Validity

- methodologically_valid: `false`
- valid_for_resume_claim: `false`
- Invalid reasons:
  - 1 case(s) failed or were invalid
  - case wiki-004: ragas:RuntimeError: OpenCode server returned no text content
  - only 1 defensible cases completed; 20 required
  - test suite was not verified by this evaluation command
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
