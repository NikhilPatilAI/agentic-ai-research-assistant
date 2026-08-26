# End-to-End RAG Evaluation Report

- Commit: `41776892afc783be2cca3e12bde9b8a8c588251a`
- Dirty worktree: `True`
- Command: `"C:\Users\sharm\Downloads\Agentic AI Research Assistant\.venv\Scripts\python.exe" -m evaluation.e2e_rag_eval --mode local --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --output-dir evaluation/results/opencode_zen --pipeline-retries 1 --ragas-max-retries 1 --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048 --verify-tests --resume`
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
| faithfulness | 0.9762 | 0.9762 | 0.0238 | 0.9524 | 1.0000 | 0.9976 |
| answer_relevancy | 0.5660 | 0.5660 | 0.1260 | 0.4399 | 0.6920 | 0.6794 |
| context_precision | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |
| context_recall | 1.0000 | 1.0000 | 0.0000 | 1.0000 | 1.0000 | 1.0000 |

## Per-case results

| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |
|---|---|---|---:|---:|---:|---:|---:|
| wiki-001 | factual_retrieval | success | 0.9524 | 0.4399 | 1.0000 | 1.0000 | 61613.09 |
| wiki-002 | factual_retrieval | success | 1.0000 | 0.6920 | 1.0000 | 1.0000 | 54015.03 |
| wiki-003 | long_context | failed | n/a | n/a | n/a | n/a | 55100.89 |

## Validity

- methodologically_valid: `false`
- valid_for_resume_claim: `false`
- Invalid reasons:
  - 1 case(s) failed or were invalid
  - case wiki-003: ragas:TimeoutError: 
  - only 2 defensible cases completed; 20 required
- Limitations:
  - Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.
  - The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.
  - Generation and judging use the same model when no independent evaluator credential is configured.
