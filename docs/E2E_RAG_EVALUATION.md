# End-to-End RAGAS Evaluation Protocol (August 2026 harness)

> History. The December 2026 rerun separates generation (`evaluation/generate_answers.py`) from
> scoring and uses a judge from a different model family.

## Evaluation definition

- **Objective:** measure answer grounding and retrieval quality for the real
  `core.graph.run_pipeline` LangGraph path. The run includes local retrieval,
  fact-checking, synthesis, and strict RAGAS 0.1.21 scoring.
- **Pipeline configuration:** `local` disables Tavily and keeps vector retrieval;
  `hybrid` enables Tavily and vector retrieval. Both bypass the API/Redis cache by
  invoking `run_pipeline` directly.
- **Dataset:** `evaluation/e2e_rag_dataset.json`, 20 fixed cases derived from the
  repository's English Wikipedia `20220301.en` corpus and seeded retrieval queries.
  Each case records the source URL, source chunk ID, row index, and curation method.
- **Categories:** 16 factual-retrieval cases and 4 long-context article cases.
  The repository does not currently contain 20 defensible gold cases for freshness,
  conflicts, insufficient evidence, or failure handling, so those categories are not
  fabricated.
- **Gold creation:** concise references were human-curated from the recorded source
  chunks. The evaluated model did not generate its own gold answers.
- **Provider:** `--model-provider groq|openrouter|orcarouter|opencode`. OpenCode mode
  invokes the installed native CLI and needs no additional repository credential.
  Router credentials remain process-only and are never written to artifacts.
- **Generation model:** explicit `--generation-model`, applied to the research,
  fact-check, and synthesis roles through process-level overrides.
- **Evaluator model:** explicit `--evaluator-model` or `RAGAS_EVALUATOR_MODEL`. If it
  equals the generation model, the report discloses the same-model judge limitation.
- **Embeddings:** local `all-MiniLM-L6-v2` through LangChain Hugging Face embeddings.
- **Vector backend:** the existing read-only-in-practice persisted FAISS
  `IndexFlatIP` store at `benchmarks/indexes/faiss_50511` (50,511 records). The CLI
  reads it and does not rebuild or delete it.
- **Web/reranking:** local mode has web disabled. Hybrid mode needs callable Tavily.
  Cohere reranking follows `RERANK_POLICY`; each case records whether it actually ran.
- **Repetitions:** one fixed-order pass, seed 42. This measures a snapshot, not model
  consistency across repetitions.
- **Retries and pacing:** one bounded pipeline retry, one RAGAS retry, one RAGAS
  worker, 25 seconds minimum between evaluator calls, a 600-second evaluator task
  timeout, and bounded waits.
- **Resume rule:** `--resume` reuses only successful RAGAS rows whose numeric metrics
  and complete configuration fingerprint match. Failed rows are rerun. Progress is
  flushed and fsynced after every case.
- **Known limitations:** same-model generation/judging may bias scores; two supported
  categories do not cover all RAG failure modes; Wikipedia gold is snapshot-bound;
  provider quotas can prevent a complete run.

## Commands

Two-case local smoke:

```powershell
.\.venv\Scripts\python.exe -m evaluation.e2e_rag_eval --mode local --model-provider opencode --limit 2 --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --output-dir evaluation/results/opencode_zen --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048 --pipeline-retries 1
```

Full local run, including the test gate:

```powershell
.\.venv\Scripts\python.exe -m evaluation.e2e_rag_eval --mode local --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --output-dir evaluation/results/opencode_zen --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048 --pipeline-retries 1 --verify-tests --resume
```

Full hybrid run:

```powershell
.\.venv\Scripts\python.exe -m evaluation.e2e_rag_eval --mode hybrid --model-provider opencode --generation-model opencode/nemotron-3.5-lightning-free --evaluator-model opencode/nemotron-3.5-lightning-free --vector-backend faiss --vector-path benchmarks/indexes/faiss_50511 --output-dir evaluation/results/opencode_zen_hybrid --evaluator-min-interval 2 --evaluator-timeout 600 --evaluator-max-tokens 4096 --generation-max-tokens 2048 --pipeline-retries 1 --verify-tests --resume
```

Do not reuse this model ID without live discovery; provider catalogs change. Chrome
discovery on 2026-08-23 found no active free DeepSeek text model. The popular free
Gemma models returned upstream shared-pool 429 errors, while Nemotron 3.5 Lightning
accepted RAGAS's object and root-array JSON schemas. The strict smoke reached the
real pipeline and RAGAS, but the OpenRouter account then exhausted its 50-request
daily free-model allowance. OpenRouter reported a reset at 2026-08-24 00:00 UTC.
No completed case or metric from that blocked run is presented as a result. A full
20-case pass needs more than 50 provider requests because the real three-agent
pipeline and RAGAS sub-judgments are separate calls. Use checkpoint/resume across
daily resets, or fund the OpenRouter account enough to unlock its higher free-model
request allowance; the selected model itself remains the `:free` variant.

OpenCode 1.18.19 live discovery on 2026-08-24 exposed multiple built-in free models.
`opencode/nemotron-3.5-lightning-free` returned a real CLI inference and completed a
strict two-case local gate with no failures or fallbacks. Aggregate means were
faithfulness 0.9750, answer relevancy 0.5650, context precision 1.0000, and context
recall 1.0000. The full resume passed 52 tests (1 skipped) and reused those two rows,
then case `wiki-003` exceeded the 600-second RAGAS task timeout. A later resumed run on
2026-08-24 completed all 20 cases; see [the canonical run](../evaluation/results/opencode_zen/README.md).
In that run one model was both generator and judge, so its scores are a historical record.

## Strict validity rules

Before scoring, the CLI rejects empty answers, empty contexts, retrieval/web error
sentinels, and detected provider/deterministic fallback answers. It calls
`ragas.evaluate` with an explicit LangChain LLM, explicit local embeddings,
`raise_exceptions=True`, `in_ci=True`, seed 42, and one worker. It fails a case if
any required metric is non-numeric, NaN, or infinite.

`methodologically_valid` requires every emitted case to succeed through the real
pipeline with real contexts and all four genuine RAGAS metrics. In addition,
`valid_for_resume_claim` requires at least 20 completed cases, a passing test gate,
saved dataset/configuration/model identifiers, and no material failed or fallback
cases. Artifact creation by itself never makes either verdict true.

For OpenRouter, the adapter extracts the JSON schema embedded by the pinned RAGAS
prompt and requests that exact schema as structured output. RAGAS's own parsers and
metric implementations still produce and validate every score; malformed, truncated,
or quota-blocked responses fail the case rather than falling back to heuristic scores.

## Artifacts

Each run writes timestamped JSONL cases, JSON and CSV summaries, a Markdown report,
`evaluation/results/e2e_rag_latest.json`, and a mode-specific checkpoint. JSONL
contains failed cases rather than silently dropping them. When enabled, MLflow
failure is recorded separately and does not destroy primary artifacts.
