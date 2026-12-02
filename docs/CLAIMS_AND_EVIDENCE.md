# Claims and evidence

Every capability this project describes, whether it is implemented, whether it is measured,
and where the evidence is. Status words: **measured** (a result file exists), **implemented**
(code and tests exist, no quality number yet), **pending** (planned measurement not run yet),
**not done**. Updated 2026-12-02.

| Claim | Status | Evidence | Notes |
|---|---|---|---|
| 50,511 unique Wikipedia chunks indexed in FAISS and Chroma | measured | [corpus check](../benchmarks/results/corpus_rebuild_check_20261202T062317Z.json), [build](../benchmarks/results/index_build_50511_20261201.json) | Rebuilt from source in December 2026 and identical to the August build: 657 of 657 labelled chunk IDs match. |
| Exact vs approximate search trade-off | measured | [sweep](../benchmarks/results/hnsw_ef_sweep_50511_20261202T060438Z.json) | Chroma ANN recall@10 0.835 at search ef 10, 0.994 at ef 400. The August "FAISS beats Chroma" gap came from chromadb 0.5.5's default search ef of 10. |
| Hybrid retrieval (BM25 + dense, reciprocal rank fusion) | measured on title queries and 200 frozen questions | [title queries](../benchmarks/results/retrieval_methods_titles_20261202T062111Z.json), [questions](../benchmarks/results/retrieval_methods_questions_20261202T073341Z.json) | Hybrid beats dense on both sets, but BM25 alone puts the right chunk first more often: Recall@1 on questions BM25 0.825, hybrid 0.70, dense 0.58. On title queries BM25 alone (nDCG@10 0.915) beats hybrid (0.876). Earlier "hybrid" meant web plus local search, and its keyword path was a substring count whose results were always cut off. |
| Cross-encoder reranking | measured on title queries and 200 frozen questions | [title queries](../benchmarks/results/retrieval_methods_titles_20261202T062111Z.json), [questions](../benchmarks/results/retrieval_methods_questions_20261202T073341Z.json) | Local `ms-marco-MiniLM-L-6-v2` over hybrid's top 20: Recall@1 on questions 0.84 vs 0.70 without it, p50 460 ms on CPU. On title queries nDCG@10 0.930 vs 0.876, p50 413 ms. `bge-reranker-base` gives 0.932 at p50 2,770 ms. |
| Cohere reranking | implemented, not measured | | Optional provider. No Cohere key in this session. The August RAGAS run had a Cohere key configured, but its effect was never measured. |
| Agentic graph: router, LLM tool calling, bounded self-correction loop | implemented; quality pending | `tests/test_agent_graph.py` (10 tests) | Router and fact check use structured output; the research agent calls `web_search` and `search_local_corpus` via `bind_tools`; at most 2 rewrite loops, then "I don't know". |
| MCP server | implemented | `tests/test_mcp_server.py`, [docs/mcp.md](mcp.md) | Official Python SDK. Tested in-process and as a stdio subprocess; not tested inside Claude Desktop. |
| Input guardrails (NeMo Guardrails) | measured | [qwen run](../evaluation/results/guardrails/guardrail_eval_qwen_qwen3.8-27b_20261202T055031Z.json) | 20/20 attacks blocked, 0/20 benign blocked, p50 283 ms. Before December 2026 the guardrail never ran: its config named undefined flows and errors returned `safe: True`. |
| Output guardrails | not done | | Answers stream token by token; a real output rail would hold the whole answer back. Regex PII redaction still runs on HTTP answers. |
| Token streaming over WebSocket | implemented | `tests/test_api.py`, `tests/test_production_upgrade.py` | Stage events are now sent as each graph step finishes. |
| Redis semantic cache | implemented; not re-measured | [August diagnostic](../evaluation/results/semantic_cache_benchmark.json) | The August call-reduction figure ran into provider rate limits and is not a valid result. |
| End-to-end answer quality (RAGAS) | pending | [historical run](../evaluation/results/opencode_zen/README.md) | The only completed run (August 2026) used the same model as generator and judge. A rerun uses `qwen/qwen3.8-27b` as generator and a Gemini judge. |
| End-to-end latency | pending | [historical](../evaluation/results/latency_benchmark.json) | August: full workflow p50 27.06 s from 5 samples with LLaMA 3.3 70B, which Groq no longer serves. |
| LLaMA 3.3 70B as the generator | not available | [Groq model list](../evaluation/results/provider_snapshots/groq_20261201T172554Z.json) | Not served by Groq on 2026-12-01; the default is now `qwen/qwen3.8-27b`. |
| Serving dependencies free of known vulnerabilities | measured | [before](../evaluation/results/dependency_audit/pip_audit_requirements_before_20261201.json), [after](../evaluation/results/dependency_audit/pip_audit_requirements_after_20261202.json) | 132 known vulnerabilities in 13 of 36 pins before; 0 after. CI fails on any new one. |
| Deployed to a local Kubernetes (kind) cluster in CI | measured | [kind run](../evaluation/results/deployment/kind_ci_20261202.json) | Every push applies the manifests to a kind cluster and waits for `/health/ready`. Never deployed to a cloud cluster; no ingress controller, real Redis or load in that test. |
| MLflow experiment tracking | implemented | `observability/mlflow_tracker.py`, `tests/test_production_upgrade.py` | Local store is SQLite (MLflow 3 retired the file store). |
