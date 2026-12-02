# Performance

> **History, August 2026.** Measured with LLaMA 3.3 70B (no longer served by Groq), the
> original linear pipeline and 5 warm samples per workflow. A re-measurement of the new graph
> with at least 20 warm samples per path is pending.

Definitions are deliberately separate:

- `end_to_end_completion_ms`: request start until the entire answer exists.
- `time_to_first_token_ms`: request start until the first real provider synthesis delta.

Warm results use five samples per live workflow and 20 cache-hit HTTP samples. The sample is small; no statistical significance is claimed.

| Workflow | Completion p50 | Completion p95 | TTFT p50 | TTFT p95 |
|---|---:|---:|---:|---:|
| Redis cache-hit HTTP | 112.02 ms | 121.66 ms | n/a | n/a |
| Local FAISS RAG | 3465.06 ms | 4124.22 ms | 3296.10 ms | 4018.92 ms |
| Web RAG | 27326.64 ms | 28582.06 ms | 27222.65 ms | 28148.69 ms |
| Full workflow | 27056.69 ms | 27702.00 ms | 25840.13 ms | 26677.36 ms |

Sub-3-second full completion was not achieved. Live Tavily/query-planning/evidence-check latency dominates web paths. Implemented improvements include parallel web/local evidence collection, parallel vector/keyword retrieval, persistent clients/indexes, configurable reranking, cache fast path, bounded context, true immediate streaming, and connection reuse through provider clients.

Retrieval benchmark MLflow run `1b395b6d66ce4e7592149cabbbb6abde`; latency run `c27ace7812cd469c9c10634e3f3faa51`. Full artifacts are in `evaluation/results/`.
