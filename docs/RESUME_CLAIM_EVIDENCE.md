# Resume Claim Evidence

| Claim | Implemented? | Code/evidence | Test/benchmark | Safe wording |
|---|---|---|---|---|
| FAISS vector search | Yes | `retrieval/backends.py` | Persistence/reload/deletion tests; retrieval artifact | “Implemented selectable persistent FAISS cosine retrieval with stable metadata mapping and safe rebuild deletion.” |
| LLaMA 4 Scout | Capability detection only | `core/model_provider.py`, capability snapshot | Scout absent from configured Groq catalog | Unsafe to claim execution or use. |
| MLflow tracking | Yes | `observability/mlflow_tracker.py` | Temporary-store test and four real local run IDs | “Added MLflow tracking for model capability, retrieval, cache, and latency experiments.” |
| Kubernetes orchestration | Manifests implemented; cluster not deployed | `deploy/kubernetes/` | YAML contract tests passed; kubectl unavailable | “Authored production-oriented Kubernetes manifests with probes, HPA, PDB, secrets, and WebSocket ingress settings.” Do not claim a live deployment. |
| LLaMA 3.3 vs Scout A/B | Harness yes; comparison no | `evaluation/model_ab.py` | Blocked because Scout unavailable | Unsafe to claim A/B results. |
| Redis cache call reduction | Mechanism yes; benchmark degraded | cache artifact | 34.09% observed but rate-limit failures invalidate resume metric | “Built a controlled semantic-cache benchmark with false-positive safety checks.” Do not quote 34.09% as an achievement. |
| Sub-3-second query resolution | No | latency artifact | Full p50 27.06 s, p95 27.70 s | Unsafe. Cache hits are ~112 ms p50; do not relabel them as uncached resolution. |
| True token streaming | Yes | `core/graph.py`, `api/routes.py` | Provider-chunk and WebSocket ordering tests; live smoke | “Replaced word replay with provider-native async token streaming and cancellation-aware WebSocket delivery.” |

| 50K Sentence Transformer indexing across Chroma and FAISS | Yes | `benchmarks/results/claim_verification.json`, `vector_benchmark.json`, `docs/50K_RETRIEVAL_BENCHMARK.md` | 50,511 unique real chunks; both persisted backends verified at 50,511; 200 labeled queries at 10K/25K/50,511 | “Indexed and benchmarked 50,000+ unique Wikipedia document chunks using Sentence Transformer embeddings across persistent ChromaDB and FAISS retrieval backends.” |

The 50K wording is defensible for this measured local run. Do not claim Cohere reranking improvement: no key was available, so reranking was not measured.

## 50,000+ indexed document chunks

- Implemented: YES
- Actual document count: 15,293
- Actual unique chunk / embedding count: 50,511
- Embedding model / dimensions: `all-MiniLM-L6-v2` / 384
- Persisted Chroma / FAISS counts: 50,511 / 50,511
- Benchmark files: `benchmarks/results/vector_benchmark.*`, `retrieval_quality.*`, `corpus_manifest.json`, `claim_verification.json`
- Test file: `tests/test_scale_retrieval.py`
- Reproduction gate: `.\.venv\Scripts\python.exe scripts\verify_50k_claim.py`
- Safe wording: “Indexed and benchmarked 50,000+ unique Wikipedia document chunks using Sentence Transformer embeddings across persistent ChromaDB and FAISS retrieval backends.”
