# 50K Retrieval Benchmark (August 2026)

> **Superseded comparison.** The Chroma rows below used chromadb 0.5.5, whose default HNSW
> search ef is 10, so Chroma searched a beam of only 10 for a top-10 query. The December 2026
> [search-ef sweep](../benchmarks/results/hnsw_ef_sweep_50511_20261202T060438Z.json) sets the
> HNSW parameters explicitly and judges Chroma by recall against exact FAISS. The corpus itself
> was rebuilt in December 2026 and is identical
> ([check](../benchmarks/results/corpus_rebuild_check_20261202T062317Z.json)).

Measured locally on 2026-08-12 using CPU-only `all-MiniLM-L6-v2` embeddings (384 dimensions). The source is streamed English Wikipedia `20220301.en`; chunk IDs are deterministic SHA-256 values and exact duplicates are removed globally.

## Corpus and embedding evidence

| Measure | Result |
|---|---:|
| Documents processed / skipped | 15,293 / 802 |
| Chunks created / duplicates removed | 50,554 / 43 |
| Unique indexed chunks | 50,511 |
| Tokens | 8,392,705 |
| Chunking | 256 tokens, 32 overlap |
| Embedding time / throughput | 2,081.055 s / 23.411 chunks/s |
| Peak embedding-process RSS | 1,287,061,504 bytes |

## Persisted index and top-10 retrieval results

Each latency row uses 200 reproducible title-to-article queries after 10 warm-ups. Quality labels map a Wikipedia title to chunks from that article.

| Backend | Vectors | Build (s) | Size (MiB) | p50 (ms) | p95 (ms) | Hit Rate@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Chroma HNSW cosine | 10,000 | 16.413 | 100.81 | 3.2303 | 5.9991 | 0.875 | 0.8521 |
| FAISS IndexFlatIP | 10,000 | 0.352 | 25.60 | 0.8540 | 1.2795 | 0.985 | 0.9426 |
| Chroma HNSW cosine | 25,000 | 43.546 | 252.65 | 3.7053 | 6.1677 | 0.810 | 0.7888 |
| FAISS IndexFlatIP | 25,000 | 1.871 | 64.06 | 2.2700 | 3.5683 | 0.965 | 0.9120 |
| Chroma HNSW cosine | 50,511 | 94.777 | 507.45 | 2.4566 | 3.2101 | 0.765 | 0.7272 |
| FAISS IndexFlatIP | 50,511 | 8.325 | 129.42 | 5.3493 | 9.3436 | 0.955 | 0.8849 |

At 50,511 vectors, mean Chroma/FAISS top-10 Jaccard overlap was 0.7637. Chroma uses approximate HNSW; FAISS uses exact flat inner-product search over normalized vectors. Cohere reranking was not measured because `COHERE_API_KEY` was unavailable.

Metric correction: the saved benchmark's `recall_at_*` fields used binary per-query success and are therefore Hit Rate@K, not standard chunk Recall@K. Thus 0.955 means FAISS returned at least one chunk from the labeled Wikipedia article in its top 10 for 95.5% of the 200 queries; Chroma achieved 76.5% on the same labels. `IndexFlatIP` remains exact with respect to nearest-neighbor search, but exact search does not guarantee perfect relevance against external article labels. Standard chunk Recall@K was not reported for this saved run. The metric implementation now separates Recall@K from Hit Rate@K for future runs; the existing benchmark was not rerun.

The hard verification gate confirmed 50,511 Chroma rows, 50,511 FAISS vectors, 50,511 FAISS metadata records, matching sampled metadata, successful reload, and application-path retrieval from both backends. Six MLflow runs are recorded under `agentic-rag-vector-scale`; IDs are stored in `benchmarks/results/vector_benchmark.json`.

## Reproduce

```powershell
.\.venv\Scripts\python.exe scripts\prepare_retrieval_corpus.py
.\.venv\Scripts\python.exe scripts\build_retrieval_index.py --backend all --vector-count 10000 --batch-size 128 --index-batch-size 500 --device cpu
.\.venv\Scripts\python.exe scripts\build_retrieval_index.py --backend all --vector-count 25000 --batch-size 128 --index-batch-size 500 --device cpu
.\.venv\Scripts\python.exe scripts\build_retrieval_index.py --backend all --vector-count 50511 --batch-size 128 --index-batch-size 500 --device cpu
.\.venv\Scripts\python.exe scripts\benchmark_vector_search.py --backend all --sizes 10000 25000 50511 --queries 200 --top-k 5 10 20
.\.venv\Scripts\python.exe scripts\generate_vector_benchmark_plots.py
.\.venv\Scripts\python.exe scripts\verify_50k_claim.py
```

Machine-readable evidence is in `benchmarks/results/`; plots are in `benchmarks/results/plots/`. The 60.6 MB chunk JSONL and mutable indexes are intentionally gitignored and reproducible from the manifest and scripts.
