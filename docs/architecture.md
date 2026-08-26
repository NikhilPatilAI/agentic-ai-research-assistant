# Architecture

## Before and after

| Concern | Before | After |
|---|---|---|
| Model access | `ChatGroq` instantiated in each agent | Role-based provider registry with sync, async, streaming, health, metadata, and catalog discovery |
| Evidence | Web then local, synchronously | LangGraph node concurrently gathers web and local evidence |
| Vector store | Chroma only | Compatible Chroma and persistent FAISS backends selected by configuration |
| Streaming | Completed answer replayed word by word with sleeps | Groq `astream` deltas forwarded as produced |
| Experiments | Optional RAGAS only | MLflow runs and JSON/CSV artifacts for capability, retrieval, cache, and latency experiments |
| Deployment | Docker Compose app + Redis | Compose adds MLflow; Kubernetes adds probes, resources, rollout, HPA, PDB, secrets, ingress, and external state contracts |

FAISS uses normalized Sentence Transformer vectors with `IndexFlatIP`, so inner product is cosine similarity. `records.json` stores stable IDs, text, and metadata in index order. Reload checks `index.ntotal` against record count. Deletion filters records and atomically rebuilds the flat index; this is simple and correct for the intended small/medium local corpus.

Production Kubernetes mounts a prebuilt FAISS snapshot read-only into every replica and rejects ingestion/deletion when `READ_ONLY_KNOWLEDGE_BASE=true`. Mutable embedded indexes are not horizontally written. Redis and MLflow are external production dependencies; the Compose Redis/MLflow services are local-development deployments, not HA claims.

Major code paths:

- `core/model_provider.py`: model settings, role routing, catalog discovery, streaming.
- `core/graph.py`: concurrent evidence collection and streaming orchestration.
- `retrieval/backends.py`: backend interface, Chroma, FAISS persistence.
- `cache/redis_cache.py`: semantic matching plus model/KB/style/date/number/entity scope validation.
- `observability/mlflow_tracker.py`: secret-filtered MLflow logging.
