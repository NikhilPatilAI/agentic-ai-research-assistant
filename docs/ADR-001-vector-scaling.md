# ADR-001: Embedded vector indexes in replicated serving

Status: Accepted.

Mutable Chroma or FAISS files are not shared for concurrent writes across application replicas. Production Kubernetes uses the smallest correct design for this repository: each app replica reads the same prebuilt FAISS snapshot from a read-only mount, while ingestion/deletion is disabled. A future online-ingestion architecture should move vector storage behind a network-safe service or database.
