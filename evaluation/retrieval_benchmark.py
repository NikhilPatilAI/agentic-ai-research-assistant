"""Controlled Chroma-versus-FAISS retrieval benchmark."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import tempfile
import time
from pathlib import Path

import psutil

from observability.mlflow_tracker import MLflowTracker
from retrieval.backends import ChromaVectorStore, FaissVectorStore
from retrieval.embeddings import get_embedding_function


def _measure(backend_type, path: Path, texts: list[str], metadata: list[dict], queries: list[str], repetitions: int):
    embeddings = get_embedding_function()
    process = psutil.Process()
    memory_before = process.memory_info().rss
    build_started = time.perf_counter()
    backend = backend_type(path, embeddings)
    if backend.count() == 0:
        backend.add_documents(texts, metadata, [f"doc-{index}" for index in range(len(texts))])
    build_ms = (time.perf_counter() - build_started) * 1000
    if hasattr(backend, "close"):
        backend.close()
    del backend
    gc.collect()
    load_started = time.perf_counter()
    backend = backend_type(path, embeddings)
    load_ms = (time.perf_counter() - load_started) * 1000
    latencies = []
    rankings = {}
    for query in queries:
        for _ in range(repetitions):
            started = time.perf_counter()
            results = backend.similarity_search_with_score(query, 3)
            latencies.append((time.perf_counter() - started) * 1000)
        rankings[query] = [document.metadata["id"] for document, _ in results]
    memory_after = process.memory_info().rss
    result = {
        "index_build_ms": round(build_ms, 2),
        "index_load_ms": round(load_ms, 2),
        "retrieval_latency_mean_ms": round(statistics.mean(latencies), 3),
        "retrieval_latency_p95_ms": round(float(__import__("numpy").percentile(latencies, 95)), 3),
        "memory_delta_bytes": max(0, memory_after - memory_before),
        "rankings": rankings,
    }
    if hasattr(backend, "close"):
        backend.close()
    del backend
    gc.collect()
    return result


def run(output_dir: Path, repetitions: int = 20) -> dict:
    cases = json.loads(Path("evaluation/model_ab_dataset.json").read_text(encoding="utf-8"))
    texts = [case["context"] for case in cases]
    metadata = [{"id": f"doc-{index}", "category": case["category"]} for index, case in enumerate(cases)]
    queries = [case["question"] for case in cases[:5]]
    with tempfile.TemporaryDirectory(prefix="retrieval-benchmark-") as temp:
        root = Path(temp)
        chroma = _measure(ChromaVectorStore, root / "chroma", texts, metadata, queries, repetitions)
        faiss = _measure(FaissVectorStore, root / "faiss", texts, metadata, queries, repetitions)
    overlaps = []
    for query in queries:
        left, right = set(chroma["rankings"][query]), set(faiss["rankings"][query])
        overlaps.append(len(left & right) / max(len(left | right), 1))
    result = {
        "dataset_size": len(texts),
        "query_count": len(queries),
        "repetitions_per_query": repetitions,
        "chroma": chroma,
        "faiss": faiss,
        "top_k_jaccard_overlap_mean": round(statistics.mean(overlaps), 4),
        "memory_note": "RSS deltas are process-level approximations and may include lazy library allocation.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "retrieval_backend_benchmark.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    tracker = MLflowTracker(enabled=True)
    result["mlflow_run_id"] = tracker.log_run(
        run_name="retrieval-backend-benchmark",
        params={"dataset_size": len(texts), "query_count": len(queries), "repetitions": repetitions},
        metrics={
            "chroma_retrieval_latency_ms": chroma["retrieval_latency_mean_ms"],
            "faiss_retrieval_latency_ms": faiss["retrieval_latency_mean_ms"],
            "top_k_overlap": result["top_k_jaccard_overlap_mean"],
            "chroma_load_ms": chroma["index_load_ms"],
            "faiss_load_ms": faiss["index_load_ms"],
        },
        artifacts={path.name: path},
    )
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--repetitions", type=int, default=20)
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir, args.repetitions), indent=2))
