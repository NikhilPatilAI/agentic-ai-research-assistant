"""Measured latency, quality, overlap, and optional reranking at vector scale."""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil

from observability.mlflow_tracker import MLflowTracker
from retrieval.backends import ChromaVectorStore, FaissVectorStore
from retrieval.embeddings import get_embedding_function
from retrieval.reranker import rerank_results
from retrieval.scale_metrics import retrieval_metrics, top_k_overlap


def latency_summary(values: list[float]) -> dict:
    data = np.asarray(values, dtype=float)
    return {
        "mean_ms": round(float(np.mean(data)), 4),
        "p50_ms": round(float(np.percentile(data, 50)), 4),
        "p90_ms": round(float(np.percentile(data, 90)), 4),
        "p95_ms": round(float(np.percentile(data, 95)), 4),
        "p99_ms": round(float(np.percentile(data, 99)), 4),
    }


def machine_info() -> dict:
    memory = psutil.virtual_memory()
    return {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "ram_bytes": memory.total,
        "gpu": "none (CPU benchmark)",
    }


def _load_queries(path: Path, count: int) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for _, line in zip(range(count), handle) if line.strip()]


def _search(backend, backend_name: str, vector: np.ndarray, k: int):
    if backend_name == "faiss":
        scores, positions = backend.index.search(np.asarray([vector], dtype="float32"), k)
        return [
            {
                "chunk_id": backend.records[position]["id"],
                "content": backend.records[position]["content"],
                "metadata": backend.records[position]["metadata"],
                "score": float(score),
            }
            for score, position in zip(scores[0], positions[0])
            if position >= 0
        ]
    result = backend.collection.query(
        query_embeddings=[vector.tolist()],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "chunk_id": chunk_id,
            "content": content,
            "metadata": metadata,
            "score": 1.0 - float(distance),
        }
        for chunk_id, content, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def benchmark_backend(
    backend_name: str,
    index_path: Path,
    query_vectors: np.ndarray,
    queries: list[dict],
    top_ks: list[int],
) -> tuple[dict, dict[str, list[list[str]]], list[list[dict]]]:
    embedding_function = get_embedding_function()
    load_started = time.perf_counter()
    backend = (
        ChromaVectorStore(index_path, embedding_function)
        if backend_name == "chroma"
        else FaissVectorStore(index_path, embedding_function)
    )
    load_seconds = time.perf_counter() - load_started
    for vector in query_vectors[:10]:
        _search(backend, backend_name, vector, max(top_ks))
    metrics = {}
    rankings_by_k = {}
    detailed_max_k = []
    for k in top_ks:
        latencies = []
        rankings = []
        detailed = []
        for vector in query_vectors:
            started = time.perf_counter()
            results = _search(backend, backend_name, vector, k)
            latencies.append((time.perf_counter() - started) * 1000)
            rankings.append([item["chunk_id"] for item in results])
            detailed.append(results)
        metrics[str(k)] = latency_summary(latencies)
        rankings_by_k[str(k)] = rankings
        if k == max(top_ks):
            detailed_max_k = detailed
    relevant = [set(item["relevant_chunk_ids"]) for item in queries]
    quality = retrieval_metrics(rankings_by_k[str(max(top_ks))], relevant, ks=tuple(top_ks))
    result = {
        "backend": backend_name,
        "vector_count": backend.count(),
        "index_type": "IndexFlatIP" if backend_name == "faiss" else "HNSW cosine",
        "reload_seconds": round(load_seconds, 4),
        "retrieval_latency": metrics,
        "quality": quality,
        "query_count": len(queries),
    }
    if hasattr(backend, "close"):
        backend.close()
    return result, rankings_by_k, detailed_max_k


def reranking_benchmark(queries: list[dict], candidates: list[list[dict]], limit: int = 20) -> dict:
    if not os.getenv("COHERE_API_KEY"):
        return {"status": "not_run", "reason": "COHERE_API_KEY is unavailable"}
    latencies = []
    before_hits = []
    after_hits = []
    failures = []
    for query, items in zip(queries[:limit], candidates[:limit]):
        relevant_document = query["expected_document_id"]
        before_hits.append(any(item["metadata"].get("document_id") == relevant_document for item in items[:5]))
        started = time.perf_counter()
        try:
            reranked = rerank_results(query["query"], items, top_k=5)
            latencies.append((time.perf_counter() - started) * 1000)
            after_hits.append(any(item["metadata"].get("document_id") == relevant_document for item in reranked))
        except Exception as exc:
            failures.append(f"{type(exc).__name__}: {exc}")
    if not latencies:
        return {"status": "failed", "failures": failures}
    return {
        "status": "completed" if not failures else "partial",
        "query_count": len(latencies),
        "before_hit_rate_at_5": sum(before_hits[: len(latencies)]) / len(latencies),
        "after_hit_rate_at_5": sum(after_hits) / len(after_hits),
        "quality_difference": (sum(after_hits) / len(after_hits)) - (sum(before_hits[: len(latencies)]) / len(latencies)),
        "reranking_latency": latency_summary(latencies),
        "failures": failures,
    }


def run_scale_benchmark(
    *,
    corpus_dir: Path,
    index_root: Path,
    results_dir: Path,
    sizes: list[int],
    query_count: int,
    top_ks: list[int],
    run_reranking: bool = True,
) -> dict:
    from sentence_transformers import SentenceTransformer

    manifest = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    embedding_meta = json.loads((index_root / "embeddings" / "embedding_metadata.json").read_text(encoding="utf-8"))
    queries = _load_queries(corpus_dir / "retrieval_queries.jsonl", query_count)
    model = SentenceTransformer(embedding_meta["model_name"], device="cpu")
    query_vectors = model.encode(
        [item["query"] for item in queries],
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")
    rows = []
    quality_rows = []
    rankings = {}
    full_candidates = None
    for size in sizes:
        for backend_name in ("chroma", "faiss"):
            result, backend_rankings, detailed = benchmark_backend(
                backend_name,
                index_root / f"{backend_name}_{size}",
                query_vectors,
                queries,
                top_ks,
            )
            build_metadata = json.loads(
                (index_root / f"{backend_name}_{size}" / "build_metadata.json").read_text(encoding="utf-8")
            )
            result.update(
                {
                    "index_build_seconds": build_metadata["index_build_seconds"],
                    "persistence_seconds": build_metadata["persistence_seconds"],
                    "index_size_bytes": build_metadata["index_size_bytes"],
                    "peak_process_memory_bytes": build_metadata["peak_process_memory_bytes"],
                }
            )
            rows.append(result)
            quality_rows.append({"backend": backend_name, "vector_count": size, **result["quality"]})
            rankings[(size, backend_name)] = backend_rankings
            if size == max(sizes) and backend_name == "faiss":
                full_candidates = detailed
    overlaps = []
    for size in sizes:
        for k in top_ks:
            overlaps.append(
                {
                    "vector_count": size,
                    "top_k": k,
                    "jaccard_overlap": top_k_overlap(
                        rankings[(size, "chroma")][str(k)], rankings[(size, "faiss")][str(k)], k
                    ),
                }
            )
    reranking = (
        reranking_benchmark(queries, full_candidates or [])
        if run_reranking
        else {"status": "not_run", "reason": "disabled by command line"}
    )
    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_commit": manifest["git_commit"],
        "machine": machine_info(),
        "dataset": manifest["dataset_name"],
        "dataset_version": manifest["dataset_version"],
        "documents": manifest["documents_processed"],
        "unique_chunks": manifest["unique_chunks"],
        "chunk_size": manifest["chunk_size"],
        "chunk_overlap": manifest["chunk_overlap"],
        "embedding_model": embedding_meta["model_name"],
        "embedding_dimensions": embedding_meta["embedding_dimensions"],
        "embedding_time_seconds": embedding_meta["embedding_time_seconds"],
        "embedding_throughput_per_second": embedding_meta["embedding_throughput_per_second"],
        "query_count": len(queries),
        "results": rows,
        "overlap": overlaps,
        "reranking": reranking,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(corpus_dir / "corpus_manifest.json", results_dir / "corpus_manifest.json")
    benchmark_json = results_dir / "vector_benchmark.json"
    quality_json = results_dir / "retrieval_quality.json"
    benchmark_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    quality_json.write_text(
        json.dumps({"quality": quality_rows, "overlap": overlaps, "reranking": reranking}, indent=2),
        encoding="utf-8",
    )
    with (results_dir / "vector_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "backend", "vector_count", "index_type", "index_build_seconds", "persistence_seconds",
            "reload_seconds", "index_size_bytes", "top_k", "mean_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for item in rows:
            for k, latency in item["retrieval_latency"].items():
                writer.writerow({**{key: item.get(key) for key in fields}, "top_k": k, **latency})
    with (results_dir / "retrieval_quality.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in quality_rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(quality_rows)
    tracker = MLflowTracker(
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"),
        experiment_name="agentic-rag-vector-scale",
        enabled=True,
    )
    run_ids = []
    for item in rows:
        size_overlaps = [
            overlap["jaccard_overlap"]
            for overlap in overlaps
            if overlap["vector_count"] == item["vector_count"]
        ]
        metrics = {
            "embedding_time_seconds": embedding_meta["embedding_time_seconds"],
            "embedding_throughput_per_second": embedding_meta["embedding_throughput_per_second"],
            "index_build_seconds": item["index_build_seconds"],
            "index_size_mb": item["index_size_bytes"] / 1024 / 1024,
            "reload_seconds": item["reload_seconds"],
            "recall_at_5": item["quality"].get("recall_at_5", 0.0),
            "recall_at_10": item["quality"].get("recall_at_10", 0.0),
            "mrr": item["quality"]["mrr"],
            "top_k_overlap_mean": float(np.mean(size_overlaps)),
        }
        if reranking.get("status") in {"completed", "partial"}:
            metrics["reranking_quality_difference"] = reranking["quality_difference"]
            metrics["reranking_p50_ms"] = reranking["reranking_latency"]["p50_ms"]
            metrics["reranking_p95_ms"] = reranking["reranking_latency"]["p95_ms"]
        for k, values in item["retrieval_latency"].items():
            metrics[f"retrieval_top_{k}_p50_ms"] = values["p50_ms"]
            metrics[f"retrieval_top_{k}_p95_ms"] = values["p95_ms"]
            metrics[f"retrieval_top_{k}_p99_ms"] = values["p99_ms"]
        run_id = tracker.log_run(
            run_name=f"{item['backend']}-{item['vector_count']}",
            params={
                "dataset": manifest["dataset_name"],
                "document_count": manifest["documents_processed"],
                "chunk_count": item["vector_count"],
                "chunk_size": manifest["chunk_size"],
                "chunk_overlap": manifest["chunk_overlap"],
                "embedding_model": embedding_meta["model_name"],
                "embedding_dimensions": embedding_meta["embedding_dimensions"],
                "backend": item["backend"],
                "index_type": item["index_type"],
                "top_k_values": ",".join(str(value) for value in top_ks),
                "reranker": reranking.get("status"),
                "machine_platform": result["machine"]["platform"],
                "logical_cpus": result["machine"]["logical_cpus"],
                "ram_bytes": result["machine"]["ram_bytes"],
                "gpu": result["machine"]["gpu"],
            },
            metrics=metrics,
            artifacts={benchmark_json.name: benchmark_json, quality_json.name: quality_json},
        )
        run_ids.append(run_id)
    result["mlflow_run_ids"] = run_ids
    benchmark_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
