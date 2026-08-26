"""Batched, resumable embedding generation and persistent scale indexing."""

from __future__ import annotations

import contextlib
import json
import os
import gc
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
from tqdm import tqdm

from retrieval.backends import ChromaVectorStore, FaissVectorStore
from retrieval.embeddings import get_embedding_function


def _iter_rows(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def embed_corpus(
    corpus_path: Path,
    *,
    chunk_count: int,
    embeddings_path: Path,
    metadata_path: Path,
    checkpoint_path: Path,
    model=None,
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 64,
    device: str = "auto",
) -> dict:
    """Generate normalized float32 embeddings once and resume by row offset."""
    torch_module = None
    if model is None:
        import torch as torch_module
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch_module.cuda.is_available() else "cpu"
        if device == "cpu":
            torch_module.set_num_threads(
                int(os.getenv("EMBEDDING_CPU_THREADS", str(psutil.cpu_count(logical=True) or 1)))
            )
        model = SentenceTransformer(model_name, device=device)
    elif device == "auto":
        device = "cpu"
    dimension = int(model.get_sentence_embedding_dimension())
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    if metadata_path.exists() and embeddings_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (
            existing.get("completed")
            and existing.get("embeddings_generated") == chunk_count
            and existing.get("model_name") == model_name
            and tuple(np.load(embeddings_path, mmap_mode="r").shape) == (chunk_count, dimension)
        ):
            existing["reused"] = True
            return existing

    start_index = 0
    mode = "w+"
    if checkpoint_path.exists() and embeddings_path.exists():
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("chunk_count") == chunk_count and checkpoint.get("dimension") == dimension:
            start_index = int(checkpoint.get("completed_rows", 0))
            mode = "r+"
    matrix = np.lib.format.open_memmap(
        embeddings_path,
        mode=mode,
        dtype="float32",
        shape=(chunk_count, dimension),
    )
    process = psutil.Process()
    peak_memory = process.memory_info().rss
    started = time.perf_counter()
    batch: list[str] = []
    batch_start = start_index
    completed = start_index
    iterator = _iter_rows(corpus_path)
    for _ in range(start_index):
        next(iterator)
    progress = tqdm(total=chunk_count, initial=start_index, desc="Embedding chunks", unit="chunk")

    def flush() -> None:
        nonlocal batch, batch_start, completed, peak_memory
        if not batch:
            return
        inference_context = torch_module.inference_mode() if torch_module is not None else contextlib.nullcontext()
        with inference_context:
            values = model.encode(
                batch,
                batch_size=batch_size,
                device=device,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        values = np.asarray(values, dtype="float32")
        matrix[batch_start : batch_start + len(values)] = values
        matrix.flush()
        completed = batch_start + len(values)
        checkpoint_path.write_text(
            json.dumps({"completed_rows": completed, "chunk_count": chunk_count, "dimension": dimension}),
            encoding="utf-8",
        )
        peak_memory = max(peak_memory, process.memory_info().rss)
        progress.update(len(values))
        batch = []
        batch_start = completed

    for row in iterator:
        if completed + len(batch) >= chunk_count:
            break
        batch.append(row["content"])
        if len(batch) >= batch_size:
            flush()
    flush()
    progress.close()
    if completed != chunk_count:
        raise ValueError(f"Corpus ended at {completed} rows; expected {chunk_count}")
    elapsed = time.perf_counter() - started
    result = {
        "model_name": model_name,
        "embedding_dimensions": dimension,
        "model_max_sequence_length": int(getattr(model, "max_seq_length", 0)),
        "embeddings_generated": completed,
        "embedding_time_seconds": round(elapsed, 3),
        "embedding_throughput_per_second": round((completed - start_index) / elapsed, 3) if elapsed else 0.0,
        "batch_size": batch_size,
        "device": device,
        "peak_process_memory_bytes": peak_memory,
        "completed": True,
        "reused": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embeddings_path": str(embeddings_path),
    }
    metadata_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    return result


def _directory_size(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def build_backend_index(
    backend_name: str,
    *,
    corpus_path: Path,
    embeddings_path: Path,
    output_dir: Path,
    vector_count: int,
    batch_size: int = 500,
) -> dict:
    """Resume a persistent backend from its verified current count."""
    if backend_name not in {"chroma", "faiss"}:
        raise ValueError("backend_name must be chroma or faiss")
    output_dir.mkdir(parents=True, exist_ok=True)
    embedding_function = get_embedding_function()
    backend = (
        ChromaVectorStore(output_dir, embedding_function)
        if backend_name == "chroma"
        else FaissVectorStore(output_dir, embedding_function)
    )
    effective_batch_size = batch_size
    if backend_name == "chroma":
        effective_batch_size = min(batch_size, backend.client.get_max_batch_size())
    start_count = backend.count()
    if start_count > vector_count:
        raise ValueError(f"Existing {backend_name} index has {start_count} vectors, above requested {vector_count}")
    embeddings = np.load(embeddings_path, mmap_mode="r")
    if len(embeddings) < vector_count:
        raise ValueError(f"Embedding cache contains {len(embeddings)} rows, below requested {vector_count}")
    process = psutil.Process()
    peak_memory = process.memory_info().rss
    build_started = time.perf_counter()
    rows = _iter_rows(corpus_path)
    for _ in range(start_count):
        next(rows)
    batch_rows: list[dict] = []
    row_position = start_count
    progress = tqdm(total=vector_count, initial=start_count, desc=f"Indexing {backend_name}", unit="vector")

    def flush() -> None:
        nonlocal batch_rows, row_position, peak_memory
        if not batch_rows:
            return
        end = row_position + len(batch_rows)
        backend.add_documents(
            [row["content"] for row in batch_rows],
            [row["metadata"] for row in batch_rows],
            [row["chunk_id"] for row in batch_rows],
            embeddings=embeddings[row_position:end],
            persist=backend_name != "faiss",
        )
        row_position = end
        progress.update(len(batch_rows))
        peak_memory = max(peak_memory, process.memory_info().rss)
        batch_rows = []
        if backend_name == "faiss" and row_position % (effective_batch_size * 10) == 0:
            backend.persist()

    for row in rows:
        if row_position + len(batch_rows) >= vector_count:
            break
        batch_rows.append(row)
        if len(batch_rows) >= effective_batch_size:
            flush()
    flush()
    progress.close()
    if row_position != vector_count:
        raise ValueError(f"Corpus ended at {row_position}; expected {vector_count}")
    build_seconds = time.perf_counter() - build_started
    persist_started = time.perf_counter()
    backend.persist()
    persistence_seconds = time.perf_counter() - persist_started
    if hasattr(backend, "close"):
        backend.close()
    backend = None
    gc.collect()
    reload_started = time.perf_counter()
    reloaded = (
        ChromaVectorStore(output_dir, embedding_function)
        if backend_name == "chroma"
        else FaissVectorStore(output_dir, embedding_function)
    )
    reload_seconds = time.perf_counter() - reload_started
    verified_count = reloaded.count()
    health = reloaded.health_check()
    if hasattr(reloaded, "close"):
        reloaded.close()
    if verified_count != vector_count:
        raise ValueError(f"Reloaded {backend_name} count {verified_count} != expected {vector_count}")
    result = {
        "backend": backend_name,
        "index_type": "IndexFlatIP" if backend_name == "faiss" else "HNSW cosine",
        "vector_count": verified_count,
        "resumed_from_count": start_count,
        "requested_batch_size": batch_size,
        "effective_batch_size": effective_batch_size,
        "index_build_seconds": round(build_seconds, 3),
        "persistence_seconds": round(persistence_seconds, 3),
        "reload_seconds": round(reload_seconds, 3),
        "index_size_bytes": _directory_size(output_dir),
        "peak_process_memory_bytes": peak_memory,
        "health": health,
        "output_dir": str(output_dir),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "build_metadata.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
