"""Streaming corpus preparation through the application's real chunker."""

from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from langchain_core.documents import Document

from retrieval.chunker import semantic_chunk_documents


def normalize_text(text: str) -> str:
    return " ".join(str(text or "").replace("\x00", " ").split())


def stable_chunk_id(document_id: str, chunk_index: int, text: str) -> str:
    material = f"{document_id}\n{chunk_index}\n{normalize_text(text)}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _git_commit() -> str:
    try:
        workspace = Path.cwd().resolve().as_posix()
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={workspace}", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).strip()
    except Exception:
        return "unknown"


def validate_manifest(manifest: dict, minimum_chunks: int = 50_000) -> bool:
    count = int(manifest.get("unique_chunks", 0))
    if count < minimum_chunks:
        raise ValueError(f"Manifest proves only {count} unique chunks; at least {minimum_chunks} are required")
    return True


def prepare_corpus(
    documents: Iterable[dict],
    *,
    corpus_path: Path,
    manifest_path: Path,
    target_chunks: int,
    chunk_size: int = 256,
    chunk_overlap: int = 32,
    dataset_name: str,
    dataset_version: str,
    minimum_document_chars: int = 200,
) -> dict:
    """Normalize, chunk, globally deduplicate, and persist meaningful documents."""
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    seen_content: set[str] = set()
    token_counts: list[int] = []
    documents_processed = 0
    documents_skipped = 0
    duplicate_chunks = 0
    chunks_created = 0
    unique_chunks = 0
    documents_after_target = 0

    with corpus_path.open("w", encoding="utf-8", newline="\n") as output:
        for raw in documents:
            document_id = str(raw.get("id") or raw.get("document_id") or "").strip()
            title = normalize_text(raw.get("title", ""))
            body = normalize_text(raw.get("text", ""))
            if not document_id or len(body) < minimum_document_chars:
                documents_skipped += 1
                continue
            source = str(raw.get("url") or f"{dataset_name}:{document_id}")
            content = f"{title}\n\n{body}" if title else body
            chunks = semantic_chunk_documents(
                [Document(page_content=content, metadata={"source": source})],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                strict_tokenizer=True,  # benchmark chunk IDs must not depend on network access
            )
            documents_processed += 1
            for index, chunk in enumerate(chunks):
                text = normalize_text(chunk.page_content)
                if not text:
                    continue
                chunks_created += 1
                content_hash = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
                if content_hash in seen_content:
                    duplicate_chunks += 1
                    continue
                seen_content.add(content_hash)
                token_count = int(chunk.metadata.get("token_count", 0))
                chunk_id = stable_chunk_id(document_id, index, text)
                row = {
                    "chunk_id": chunk_id,
                    "document_id": document_id,
                    "chunk_index": index,
                    "content": text,
                    "metadata": {
                        "chunk_id": chunk_id,
                        "document_id": document_id,
                        "source": source,
                        "chunk_index": index,
                        "token_count": token_count,
                        "dataset_name": dataset_name,
                        "title": title,
                        "document_type": str(raw.get("document_type", "article")),
                    },
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                token_counts.append(token_count)
                unique_chunks += 1
            if unique_chunks >= target_chunks:
                documents_after_target += 1
                if documents_after_target >= 2:
                    break

    manifest = {
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "documents_processed": documents_processed,
        "documents_skipped": documents_skipped,
        "chunks_created": chunks_created,
        "unique_chunks": unique_chunks,
        "duplicate_chunks_removed": duplicate_chunks,
        "total_tokens": sum(token_counts),
        "average_tokens_per_chunk": round(statistics.mean(token_counts), 2) if token_counts else 0.0,
        "median_tokens_per_chunk": round(statistics.median(token_counts), 2) if token_counts else 0.0,
        "minimum_tokens": min(token_counts, default=0),
        "maximum_tokens": max(token_counts, default=0),
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "corpus_path": str(corpus_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    validate_manifest(manifest, target_chunks)
    return manifest


def build_query_set(
    corpus_path: Path,
    output_path: Path,
    *,
    query_count: int = 200,
    seed: int = 42,
    source_row_limit: int = 10_000,
) -> dict:
    """Create weak but reproducible title-to-source labels from real corpus rows."""
    documents: dict[str, dict] = {}
    with corpus_path.open("r", encoding="utf-8") as handle:
        for row_index, line in enumerate(handle):
            if row_index >= source_row_limit:
                break
            row = json.loads(line)
            document_id = row["document_id"]
            title = normalize_text(row.get("metadata", {}).get("title", ""))
            if not title:
                continue
            entry = documents.setdefault(
                document_id,
                {"query": title, "expected_document_id": document_id, "relevant_chunk_ids": [], "source_row_indexes": []},
            )
            entry["relevant_chunk_ids"].append(row["chunk_id"])
            entry["source_row_indexes"].append(row_index)
    candidates = list(documents.values())
    rng = random.Random(seed)
    rng.shuffle(candidates)
    selected = candidates[: min(query_count, len(candidates))]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for item in selected:
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
    return {
        "query_count": len(selected),
        "seed": seed,
        "label_method": "Wikipedia article title mapped to chunks from the same page",
        "source_row_limit": source_row_limit,
        "output_path": str(output_path),
    }
