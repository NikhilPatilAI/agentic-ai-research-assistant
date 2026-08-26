"""Download and prepare a reproducible real-text Wikipedia benchmark corpus."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: F401  # Load before datasets on Windows for DLL initialization.
from datasets import load_dataset

from retrieval.scale_corpus import build_query_set, prepare_corpus


def wikipedia_documents(seed: int, max_documents: int | None):
    dataset = load_dataset(
        "wikipedia",
        "20220301.en",
        split="train",
        streaming=True,
        trust_remote_code=True,
    ).shuffle(seed=seed, buffer_size=10_000)
    rows = dataset if max_documents is None else itertools.islice(dataset, max_documents)
    for index, row in enumerate(rows, start=1):
        if index % 500 == 0:
            print(f"Source documents streamed: {index:,}", flush=True)
        yield {
            "id": row["id"],
            "title": row["title"],
            "text": row["text"],
            "url": row["url"],
            "document_type": "wikipedia_article",
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-chunks", type=int, default=50_500)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/corpus"))
    parser.add_argument("--max-documents", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--chunk-overlap", type=int, default=32)
    parser.add_argument("--query-count", type=int, default=200)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest = prepare_corpus(
        wikipedia_documents(args.seed, args.max_documents),
        corpus_path=args.output_dir / "chunks.jsonl",
        manifest_path=args.output_dir / "corpus_manifest.json",
        target_chunks=args.target_chunks,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        dataset_name="English Wikipedia",
        dataset_version="20220301.en",
    )
    query_manifest = build_query_set(
        args.output_dir / "chunks.jsonl",
        args.output_dir / "retrieval_queries.jsonl",
        query_count=args.query_count,
        seed=args.seed,
        source_row_limit=min(10_000, manifest["unique_chunks"]),
    )
    summary = {**manifest, "retrieval_queries": query_manifest}
    (args.output_dir / "corpus_manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
