"""Embed the prepared corpus once and persist it in Chroma and/or FAISS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.scale_index import build_backend_index, embed_corpus


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["chroma", "faiss", "all"], default="all")
    parser.add_argument("--corpus-dir", type=Path, default=Path("benchmarks/corpus"))
    parser.add_argument("--output-root", type=Path, default=Path("benchmarks/indexes"))
    parser.add_argument("--vector-count", type=int)
    parser.add_argument("--batch-size", type=int, default=64, help="Sentence Transformer embedding batch size")
    parser.add_argument("--index-batch-size", type=int, default=500)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    manifest = json.loads((args.corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    vector_count = args.vector_count or int(manifest["unique_chunks"])
    if vector_count > int(manifest["unique_chunks"]):
        raise SystemExit("Requested vector count exceeds the verified unique corpus chunks")
    embeddings_dir = args.output_root / "embeddings"
    embedding_result = embed_corpus(
        args.corpus_dir / "chunks.jsonl",
        chunk_count=int(manifest["unique_chunks"]),
        embeddings_path=embeddings_dir / "embeddings.npy",
        metadata_path=embeddings_dir / "embedding_metadata.json",
        checkpoint_path=embeddings_dir / "embedding_checkpoint.json",
        model_name="all-MiniLM-L6-v2",
        batch_size=args.batch_size,
        device=args.device,
    )
    backends = ["chroma", "faiss"] if args.backend == "all" else [args.backend]
    results = []
    for backend in backends:
        results.append(
            build_backend_index(
                backend,
                corpus_path=args.corpus_dir / "chunks.jsonl",
                embeddings_path=embeddings_dir / "embeddings.npy",
                output_dir=args.output_root / f"{backend}_{vector_count}",
                vector_count=vector_count,
                batch_size=args.index_batch_size,
            )
        )
    output = {"embedding": embedding_result, "indexes": results, "vector_count": vector_count}
    args.output_root.mkdir(parents=True, exist_ok=True)
    (args.output_root / f"index_build_{vector_count}.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
