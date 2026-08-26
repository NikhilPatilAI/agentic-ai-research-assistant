"""CLI for Chroma/FAISS scale, quality, overlap, and reranking benchmarks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.scale_benchmark import run_scale_benchmark


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["all"], default="all", help="Both backends are required for overlap evidence")
    parser.add_argument("--sizes", nargs="+", type=int, default=[10_000, 25_000, 50_000])
    parser.add_argument("--queries", type=int, default=200)
    parser.add_argument("--top-k", nargs="+", type=int, default=[5, 10, 20])
    parser.add_argument("--corpus-dir", type=Path, default=Path("benchmarks/corpus"))
    parser.add_argument("--index-root", type=Path, default=Path("benchmarks/indexes"))
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--skip-reranking", action="store_true")
    args = parser.parse_args()
    result = run_scale_benchmark(
        corpus_dir=args.corpus_dir,
        index_root=args.index_root,
        results_dir=args.results_dir,
        sizes=args.sizes,
        query_count=args.queries,
        top_ks=args.top_k,
        run_reranking=not args.skip_reranking,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
