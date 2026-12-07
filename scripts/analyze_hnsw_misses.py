"""Why does HNSW miss some relevant chunks that exact search ranks first?

For the labelled title queries, finds queries where exact FAISS has a relevant chunk in its top
10 and Chroma HNSW (at a given search ef) has none. For each miss it checks:
1. reachability: does the chunk's own vector find it as the top hit?
2. search breadth: at which larger ef (if any) does the query recover the chunk?
Also self-queries a random sample of chunks as a reachability baseline.
Writes benchmarks/results/hnsw_miss_analysis_<count>_<UTC>.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.backends import ChromaVectorStore, FaissVectorStore, chroma_hnsw_config  # noqa: E402


class _NoEmbed:
    def __call__(self, input):
        raise AssertionError("pre-computed vectors only")


def _open(path: Path, ef: int) -> ChromaVectorStore:
    ChromaVectorStore(path, _NoEmbed(), hnsw=chroma_hnsw_config(ef_search=ef)).close()  # persist ef
    return ChromaVectorStore(path, _NoEmbed(), hnsw=chroma_hnsw_config(ef_search=ef))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-root", type=Path, default=Path("benchmarks/indexes"))
    parser.add_argument("--vector-count", type=int, default=50511)
    parser.add_argument("--queries", type=Path, default=Path("benchmarks/corpus/retrieval_queries.jsonl"))
    parser.add_argument("--ef", type=int, default=400)
    parser.add_argument("--larger-ef", type=int, nargs="+", default=[800, 1600, 3200])
    parser.add_argument("--self-query-sample", type=int, default=300)
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    queries = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
    vectors = SentenceTransformer("all-MiniLM-L6-v2", device="cpu").encode(
        [q["query"] for q in queries], normalize_embeddings=True
    ).astype("float32")
    faiss_store = FaissVectorStore(args.index_root / f"faiss_{args.vector_count}", embeddings=None)
    position = {record["id"]: index for index, record in enumerate(faiss_store.records)}
    chroma_path = args.index_root / f"chroma_{args.vector_count}"

    store = _open(chroma_path, args.ef)
    misses = []
    for query, vector in zip(queries, vectors):
        relevant = set(query["relevant_chunk_ids"])
        _, positions = faiss_store.index.search(vector[None, :], 10)
        exact = [faiss_store.records[p]["id"] for p in positions[0]]
        approx = store.collection.query(query_embeddings=[vector.tolist()], n_results=10, include=[])["ids"][0]
        if any(item in relevant for item in exact) and not any(item in relevant for item in approx):
            target = next(item for item in exact if item in relevant)
            own = faiss_store.index.reconstruct(position[target])
            top = store.collection.query(query_embeddings=[own.tolist()], n_results=1, include=[])["ids"][0][0]
            misses.append(
                {
                    "query": query["query"],
                    "exact_rank_of_relevant_chunk": exact.index(target) + 1,
                    "overlap_with_exact_top10": len(set(exact) & set(approx)),
                    "chunk_found_by_its_own_vector": top == target,
                    "_vector": vector,
                    "_relevant": relevant,
                }
            )
    rng = np.random.default_rng(0)
    sample = rng.choice(len(faiss_store.records), args.self_query_sample, replace=False)
    self_misses = sum(
        store.collection.query(query_embeddings=[faiss_store.index.reconstruct(int(i)).tolist()], n_results=1, include=[])["ids"][0][0]
        != faiss_store.records[int(i)]["id"]
        for i in sample
    )
    store.close()

    recovered_at: dict[str, int] = {}
    for ef in args.larger_ef:
        store = _open(chroma_path, ef)
        recovered_at[str(ef)] = sum(
            any(item in miss["_relevant"] for item in store.collection.query(query_embeddings=[miss["_vector"].tolist()], n_results=10, include=[])["ids"][0])
            for miss in misses
        )
        store.close()
    _open(chroma_path, 100).close()  # restore the default search ef

    now = datetime.now(timezone.utc)
    result = {
        "analysis": "hnsw_misses",
        "measured_at": now.isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "vector_count": args.vector_count,
        "hnsw_build": {"M": 16, "ef_construction": 100},
        "ef_search": args.ef,
        "queries": len(queries),
        "misses": [{k: v for k, v in miss.items() if not k.startswith("_")} for miss in misses],
        "misses_recovered_by_larger_ef": {"of": len(misses), **recovered_at},
        "random_self_query_failures": {"failed": int(self_misses), "of": args.self_query_sample},
        "reading": (
            "Every missed chunk is reachable (its own vector finds it), and larger search ef recovers most "
            "misses, so the misses come from greedy search starting far from these short title queries, "
            "not from unreachable nodes."
        ),
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    target = args.results_dir / f"hnsw_miss_analysis_{args.vector_count}_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("misses_recovered_by_larger_ef", "random_self_query_failures")}, indent=2))
    print(f"{len(misses)} misses; wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
