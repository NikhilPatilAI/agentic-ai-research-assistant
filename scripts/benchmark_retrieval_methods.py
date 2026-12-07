"""Compare dense, BM25, hybrid (RRF) and cross-encoder reranked retrieval on one query set.

Dense search is exact FAISS (IndexFlatIP) over all-MiniLM-L6-v2 vectors; BM25 is bm25s over the
same chunk texts; hybrid fuses the dense and BM25 top 50 with reciprocal rank fusion (k=60).
Reranking runs a cross-encoder over the top C candidates of dense or hybrid.

Every stage is timed per query on CPU, one query at a time. A method's latency is the sum of
the stages it uses (dense and BM25 could run in parallel in production; this sum is the
conservative figure).

    python scripts/benchmark_retrieval_methods.py --query-set titles
    python scripts/benchmark_retrieval_methods.py --query-set questions \
        --questions benchmarks/corpus/retrieval_questions_v2.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.backends import FaissVectorStore  # noqa: E402
from retrieval.hybrid import BM25Retriever, reciprocal_rank_fusion  # noqa: E402
from retrieval.reranker import cross_encoder_scores  # noqa: E402
from retrieval.scale_metrics import graded_retrieval_metrics  # noqa: E402

FIRST_STAGE_K = 50


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_queries(query_set: str, path: Path, article_chunks: dict[str, list[str]]):
    """Return (queries, relevance grades, target chunk sets, label description)."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    queries, relevance, target = [], [], []
    if query_set == "titles":
        for row in rows:
            queries.append(row["query"])
            relevance.append({chunk: 1 for chunk in row["relevant_chunk_ids"]})
            target.append(set(row["relevant_chunk_ids"]))
        label = "article title as query; every chunk of the article is relevant (grade 1) and is a Recall target"
    else:
        for row in rows:
            queries.append(row["question"])
            grades = {chunk: 1 for chunk in article_chunks[row["document_id"]]}
            grades[row["source_chunk_id"]] = 2
            relevance.append(grades)
            target.append({row["source_chunk_id"]})
        label = ("generated question; source chunk grade 2 and the only Recall/MRR target; "
                 "other chunks of the same article grade 1 (count for Hit@k and nDCG)")
    return queries, relevance, target, label


def _pct(values, q):
    return round(float(np.percentile(values, q)), 2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--query-set", choices=["titles", "questions"], required=True)
    parser.add_argument("--titles", type=Path, default=Path("benchmarks/corpus/retrieval_queries.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("benchmarks/corpus/retrieval_questions_v2.jsonl"))
    parser.add_argument("--index-root", type=Path, default=Path("benchmarks/indexes"))
    parser.add_argument("--vector-count", type=int, default=50511)
    parser.add_argument("--candidates", type=int, nargs="+", default=[20, 50])
    parser.add_argument("--cross-encoders", nargs="+",
                        default=["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"])
    parser.add_argument("--heavy-candidates", type=int, default=20,
                        help="candidate count for cross-encoders other than the first (CPU cost)")
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    faiss_store = FaissVectorStore(args.index_root / f"faiss_{args.vector_count}", embeddings=None)
    records = faiss_store.records
    texts_by_id = {record["id"]: record["content"] for record in records}
    article_chunks: dict[str, list[str]] = defaultdict(list)
    for record in records:
        article_chunks[record["metadata"]["document_id"]].append(record["id"])

    bm25_dir = args.index_root / f"bm25_{args.vector_count}"
    build_started = time.perf_counter()
    if (bm25_dir / "chunk_ids.json").exists():
        bm25 = BM25Retriever.load(bm25_dir)
        bm25_build = {"loaded_from_disk": True}
    else:
        bm25 = BM25Retriever.build([r["id"] for r in records], [r["content"] for r in records])
        bm25.save(bm25_dir)
        bm25_build = {"loaded_from_disk": False, "build_seconds": round(time.perf_counter() - build_started, 2)}
    assert len(bm25) == len(records) == args.vector_count

    query_path = args.titles if args.query_set == "titles" else args.questions
    queries, relevance, target, label = load_queries(args.query_set, query_path, article_chunks)
    embedding_meta = json.loads((args.index_root / "embeddings" / "embedding_metadata.json").read_text(encoding="utf-8"))
    model = SentenceTransformer(embedding_meta["model_name"], device="cpu")
    for warm in queries[:5]:  # warm-up
        model.encode([warm], normalize_embeddings=True)
        bm25.search(warm, k=FIRST_STAGE_K)

    stage_ms: dict[str, list[float]] = defaultdict(list)
    dense_rank, sparse_rank, hybrid_rank = [], [], []
    for query in queries:
        started = time.perf_counter()
        vector = model.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        stage_ms["embed"].append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        _, positions = faiss_store.index.search(vector, FIRST_STAGE_K)
        dense = [records[int(p)]["id"] for p in positions[0] if p >= 0]
        stage_ms["dense"].append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        sparse = [item for item, _ in bm25.search(query, k=FIRST_STAGE_K)]
        stage_ms["bm25"].append((time.perf_counter() - started) * 1000)
        started = time.perf_counter()
        hybrid = [item for item, _ in reciprocal_rank_fusion([dense, sparse], k=60, limit=FIRST_STAGE_K)]
        stage_ms["rrf"].append((time.perf_counter() - started) * 1000)
        dense_rank.append(dense)
        sparse_rank.append(sparse)
        hybrid_rank.append(hybrid)

    def per_query(*stages):
        return [sum(values) for values in zip(*(stage_ms[stage] for stage in stages))]

    methods = {
        "dense": (dense_rank, per_query("embed", "dense")),
        "bm25": (sparse_rank, per_query("bm25")),
        "hybrid_rrf": (hybrid_rank, per_query("embed", "dense", "bm25", "rrf")),
    }

    def reranked(base_rankings, candidates, model_name):
        output, latency = [], []
        for query, ranking in zip(queries, base_rankings):
            pool = ranking[:candidates]
            started = time.perf_counter()
            scores = cross_encoder_scores(query, [texts_by_id[item] for item in pool], model_name)
            latency.append((time.perf_counter() - started) * 1000)
            order = [item for _, item in sorted(zip(scores, pool), key=lambda pair: -pair[0])]
            output.append(order + ranking[candidates:])
        return output, latency

    for model_index, ce_model in enumerate(args.cross_encoders):
        short = ce_model.split("/")[-1]
        cross_encoder_scores(queries[0], [texts_by_id[dense_rank[0][0]]], ce_model)  # load + warm-up
        counts = args.candidates if model_index == 0 else [args.heavy_candidates]
        for candidates in counts:
            for base_name, base_rank, base_stages in (
                ("dense", dense_rank, ("embed", "dense")),
                ("hybrid_rrf", hybrid_rank, ("embed", "dense", "bm25", "rrf")),
            ):
                if model_index > 0 and base_name == "dense":
                    continue
                ranking, ce_latency = reranked(base_rank, candidates, ce_model)
                total = [a + b for a, b in zip(per_query(*base_stages), ce_latency)]
                methods[f"{base_name}+{short}@{candidates}"] = (ranking, total)
                print(f"  done {base_name}+{short}@{candidates}", flush=True)

    rows = []
    for name, (ranking, latency) in methods.items():
        metrics = graded_retrieval_metrics(ranking, relevance, target)
        rows.append({"method": name, **metrics, "latency_p50_ms": _pct(latency, 50), "latency_p95_ms": _pct(latency, 95)})
        print(json.dumps(rows[-1]), flush=True)

    import faiss
    import sentence_transformers

    now = datetime.now(timezone.utc)
    result = {
        "benchmark": "retrieval_methods",
        "measured_at": now.isoformat(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "query_set": args.query_set,
        "query_file": str(query_path),
        "query_file_sha256": _sha256(query_path),
        "query_count": len(queries),
        "label_method": label,
        "corpus_chunks_sha256": _sha256(args.titles.parent / "chunks.jsonl"),
        "vector_count": args.vector_count,
        "embedding_model": embedding_meta["model_name"],
        "dense_index": "FAISS IndexFlatIP (exact)",
        "bm25": {"library": "bm25s", "method": "lucene", "stopwords": "en", "stemmer": "PyStemmer english", **bm25_build},
        "fusion": "reciprocal rank fusion, k=60, dense top 50 + BM25 top 50",
        "first_stage_k": FIRST_STAGE_K,
        "latency_scope": ("per query, CPU, one query at a time, after warm-up; method latency is the "
                          "sum of its stages (embed, dense, bm25, rrf, rerank)"),
        "stage_latency_ms": {stage: {"p50": _pct(values, 50), "p95": _pct(values, 95)} for stage, values in stage_ms.items()},
        "versions": {"faiss": faiss.__version__, "sentence_transformers": sentence_transformers.__version__,
                     "python": platform.python_version()},
        "machine": {"platform": platform.platform()},
        "results": rows,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    base = args.results_dir / f"retrieval_methods_{args.query_set}_{stamp}"
    base.with_suffix(".json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with base.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {base.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
