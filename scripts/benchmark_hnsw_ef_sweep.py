"""Fair HNSW benchmark: sweep Chroma's search ef at 50,511 vectors against exact FAISS.

For every ef_search value, over the same labelled queries, the script reports:
- Hit Rate@10 and MRR against the article labels (the labels of the original benchmark),
- ANN recall@10: how many of exact FAISS's top 10 Chroma also returns (the right way to judge
  an approximate index, because it does not depend on label quality),
- query latency p50 and p95 for the index search alone (ids and distances; no document fetch).

FAISS IndexFlatIP over normalized vectors is the exact reference. Build-time HNSW settings
(M and ef_construction) are fixed when the index is built; the script prints Chroma's own
effective configuration for every ef value as proof.

    python scripts/benchmark_hnsw_ef_sweep.py --ef 10 20 50 100 200 400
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
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retrieval.backends import ChromaVectorStore, FaissVectorStore, chroma_hnsw_config  # noqa: E402

TOP_K = 10


class _NoEmbed:
    """Queries are pre-embedded; the stores must never embed text here."""

    def __call__(self, input):
        raise AssertionError("pre-computed query vectors must be used")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _percentile(values, q):
    return round(float(np.percentile(np.asarray(values, dtype=float), q)), 4)


def quality(rankings: list[list[str]], labels: list[set[str]], exact: list[list[str]] | None) -> dict:
    hits, reciprocal, overlap = [], [], []
    for index, ranked in enumerate(rankings):
        top = ranked[:TOP_K]
        rank = next((position for position, item in enumerate(top, start=1) if item in labels[index]), None)
        hits.append(rank is not None)
        reciprocal.append(1.0 / rank if rank else 0.0)
        if exact is not None:
            overlap.append(len(set(top) & set(exact[index][:TOP_K])) / TOP_K)
    result = {
        "hit_rate_at_10": round(sum(hits) / len(hits), 4),
        "hits": int(sum(hits)),
        "mrr_at_10": round(sum(reciprocal) / len(reciprocal), 4),
    }
    if exact is not None:
        result["ann_recall_at_10_vs_exact"] = round(float(np.mean(overlap)), 4)
    return result


def _timed(search, vectors, passes: int, warmup: int):
    for vector in vectors[:warmup]:
        search(vector)
    latencies, rankings = [], []
    for pass_index in range(passes):
        for vector in vectors:
            started = time.perf_counter()
            ids = search(vector)
            latencies.append((time.perf_counter() - started) * 1000)
            if pass_index == 0:
                rankings.append(ids)
    return rankings, latencies


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-root", type=Path, default=Path("benchmarks/indexes"))
    parser.add_argument("--vector-count", type=int, default=50511)
    parser.add_argument("--queries", type=Path, default=Path("benchmarks/corpus/retrieval_queries.jsonl"))
    parser.add_argument("--ef", type=int, nargs="+", default=[10, 20, 50, 100, 200, 400])
    parser.add_argument("--passes", type=int, default=3, help="timed passes over all queries per setting")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()

    from sentence_transformers import SentenceTransformer

    embedding_meta = json.loads((args.index_root / "embeddings" / "embedding_metadata.json").read_text(encoding="utf-8"))
    queries = [json.loads(line) for line in args.queries.read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = [set(item["relevant_chunk_ids"]) for item in queries]
    model = SentenceTransformer(embedding_meta["model_name"], device="cpu")
    vectors = model.encode(
        [item["query"] for item in queries], batch_size=64, normalize_embeddings=True, convert_to_numpy=True
    ).astype("float32")

    # Exact reference: FAISS IndexFlatIP.
    faiss_dir = args.index_root / f"faiss_{args.vector_count}"
    faiss_store = FaissVectorStore(faiss_dir, embeddings=None)
    assert faiss_store.count() == args.vector_count, faiss_store.count()

    def faiss_search(vector):
        _, positions = faiss_store.index.search(vector[None, :], TOP_K)
        return [faiss_store.records[position]["id"] for position in positions[0] if position >= 0]

    exact, faiss_latency = _timed(faiss_search, vectors, args.passes, args.warmup)
    faiss_row = {
        "backend": "faiss_flat_exact",
        "ef_search": None,
        **quality(exact, labels, None),
        "ann_recall_at_10_vs_exact": 1.0,
        "latency_p50_ms": _percentile(faiss_latency, 50),
        "latency_p95_ms": _percentile(faiss_latency, 95),
        "latency_samples": len(faiss_latency),
    }
    print(json.dumps(faiss_row), flush=True)

    chroma_dir = args.index_root / f"chroma_{args.vector_count}"
    build_meta = json.loads((chroma_dir / "build_metadata.json").read_text(encoding="utf-8"))
    rows = [faiss_row]
    for ef in args.ef:
        # Persist the new search beam, then reopen so the index is loaded with it.
        ChromaVectorStore(chroma_dir, _NoEmbed(), hnsw=chroma_hnsw_config(ef_search=ef)).close()
        store = ChromaVectorStore(chroma_dir, _NoEmbed(), hnsw=chroma_hnsw_config(ef_search=ef))
        effective = store.hnsw_config()
        assert effective["ef_search"] == ef, effective
        assert store.count() == args.vector_count, store.count()

        def chroma_search(vector, collection=store.collection):
            result = collection.query(query_embeddings=[vector.tolist()], n_results=TOP_K, include=["distances"])
            return result["ids"][0]

        rankings, latency = _timed(chroma_search, vectors, args.passes, args.warmup)
        store.close()
        row = {
            "backend": "chroma_hnsw",
            "ef_search": ef,
            **quality(rankings, labels, exact),
            "latency_p50_ms": _percentile(latency, 50),
            "latency_p95_ms": _percentile(latency, 95),
            "latency_samples": len(latency),
            "effective_hnsw_config": effective,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

    import chromadb
    import faiss
    import sentence_transformers

    now = datetime.now(timezone.utc)
    corpus_dir = args.queries.parent
    result = {
        "benchmark": "hnsw_ef_sweep",
        "measured_at": now.isoformat(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "vector_count": args.vector_count,
        "top_k": TOP_K,
        "query_count": len(queries),
        "label_method": "Wikipedia article title as the query; every chunk of that article is relevant",
        "latency_scope": "index search only (ids and distances); one query at a time; after warm-up",
        "passes": args.passes,
        "warmup_queries": args.warmup,
        "embedding_model": embedding_meta["model_name"],
        "embedding_dimensions": embedding_meta.get("embedding_dimensions"),
        "dataset": {
            "corpus_manifest_sha256": _sha256(corpus_dir / "corpus_manifest.json"),
            "chunks_sha256": _sha256(corpus_dir / "chunks.jsonl"),
            "queries_sha256": _sha256(args.queries),
        },
        "chroma_build": {key: build_meta.get(key) for key in ("index_build_seconds", "index_size_bytes")},
        "versions": {
            "chromadb": chromadb.__version__,
            "faiss": faiss.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "python": platform.python_version(),
        },
        "machine": {"platform": platform.platform(), "processor": platform.processor() or "unknown"},
        "results": rows,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    json_path = args.results_dir / f"hnsw_ef_sweep_{args.vector_count}_{stamp}.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    fields = ["backend", "ef_search", "hit_rate_at_10", "hits", "mrr_at_10", "ann_recall_at_10_vs_exact",
              "latency_p50_ms", "latency_p95_ms", "latency_samples"]
    with (args.results_dir / f"hnsw_ef_sweep_{args.vector_count}_{stamp}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    _plot(result, args.results_dir / "plots", stamp)
    print(f"wrote {json_path}")
    return 0


def _plot(result: dict, plot_dir: Path, stamp: str) -> None:
    """Recall vs latency (one axis pair), Chroma HNSW per ef with exact FAISS as a reference point."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text_primary, text_secondary, grid = "#191919", "#666666", "#e7e7e7"
    chroma_color, faiss_color = "#257de0", "#f47230"  # validated categorical slots 1 and 2
    rows = result["results"]
    chroma = [row for row in rows if row["backend"] == "chroma_hnsw"]
    faiss_row = next(row for row in rows if row["backend"] == "faiss_flat_exact")

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": text_secondary,
                         "xtick.color": text_secondary, "ytick.color": text_secondary})
    plot_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=150)
    xs = [row["latency_p50_ms"] for row in chroma]
    ys = [row["ann_recall_at_10_vs_exact"] for row in chroma]
    ax.plot(xs, ys, color=chroma_color, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2, label="Chroma HNSW (M=16, ef_construction=100)")
    for row, x, y in zip(chroma, xs, ys):
        ax.annotate(f"ef={row['ef_search']}", (x, y), textcoords="offset points", xytext=(6, -12),
                    color=text_primary, fontsize=9)
    ax.plot([faiss_row["latency_p50_ms"]], [1.0], linestyle="none", color=faiss_color, marker="D",
            markersize=9, markeredgecolor="white", markeredgewidth=2, label="FAISS IndexFlatIP (exact)")
    ax.annotate("FAISS exact", (faiss_row["latency_p50_ms"], 1.0), textcoords="offset points", xytext=(6, 6),
                color=text_primary, fontsize=9)
    ax.set_xlabel("Query latency p50 (ms, index search only)")
    ax.set_ylabel("ANN recall@10 vs exact search")
    ax.set_ylim(min(ys + [1.0]) - 0.05, 1.03)
    ax.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_title(f"HNSW search breadth vs recall, {result['vector_count']:,} vectors, {result['query_count']} queries",
                 color=text_primary, fontsize=11, loc="left")
    ax.legend(frameon=False, loc="lower right", labelcolor=text_primary)
    fig.tight_layout()
    fig.savefig(plot_dir / f"hnsw_recall_vs_latency_{result['vector_count']}.png", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
