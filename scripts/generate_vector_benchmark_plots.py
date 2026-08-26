"""Generate plots exclusively from measured vector benchmark artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=Path("benchmarks/results"))
    args = parser.parse_args()
    data = json.loads((args.results_dir / "vector_benchmark.json").read_text(encoding="utf-8"))
    plots = args.results_dir / "plots"
    plots.mkdir(parents=True, exist_ok=True)

    for metric, filename, ylabel in (
        ("p95_ms", "retrieval_p95_vs_vectors.png", "Retrieval p95 (ms)"),
        ("p50_ms", "retrieval_p50_vs_vectors.png", "Retrieval p50 (ms)"),
    ):
        plt.figure(figsize=(8, 5))
        for backend in ("chroma", "faiss"):
            rows = sorted((row for row in data["results"] if row["backend"] == backend), key=lambda row: row["vector_count"])
            plt.plot(
                [row["vector_count"] for row in rows],
                [row["retrieval_latency"]["10"][metric] for row in rows],
                marker="o",
                label=backend,
            )
        plt.xlabel("Persisted vector count")
        plt.ylabel(ylabel)
        plt.title("Top-10 retrieval latency scaling")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(plots / filename, dpi=160)
        plt.close()

    plt.figure(figsize=(8, 5))
    for backend in ("chroma", "faiss"):
        rows = sorted((row for row in data["results"] if row["backend"] == backend), key=lambda row: row["vector_count"])
        plt.plot([row["vector_count"] for row in rows], [row["index_build_seconds"] for row in rows], marker="o", label=backend)
    plt.xlabel("Persisted vector count")
    plt.ylabel("Index build time (s)")
    plt.title("Index build scaling")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(plots / "index_build_vs_vectors.png", dpi=160)
    plt.close()

    print(f"Generated measured plots in {plots}")


if __name__ == "__main__":
    main()
