"""Controlled semantic-cache benchmark metrics and live harness."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from core.graph import run_pipeline
from evaluation.call_counter import external_calls
from observability.mlflow_tracker import MLflowTracker
from retrieval.embeddings import get_embedding_function


def _pct(before: int, after: int) -> float:
    return round(((before - after) / before * 100), 2) if before else 0.0


def reduction_metrics(baseline: dict, cached: dict) -> dict:
    return {
        "external_call_reduction_pct": _pct(baseline["total_provider_calls"], cached["total_provider_calls"]),
        "llm_call_reduction_pct": _pct(baseline["llm_calls"], cached["llm_calls"]),
        "tavily_call_reduction_pct": _pct(baseline["tavily_calls"], cached["tavily_calls"]),
        "cohere_call_reduction_pct": _pct(baseline["cohere_calls"], cached["cohere_calls"]),
    }


class BenchmarkCache:
    def __init__(self, threshold: float = 0.92):
        self.threshold = threshold
        self.entries = []
        self.embeddings = get_embedding_function()

    @staticmethod
    def compatible(left: dict, right: dict) -> bool:
        return (
            left.get("years", []) == right.get("years", [])
            and left.get("numbers", []) == right.get("numbers", [])
            and left.get("entities", []) == right.get("entities", [])
        )

    def get(self, case: dict):
        vector = np.asarray(self.embeddings.embed_query(case["query"]), dtype=float)
        candidates = [entry for entry in self.entries if self.compatible(case, entry["case"])]
        if not candidates:
            return None
        best = max(candidates, key=lambda entry: float(np.dot(vector, entry["vector"])))
        return best if float(np.dot(vector, best["vector"])) >= self.threshold else None

    def set(self, case: dict, response: dict):
        self.entries.append({"case": case, "response": response, "vector": np.asarray(self.embeddings.embed_query(case["query"]), dtype=float)})


async def _mode(cases: list[dict], cache_enabled: bool) -> dict:
    cache = BenchmarkCache()
    external_calls.reset()
    rows = []
    for case in cases:
        started = time.perf_counter()
        hit = cache.get(case) if cache_enabled else None
        if hit:
            response = hit["response"]
        else:
            response = await run_pipeline(case["query"])
            if cache_enabled:
                cache.set(case, response)
        rows.append({"query": case["query"], "cache_hit": bool(hit), "latency_ms": round((time.perf_counter() - started) * 1000, 2), "expected_reuse": case["expected_reuse"], "provider_failure": bool(response.get("agent_errors"))})
    return {"calls": external_calls.snapshot(), "rows": rows, "provider_failures": sum(row["provider_failure"] for row in rows)}


async def run(dataset: Path, output_dir: Path) -> dict:
    load_dotenv(".env")
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    baseline = await _mode(cases, False)
    cached = await _mode(cases, True)
    reductions = reduction_metrics(baseline["calls"], cached["calls"])
    hits = [row for row in cached["rows"] if row["cache_hit"]]
    true_hits = sum(row["expected_reuse"] for row in hits)
    baseline_mean_ms = sum(row["latency_ms"] for row in baseline["rows"]) / len(cases)
    cached_mean_ms = sum(row["latency_ms"] for row in cached["rows"]) / len(cases)
    result = {
        "methodology": "same ordered live query workload; cache disabled then enabled",
        "baseline": baseline,
        "cached": cached,
        **reductions,
        "cache_hit_rate": round(len(hits) / len(cases), 4),
        "true_positive_hits": true_hits,
        "false_positive_hits": len(hits) - true_hits,
        "false_negative_misses": sum(row["expected_reuse"] and not row["cache_hit"] for row in cached["rows"]),
        "mean_latency_improvement_pct": round((baseline_mean_ms - cached_mean_ms) / baseline_mean_ms * 100, 2),
        "valid_for_resume_claim": baseline["provider_failures"] == 0 and cached["provider_failures"] == 0,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "semantic_cache_benchmark.json"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    with (output_dir / "semantic_cache_benchmark.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cached["rows"][0].keys())
        writer.writeheader()
        writer.writerows(cached["rows"])
    tracker = MLflowTracker(enabled=True)
    result["mlflow_run_id"] = tracker.log_run(run_name="semantic-cache-benchmark", params={"threshold": 0.92, "query_count": len(cases)}, metrics={key: value for key, value in reductions.items()} | {"cache_hit_rate": result["cache_hit_rate"], "false_positive_hits": result["false_positive_hits"]}, artifacts={json_path.name: json_path})
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/cache_benchmark_dataset.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.dataset, args.output_dir)), indent=2))
