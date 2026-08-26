"""Live latency harness with explicit completion and TTFT definitions."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv


def summarize_latencies(values: list[float]) -> dict:
    if not values:
        return {key: None for key in ("min", "mean", "median", "p50", "p90", "p95", "p99")}
    data = np.asarray(values, dtype=float)
    return {
        "min": round(float(np.min(data)), 2),
        "mean": round(float(np.mean(data)), 2),
        "median": round(float(np.median(data)), 2),
        "p50": round(float(np.percentile(data, 50)), 2),
        "p90": round(float(np.percentile(data, 90)), 2),
        "p95": round(float(np.percentile(data, 95)), 2),
        "p99": round(float(np.percentile(data, 99)), 2),
    }


async def _stream_sample(query: str, *, web: bool, vector: bool) -> dict:
    from core.graph import stream_pipeline

    complete = None
    async for event in stream_pipeline(query, include_web_search=web, include_vector_search=vector):
        if event["type"] == "complete":
            complete = event
    if not complete:
        raise RuntimeError("stream completed without a completion event")
    return complete["timings"]


async def _measure_stream_category(name: str, query: str, web: bool, vector: bool, repetitions: int) -> dict:
    cold = await _stream_sample(query, web=web, vector=vector)
    await _stream_sample(query, web=web, vector=vector)  # unmeasured warm-up
    rows = []
    for _ in range(repetitions):
        rows.append(await _stream_sample(query, web=web, vector=vector))
    return {
        "workflow": name,
        "sample_count": repetitions,
        "cold_start": {
            "end_to_end_completion_ms": cold["total_request_ms"],
            "time_to_first_token_ms": cold["time_to_first_token_ms"],
        },
        "warm": {
            "end_to_end_completion_ms": summarize_latencies([row["total_request_ms"] for row in rows]),
            "time_to_first_token_ms": summarize_latencies([row["time_to_first_token_ms"] for row in rows]),
        },
    }


def _measure_cache_hits(repetitions: int = 20) -> dict:
    from fastapi.testclient import TestClient

    from api.main import app
    from api.routes import _cache_key
    from api.schemas import QueryRequest
    from cache.redis_cache import cache

    query = "Explain semantic caching in a concise sentence."
    request = QueryRequest(query=query, include_web_search=False, include_vector_search=False)
    response = {
        "query": query,
        "answer": "Semantic caching reuses an earlier answer for a sufficiently similar, safely scoped query.",
        "confidence_score": 0.8,
        "cache_hit": False,
        "latency_ms": 1.0,
    }
    cache.set(_cache_key(request), response)
    client = TestClient(app)
    client.post("/api/v1/query", json=request.model_dump())
    samples = []
    for _ in range(repetitions):
        started = time.perf_counter()
        result = client.post("/api/v1/query", json=request.model_dump())
        samples.append((time.perf_counter() - started) * 1000)
        if result.status_code != 200 or not result.json().get("cache_hit"):
            raise RuntimeError(f"Expected Redis cache hit, received {result.status_code}: {result.text}")
    return {
        "workflow": "redis_semantic_cache_http_hit",
        "sample_count": repetitions,
        "warm": {"end_to_end_completion_ms": summarize_latencies(samples), "time_to_first_token_ms": None},
        "note": "HTTP request completion for a Redis semantic-cache hit; no tokens are streamed for cached answers.",
    }


async def run(output_dir: Path, repetitions: int = 5) -> dict:
    load_dotenv(".env")
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    from retrieval.backends import get_vector_store

    cases = json.loads(Path("evaluation/model_ab_dataset.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(prefix="latency-faiss-") as temp:
        os.environ["VECTOR_BACKEND"] = "faiss"
        os.environ["FAISS_PERSIST_DIR"] = temp
        backend = get_vector_store(reset=True)
        backend.add_documents(
            [case["context"] for case in cases],
            [{"source": f"benchmark:{case['category']}"} for case in cases],
        )
        categories = {
            "local_rag": await _measure_stream_category(
                "local_rag", "Why distinguish time to first token from completion latency?", False, True, repetitions
            ),
            "web_rag": await _measure_stream_category(
                "web_rag", "What is the latest stable Python release and when was it released?", True, False, repetitions
            ),
            "full_workflow": await _measure_stream_category(
                "full_workflow", "Compare FAISS and Chroma for retrieval in a production RAG system.", True, True, repetitions
            ),
        }
    categories["cache_hit"] = _measure_cache_hits(max(20, repetitions))
    result = {
        "measured_at": time.time(),
        "model": os.getenv("SYNTHESIS_MODEL") or os.getenv("PRIMARY_MODEL") or os.getenv("GROQ_MODEL"),
        "vector_backend": "faiss",
        "definitions": {
            "end_to_end_completion_ms": "request start until the complete answer exists",
            "time_to_first_token_ms": "request start until the first provider-generated synthesis delta",
        },
        "categories": categories,
        "sub_3_second_full_completion_achieved": categories["full_workflow"]["warm"]["end_to_end_completion_ms"]["p95"] < 3000,
        "limitations": ["Warm distributions use a small sample; no statistical significance is claimed."],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "latency_benchmark.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    from observability.mlflow_tracker import MLflowTracker

    metrics = {}
    for name, category in categories.items():
        completion = category["warm"]["end_to_end_completion_ms"]
        metrics[f"{name}_completion_p50_ms"] = completion["p50"]
        metrics[f"{name}_completion_p95_ms"] = completion["p95"]
        ttft = category["warm"].get("time_to_first_token_ms")
        if ttft:
            metrics[f"{name}_ttft_p50_ms"] = ttft["p50"]
            metrics[f"{name}_ttft_p95_ms"] = ttft["p95"]
    tracker = MLflowTracker(enabled=True)
    result["mlflow_run_id"] = tracker.log_run(
        run_name="live-latency-benchmark",
        params={"repetitions": repetitions, "vector_backend": "faiss", "model": result["model"]},
        metrics=metrics,
        artifacts={path.name: path},
    )
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    parser.add_argument("--repetitions", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.output_dir, args.repetitions)), indent=2))
