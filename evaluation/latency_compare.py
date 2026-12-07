"""Latency before vs after: the linear pipeline against the agentic graph, per path.

For each path (local only, web plus local) and each graph mode it streams real queries through
`core.graph.stream_pipeline` and records, per sample:
- total_ms: request start until the answer is complete,
- ttft_ms: request start until the first answer token,
- first_stage_ms: request start until the first completed stage event (what a user first sees),
- LLM calls, tokens, route, tool calls and loop count.

With --cache-samples it also times HTTP cache hits through the API (real Redis), once with the
input guardrail off (how the August numbers were taken) and once with it on (how it serves now:
the guardrail must allow the query before a cached answer is returned).

Modes alternate query by query, so slow provider periods hit both modes alike. Two unmeasured
warm-up runs per mode and path come first. Samples with a provider failure (rate limit, fallback)
are marked invalid and excluded from the percentiles, and the count of those is reported.

    python -m evaluation.latency_compare --samples 20 --paths local web
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

QUERIES = {
    "local": [
        "Who was Felix Eisengräber and where did he study art?",
        "What is the Apuí Mosaic in Brazil and how is it reached by land?",
        "Who described the red algae species Ceramium aucklandicum?",
        "What happened during the Persian famine of 1917 to 1919 in Kermanshah?",
        "What is the Turtle Islands archipelago and how many islands are inhabited?",
        "Who was Elli Barczatis and whom did she work for?",
        "What did the 2nd Beijing College Student Film Festival award?",
        "Who directed the 1953 western The Tall Texan?",
        "What is the common name of Ricinus communis?",
        "What is the Firestone Library and how many volumes does it hold?",
    ],
    "web": [
        "What were the main announcements at the most recent Apple product event?",
        "What is the current repo rate set by the Reserve Bank of India?",
        "Who won the most recent Nobel Prize in Physics and for what?",
        "What is the latest stable version of Python?",
        "What are the newest models available in Azure AI Foundry?",
        "Who is the current Secretary-General of the United Nations?",
        "What is the population of Mumbai according to recent estimates?",
        "What did the latest IPCC report conclude about warming?",
        "Which team won the most recent IPL season?",
        "What is the current price range of a Tesla Model 3 in the United States?",
    ],
}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def summary(values: list[float]) -> dict:
    if not values:
        return {"samples": 0}
    data = np.asarray(values, dtype=float)
    return {
        "samples": len(values),
        "p50": round(float(np.percentile(data, 50)), 1),
        "p95": round(float(np.percentile(data, 95)), 1),
        "mean": round(float(np.mean(data)), 1),
        "min": round(float(np.min(data)), 1),
        "max": round(float(np.max(data)), 1),
    }


async def one_run(query: str, mode: str, web: bool) -> dict:
    from langchain_core.callbacks import get_usage_metadata_callback

    from core.graph import stream_pipeline
    from evaluation.call_counter import external_calls
    from evaluation.generate_answers import provider_failure

    before = external_calls.snapshot()
    started = time.perf_counter()
    first_stage = None
    complete = None
    with get_usage_metadata_callback() as usage:
        async for event in stream_pipeline(query, include_web_search=web, include_vector_search=True, graph_mode=mode):
            if event["type"] == "stage" and event.get("status") != "started" and first_stage is None:
                first_stage = (time.perf_counter() - started) * 1000
            if event["type"] == "complete":
                complete = event
    after = external_calls.snapshot()
    state = complete["state"] if complete else {}
    timings = complete["timings"] if complete else {}
    tokens = {"input": 0, "output": 0}
    for model_usage in usage.usage_metadata.values():
        tokens["input"] += int(model_usage.get("input_tokens", 0))
        tokens["output"] += int(model_usage.get("output_tokens", 0))
    return {
        "query": query,
        "mode": mode,
        "path": "web" if web else "local",
        "total_ms": timings.get("total_request_ms"),
        "ttft_ms": timings.get("time_to_first_token_ms"),
        "first_stage_ms": round(first_stage, 1) if first_stage is not None else None,
        "llm_calls": after.get("llm_calls", 0) - before.get("llm_calls", 0),
        "tavily_calls": after.get("tavily_calls", 0) - before.get("tavily_calls", 0),
        "tokens": tokens,
        "route": state.get("route", ""),
        "tool_calls": len(state.get("tool_calls") or []),
        "loop_count": state.get("loop_count", 0),
        "refused": bool(state.get("answer_refused")),
        "provider_failure": provider_failure(state) if complete else "no completion event",
    }


def _time_cache_hits(samples: int) -> list[float]:
    """Store one answer in the cache, then time HTTP requests that must be served from it."""
    from fastapi.testclient import TestClient

    from api.main import app
    from api.routes import _cache_key
    from api.schemas import QueryRequest
    from cache.redis_cache import cache

    query = "Explain semantic caching in a concise sentence."
    request = QueryRequest(query=query, include_web_search=False, include_vector_search=False)
    cache.set(_cache_key(request), {
        "query": query,
        "answer": "Semantic caching reuses an earlier answer for a sufficiently similar, safely scoped query.",
        "confidence_score": 0.8,
        "cache_hit": False,
        "latency_ms": 1.0,
    })
    client = TestClient(app)
    client.post("/api/v1/query", json=request.model_dump())  # warm-up, not measured
    timings = []
    for _ in range(samples):
        started = time.perf_counter()
        result = client.post("/api/v1/query", json=request.model_dump())
        timings.append((time.perf_counter() - started) * 1000)
        if result.status_code != 200 or not result.json().get("cache_hit"):
            raise RuntimeError(f"expected a cache hit, got {result.status_code}: {result.text[:200]}")
    return timings


def cache_hits(samples: int) -> dict:
    """Time warm HTTP cache hits with the guardrail off and on (needs Redis at REDIS_URL)."""
    from core.guardrails import reset_guardrails

    results = {}
    for label, enabled in (("guardrail_off", "false"), ("guardrail_on", "true")):
        os.environ["GUARDRAILS_ENABLED"] = enabled
        reset_guardrails()
        results[label] = summary(_time_cache_hits(samples))
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=20, help="measured samples per mode and path")
    parser.add_argument("--paths", nargs="+", choices=sorted(QUERIES), default=["local", "web"])
    parser.add_argument("--modes", nargs="+", choices=["linear", "agentic"], default=["linear", "agentic"])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--min-interval", type=float, default=8.0, help="seconds between runs (free-tier pacing)")
    parser.add_argument("--cache-samples", type=int, default=0, help="also time HTTP cache hits (needs Redis)")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results/latency"))
    args = parser.parse_args()

    rows = []
    for path in args.paths if args.samples else []:
        web = path == "web"
        queries = QUERIES[path]
        for index in range(args.warmup):
            for mode in args.modes:
                asyncio.run(one_run(queries[index % len(queries)], mode, web))
                time.sleep(args.min_interval)
        for index in range(args.samples):
            for mode in args.modes:
                row = asyncio.run(one_run(queries[index % len(queries)], mode, web))
                row["sample"] = index + 1
                rows.append(row)
                print(f"[{path}/{mode} {index + 1:02d}/{args.samples}] total={row['total_ms']} ttft={row['ttft_ms']} "
                      f"first_stage={row['first_stage_ms']} llm={row['llm_calls']} route={row['route']} "
                      f"loops={row['loop_count']}{' FAILED: ' + str(row['provider_failure'])[:60] if row['provider_failure'] else ''}", flush=True)
                time.sleep(args.min_interval)

    results = {}
    for path in args.paths if args.samples else []:
        for mode in args.modes:
            group = [row for row in rows if row["path"] == path and row["mode"] == mode]
            valid = [row for row in group if not row["provider_failure"]]
            results[f"{path}/{mode}"] = {
                "runs": len(group),
                "invalid_runs": len(group) - len(valid),
                "total_ms": summary([row["total_ms"] for row in valid]),
                "ttft_ms": summary([row["ttft_ms"] for row in valid]),
                "first_stage_ms": summary([row["first_stage_ms"] for row in valid if row["first_stage_ms"] is not None]),
                "llm_calls_mean": round(float(np.mean([row["llm_calls"] for row in valid])), 2) if valid else None,
                "tokens_mean": {k: round(float(np.mean([row["tokens"][k] for row in valid])), 1) for k in ("input", "output")} if valid else None,
                "refusals": sum(row["refused"] for row in valid),
            }

    if args.cache_samples:
        os.environ.setdefault("RATE_LIMIT_PER_MINUTE", "1000")  # the harness, not users, sends these
        results["cache_hit"] = cache_hits(args.cache_samples)

    from core.model_provider import get_model_provider

    now = datetime.now(timezone.utc)
    report = {
        "benchmark": "latency_linear_vs_agentic",
        "measured_at": now.isoformat(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "model": get_model_provider("synthesis").model,
        "settings": {key: os.getenv(key) for key in ("RETRIEVAL_MODE", "RERANKER", "VECTOR_BACKEND", "AGENT_MAX_LOOPS", "MODEL_MAX_TOKENS", "TAVILY_SEARCH_DEPTH", "TAVILY_TIMEOUT_SECONDS", "RATE_LIMIT_PER_MINUTE",
                                                          "MODEL_REASONING_EFFORT", "GUARDRAILS_MODEL")},
        "conditions": ("4-vCPU cloud container, CPU only; models on Azure AI Foundry; Tavily for web; FAISS 50,511 chunks. "
                       "Pipeline paths exclude the guardrail and cache; cache_hit is a full HTTP request through the API."),
        "samples_per_group": args.samples,
        "warmup_runs_per_group": args.warmup,
        "min_interval_seconds": args.min_interval,
        "queries": {path: QUERIES[path] for path in args.paths},
        "results": results,
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    target = args.output_dir / f"latency_compare_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
