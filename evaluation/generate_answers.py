"""Step 1 of the RAGAS evaluation: run the pipeline and save answers and contexts.

Scoring is a separate step (evaluation/score_answers.py) in its own environment, so the
generator and the judge never share a process, and the judge can be a different model family.

Ablation configurations (same dataset, same generator model):
    A  original linear pipeline: dense + naive keyword retrieval, fixed order, no loop
    B  agentic graph: router + tool-calling research + bounded rewrite loop, dense retrieval
    C  B + hybrid retrieval (dense + BM25, RRF) + local cross-encoder reranking

Per case it records the answer, retrieved contexts, whether the system refused, route, tool
calls, loop count, LLM calls, tokens, latency, and any provider error. A checkpoint line is
written after every case, and --resume skips finished cases with the same configuration.

    python -m evaluation.generate_answers --dataset evaluation/e2e_rag_dataset_v2.json --config C
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

CONFIGS = {
    "A": {"GRAPH_MODE": "linear", "RETRIEVAL_MODE": "dense", "RERANKER": "none", "RERANK_POLICY": "never"},
    "B": {"GRAPH_MODE": "agentic", "RETRIEVAL_MODE": "dense", "RERANKER": "none", "RERANK_POLICY": "never"},
    "C": {"GRAPH_MODE": "agentic", "RETRIEVAL_MODE": "hybrid", "RERANKER": "cross_encoder", "RERANK_POLICY": "never"},
}
REFUSAL = re.compile(r"^\s*(i don't know|i do not know|i could not find|i can't find|the (sources|knowledge base) do(es)? not)", re.I)
PROVIDER_ERROR = re.compile(r"\b(429|rate.?limit|503|timeout|timed out|connection)\b", re.I)


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def is_refusal(state: dict) -> bool:
    return bool(state.get("answer_refused")) or bool(REFUSAL.search(str(state.get("final_answer", ""))))


def contexts_from_state(state: dict) -> list[str]:
    local = [str(chunk.get("content", "")) for chunk in state.get("retrieved_chunks", []) if chunk.get("content")]
    web = [f"{item.get('title', '')}: {item.get('content', '')}" for item in state.get("web_results", []) if item.get("content")]
    return local + web


CONTENT_FILTER = re.compile(r"content management policy|content_filter|ResponsibleAIPolicyViolation", re.I)


def content_filtered_state(state: dict) -> bool:
    """True when the platform's content filter refused one of this case's model calls."""
    texts = [str(message) for message in (state.get("agent_errors") or {}).values()] + [str(w) for w in state.get("warnings", [])]
    return any(CONTENT_FILTER.search(text) for text in texts)


def provider_failure(state: dict) -> str | None:
    """A case where a model call failed and a fallback answered is not a valid sample."""
    errors = state.get("agent_errors") or {}
    for node, message in errors.items():
        if PROVIDER_ERROR.search(str(message)):
            return f"{node}: {str(message)[:200]}"
    if any("fallback answer" in str(w) for w in state.get("warnings", [])):
        return "synthesis fallback answer"
    return None


async def run_case(case: dict, web: bool) -> dict:
    from langchain_core.callbacks import get_usage_metadata_callback

    from core.graph import run_pipeline
    from evaluation.call_counter import external_calls

    before = external_calls.snapshot()
    started = time.perf_counter()
    with get_usage_metadata_callback() as usage:
        state = await run_pipeline(case["question"], answer_style="concise", include_web_search=web, include_vector_search=True)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)
    after = external_calls.snapshot()
    tokens = {"input": 0, "output": 0}
    for model_usage in usage.usage_metadata.values():
        tokens["input"] += int(model_usage.get("input_tokens", 0))
        tokens["output"] += int(model_usage.get("output_tokens", 0))
    return {
        "case_id": case["id"],
        "category": case["category"],
        "expected_behavior": case.get("expected_behavior", "answer"),
        "question": case["question"],
        "reference": case["ground_truth"],
        "answer": state.get("final_answer", ""),
        "contexts": contexts_from_state(state),
        "refused": is_refusal(state),
        "graph_mode": state.get("graph_mode"),
        "route": state.get("route", ""),
        "tool_calls": state.get("tool_calls", []),
        "loop_count": state.get("loop_count", 0),
        "factcheck_verdict": state.get("factcheck_verdict", ""),
        "llm_calls": after.get("llm_calls", 0) - before.get("llm_calls", 0),
        "llm_calls_by_node": state.get("llm_calls", {}),
        "tavily_calls": after.get("tavily_calls", 0) - before.get("tavily_calls", 0),
        "tokens": tokens,
        "tokens_by_model": usage.usage_metadata,
        "latency_ms": latency_ms,
        "provider_failure": provider_failure(state),
        "content_filtered": content_filtered_state(state),
        "warnings": state.get("warnings", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", choices=sorted(CONFIGS), required=True)
    parser.add_argument("--web", action="store_true", help="enable web search (default: local corpus only)")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results/ragas_v2"))
    parser.add_argument("--min-interval", type=float, default=20.0, help="seconds between cases (free-tier pacing)")
    parser.add_argument("--retries", type=int, default=2, help="reruns of a case that hit a provider error")
    parser.add_argument("--retry-wait", type=float, default=60.0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.environ.update(CONFIGS[args.config])
    from core.model_provider import get_model_provider

    raw = json.loads(args.dataset.read_text(encoding="utf-8"))
    cases = raw["cases"] if isinstance(raw, dict) else raw
    cases = cases[: args.limit] if args.limit else cases
    roles = {role: get_model_provider(role, reset=role == "router").model for role in ("router", "research", "fact_check", "rewrite", "synthesis")}
    config = {
        "config": args.config,
        "settings": CONFIGS[args.config],
        "web_search": args.web,
        "models": roles,
        "provider": "azure_foundry",
        "reasoning_effort": os.getenv("MODEL_REASONING_EFFORT") or None,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        "vector_backend": os.getenv("VECTOR_BACKEND", "faiss"),
        "vector_path": os.getenv("FAISS_PERSIST_DIR") or os.getenv("CHROMA_PERSIST_DIR"),
        "bm25_index": os.getenv("BM25_INDEX_DIR") if CONFIGS[args.config]["RETRIEVAL_MODE"] == "hybrid" else None,
        "reranker_model": os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2") if CONFIGS[args.config]["RERANKER"] == "cross_encoder" else None,
        "rerank_candidates": os.getenv("RERANK_CANDIDATES", "20") if CONFIGS[args.config]["RERANKER"] != "none" else None,
        "agent_max_loops": os.getenv("AGENT_MAX_LOOPS", "2"),
        "model_max_tokens": os.getenv("MODEL_MAX_TOKENS", "900"),
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(args.dataset.read_bytes()).hexdigest(),
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]
    out_dir = args.output_dir / f"config_{args.config}"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / f"answers_{fingerprint}.jsonl"
    done = {}
    if args.resume and checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row.get("provider_failure"):
                done[row["case_id"]] = row

    with checkpoint.open("a", encoding="utf-8") as handle:
        for index, case in enumerate(cases, start=1):
            if case["id"] in done:
                continue
            for attempt in range(args.retries + 1):
                row = asyncio.run(run_case(case, args.web))
                row["attempt"] = attempt + 1
                if not row["provider_failure"] or attempt == args.retries:
                    break
                print(f"  {case['id']}: provider failure ({row['provider_failure'][:80]}); waiting {args.retry_wait:.0f} s", flush=True)
                time.sleep(args.retry_wait)
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
            done[case["id"]] = row
            print(f"[{index:02d}/{len(cases)}] {case['id']} refused={row['refused']} loops={row['loop_count']} "
                  f"llm={row['llm_calls']} tokens={row['tokens']} {row['latency_ms']:.0f} ms"
                  f"{' FAILED: ' + row['provider_failure'][:60] if row['provider_failure'] else ''}", flush=True)
            time.sleep(args.min_interval)

    meta = {
        "step": "generate_answers",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "fingerprint": fingerprint,
        "answers_file": str(checkpoint),
        "cases": len(cases),
        "completed": sum(1 for row in done.values() if not row.get("provider_failure")),
        # Deployment names are free text; the model name each response reports is not.
        "served_models": sorted({name for row in done.values() for name in (row.get("tokens_by_model") or {})}),
        **config,
    }
    (out_dir / f"answers_{fingerprint}.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({key: meta[key] for key in ("fingerprint", "cases", "completed", "git_sha", "git_dirty")}, indent=2))
    return 0 if meta["completed"] == len(cases) else 2


if __name__ == "__main__":
    raise SystemExit(main())
