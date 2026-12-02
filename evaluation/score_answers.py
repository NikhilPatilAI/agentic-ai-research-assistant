"""Step 2 of the RAGAS evaluation: score saved answers with a judge from another model family.

Reads the answers file written by evaluation/generate_answers.py and scores each case with
RAGAS 0.4 metrics. The judge is reached through an OpenAI-compatible endpoint (for Gemini:
https://generativelanguage.googleapis.com/v1beta/openai/). The script refuses to run when the
judge's model family matches any generator model's family: a model never grades itself.

Scoring rules:
- Answerable cases: faithfulness, answer relevancy, context precision (with reference),
  context recall and answer correctness.
- An answerable case the system refused counts as a false refusal and gets answer
  correctness 0; metrics that need an answer (faithfulness, relevancy) are skipped for it.
- Unanswerable cases: refusal accuracy (did it say it does not know?). No RAGAS metrics.
- Means per category with bootstrap 95% intervals (2,000 resamples, seed 42).

    python -m evaluation.score_answers --answers <answers.jsonl> --judge-model <model>
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ANSWER_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")
FAMILIES = {
    "qwen": "alibaba-qwen", "gpt-oss": "openai", "openai/": "openai", "gpt-": "openai", "gemini": "google",
    "gemma": "google", "llama": "meta", "meta-llama": "meta", "nemotron": "nvidia", "claude": "anthropic",
    "mistral": "mistral", "deepseek": "deepseek", "allam": "sdaia",
}


def model_family(model_id: str) -> str:
    lowered = model_id.casefold()
    for marker, family in FAMILIES.items():
        if marker in lowered:
            return family
    return lowered.split("/")[0]


def check_judge_independence(judge_model: str, generator_models: dict) -> None:
    judge = model_family(judge_model)
    clashes = sorted({model for model in generator_models.values() if model_family(model) == judge})
    if clashes:
        raise SystemExit(f"Refusing to score: judge {judge_model!r} is in the same model family ({judge}) as generator {clashes}.")


def bootstrap_ci(values: list[float], resamples: int = 2000, seed: int = 42) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(values) for _ in values) / len(values) for _ in range(resamples))
    return [round(means[int(0.025 * resamples)], 4), round(means[int(0.975 * resamples) - 1], 4)]


def summarise(rows: list[dict]) -> dict:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)
    groups = {"all_answerable": [row for row in rows if row["expected_behavior"] == "answer"], **by_category}
    summary = {}
    for name, group in groups.items():
        entry: dict = {"cases": len(group)}
        answerable = [row for row in group if row["expected_behavior"] == "answer"]
        if answerable:
            refused = [row for row in answerable if row["refused"]]
            entry["false_refusals"] = {"count": len(refused), "of": len(answerable)}
            for metric in ANSWER_METRICS:
                values = [row["scores"][metric] for row in answerable if row["scores"].get(metric) is not None]
                if values:
                    entry[metric] = {"mean": round(sum(values) / len(values), 4), "n": len(values), "bootstrap_95": bootstrap_ci(values)}
        unanswerable = [row for row in group if row["expected_behavior"] == "refuse"]
        if unanswerable:
            correct = [1.0 if row["refused"] else 0.0 for row in unanswerable]
            entry["refusal_accuracy"] = {"correct": int(sum(correct)), "of": len(correct), "rate": round(sum(correct) / len(correct), 4), "bootstrap_95": bootstrap_ci(correct)}
        summary[name] = entry
    return summary


def build_metrics(judge_model: str, base_url: str, embedding_model: str):
    from openai import AsyncOpenAI
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    client = AsyncOpenAI(base_url=base_url, api_key=os.getenv("JUDGE_API_KEY") or "proxy-injected", max_retries=3)
    llm = llm_factory(judge_model, provider="openai", client=client)
    embeddings = HuggingFaceEmbeddings(model=embedding_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
    }


async def score_case(row: dict, metrics: dict, max_contexts: int) -> dict:
    scores, errors = {}, {}
    contexts = row["contexts"][:max_contexts]
    if row["expected_behavior"] != "answer":
        return {"scores": {}, "errors": {}}
    calls = {
        "context_precision": lambda m: m.ascore(user_input=row["question"], reference=row["reference"], retrieved_contexts=contexts),
        "context_recall": lambda m: m.ascore(user_input=row["question"], retrieved_contexts=contexts, reference=row["reference"]),
    }
    if row["refused"]:
        scores["answer_correctness"] = 0.0  # a refusal to answer an answerable question is wrong
    else:
        calls.update(
            {
                "faithfulness": lambda m: m.ascore(user_input=row["question"], response=row["answer"], retrieved_contexts=contexts),
                "answer_relevancy": lambda m: m.ascore(user_input=row["question"], response=row["answer"]),
                "answer_correctness": lambda m: m.ascore(user_input=row["question"], response=row["answer"], reference=row["reference"]),
            }
        )
    for name, call in calls.items():
        if not contexts and name in {"faithfulness", "context_precision", "context_recall"}:
            continue
        try:
            result = await call(metrics[name])
            value = float(getattr(result, "value", result))
            if math.isnan(value) or math.isinf(value):
                raise ValueError("non-numeric score")
            scores[name] = value
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"
    return {"scores": scores, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-base-url", default="https://generativelanguage.googleapis.com/v1beta/openai/")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--max-contexts", type=int, default=8)
    parser.add_argument("--min-interval", type=float, default=4.0, help="seconds between cases (judge pacing)")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    meta = json.loads(args.answers.with_suffix(".meta.json").read_text(encoding="utf-8"))
    check_judge_independence(args.judge_model, meta.get("models", {}))
    rows = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if not row.get("provider_failure")][: args.limit or None]
    metrics = build_metrics(args.judge_model, args.judge_base_url, args.embedding_model)

    scored_path = args.answers.with_name(args.answers.stem + f"_scored_{args.judge_model.replace('/', '_')}.jsonl")
    done = {}
    if scored_path.exists():
        for line in scored_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row["score_errors"]:
                done[row["case_id"]] = row
    with scored_path.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows, start=1):
            if row["case_id"] in done:
                continue
            started = time.perf_counter()
            result = asyncio.run(score_case(row, metrics, args.max_contexts))
            scored = {**{k: row[k] for k in ("case_id", "category", "expected_behavior", "refused", "latency_ms", "llm_calls", "tokens")},
                      "scores": result["scores"], "score_errors": result["errors"], "scoring_seconds": round(time.perf_counter() - started, 1)}
            handle.write(json.dumps(scored) + "\n")
            handle.flush()
            done[row["case_id"]] = scored
            print(f"[{index:02d}/{len(rows)}] {row['case_id']} {result['scores']} errors={list(result['errors'])}", flush=True)
            time.sleep(args.min_interval)

    import ragas

    scored_rows = list(done.values())
    now = datetime.now(timezone.utc)
    report = {
        "step": "score_answers",
        "scored_at": now.isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "answers_file": str(args.answers),
        "answers_sha256": hashlib.sha256(args.answers.read_bytes()).hexdigest(),
        "generation": {key: meta.get(key) for key in ("config", "settings", "models", "web_search", "dataset", "dataset_sha256", "git_sha", "git_dirty")},
        "judge": {"model": args.judge_model, "family": model_family(args.judge_model), "base_url": args.judge_base_url},
        "ragas_version": ragas.__version__,
        "embedding_model": args.embedding_model,
        "max_contexts": args.max_contexts,
        "cases_scored": len(scored_rows),
        "cases_with_score_errors": [row["case_id"] for row in scored_rows if row["score_errors"]],
        "summary": summarise(scored_rows),
        "operations": {
            "latency_ms_p50": _percentile([row["latency_ms"] for row in scored_rows], 0.5),
            "latency_ms_p95": _percentile([row["latency_ms"] for row in scored_rows], 0.95),
            "llm_calls_mean": round(sum(row["llm_calls"] for row in scored_rows) / max(1, len(scored_rows)), 2),
            "tokens_mean": {key: round(sum(row["tokens"][key] for row in scored_rows) / max(1, len(scored_rows)), 1) for key in ("input", "output")},
        },
    }
    target = args.answers.with_name(args.answers.stem + f"_report_{args.judge_model.replace('/', '_')}.json")
    target.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"].get("all_answerable", {}), indent=2))
    print(f"wrote {target}")
    return 0


def _percentile(values: list[float], q: float):
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return round(ordered[low] + (ordered[high] - ordered[low]) * (position - low), 2)


if __name__ == "__main__":
    raise SystemExit(main())
