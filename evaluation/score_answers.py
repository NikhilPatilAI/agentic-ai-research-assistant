"""Step 2 of the RAGAS evaluation: score saved answers with a judge from another model family.

Reads the answers file written by evaluation/generate_answers.py and scores each case with
RAGAS 0.4 metrics. The judge is a deployment on the same Azure AI Foundry endpoint as the
generator (OpenAI-compatible v1 API), from a different model family: for example DeepSeek judges
answers from an OpenAI GPT model. The script refuses to run when the judge's model family
matches any generator model's family: a model never grades itself.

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
import re
import subprocess
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ANSWER_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness")
FAMILIES = {
    "deepseek": "deepseek", "kimi": "moonshot", "moonshot": "moonshot", "qwen": "alibaba-qwen",
    "gemini": "google", "gemma": "google", "llama": "meta", "nemotron": "nvidia", "claude": "anthropic",
    "mistral": "mistral", "codestral": "mistral", "grok": "xai", "phi-": "microsoft", "mai-": "microsoft",
    "cohere": "cohere", "command-": "cohere", "allam": "sdaia",
    "gpt-oss": "openai", "openai/": "openai", "gpt-": "openai", "gpt5": "openai",
}
OPENAI_REASONING = re.compile(r"(^|/)o[1-9]([-.]|$)")


SHORT_NAMES = {"faithfulness": "faith", "answer_relevancy": "relevancy", "context_precision": "cprec",
               "context_recall": "crecall", "answer_correctness": "correct"}


def metric_tag(metrics) -> str:
    """Output files are per judge and per metric set, so a later pass with other metrics never mixes in."""
    chosen = [name for name in ANSWER_METRICS if name in set(metrics)]
    return "all" if len(chosen) == len(ANSWER_METRICS) else "-".join(SHORT_NAMES[name] for name in chosen)


def model_family(model_id: str) -> str:
    lowered = model_id.casefold()
    for marker, family in FAMILIES.items():
        if marker in lowered:
            return family
    if OPENAI_REASONING.search(lowered):
        return "openai"
    return lowered.split("/")[0]


def check_judge_independence(judge_model: str, generator_models: dict, judge_served: str | None = None,
                              generator_served: list[str] | tuple = ()) -> None:
    """Refuse when the judge shares a family with any generator, by deployment or served name."""
    judge_names = [name for name in (judge_model, judge_served) if name]
    generator_names = [*generator_models.values(), *generator_served]
    judge_families = {model_family(name) for name in judge_names}
    clashes = sorted({name for name in generator_names if model_family(name) in judge_families})
    if clashes:
        raise SystemExit(f"Refusing to score: judge {judge_names} is in the same model family as generator {clashes}.")


def served_model_name(base_url: str, deployment: str) -> str:
    """Ask the judge deployment once which model it serves (a few tokens)."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=os.getenv("AZURE_FOUNDRY_API_KEY") or "proxy-injected", max_retries=3)
    response = client.chat.completions.create(model=deployment, messages=[{"role": "user", "content": "Reply with OK."}],
                                              max_completion_tokens=256)
    return response.model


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


def judge_model_args(judge_model: str, max_tokens: int, reasoning_effort: str | None) -> dict:
    """Reasoning judges spend output tokens on hidden reasoning; RAGAS' default of 1,024 truncates them."""
    args = {"max_tokens": max_tokens}
    if reasoning_effort and "gpt-oss" in judge_model.casefold():
        args["reasoning_effort"] = reasoning_effort
    return args


JUDGE_USAGE = {"calls": 0, "input": 0, "output": 0}


async def _meter_judge_usage(response) -> None:
    """Count the judge's tokens from each chat completion response (for the spend cap)."""
    if response.status_code == 200 and response.request.url.path.endswith("/chat/completions"):
        await response.aread()
        usage = response.json().get("usage") or {}
        JUDGE_USAGE["calls"] += 1
        JUDGE_USAGE["input"] += int(usage.get("prompt_tokens") or 0)
        JUDGE_USAGE["output"] += int(usage.get("completion_tokens") or 0)


REFUSAL_PROMPT = """You are grading a question-answering system. Decide whether the response gives the
specific information the question asks for, or declines to.

DECLINED: the response says it cannot find, verify or determine the requested information, or that
the sources do not contain it, even if it adds related background.
ANSWERED: the response states the requested information (a name, number, date or fact), even if it
adds that it could not cite a source, and even if the stated information is wrong.

Question: {question}

Response: {answer}

Reply with exactly one word: ANSWERED or DECLINED."""


def truncated_cases(rows: list[dict], max_contexts: int) -> list[str]:
    """Cases whose retrieved contexts would be cut by the judge's context limit."""
    return [row["case_id"] for row in rows if len(row.get("contexts") or []) > max_contexts]


def parse_refusal_verdict(text: str) -> bool:
    """True for DECLINED, False for ANSWERED; anything else is an error, never a guess."""
    word = (text or "").strip().split()[0].strip(".,:;*\"'").upper() if (text or "").strip() else ""
    if word not in {"ANSWERED", "DECLINED"}:
        raise ValueError(f"unparseable refusal verdict: {text[:60]!r}")
    return word == "DECLINED"


async def judge_refusal(client, judge_model: str, question: str, answer: str) -> bool:
    response = await client.chat.completions.create(
        model=judge_model, max_completion_tokens=16,
        messages=[{"role": "user", "content": REFUSAL_PROMPT.format(question=question, answer=answer)}])
    return parse_refusal_verdict(response.choices[0].message.content or "")


def build_judge_client(base_url: str):
    import httpx
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=base_url, api_key=os.getenv("AZURE_FOUNDRY_API_KEY") or "proxy-injected", max_retries=3,
                       http_client=httpx.AsyncClient(timeout=180, event_hooks={"response": [_meter_judge_usage]}))


def build_metrics(judge_model: str, client, embedding_model: str, model_args: dict | None = None):
    from ragas.embeddings import HuggingFaceEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecisionWithReference,
        ContextRecall,
        Faithfulness,
    )

    llm = llm_factory(judge_model, provider="openai", client=client, **(model_args or {}))
    embeddings = HuggingFaceEmbeddings(model=embedding_model)
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_precision": ContextPrecisionWithReference(llm=llm),
        "context_recall": ContextRecall(llm=llm),
        "answer_correctness": AnswerCorrectness(llm=llm, embeddings=embeddings),
    }


async def score_case(row: dict, metrics: dict, max_contexts: int, selected: tuple = ANSWER_METRICS) -> dict:
    scores, errors = {}, {}
    contexts = row["contexts"][:max_contexts]
    if row["expected_behavior"] != "answer":
        return {"scores": {}, "errors": {}}
    calls = {
        "context_precision": lambda m: m.ascore(user_input=row["question"], reference=row["reference"], retrieved_contexts=contexts),
        "context_recall": lambda m: m.ascore(user_input=row["question"], retrieved_contexts=contexts, reference=row["reference"]),
    }
    if row["refused"] and "answer_correctness" in selected:
        scores["answer_correctness"] = 0.0  # a refusal to answer an answerable question is wrong
    else:
        calls.update(
            {
                "faithfulness": lambda m: m.ascore(user_input=row["question"], response=row["answer"], retrieved_contexts=contexts),
                "answer_relevancy": lambda m: m.ascore(user_input=row["question"], response=row["answer"]),
                "answer_correctness": lambda m: m.ascore(user_input=row["question"], response=row["answer"], reference=row["reference"]),
            }
        )
    async def one(name, call):
        try:
            result = await call(metrics[name])
            value = float(getattr(result, "value", result))
            if math.isnan(value) or math.isinf(value):
                raise ValueError("non-numeric score")
            scores[name] = value
        except Exception as exc:
            errors[name] = f"{type(exc).__name__}: {str(exc)[:200]}"

    await asyncio.gather(*(one(name, call) for name, call in calls.items() if name in selected
                           and (contexts or name not in {"faithfulness", "context_precision", "context_recall"})))
    return {"scores": scores, "errors": errors}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--judge-model", required=True)
    parser.add_argument("--judge-base-url", default=None, help="default: the Azure AI Foundry endpoint (AZURE_FOUNDRY_*)")
    parser.add_argument("--metrics", nargs="+", choices=ANSWER_METRICS, default=list(ANSWER_METRICS),
                        help="subset of metrics to score (refusal accuracy is always computed)")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--judge-max-tokens", type=int, default=4096)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default="low",
                        help="for gpt-oss judges only")
    parser.add_argument("--max-contexts", type=int, default=8)
    parser.add_argument("--min-interval", type=float, default=1.0, help="seconds between cases (judge pacing)")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    if not args.judge_base_url:
        from core.model_provider import foundry_base_url

        args.judge_base_url = foundry_base_url()
        if not args.judge_base_url:
            raise SystemExit("Set AZURE_FOUNDRY_ENDPOINT (or pass --judge-base-url).")
    meta = json.loads(args.answers.with_suffix(".meta.json").read_text(encoding="utf-8"))
    judge_served = served_model_name(args.judge_base_url, args.judge_model)
    check_judge_independence(args.judge_model, meta.get("models", {}), judge_served, meta.get("served_models", []))
    rows = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in rows if not row.get("provider_failure")][: args.limit or None]
    truncated = truncated_cases(rows, args.max_contexts)
    if truncated:
        # The judge must see what the generator saw; a lower limit makes grounded claims look
        # unsupported (this hid second-hop evidence from the judge once).
        print(f"WARNING: --max-contexts {args.max_contexts} cuts the contexts of {len(truncated)} cases; "
              f"faithfulness and context metrics will not see everything the generator used.", flush=True)
    model_args = judge_model_args(args.judge_model, args.judge_max_tokens, args.reasoning_effort)
    client = build_judge_client(args.judge_base_url)
    metrics = build_metrics(args.judge_model, client, args.embedding_model, model_args)

    suffix = f"{args.judge_model.replace('/', '_')}_{metric_tag(args.metrics)}"
    scored_path = args.answers.with_name(args.answers.stem + f"_scored_{suffix}.jsonl")
    done = {}
    if scored_path.exists():
        for line in scored_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not row["score_errors"]:
                done[row["case_id"]] = row
    async def score_all() -> None:
        with scored_path.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(rows, start=1):
                if row["case_id"] in done:
                    continue
                started, before = time.perf_counter(), dict(JUDGE_USAGE)
                row = {**row, "refused_pattern": row["refused"]}
                refusal_error = None
                try:
                    row["refused"] = await judge_refusal(client, args.judge_model, row["question"], row["answer"])
                except Exception as exc:  # keep the pattern's call and record why
                    refusal_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                result = await score_case(row, metrics, args.max_contexts, tuple(args.metrics))
                if refusal_error:
                    result["errors"]["refusal_judge"] = refusal_error
                scored = {**{k: row[k] for k in ("case_id", "category", "expected_behavior", "refused", "refused_pattern", "latency_ms", "llm_calls", "tokens")},
                          "scores": result["scores"], "score_errors": result["errors"],
                          "judge_usage": {key: JUDGE_USAGE[key] - before[key] for key in JUDGE_USAGE},
                          "scoring_seconds": round(time.perf_counter() - started, 1)}
                handle.write(json.dumps(scored) + "\n")
                handle.flush()
                done[row["case_id"]] = scored
                print(f"[{index:02d}/{len(rows)}] {row['case_id']} {result['scores']} errors={list(result['errors'])} "
                      f"judge_tokens={scored['judge_usage']['input'] + scored['judge_usage']['output']}", flush=True)
                await asyncio.sleep(args.min_interval)

    asyncio.run(score_all())

    import ragas

    from core.model_provider import public_base_url

    scored_rows = list(done.values())
    now = datetime.now(timezone.utc)
    report = {
        "step": "score_answers",
        "scored_at": now.isoformat(),
        "git_sha": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "answers_file": str(args.answers),
        "answers_sha256": hashlib.sha256(args.answers.read_bytes()).hexdigest(),
        "generation": {key: meta.get(key) for key in ("config", "settings", "models", "served_models", "web_search", "dataset", "dataset_sha256", "git_sha", "git_dirty")},
        "judge": {"model": args.judge_model, "served_model": judge_served, "family": model_family(judge_served or args.judge_model),
                  "base_url": public_base_url(args.judge_base_url),
                  "model_args": model_args},
        "ragas_version": ragas.__version__,
        "embedding_model": args.embedding_model,
        "max_contexts": args.max_contexts,
        "cases_with_truncated_contexts": truncated,
        "metrics": args.metrics,
        "cases_scored": len(scored_rows),
        "cases_with_score_errors": [row["case_id"] for row in scored_rows if row["score_errors"]],
        "refusal_method": "judge classifies each answer as ANSWERED or DECLINED; refused_pattern keeps the earlier text-pattern call",
        "refusal_pattern_disagreements": sorted(row["case_id"] for row in scored_rows if row.get("refused_pattern") is not None
                                                and row["refused_pattern"] != row["refused"]),
        "summary": summarise(scored_rows),
        "operations": {
            "latency_ms_p50": _percentile([row["latency_ms"] for row in scored_rows], 0.5),
            "latency_ms_p95": _percentile([row["latency_ms"] for row in scored_rows], 0.95),
            "llm_calls_mean": round(sum(row["llm_calls"] for row in scored_rows) / max(1, len(scored_rows)), 2),
            "tokens_mean": {key: round(sum(row["tokens"][key] for row in scored_rows) / max(1, len(scored_rows)), 1) for key in ("input", "output")},
        },
        "judge_usage_total": {key: sum((row.get("judge_usage") or {}).get(key, 0) for row in scored_rows) for key in JUDGE_USAGE},
    }
    target = args.answers.with_name(args.answers.stem + f"_report_{suffix}.json")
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
