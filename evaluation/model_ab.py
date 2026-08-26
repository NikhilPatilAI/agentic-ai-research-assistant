"""Reproducible model A/B evaluation with capability gating."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage

from core.model_provider import GroqModelProvider, ModelSettings, get_model_provider
from evaluation.ragas_eval import evaluate_single_query
from observability.mlflow_tracker import MLflowTracker


def capability_report(available_models: list[str], *, model_a: str, model_b: str) -> dict:
    available = set(available_models)
    return {
        "model_a": model_a,
        "model_b": model_b,
        "model_a_available": model_a in available,
        "model_b_available": model_b in available,
        "can_run": model_a in available and model_b in available,
    }


def summarize_samples(values: list[float]) -> dict:
    if not values:
        return {key: None for key in ("mean", "median", "stddev", "p50", "p95")} | {"sample_count": 0}
    array = np.asarray(values, dtype=float)
    return {
        "mean": round(float(np.mean(array)), 4),
        "median": round(float(np.median(array)), 4),
        "stddev": round(float(np.std(array)), 4),
        "p50": round(float(np.percentile(array, 50)), 4),
        "p95": round(float(np.percentile(array, 95)), 4),
        "sample_count": len(values),
    }


async def _evaluate_model(provider, cases: list[dict]) -> list[dict]:
    rows = []
    for case in cases:
        messages = [
            SystemMessage(content="Answer only from the context. Cite statements as [Source 1]."),
            HumanMessage(content=f"Question: {case['question']}\nContext: {case['context']}"),
        ]
        started = time.perf_counter()
        first = None
        chunks = []
        error = None
        try:
            async for chunk in provider.astream(messages):
                first = first or time.perf_counter()
                chunks.append(chunk)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        ended = time.perf_counter()
        answer = "".join(chunks)
        scores = evaluate_single_query(case["question"], answer, [case["context"]], case["reference"])
        rows.append(
            {
                "category": case["category"],
                "question": case["question"],
                "model": provider.model,
                "success": bool(answer) and error is None,
                "latency_ms": round((ended - started) * 1000, 2),
                "time_to_first_token_ms": round(((first or ended) - started) * 1000, 2),
                "output_tokens_approx": max(1, int(len(answer.split()) * 1.35)) if answer else 0,
                "citation_validity": 1.0 if "[Source 1]" in answer else 0.0,
                **scores,
                "error": error,
            }
        )
    return rows


async def run(output_dir: Path, dataset_path: Path) -> dict:
    load_dotenv(".env")
    output_dir.mkdir(parents=True, exist_ok=True)
    model_a = __import__("os").getenv("AB_TEST_MODEL_A") or "llama-3.3-70b-versatile"
    configured_model_b = (__import__("os").getenv("AB_TEST_MODEL_B") or "").strip()
    primary = get_model_provider("primary", reset=True)
    discovery_source = "live_provider_api"
    try:
        models = await primary.discover_models()
    except Exception as exc:
        snapshot_path = output_dir / "groq_model_capability_snapshot.json"
        if not snapshot_path.exists():
            raise
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        models = snapshot["relevant_models"]
        discovery_source = f"recorded_provider_snapshot ({type(exc).__name__})"
    scout_candidates = [
        model for model in models
        if "llama-4" in model.casefold() and "scout" in model.casefold()
    ]
    model_b = configured_model_b or (scout_candidates[0] if scout_candidates else "not-discovered")
    capability = capability_report(models, model_a=model_a, model_b=model_b)
    capability["discovery_source"] = discovery_source
    result = {"status": "blocked_missing_model" if not capability["can_run"] else "completed", "capability": capability, "rows": [], "summary": {}}
    if capability["can_run"]:
        cases = json.loads(dataset_path.read_text(encoding="utf-8"))
        providers = [
            GroqModelProvider(ModelSettings(model_a, temperature=0.1), primary.api_key),
            GroqModelProvider(ModelSettings(model_b, temperature=0.1), primary.api_key),
        ]
        for provider in providers:
            result["rows"].extend(await _evaluate_model(provider, cases))
        for model in (model_a, model_b):
            rows = [row for row in result["rows"] if row["model"] == model]
            result["summary"][model] = {
                "latency_ms": summarize_samples([row["latency_ms"] for row in rows]),
                "time_to_first_token_ms": summarize_samples([row["time_to_first_token_ms"] for row in rows]),
                "success_rate": sum(row["success"] for row in rows) / len(rows),
                "faithfulness_mean": statistics.mean(row["faithfulness"] for row in rows),
                "answer_relevancy_mean": statistics.mean(row["answer_relevancy"] for row in rows),
                "citation_validity_mean": statistics.mean(row["citation_validity"] for row in rows),
            }
    (output_dir / "model_ab_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    fields = sorted({key for row in result["rows"] for key in row}) or ["status", "model_a", "model_b"]
    with (output_dir / "model_ab_test.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        if result["rows"]:
            writer.writerows(result["rows"])
        else:
            writer.writerow({"status": result["status"], "model_a": model_a, "model_b": model_b})
    report = (
        "# Model A/B Evaluation\n\n"
        f"Status: **{result['status']}**\n\n"
        f"Model A available: {capability['model_a_available']}\n\n"
        f"Model B available: {capability['model_b_available']}\n\n"
        "No comparison metrics are reported unless both models execute on the same dataset.\n"
    )
    (output_dir / "model_ab_test.md").write_text(report, encoding="utf-8")
    tracker = MLflowTracker(enabled=True)
    result["mlflow_run_id"] = tracker.log_run(
        run_name="model-ab-capability" if not capability["can_run"] else "model-ab-evaluation",
        params=capability,
        metrics={"model_a_available": float(capability["model_a_available"]), "model_b_available": float(capability["model_b_available"])},
        artifacts={"model_ab_test.json": json.dumps(result, indent=2)},
    )
    (output_dir / "model_ab_test.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=Path("evaluation/model_ab_dataset.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results"))
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run(args.output_dir, args.dataset)), indent=2))
