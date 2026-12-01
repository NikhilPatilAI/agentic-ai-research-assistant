"""Strict, resumable end-to-end RAGAS evaluation of the real LangGraph pipeline."""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import math
import os
import random
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
SENTINELS = (
    "retrieval unavailable",
    "vector retrieval unavailable",
    "web search unavailable",
    "web search not configured",
    "set tavily_api_key",
    "could not run for query",
)
FALLBACK_ANSWERS = (
    "i could not find configured web or local knowledge-base sources",
    "i found source material, but the synthesis llm is not configured",
    "the pipeline could not synthesize an answer",
)
REQUIRED_CASE_FIELDS = {
    "id",
    "category",
    "question",
    "ground_truth",
    "source",
    "source_chunk_id",
    "source_row_index",
    "provenance",
}


class EvaluationValidationError(ValueError):
    """Raised when strict evaluation validity requirements are violated."""


def load_gold_dataset(path: str | Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise EvaluationValidationError("dataset must be a non-empty JSON array")
    seen: set[str] = set()
    for index, case in enumerate(data):
        if not isinstance(case, dict):
            raise EvaluationValidationError(f"dataset row {index} must be an object")
        missing = REQUIRED_CASE_FIELDS - set(case)
        if missing:
            raise EvaluationValidationError(
                f"dataset row {index} is missing: {', '.join(sorted(missing))}"
            )
        for field in ("id", "category", "question", "ground_truth", "source", "provenance"):
            if not isinstance(case[field], str) or not case[field].strip():
                raise EvaluationValidationError(f"dataset row {index} has empty {field}")
        if case["id"] in seen:
            raise EvaluationValidationError(f"duplicate case id: {case['id']}")
        seen.add(case["id"])
    return data


def _context_text(item: Any, *, web: bool) -> str:
    if not isinstance(item, dict):
        return ""
    content = str(item.get("content") or "").strip()
    if not content:
        return ""
    prefix = " ".join(
        str(value).strip()
        for value in (
            item.get("title") if web else item.get("metadata", {}).get("source"),
            item.get("url") if web else "",
        )
        if value
    )
    return f"{prefix}\n{content}".strip()


def is_error_sentinel(text: str) -> bool:
    normalized = str(text or "").casefold()
    return any(marker in normalized for marker in SENTINELS)


def pipeline_state_to_contexts(state: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    local = [
        text
        for item in state.get("retrieved_chunks", [])
        if (text := _context_text(item, web=False)) and not is_error_sentinel(text)
    ]
    web = [
        text
        for item in state.get("web_results", [])
        if (text := _context_text(item, web=True)) and not is_error_sentinel(text)
    ]
    return local, web, [*local, *web]


def provider_fallback_detected(state: dict[str, Any]) -> bool:
    answer = str(state.get("final_answer") or "").casefold()
    warnings = " ".join(str(value) for value in state.get("warnings", [])).casefold()
    errors = state.get("agent_errors") or {}
    return (
        any(marker in answer for marker in FALLBACK_ANSWERS)
        or "fallback" in warnings
        or bool(errors.get("synthesis_provider"))
        or bool(errors.get("factcheck_provider"))
    )


def validate_pipeline_output(answer: str, contexts: list[str], fallback: bool) -> None:
    if not str(answer or "").strip():
        raise EvaluationValidationError("empty generated answer")
    if not contexts:
        raise EvaluationValidationError("empty real contexts")
    if fallback:
        raise EvaluationValidationError("provider or deterministic fallback output detected")
    if any(is_error_sentinel(context) for context in contexts):
        raise EvaluationValidationError("error sentinel was included as RAGAS context")


def validate_ragas_scores(scores: dict[str, Any], evaluation_method: str = "ragas") -> None:
    if evaluation_method != "ragas":
        raise EvaluationValidationError(
            f"strict evaluation requires ragas, got {evaluation_method!r}"
        )
    for metric in METRICS:
        value = scores.get(metric)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EvaluationValidationError(f"{metric} is not numeric")
        if not math.isfinite(float(value)):
            raise EvaluationValidationError(f"{metric} is NaN or infinite")


def merge_token_usage(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Merge Groq usage metadata, including nested reasoning-token dictionaries."""
    merged = dict(left)
    for key, value in right.items():
        if value is None:
            continue
        current = merged.get(key)
        if isinstance(current, dict) and isinstance(value, dict):
            merged[key] = merge_token_usage(current, value)
        elif isinstance(current, (int, float)) and isinstance(value, (int, float)):
            merged[key] = current + value
        elif current is None:
            merged[key] = value
    return merged


def map_pipeline_state(
    case: dict[str, Any], state: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    local, web, combined = pipeline_state_to_contexts(state)
    citations = [str(value) for value in state.get("citations", []) if str(value).strip()]
    source_strings = "\n".join(combined).casefold()
    citation_valid = sum(1 for citation in citations if citation.casefold() in source_strings)
    answer = str(state.get("final_answer") or "").strip()
    fallback = provider_fallback_detected(state)
    row = {
        "case_id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "ground_truth": case["ground_truth"],
        "gold_source": case["source"],
        "gold_source_chunk_id": case["source_chunk_id"],
        "final_answer": answer,
        "local_retrieved_chunks": local,
        "web_contexts": web,
        "ragas_contexts": combined,
        "citations": citations,
        "citation_count": len(citations),
        "citation_valid_count": citation_valid,
        "citation_context_coverage": citation_valid / len(citations) if citations else 0.0,
        "grounding_status": bool(state.get("is_grounded", False)),
        "warnings": list(state.get("warnings", [])),
        "agent_errors": dict(state.get("agent_errors", {})),
        "agent_stage_timings_ms": dict(state.get("agent_timings", {})),
        "pipeline_timings_ms": dict(state.get("timings", {})),
        "latency_ms": float(state.get("latency_ms", 0.0)),
        "active_vector_backend": config["vector_backend"],
        "reranker_applied": bool(state.get("timings", {}).get("reranker_applied", False)),
        "generation_model": config["generation_model"],
        "evaluator_model": config["evaluator_model"],
        "evaluation_method": None,
        "real_pipeline": True,
        "provider_fallback_detected": fallback,
        "status": "pipeline_complete",
        "failure_reason": None,
    }
    return row


def _make_ragas_components(config: dict[str, Any]):
    # Import torch first on Windows. Importing pyarrow/datasets first can make
    # torch's c10.dll initialization fail in this pinned environment.
    import torch  # noqa: F401
    from langchain_core.rate_limiters import InMemoryRateLimiter
    from langchain_huggingface import HuggingFaceEmbeddings

    limiter = InMemoryRateLimiter(
        requests_per_second=1.0 / config["evaluator_min_interval_seconds"],
        check_every_n_seconds=0.25,
        max_bucket_size=1,
    )
    if config["model_provider"] == "opencode":
        import asyncio

        from langchain_core.outputs import Generation, LLMResult
        from ragas.llms import BaseRagasLLM

        from core.model_provider import ModelSettings, OpenCodeCLIModelProvider

        cli_provider = OpenCodeCLIModelProvider(
            ModelSettings(
                model=config["evaluator_model"],
                temperature=0,
                timeout_seconds=config["evaluator_timeout_seconds"],
                max_tokens=config["evaluator_max_tokens"],
                max_retries=0,
            )
        )

        class OpenCodeCLIRagasLLM(BaseRagasLLM):
            """Run pinned RAGAS prompts through OpenCode's installed free model."""

            def generate_text(
                self, prompt, n=1, temperature=1e-8, stop=None, callbacks=None
            ) -> LLMResult:
                del temperature, stop, callbacks
                generations = []
                for _ in range(n):
                    response = cli_provider.invoke(prompt.to_messages())
                    generations.append(Generation(text=str(response.content)))
                return LLMResult(generations=[generations])

            async def agenerate_text(
                self, prompt, n=1, temperature=None, stop=None, callbacks=None
            ) -> LLMResult:
                del temperature, stop, callbacks
                generations = []
                for _ in range(n):
                    response = await cli_provider.ainvoke(prompt.to_messages())
                    generations.append(Generation(text=str(response.content)))
                    if n > 1:
                        await asyncio.sleep(config["evaluator_min_interval_seconds"])
                return LLMResult(generations=[generations])

        llm = OpenCodeCLIRagasLLM()
    elif config["model_provider"] in {"openrouter", "orcarouter"}:
        import asyncio
        import hashlib
        import re

        from langchain_core.outputs import Generation, LLMResult
        from langchain_openai import ChatOpenAI
        from ragas.llms import BaseRagasLLM

        class StructuredOpenRouterRagasLLM(BaseRagasLLM):
            """Enforce the JSON schema embedded in each pinned RAGAS prompt."""

            _schema_pattern = re.compile(
                r"Here is the output JSON schema:\s*```\s*(.*?)\s*```",
                re.DOTALL,
            )

            def __init__(self, langchain_llm):
                super().__init__()
                self.langchain_llm = langchain_llm

            @classmethod
            def _response_format(cls, prompt_text: str) -> dict[str, Any]:
                match = cls._schema_pattern.search(prompt_text)
                if match is None:
                    raise ValueError("RAGAS prompt did not contain its required JSON schema")
                schema = json.loads(match.group(1))

                def close_objects(node: Any) -> None:
                    if isinstance(node, dict):
                        if node.get("type") == "object":
                            node.setdefault("additionalProperties", False)
                        for child in node.values():
                            close_objects(child)
                    elif isinstance(node, list):
                        for child in node:
                            close_objects(child)

                close_objects(schema)
                digest = hashlib.sha256(match.group(1).encode("utf-8")).hexdigest()[:12]
                return {
                    "type": "json_schema",
                    "json_schema": {
                        "name": f"ragas_{digest}",
                        "strict": True,
                        "schema": schema,
                    },
                }

            def _bound(self, prompt):
                return self.langchain_llm.bind(
                    response_format=self._response_format(prompt.to_string())
                )

            def generate_text(
                self, prompt, n=1, temperature=1e-8, stop=None, callbacks=None
            ) -> LLMResult:
                bound = self._bound(prompt)
                generations = []
                for _ in range(n):
                    message = bound.invoke(
                        prompt.to_messages(),
                        stop=stop,
                        config={"callbacks": callbacks} if callbacks else None,
                    )
                    generations.append(Generation(text=str(message.content)))
                return LLMResult(generations=[generations])

            async def agenerate_text(
                self, prompt, n=1, temperature=None, stop=None, callbacks=None
            ) -> LLMResult:
                bound = self._bound(prompt)
                generations = []
                for _ in range(n):
                    message = await bound.ainvoke(
                        prompt.to_messages(),
                        stop=stop,
                        config={"callbacks": callbacks} if callbacks else None,
                    )
                    generations.append(Generation(text=str(message.content)))
                    if n > 1:
                        await asyncio.sleep(config["evaluator_min_interval_seconds"])
                return LLMResult(generations=[generations])

        class SerialOpenAICompatibleRagasLLM(StructuredOpenRouterRagasLLM):
            """Preserve RAGAS n-sampling for endpoints that only accept n=1."""

            def _bound(self, prompt):
                del prompt
                return self.langchain_llm

        is_openrouter = config["model_provider"] == "openrouter"
        credential_name = "OPENROUTER_API_KEY" if is_openrouter else "ORCAROUTER_API_KEY"
        base_url = (
            os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
            if is_openrouter
            else os.getenv("ORCAROUTER_BASE_URL", "https://api.orcarouter.ai/v1")
        )
        compatible_llm = ChatOpenAI(
            model=config["evaluator_model"],
            api_key=os.environ[credential_name],
            base_url=base_url,
            temperature=0,
            timeout=config["evaluator_timeout_seconds"],
            max_tokens=config["evaluator_max_tokens"],
            max_retries=0,
            rate_limiter=limiter,
            default_headers=(
                {
                    "HTTP-Referer": os.getenv(
                        "OPENROUTER_HTTP_REFERER", "https://localhost"
                    ),
                    "X-Title": "Agentic AI Research Assistant Evaluation",
                }
                if is_openrouter
                else None
            ),
            model_kwargs=(
                {} if is_openrouter else {"response_format": {"type": "json_object"}}
            ),
            extra_body=(
                {"reasoning": {"effort": "none"}}
                if is_openrouter
                else {"reasoning_effort": "none"}
            ),
        )
        llm = (
            StructuredOpenRouterRagasLLM(compatible_llm)
            if is_openrouter
            else SerialOpenAICompatibleRagasLLM(compatible_llm)
        )
    else:
        from langchain_groq import ChatGroq

        class RagasCompatibleChatGroq(ChatGroq):
            """Work around langchain-groq 0.1.9 nested usage metadata."""

            def _combine_llm_outputs(self, llm_outputs):
                usage: dict[str, Any] = {}
                fingerprint = None
                for output in llm_outputs:
                    if not output:
                        continue
                    usage = merge_token_usage(usage, output.get("token_usage") or {})
                    fingerprint = fingerprint or output.get("system_fingerprint")
                combined = {"token_usage": usage, "model_name": self.model_name}
                if fingerprint:
                    combined["system_fingerprint"] = fingerprint
                return combined

        llm = RagasCompatibleChatGroq(
            model=config["evaluator_model"],
            api_key=os.environ["GROQ_API_KEY"],
            temperature=0,
            timeout=config["evaluator_timeout_seconds"],
            max_tokens=config["evaluator_max_tokens"],
            max_retries=0,
            rate_limiter=limiter,
        )
    embeddings = HuggingFaceEmbeddings(
        model_name=config["embedding_model"],
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    return llm, embeddings


def score_with_ragas(
    row: dict[str, Any], llm: Any, embeddings: Any, config: dict[str, Any]
) -> dict[str, float]:
    import torch  # noqa: F401
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness
    from ragas.run_config import RunConfig

    validate_pipeline_output(
        row["final_answer"], row["ragas_contexts"], row["provider_fallback_detected"]
    )
    dataset = Dataset.from_dict(
        {
            "question": [row["question"]],
            "answer": [row["final_answer"]],
            "contexts": [row["ragas_contexts"]],
            "ground_truth": [row["ground_truth"]],
        }
    )
    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=True,
        in_ci=True,
        run_config=RunConfig(
            timeout=config["ragas_task_timeout_seconds"],
            max_retries=config["ragas_max_retries"],
            max_wait=config["retry_max_wait_seconds"],
            max_workers=config["ragas_max_workers"],
            seed=config["seed"],
        ),
    )
    scores = {metric: float(result[metric]) for metric in METRICS}
    validate_ragas_scores(scores, "ragas")
    return scores


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def metric_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {key: None for key in ("mean", "median", "stddev", "min", "max", "p50", "p95")}
    return {
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "stddev": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
    }


def bootstrap_mean_ci(
    values: list[float], *, seed: int = 42, samples: int = 2000
) -> dict[str, float] | None:
    if len(values) < 20:
        return None
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.choice(values) for _ in values) for _ in range(samples)
    )
    return {"lower_95": percentile(means, 0.025), "upper_95": percentile(means, 0.975)}


def _stage_failure_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for row in rows:
        for stage in row.get("agent_errors", {}):
            counts[stage] += 1
    return dict(sorted(counts.items()))


def calculate_summary(
    rows: list[dict[str, Any]], config: dict[str, Any], *, tests_passed: bool
) -> dict[str, Any]:
    scored = [row for row in rows if row.get("status") == "success"]
    failed = [row for row in rows if row.get("status") != "success"]
    aggregates: dict[str, Any] = {}
    nan_count = 0
    for metric in METRICS:
        values = []
        for row in scored:
            value = row.get(metric)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                values.append(float(value))
            else:
                nan_count += 1
        aggregates[metric] = metric_summary(values)
        aggregates[metric]["bootstrap_mean_95_ci"] = bootstrap_mean_ci(
            values, seed=config["seed"]
        )

    by_category: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in scored:
        grouped[row["category"]].append(row)
    for category, category_rows in sorted(grouped.items()):
        by_category[category] = {
            metric: metric_summary([float(row[metric]) for row in category_rows])
            for metric in METRICS
        }

    latencies = [float(row.get("latency_ms", 0.0)) for row in rows]
    completed_count = len(scored)
    invalid_reasons = []
    if failed:
        invalid_reasons.append(f"{len(failed)} case(s) failed or were invalid")
        invalid_reasons.extend(
            f"case {row.get('case_id', 'unknown')}: {row['failure_reason']}"
            for row in failed
            if row.get("failure_reason")
        )
    if nan_count:
        invalid_reasons.append(f"{nan_count} required metric value(s) were non-numeric or NaN")
    if any(row.get("evaluation_method") != "ragas" for row in scored):
        invalid_reasons.append("not every scored case used RAGAS")
    if any(not row.get("real_pipeline") for row in scored):
        invalid_reasons.append("not every scored answer came from the real pipeline")
    if any(not row.get("ragas_contexts") for row in scored):
        invalid_reasons.append("at least one scored case had empty contexts")
    if any(row.get("provider_fallback_detected") for row in scored):
        invalid_reasons.append("at least one provider fallback answer was scored")
    methodologically_valid = bool(scored) and not invalid_reasons

    reporting_reasons = list(invalid_reasons)
    if completed_count < 20:
        reporting_reasons.append(f"only {completed_count} defensible cases completed; 20 required")
    if not tests_passed:
        reporting_reasons.append("test suite was not verified by this evaluation command")
    if not config.get("dataset_sha256") or not config.get("git_commit"):
        reporting_reasons.append("dataset or commit configuration was not saved")

    limitations = [
        "Gold references are concise human-curated excerpts from fixed Wikipedia 20220301.en source rows.",
        "The dataset covers local factual retrieval and long-context articles, not every requested failure or freshness category.",
        "Generation and judging use the same model when no independent evaluator credential is configured.",
    ]
    operational = {
        "pipeline_success_rate": completed_count / len(rows) if rows else 0.0,
        "empty_answer_rate": sum(not row.get("final_answer") for row in rows) / len(rows) if rows else 0.0,
        "empty_context_rate": sum(not row.get("ragas_contexts") for row in rows) / len(rows) if rows else 0.0,
        "citation_presence_rate": sum(bool(row.get("citations")) for row in rows) / len(rows) if rows else 0.0,
        "citation_context_coverage": (
            statistics.fmean(float(row.get("citation_context_coverage", 0.0)) for row in rows)
            if rows
            else 0.0
        ),
        "grounding_pass_rate": sum(bool(row.get("grounding_status")) for row in rows) / len(rows) if rows else 0.0,
        "provider_or_rate_limit_error_rate": (
            sum(bool(row.get("agent_errors")) or "rate" in str(row.get("failure_reason", "")).casefold() for row in rows)
            / len(rows)
            if rows
            else 0.0
        ),
        "agent_stage_failure_counts": _stage_failure_counts(rows),
        "latency_ms": metric_summary(latencies),
    }
    return {
        "evaluation_method": "ragas",
        "case_count": len(rows),
        "completed_case_count": completed_count,
        "failed_case_count": len(failed),
        "nan_score_count": nan_count,
        "nan_score_percentage": nan_count / (max(len(scored), 1) * len(METRICS)) * 100,
        "ragas_metrics": aggregates,
        "category_metrics": by_category,
        "operational_metrics": operational,
        "methodologically_valid": methodologically_valid,
        "valid_for_reporting": methodologically_valid and not reporting_reasons,
        "invalid_reasons": reporting_reasons,
        "limitations": limitations,
    }


def _config_fingerprint(config: dict[str, Any]) -> str:
    stable = {
        key: value
        for key, value in config.items()
        if key
        not in {
            "command",
            "started_at",
            "git_dirty",
            "git_commit",
            "dataset_size",
            "category_distribution",
            "ragas_task_timeout_seconds",
            "ragas_max_workers",
            "opencode_transport",
        }
    }
    return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def load_checkpoint(path: str | Path, fingerprint: str) -> dict[str, dict[str, Any]]:
    target = Path(path)
    if not target.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    for line_number, line in enumerate(target.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("config_fingerprint") != fingerprint:
            raise EvaluationValidationError(
                f"checkpoint configuration mismatch at line {line_number}"
            )
        rows[row["case_id"]] = row
    return rows


def _append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-c", "safe.directory=C:/Users/sharm/Downloads/Agentic AI Research Assistant", *args],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def _redact(value: Any) -> Any:
    secrets = [
        os.getenv(name, "")
        for name in (
            "GROQ_API_KEY",
            "TAVILY_API_KEY",
            "COHERE_API_KEY",
            "OPENAI_API_KEY",
            "OPENROUTER_API_KEY",
            "ORCAROUTER_API_KEY",
        )
        if os.getenv(name)
    ]
    if isinstance(value, str):
        result = value
        for secret in secrets:
            result = result.replace(secret, "[REDACTED_SECRET]")
        return result
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


async def _run_pipeline(question: str, mode: str) -> dict[str, Any]:
    from core.graph import run_pipeline

    return await run_pipeline(
        question,
        answer_style="concise",
        include_web_search=mode == "hybrid",
        include_vector_search=True,
    )


def _run_tests() -> bool:
    test_env = os.environ.copy()
    for name in (
        "MODEL_PROVIDER",
        "PRIMARY_MODEL",
        "RESEARCH_MODEL",
        "FACT_CHECK_MODEL",
        "SYNTHESIS_MODEL",
        "AB_TEST_MODEL_A",
        "AB_TEST_MODEL_B",
        "OPENROUTER_JSON_MODE",
        "ORCAROUTER_JSON_MODE",
    ):
        test_env.pop(name, None)
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        check=False,
        text=True,
        timeout=900,
        env=test_env,
    )
    return completed.returncode == 0


def _write_artifacts(
    rows: list[dict[str, Any]], summary: dict[str, Any], paths: dict[str, Path]
) -> None:
    sanitized_rows = _redact(rows)
    sanitized_summary = _redact(summary)
    paths["cases"].write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in sanitized_rows),
        encoding="utf-8",
    )
    paths["summary_json"].write_text(
        json.dumps(sanitized_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    paths["latest"].write_text(
        json.dumps(sanitized_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with paths["summary_csv"].open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["scope", "category", "metric", "count", "mean", "median", "stddev", "min", "max", "p50", "p95"])
        writer.writeheader()
        for metric, values in summary["ragas_metrics"].items():
            writer.writerow({"scope": "overall", "category": "all", "metric": metric, "count": summary["completed_case_count"], **{key: values[key] for key in ("mean", "median", "stddev", "min", "max", "p50", "p95")}})
        for category, metrics in summary["category_metrics"].items():
            count = sum(row.get("status") == "success" and row.get("category") == category for row in rows)
            for metric, values in metrics.items():
                writer.writerow({"scope": "category", "category": category, "metric": metric, "count": count, **{key: values[key] for key in ("mean", "median", "stddev", "min", "max", "p50", "p95")}})
    lines = [
        "# End-to-End RAG Evaluation Report",
        "",
        f"- Commit: `{summary['configuration']['git_commit']}`",
        f"- Dirty worktree: `{summary['configuration']['git_dirty']}`",
        f"- Command: `{summary['configuration']['command']}`",
        f"- Mode: `{summary['configuration']['mode']}`",
        f"- Dataset: `{summary['configuration']['dataset_path']}` ({summary['configuration']['dataset_size']} cases)",
        f"- Generation model: `{summary['configuration']['generation_model']}`",
        f"- Evaluator model: `{summary['configuration']['evaluator_model']}`",
        f"- Embeddings: `{summary['configuration']['embedding_model']}`",
        f"- Vector backend: `{summary['configuration']['vector_backend']}`",
        f"- RAGAS: `{summary['configuration']['ragas_version']}`",
        f"- MLflow run ID: `{summary.get('mlflow_run_id') or 'not recorded'}`",
        "",
        "## Aggregate RAGAS metrics",
        "",
        "| Metric | Mean | Median | Stddev | Min | Max | P95 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for metric, values in summary["ragas_metrics"].items():
        lines.append("| " + metric + " | " + " | ".join("n/a" if values[key] is None else f"{values[key]:.4f}" for key in ("mean", "median", "stddev", "min", "max", "p95")) + " |")
    lines.extend(["", "## Per-case results", "", "| Case | Category | Status | Faithfulness | Relevancy | Precision | Recall | Latency ms |", "|---|---|---|---:|---:|---:|---:|---:|"])
    for row in rows:
        metric_cells = ["n/a" if row.get(metric) is None else f"{row[metric]:.4f}" for metric in METRICS]
        lines.append(f"| {row['case_id']} | {row['category']} | {row['status']} | " + " | ".join(metric_cells) + f" | {row.get('latency_ms', 0):.2f} |")
    lines.extend(["", "## Validity", "", f"- methodologically_valid: `{str(summary['methodologically_valid']).lower()}`", f"- valid_for_reporting: `{str(summary['valid_for_reporting']).lower()}`", "- Invalid reasons:"])
    lines.extend(f"  - {reason}" for reason in summary["invalid_reasons"] or ["none"])
    lines.append("- Limitations:")
    lines.extend(f"  - {item}" for item in summary["limitations"])
    paths["report"].write_text("\n".join(lines) + "\n", encoding="utf-8")


def _log_mlflow(summary: dict[str, Any], paths: dict[str, Path]) -> tuple[str | None, str | None]:
    try:
        from observability.mlflow_tracker import tracker

        run_id = tracker.log_run(
            run_name=f"e2e-rag-{summary['configuration']['mode']}",
            params={key: value for key, value in summary["configuration"].items() if isinstance(value, (str, int, float, bool))},
            metrics={f"ragas_{metric}": values["mean"] for metric, values in summary["ragas_metrics"].items() if values["mean"] is not None},
            artifacts={name: path for name, path in paths.items() if name not in {"latest", "checkpoint"} and path.exists()},
        )
        return run_id, None
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("local", "hybrid"), required=True)
    parser.add_argument("--dataset", default="evaluation/e2e_rag_dataset.json")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--generation-model")
    parser.add_argument("--evaluator-model")
    parser.add_argument(
        "--model-provider",
        choices=("groq", "openrouter", "orcarouter", "opencode"),
        default="groq",
    )
    parser.add_argument("--vector-backend", choices=("chroma", "faiss"), default="faiss")
    parser.add_argument("--vector-path", default="benchmarks/indexes/faiss_50511")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", action="append", default=[])
    parser.add_argument("--verify-tests", action="store_true")
    parser.add_argument("--pipeline-retries", type=int, default=1)
    parser.add_argument("--ragas-max-retries", type=int, default=1)
    parser.add_argument("--ragas-workers", type=int)
    parser.add_argument("--retry-max-wait", type=float, default=15.0)
    parser.add_argument("--evaluator-min-interval", type=float, default=25.0)
    parser.add_argument("--evaluator-timeout", type=float, default=600.0)
    parser.add_argument("--evaluator-max-tokens", type=int, default=512)
    parser.add_argument("--generation-max-tokens", type=int, default=1024)
    parser.add_argument("--generation-timeout", type=float, default=90.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # This must precede the first RAGAS/datasets import on this Windows build.
    import torch  # noqa: F401

    load_dotenv(".env", override=False)
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["EVALUATION_BACKEND"] = "ragas"
    os.environ["MODEL_MAX_TOKENS"] = str(args.generation_max_tokens)
    os.environ["MODEL_TIMEOUT_SECONDS"] = str(args.generation_timeout)
    os.environ["MODEL_MAX_RETRIES"] = "0"
    os.environ["MODEL_PROVIDER"] = args.model_provider
    if args.model_provider == "openrouter":
        os.environ["OPENROUTER_JSON_MODE"] = "true"
    elif args.model_provider == "orcarouter":
        os.environ["ORCAROUTER_JSON_MODE"] = "true"
    os.environ["VECTOR_BACKEND"] = args.vector_backend
    if args.vector_backend == "faiss":
        os.environ["FAISS_PERSIST_DIR"] = args.vector_path
    else:
        os.environ["CHROMA_PERSIST_DIR"] = args.vector_path
    provider_model_env = {
        "openrouter": "OPENROUTER_MODEL",
        "orcarouter": "ORCAROUTER_MODEL",
        "opencode": "OPENCODE_MODEL",
        "groq": "GROQ_MODEL",
    }[args.model_provider]
    generation_model = args.generation_model or os.getenv("PRIMARY_MODEL") or os.getenv(provider_model_env) or ""
    evaluator_model = args.evaluator_model or os.getenv("RAGAS_EVALUATOR_MODEL") or generation_model
    credential_name = {
        "openrouter": "OPENROUTER_API_KEY",
        "orcarouter": "ORCAROUTER_API_KEY",
        "opencode": None,
        "groq": "GROQ_API_KEY",
    }[args.model_provider]
    if credential_name and not os.getenv(credential_name):
        raise EvaluationValidationError(f"{credential_name} is missing")
    if args.model_provider == "opencode":
        from core.model_provider import has_model_credentials

        if not has_model_credentials():
            raise EvaluationValidationError("OpenCode executable is missing")
    if args.mode == "hybrid" and not os.getenv("TAVILY_API_KEY"):
        raise EvaluationValidationError("TAVILY_API_KEY is missing for hybrid mode")
    if not generation_model or not evaluator_model:
        raise EvaluationValidationError("generation or evaluator model is not configured")
    if args.ragas_workers is not None and args.ragas_workers <= 0:
        raise EvaluationValidationError("--ragas-workers must be greater than zero")
    for name in ("PRIMARY_MODEL", "RESEARCH_MODEL", "FACT_CHECK_MODEL", "SYNTHESIS_MODEL"):
        os.environ[name] = generation_model
    cases = load_gold_dataset(args.dataset)
    if args.start_index < 0 or args.start_index >= len(cases):
        raise EvaluationValidationError(
            f"--start-index must be between 0 and {len(cases) - 1}"
        )
    cases = cases[args.start_index :]
    if args.limit is not None:
        if args.limit <= 0:
            raise EvaluationValidationError("--limit must be greater than zero")
        cases = cases[: args.limit]
    dataset_bytes = Path(args.dataset).read_bytes()
    import ragas

    config = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "command": subprocess.list2cmdline([sys.executable, "-m", "evaluation.e2e_rag_eval", *(argv if argv is not None else sys.argv[1:])]),
        "git_commit": _git_value("rev-parse", "HEAD"),
        "git_dirty": bool(_git_value("status", "--porcelain")),
        "mode": args.mode,
        "dataset_path": str(Path(args.dataset)),
        "dataset_size": len(cases),
        "dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        "category_distribution": dict(sorted(Counter(case["category"] for case in cases).items())),
        "generation_model": generation_model,
        "evaluator_model": evaluator_model,
        "model_provider": args.model_provider,
        "same_generation_and_evaluator_model": generation_model == evaluator_model,
        "embedding_model": os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
        "vector_backend": os.environ["VECTOR_BACKEND"],
        "vector_path": os.getenv("FAISS_PERSIST_DIR") if os.environ["VECTOR_BACKEND"] == "faiss" else os.getenv("CHROMA_PERSIST_DIR"),
        "web_search_enabled": args.mode == "hybrid",
        "rerank_policy": os.getenv("RERANK_POLICY", "auto"),
        "cohere_configured": bool(os.getenv("COHERE_API_KEY")),
        "repetition_count": 1,
        "pipeline_retries": args.pipeline_retries,
        "ragas_max_retries": args.ragas_max_retries,
        "retry_max_wait_seconds": args.retry_max_wait,
        "evaluator_min_interval_seconds": args.evaluator_min_interval,
        "evaluator_timeout_seconds": args.evaluator_timeout,
        "ragas_task_timeout_seconds": (
            args.evaluator_timeout * 3
            if args.model_provider == "opencode"
            else args.evaluator_timeout
        ),
        "ragas_max_workers": (
            args.ragas_workers
            if args.ragas_workers is not None
            else (
                4
                if args.model_provider == "opencode" and os.getenv("OPENCODE_SERVER_URL")
                else 1
            )
        ),
        "opencode_transport": (
            "server" if os.getenv("OPENCODE_SERVER_URL") else "cli"
        )
        if args.model_provider == "opencode"
        else None,
        "evaluator_max_tokens": args.evaluator_max_tokens,
        "generation_max_tokens": args.generation_max_tokens,
        "generation_timeout_seconds": args.generation_timeout,
        "seed": args.seed,
        "ragas_version": ragas.__version__,
        "resume_rules": "reuse only successful, numeric, non-NaN RAGAS rows with an identical configuration fingerprint",
    }
    fingerprint = _config_fingerprint(config)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = f"e2e_rag_{args.mode}_{stamp}"
    paths = {
        "checkpoint": output_dir / f"e2e_rag_checkpoint_{args.mode}.jsonl",
        "cases": output_dir / f"{prefix}_cases.jsonl",
        "summary_json": output_dir / f"{prefix}_summary.json",
        "summary_csv": output_dir / f"{prefix}_summary.csv",
        "report": output_dir / f"{prefix}_report.md",
        "latest": output_dir / "e2e_rag_latest.json",
    }
    if args.resume:
        existing = load_checkpoint(paths["checkpoint"], fingerprint)
        for source_path in args.resume_from:
            imported = load_checkpoint(source_path, fingerprint)
            for case_id, imported_row in imported.items():
                current = existing.get(case_id)
                if imported_row.get("status") != "success":
                    continue
                validate_ragas_scores(
                    imported_row, imported_row.get("evaluation_method")
                )
                if current is None or current.get("status") != "success":
                    _append_checkpoint(paths["checkpoint"], imported_row)
                    existing[case_id] = imported_row
    else:
        paths["checkpoint"].write_text("", encoding="utf-8")
        existing = {}
    llm, embeddings = _make_ragas_components(config)
    tests_passed = _run_tests() if args.verify_tests else False
    rows: list[dict[str, Any]] = []
    for case in cases:
        prior = existing.get(case["id"])
        if prior and prior.get("status") == "success":
            validate_ragas_scores(prior, prior.get("evaluation_method"))
            rows.append(prior)
            continue
        row = None
        for attempt in range(args.pipeline_retries + 1):
            try:
                state = asyncio.run(_run_pipeline(case["question"], args.mode))
                row = map_pipeline_state(case, state, config)
                validate_pipeline_output(row["final_answer"], row["ragas_contexts"], row["provider_fallback_detected"])
                break
            except Exception as exc:
                if attempt >= args.pipeline_retries:
                    row = row or {"case_id": case["id"], "category": case["category"], "question": case["question"], "ground_truth": case["ground_truth"], "final_answer": "", "ragas_contexts": [], "citations": [], "agent_errors": {}, "latency_ms": 0.0, "evaluation_method": None, "real_pipeline": True, "provider_fallback_detected": True}
                    row["status"] = "failed"
                    row["failure_reason"] = f"pipeline:{type(exc).__name__}: {exc}"
                else:
                    time.sleep(min(args.retry_max_wait * (2**attempt), args.retry_max_wait))
        if row.get("status") != "failed":
            try:
                scores = score_with_ragas(row, llm, embeddings, config)
                row.update(scores)
                row["evaluation_method"] = "ragas"
                row["status"] = "success"
            except Exception as exc:
                row["status"] = "failed"
                row["failure_reason"] = f"ragas:{type(exc).__name__}: {exc}"
        row["config_fingerprint"] = fingerprint
        row = _redact(row)
        _append_checkpoint(paths["checkpoint"], row)
        rows.append(row)
        if row["status"] != "success":
            break
    summary = calculate_summary(rows, config, tests_passed=tests_passed)
    summary["configuration"] = config
    summary["artifacts"] = {key: str(value) for key, value in paths.items()}
    _write_artifacts(rows, summary, paths)
    run_id, mlflow_error = _log_mlflow(summary, paths)
    summary["mlflow_run_id"] = run_id
    summary["mlflow_error"] = mlflow_error
    _write_artifacts(rows, summary, paths)
    print(json.dumps(_redact({"status": "complete" if summary["methodologically_valid"] else "invalid", "summary": str(paths["summary_json"]), "completed": summary["completed_case_count"], "failed": summary["failed_case_count"], "methodologically_valid": summary["methodologically_valid"], "valid_for_reporting": summary["valid_for_reporting"], "invalid_reasons": summary["invalid_reasons"]}), indent=2))
    return 0 if summary["methodologically_valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
