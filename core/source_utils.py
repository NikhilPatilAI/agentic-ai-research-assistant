"""
Helpers for query planning, source quality, claim checks, and evidence formatting.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from urllib.parse import urlparse


TRUSTED_DOMAINS = (
    "docs.langchain.com",
    "github.com",
    "ibm.com",
    "microsoft.com",
    "google.com",
    "openai.com",
    "arxiv.org",
    "nature.com",
    "science.org",
    ".gov",
    ".edu",
)


def clean_text(text: str) -> str:
    value = str(text or "")
    for _ in range(2):
        try:
            fixed = value.encode("latin1").decode("utf-8")
        except UnicodeError:
            break
        if fixed == value:
            break
        value = fixed

    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u201c": '"',
        "\u201d": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u00b7": "|",
        "\u00e2\u0080\u0094": "-",
        "\u00e2\u0080\u0093": "-",
        "\u00e2\u0080\u009c": '"',
        "\u00e2\u0080\u009d": '"',
        "\u00e2\u0080\u0099": "'",
        "\u00c2\u00b7": "|",
        "\u00c2": "",
    }
    for bad, good in replacements.items():
        value = value.replace(bad, good)
    return value


def classify_query(query: str) -> str:
    text = query.lower()
    if any(term in text for term in ("compare", " vs ", "versus", "difference between")):
        return "comparative"
    if any(term in text for term in ("why", "how", "impact", "trend", "analyze", "analysis")):
        return "analytical"
    if any(term in text for term in ("paper", "study", "literature", "research review")):
        return "literature_review"
    if any(term in text for term in ("market", "competitor", "pricing", "industry")):
        return "market_research"
    return "factual"


def plan_subquestions(query: str, query_type: str) -> list[str]:
    clean_query = query.rstrip(" ?")
    if query_type == "comparative":
        return [
            f"What are the main entities or options in: {clean_query}?",
            "What are the strongest similarities, differences, and tradeoffs?",
            "Which sources support each comparison point?",
        ]
    if query_type == "analytical":
        return [
            f"What is the direct answer to: {clean_query}?",
            "What evidence explains the causes, mechanisms, or implications?",
            "What limitations or disagreements appear in the sources?",
        ]
    return [
        f"What is the concise answer to: {clean_query}?",
        "Which authoritative sources support the answer?",
        "What caveats or source-quality issues should be shown?",
    ]


def source_quality(url: str, score: float | None = None) -> tuple[float, str]:
    host = urlparse(url or "").netloc.lower().removeprefix("www.")
    if any(domain in host for domain in TRUSTED_DOMAINS):
        return 0.95, "authoritative"
    if host.endswith(".org"):
        return 0.82, "reference"
    if host:
        base = 0.65
        if score is not None:
            base = max(base, min(float(score), 1.0))
        return round(base, 2), "general_web"
    return 0.4, "unknown"


def freshness_label(value: str | None) -> str:
    if not value:
        return "unknown"
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return str(value)[:24]
    age_days = (datetime.now(timezone.utc) - dt.astimezone(timezone.utc)).days
    if age_days <= 45:
        return "recent"
    if age_days <= 370:
        return "current"
    return "older"


def truncate(text: str, limit: int = 420) -> str:
    value = " ".join(clean_text(text).split())
    if len(value) <= limit:
        return value
    return value[: limit - 3].rstrip() + "..."


def evidence_from_state(state: dict) -> list[dict]:
    evidence = []
    for idx, item in enumerate(state.get("web_results", []), start=1):
        evidence.append(
            {
                "id": f"Source {idx}",
                "title": clean_text(item.get("title") or item.get("url") or "Web source"),
                "url": item.get("url", ""),
                "source_type": "web",
                "quality_score": float(item.get("quality_score", 0.0)),
                "authority": item.get("authority", "unknown"),
                "freshness": freshness_label(item.get("published_date")),
                "excerpt": truncate(item.get("content") or item.get("raw_content") or ""),
            }
        )

    offset = len(evidence)
    for idx, item in enumerate(state.get("retrieved_chunks", []), start=1):
        meta = item.get("metadata", {})
        evidence.append(
            {
                "id": f"Source {offset + idx}",
                "title": clean_text(meta.get("source", "Local document")),
                "url": meta.get("source", ""),
                "source_type": "document",
                "quality_score": float(item.get("rerank_score") or item.get("similarity_score") or 0.0),
                "authority": "local_kb",
                "freshness": "local",
                "excerpt": truncate(item.get("content", "")),
            }
        )
    return evidence


def citations_from_state(state: dict) -> list[dict]:
    citations = []
    for source in evidence_from_state(state):
        if not source["url"] and source["source_type"] == "web":
            continue
        citations.append(
            {
                "title": source["title"],
                "url": source["url"],
                "source_type": source["source_type"],
                "quality_score": source["quality_score"],
            }
        )
    return citations[:8]


def claim_checks(answer: str, evidence: list[dict]) -> list[dict]:
    source_ids = {source["id"] for source in evidence}
    checks = []
    sentences = [item.strip() for item in re.split(r"(?<=[.!?])\s+", clean_text(answer)) if item.strip()]
    for sentence in sentences[:8]:
        refs = re.findall(r"\[(Source \d+)\]", sentence)
        supported = bool(refs) and all(ref in source_ids for ref in refs)
        checks.append(
            {
                "claim": sentence,
                "status": "supported" if supported else "needs_review",
                "sources": refs,
            }
        )
    return checks


def answer_quality(result: dict, evidence: list[dict]) -> dict:
    confidence = float(result.get("confidence_score", 0.0))
    source_quality_value = float(result.get("source_quality", 0.0))
    grounded = 1.0 if result.get("is_grounded") else 0.35
    score = round((confidence * 0.45) + (source_quality_value * 0.35) + (grounded * 0.2), 2)
    return {
        "overall_score": score,
        "confidence": confidence,
        "source_quality": source_quality_value,
        "grounded": bool(result.get("is_grounded")),
        "source_count": len(evidence),
    }


def confidence_explanation(result: dict, evidence: list[dict]) -> str:
    confidence = float(result.get("confidence_score", 0.0))
    source_quality_value = float(result.get("source_quality", 0.0))
    source_count = len(evidence)
    grounded = bool(result.get("is_grounded"))

    if confidence >= 0.85 and grounded and source_quality_value >= 0.7:
        level = "High"
    elif confidence >= 0.65 and source_count:
        level = "Moderate"
    else:
        level = "Low"

    grounding_text = "source-grounded" if grounded else "not fully source-grounded"
    return (
        f"{level} confidence: {source_count} evidence sources, "
        f"{source_quality_value:.0%} average source quality, and {grounding_text} fact-checking."
    )


def cost_estimate(answer: str, result: dict, evidence: list[dict]) -> dict:
    answer_tokens = int(len(clean_text(answer).split()) * 1.35)
    evidence_tokens = int(
        sum(len(clean_text(source.get("excerpt", "")).split()) for source in evidence) * 1.35
    )
    tracked_tokens = int(result.get("total_tokens_used") or 0)
    approx_total = tracked_tokens or (answer_tokens + evidence_tokens)
    return {
        "approx_output_tokens": max(answer_tokens, 0),
        "approx_context_tokens": max(evidence_tokens, 0),
        "approx_total_tokens": max(approx_total, 0),
        "billing_note": "Approximate token count only; provider billing and free-tier credits vary.",
    }


def contradiction_flags(evidence: list[dict]) -> list[str]:
    text = " ".join(source.get("excerpt", "").lower() for source in evidence)
    flags = []
    for left, right in (("supports", "criticizes"), ("increased", "decreased"), ("legal", "illegal")):
        if left in text and right in text:
            flags.append(f"Potential source disagreement: '{left}' and '{right}' both appear.")
    return flags
