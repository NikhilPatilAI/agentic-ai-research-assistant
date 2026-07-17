"""
JSON-backed metrics for local observability.
"""

from __future__ import annotations

import json
import time
from pathlib import Path


PATH = Path("data/metrics.json")


def _read() -> list[dict]:
    if not PATH.exists():
        return []
    try:
        return json.loads(PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def record_query(response: dict) -> None:
    rows = _read()
    answer = response.get("answer", "")
    rows.append(
        {
            "ts": time.time(),
            "query_type": response.get("query_type", "factual"),
            "latency_ms": response.get("latency_ms", 0.0),
            "confidence_score": response.get("confidence_score", 0.0),
            "source_quality": response.get("source_quality", 0.0),
            "source_count": len(response.get("citations", [])),
            "cache_hit": response.get("cache_hit", False),
            "approx_tokens": max(1, len(answer.split()) + len(response.get("query", "").split())),
        }
    )
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = PATH.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(rows[-1000:], indent=2), encoding="utf-8")
    tmp_path.replace(PATH)


def summary() -> dict:
    rows = _read()
    if not rows:
        return {
            "total_queries": 0,
            "cache_hit_rate": 0.0,
            "avg_latency_ms": 0.0,
            "avg_confidence": 0.0,
            "avg_source_quality": 0.0,
            "approx_tokens": 0,
        }
    return {
        "total_queries": len(rows),
        "cache_hit_rate": round(sum(1 for row in rows if row.get("cache_hit")) / len(rows), 3),
        "avg_latency_ms": round(sum(row.get("latency_ms", 0.0) for row in rows) / len(rows), 1),
        "avg_confidence": round(sum(row.get("confidence_score", 0.0) for row in rows) / len(rows), 3),
        "avg_source_quality": round(sum(row.get("source_quality", 0.0) for row in rows) / len(rows), 3),
        "approx_tokens": int(sum(row.get("approx_tokens", 0) for row in rows)),
    }


def reset() -> dict:
    PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = PATH.with_suffix(".tmp")
    tmp_path.write_text("[]", encoding="utf-8")
    tmp_path.replace(PATH)
    return summary()
