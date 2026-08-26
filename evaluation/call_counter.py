"""Thread-safe external-call instrumentation used by benchmarks."""

from __future__ import annotations

from collections import Counter
from threading import Lock


class ExternalCallCounter:
    def __init__(self):
        self._counts: Counter[str] = Counter()
        self._lock = Lock()

    def increment(self, category: str, **metadata) -> None:
        del metadata
        with self._lock:
            self._counts[category] += 1

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            values = dict(self._counts)
        result = {
            "llm_calls": values.get("llm", 0),
            "tavily_calls": values.get("tavily", 0),
            "cohere_calls": values.get("cohere", 0),
            "embedding_calls": values.get("embedding", 0),
        }
        result["total_provider_calls"] = (
            result["llm_calls"] + result["tavily_calls"] + result["cohere_calls"]
        )
        return result


external_calls = ExternalCallCounter()
