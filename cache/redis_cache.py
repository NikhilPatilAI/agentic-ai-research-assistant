"""
Redis semantic caching layer.
Caches query -> answer pairs using vector similarity.
Identical or near-identical queries hit cache instead of running the full pipeline.
"""

import hashlib
import copy
import json
import os
import re

import numpy as np
import redis


def cache_fingerprint(
    query: str,
    *,
    model: str = "",
    knowledge_base_version: str = "",
    answer_style: str = "concise",
    web_enabled: bool = True,
    vector_enabled: bool = True,
) -> str:
    """Canonical cache scope; keeps dates, numbers, entities, and execution mode."""
    normalized = " ".join(query.casefold().split())
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", normalized)
    entities = re.findall(r"\b[A-Z][A-Za-z0-9.-]+(?:\s+[A-Z][A-Za-z0-9.-]+)*", query)
    return json.dumps(
        {
            "query": normalized,
            "numbers": numbers,
            "entities": [item.casefold() for item in entities],
            "model": model,
            "knowledge_base_version": knowledge_base_version,
            "answer_style": answer_style,
            "web_enabled": web_enabled,
            "vector_enabled": vector_enabled,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


class SemanticCache:
    """
    Semantic cache using Redis.
    Stores query embeddings + answers.
    Cache hit if cosine similarity > threshold (0.92).
    """

    def __init__(self):
        self.client = redis.from_url(
            os.getenv("REDIS_URL", "redis://localhost:6379"),
            socket_connect_timeout=float(os.getenv("REDIS_CONNECT_TIMEOUT_SECONDS", "1")),
            socket_timeout=float(os.getenv("REDIS_TIMEOUT_SECONDS", "1")),
        )
        self.model = None
        self.ttl = int(os.getenv("CACHE_TTL_SECONDS", 3600))
        self.similarity_threshold = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92"))
        self.cache_prefix = "semantic_cache:"
        self.hits = 0
        self.misses = 0

    def _model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
        return self.model

    def _embed(self, text: str) -> np.ndarray:
        return self._model().encode(text, normalize_embeddings=True)

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def get(self, query: str) -> dict | None:
        """Check if a semantically similar query exists in cache."""
        try:
            query_embedding = self._embed(query)
            keys = self.client.scan_iter(f"{self.cache_prefix}*", count=200)
        except Exception:
            self.misses += 1
            return None

        best_match = None
        best_score = 0.0

        for key in keys:
            cached = self.client.get(key)
            if not cached:
                continue

            entry = json.loads(cached)
            if not self._scope_compatible(query, entry.get("query", "")):
                continue
            cached_embedding = np.array(entry["embedding"])
            score = self._cosine_similarity(query_embedding, cached_embedding)

            if score > best_score:
                best_score = score
                best_match = entry

        if best_score >= self.similarity_threshold and best_match:
            self.hits += 1
            answer = copy.deepcopy(best_match["answer"])
            answer["cache_hit"] = True
            return answer

        self.misses += 1
        return None

    @staticmethod
    def _scope_compatible(left: str, right: str) -> bool:
        try:
            left_scope = json.loads(left)
            right_scope = json.loads(right)
        except (TypeError, json.JSONDecodeError):
            return left == right
        protected = (
            "numbers", "entities", "model", "knowledge_base_version",
            "answer_style", "web_enabled", "vector_enabled",
        )
        return all(left_scope.get(key) == right_scope.get(key) for key in protected)

    def set(self, query: str, answer: dict) -> None:
        """Store a query-answer pair in cache."""
        try:
            embedding = self._embed(query).tolist()
            key_hash = hashlib.md5(query.encode()).hexdigest()
            cache_key = f"{self.cache_prefix}{key_hash}"

            entry = {
                "query": query,
                "embedding": embedding,
                "answer": answer,
            }

            self.client.setex(cache_key, self.ttl, json.dumps(entry))
        except Exception:
            return None

    def get_stats(self) -> dict:
        """Return cache statistics."""
        try:
            keys = self.client.keys(f"{self.cache_prefix}*")
            total = len(keys)
        except Exception:
            total = 0
        return {
            "total_cached_queries": total,
            "ttl_seconds": self.ttl,
            "similarity_threshold": self.similarity_threshold,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / max(self.hits + self.misses, 1), 4),
        }


cache = SemanticCache()
