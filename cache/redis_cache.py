"""
Redis semantic caching layer.
Caches query -> answer pairs using vector similarity.
Identical or near-identical queries hit cache instead of running the full pipeline.
"""

import hashlib
import json
import os

import numpy as np
import redis


class SemanticCache:
    """
    Semantic cache using Redis.
    Stores query embeddings + answers.
    Cache hit if cosine similarity > threshold (0.92).
    """

    def __init__(self):
        self.client = redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379"))
        self.model = None
        self.ttl = int(os.getenv("CACHE_TTL_SECONDS", 3600))
        self.similarity_threshold = 0.92
        self.cache_prefix = "semantic_cache:"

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
            keys = self.client.keys(f"{self.cache_prefix}*")
        except Exception:
            return None

        best_match = None
        best_score = 0.0

        for key in keys:
            cached = self.client.get(key)
            if not cached:
                continue

            entry = json.loads(cached)
            cached_embedding = np.array(entry["embedding"])
            score = self._cosine_similarity(query_embedding, cached_embedding)

            if score > best_score:
                best_score = score
                best_match = entry

        if best_score >= self.similarity_threshold and best_match:
            best_match["answer"]["cache_hit"] = True
            return best_match["answer"]

        return None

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
        }


cache = SemanticCache()
