"""Sparse (BM25) and hybrid (dense + BM25 fused by reciprocal rank) retrieval.

Dense retrieval matches meaning; BM25 matches exact words (names, codes, rare terms).
Reciprocal rank fusion (RRF) merges the two ranked lists using ranks only, so the two
very different score scales never have to be calibrated against each other:

    score(d) = sum over lists of 1 / (k + rank of d in that list),  k = 60 by default
"""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

IDS_FILE = "chunk_ids.json"


def _stemmer():
    import Stemmer

    return Stemmer.Stemmer("english")


class BM25Retriever:
    """BM25 (Lucene variant) over chunk texts, with English stopwords and Porter stemming."""

    def __init__(self, model, ids: list[str]):
        self.model = model
        self.ids = ids
        self._stem = _stemmer()
        self._lock = threading.Lock()

    @classmethod
    def build(cls, ids: Sequence[str], texts: Sequence[str]) -> "BM25Retriever":
        import bm25s

        if len(ids) != len(texts):
            raise ValueError("ids and texts must have the same length")
        tokens = bm25s.tokenize(list(texts), stopwords="en", stemmer=_stemmer(), show_progress=False)
        model = bm25s.BM25(method="lucene")
        model.index(tokens, show_progress=False)
        return cls(model, list(ids))

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(str(directory))
        (directory / IDS_FILE).write_text(json.dumps(self.ids), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "BM25Retriever":
        import bm25s

        directory = Path(directory)
        model = bm25s.BM25.load(str(directory))
        ids = json.loads((directory / IDS_FILE).read_text(encoding="utf-8"))
        return cls(model, ids)

    def __len__(self) -> int:
        return len(self.ids)

    def search_many(self, queries: Sequence[str], k: int = 10) -> list[list[tuple[str, float]]]:
        import bm25s

        if not self.ids:
            return [[] for _ in queries]
        k = min(k, len(self.ids))
        tokens = bm25s.tokenize(list(queries), stopwords="en", stemmer=self._stem, show_progress=False)
        with self._lock:
            positions, scores = self.model.retrieve(tokens, k=k, show_progress=False)
        results = []
        for row_positions, row_scores in zip(positions, scores):
            # Zero score means no query term matched; those are not real hits.
            results.append(
                [(self.ids[int(position)], float(score)) for position, score in zip(row_positions, row_scores) if score > 0]
            )
        return results

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        return self.search_many([query], k)[0]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60, limit: int | None = None) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Ties break by best single rank, then by id, so output is deterministic."""
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = defaultdict(float)
    best_rank: dict[str, int] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
            best_rank[item] = min(rank, best_rank.get(item, rank))
    fused = sorted(scores.items(), key=lambda pair: (-pair[1], best_rank[pair[0]], pair[0]))
    return fused[:limit] if limit is not None else fused
