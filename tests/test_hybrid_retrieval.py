"""BM25 and reciprocal rank fusion."""

import pytest

from retrieval.hybrid import BM25Retriever, reciprocal_rank_fusion


def test_rrf_rewards_items_ranked_well_by_both_lists():
    dense = ["a", "b", "c"]
    sparse = ["c", "a", "d"]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    order = [item for item, _ in fused]
    # a: 1/61 + 1/62; c: 1/63 + 1/61; b: 1/62; d: 1/63
    assert order == ["a", "c", "b", "d"]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_is_deterministic_on_ties_and_respects_limit():
    fused = reciprocal_rank_fusion([["x", "y"], ["y", "x"]], k=60)
    assert [item for item, _ in fused] == ["x", "y"]  # equal scores, equal best rank, then id
    assert len(reciprocal_rank_fusion([["a", "b", "c"]], limit=2)) == 2
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], k=0)


def test_bm25_finds_exact_rare_terms_and_round_trips_to_disk(tmp_path):
    ids = ["c1", "c2", "c3"]
    texts = [
        "The Reserve Bank of India sets the repo rate.",
        "Kenneth Ropke is a Danish cyclist who raced professionally.",
        "Dense embeddings capture meaning rather than exact words.",
    ]
    bm25 = BM25Retriever.build(ids, texts)
    assert bm25.search("Ropke cyclist", k=3)[0][0] == "c2"
    assert bm25.search("cycling races", k=3)[0][0] == "c2"  # Porter stemming: races and raced both become "race"
    assert bm25.search("zzzz unmatched", k=3) == []

    bm25.save(tmp_path / "bm25")
    reloaded = BM25Retriever.load(tmp_path / "bm25")
    assert len(reloaded) == 3
    assert reloaded.search("repo rate", k=1)[0][0] == "c1"


def _chunks():
    return [{"content": "alpha"}, {"content": "bravo answer"}, {"content": "charlie"}]


def test_reranker_none_keeps_order_and_cross_encoder_reorders(monkeypatch):
    import retrieval.reranker as reranker

    kept, info = reranker.rerank("q", _chunks(), top_k=2, provider="none")
    assert [c["content"] for c in kept] == ["alpha", "bravo answer"] and info["applied"] is False

    class FakeCrossEncoder:
        def predict(self, pairs, **kwargs):
            return [2.0 if "answer" in text else 0.1 for _, text in pairs]

    monkeypatch.setattr(reranker, "_cross_encoder", lambda name: FakeCrossEncoder())
    ranked, info = reranker.rerank("q", _chunks(), top_k=2, provider="cross_encoder")
    assert ranked[0]["content"] == "bravo answer" and ranked[0]["rerank_score"] == 2.0
    assert info["applied"] is True and info["candidates"] == 3


def test_reranker_failure_keeps_candidates_and_reports_the_error(monkeypatch):
    import retrieval.reranker as reranker

    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    kept, info = reranker.rerank("q", _chunks(), top_k=2, provider="cohere")
    assert [c["content"] for c in kept] == ["alpha", "bravo answer"]
    assert info["applied"] is False and "COHERE_API_KEY" in info["error"]
