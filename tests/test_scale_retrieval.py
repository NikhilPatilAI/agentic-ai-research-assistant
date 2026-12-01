import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


def test_stable_chunk_ids_and_global_deduplication(tmp_path):
    from retrieval.scale_corpus import prepare_corpus, stable_chunk_id

    documents = [
        {"id": "doc-a", "title": "Alpha", "text": "Alpha is the first letter. " * 20, "url": "https://example/a"},
        {"id": "doc-b", "title": "Duplicate", "text": "Alpha is the first letter. " * 20, "url": "https://example/b"},
        {"id": "doc-c", "title": "Beta", "text": "Beta is the second letter. " * 20, "url": "https://example/c"},
    ]
    corpus = tmp_path / "chunks.jsonl"
    manifest = tmp_path / "manifest.json"
    result = prepare_corpus(
        documents,
        corpus_path=corpus,
        manifest_path=manifest,
        target_chunks=2,
        chunk_size=80,
        chunk_overlap=10,
        dataset_name="unit-corpus",
        dataset_version="1",
    )

    rows = [json.loads(line) for line in corpus.read_text(encoding="utf-8").splitlines()]
    assert result["unique_chunks"] >= 2
    assert result["duplicate_chunks_removed"] >= 1
    assert rows[0]["chunk_id"] == stable_chunk_id(
        rows[0]["document_id"], rows[0]["chunk_index"], rows[0]["content"]
    )
    assert {"source", "token_count", "dataset_name", "title"} <= set(rows[0]["metadata"])


def test_manifest_validation_refuses_unproven_50k_claim():
    from retrieval.scale_corpus import validate_manifest

    with pytest.raises(ValueError, match="50000"):
        validate_manifest({"unique_chunks": 49_999}, minimum_chunks=50_000)
    assert validate_manifest({"unique_chunks": 50_001}, minimum_chunks=50_000)


def test_retrieval_quality_metrics_are_computed_from_labels():
    from retrieval.scale_metrics import retrieval_metrics

    rankings = [["a", "b", "c"], ["x", "d", "e"], ["z", "y", "q"]]
    relevant = [{"a"}, {"d"}, {"missing"}]
    result = retrieval_metrics(rankings, relevant, ks=(1, 2, 3))

    assert result["recall_at_1"] == pytest.approx(1 / 3)
    assert result["recall_at_2"] == pytest.approx(2 / 3)
    assert result["mrr"] == pytest.approx((1 + 0.5 + 0) / 3)


def test_recall_and_hit_rate_are_distinct_for_multiple_relevant_chunks():
    from retrieval.scale_metrics import retrieval_metrics

    result = retrieval_metrics([["a", "x"]], [{"a", "b"}], ks=(1, 2))

    assert result["recall_at_1"] == pytest.approx(0.5)
    assert result["recall_at_2"] == pytest.approx(0.5)
    assert result["hit_rate_at_1"] == pytest.approx(1.0)


def test_query_labels_are_derived_from_corpus_titles(tmp_path):
    from retrieval.scale_corpus import build_query_set

    corpus = tmp_path / "chunks.jsonl"
    rows = [
        {"chunk_id": "a1", "document_id": "a", "content": "Alpha content", "metadata": {"title": "Alpha"}},
        {"chunk_id": "a2", "document_id": "a", "content": "More alpha", "metadata": {"title": "Alpha"}},
        {"chunk_id": "b1", "document_id": "b", "content": "Beta content", "metadata": {"title": "Beta"}},
    ]
    corpus.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    output = tmp_path / "queries.jsonl"
    result = build_query_set(corpus, output, query_count=2, seed=7, source_row_limit=10)

    queries = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert result["query_count"] == 2
    assert {query["query"] for query in queries} == {"Alpha", "Beta"}
    assert set(queries[0]["relevant_chunk_ids"])


@pytest.mark.eval
def test_embedding_cache_writes_real_model_outputs_in_batches(tmp_path):
    from retrieval.scale_index import embed_corpus

    corpus = tmp_path / "chunks.jsonl"
    corpus.write_text(
        "\n".join(
            json.dumps({"chunk_id": str(index), "content": text})
            for index, text in enumerate(["alpha", "beta", "gamma"])
        )
        + "\n",
        encoding="utf-8",
    )

    class FakeEncoder:
        max_seq_length = 32

        def get_sentence_embedding_dimension(self):
            return 2

        def encode(self, texts, **kwargs):
            del kwargs
            return np.asarray([[len(text), 1.0] for text in texts], dtype="float32")

    result = embed_corpus(
        corpus,
        chunk_count=3,
        embeddings_path=tmp_path / "embeddings.npy",
        metadata_path=tmp_path / "embedding_metadata.json",
        checkpoint_path=tmp_path / "checkpoint.json",
        model=FakeEncoder(),
        model_name="fake",
        batch_size=2,
        device="cpu",
    )
    embeddings = np.load(tmp_path / "embeddings.npy", mmap_mode="r")
    assert embeddings.shape == (3, 2)
    assert result["embedding_dimensions"] == 2
    assert result["embeddings_generated"] == 3


@pytest.mark.eval
def test_backends_accept_same_precomputed_embeddings_and_reload(tmp_path):
    from retrieval.backends import ChromaVectorStore, FaissVectorStore

    class NeverEmbed:
        def __call__(self, input):
            del input
            raise AssertionError("precomputed embeddings must be used")

    vectors = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype="float32")
    texts = ["alpha document", "beta document"]
    metadata = [{"document_id": "a"}, {"document_id": "b"}]
    ids = ["chunk-a", "chunk-b"]

    faiss = FaissVectorStore(tmp_path / "faiss", NeverEmbed())
    faiss.add_documents(texts, metadata, ids, embeddings=vectors)
    assert FaissVectorStore(tmp_path / "faiss", NeverEmbed()).count() == 2

    chroma = ChromaVectorStore(tmp_path / "chroma", NeverEmbed())
    chroma.add_documents(texts, metadata, ids, embeddings=vectors)
    chroma.close()
    reloaded = ChromaVectorStore(tmp_path / "chroma", NeverEmbed())
    assert reloaded.count() == 2
    stored = reloaded.collection.get(ids=["chunk-b"], include=["metadatas"])
    assert stored["metadatas"][0]["document_id"] == "b"
    reloaded.close()


@pytest.mark.eval
def test_chroma_hnsw_settings_are_explicit_and_search_ef_is_adjustable(tmp_path):
    from retrieval.backends import ChromaVectorStore, chroma_hnsw_config

    class NoEmbed:
        def __call__(self, input):
            raise AssertionError("not used")

    requested = chroma_hnsw_config(ef_search=10, ef_construction=200, max_neighbors=32)
    store = ChromaVectorStore(tmp_path / "chroma", NoEmbed(), hnsw=requested)
    effective = store.hnsw_config()
    assert effective["space"] == "cosine"
    assert effective["ef_search"] == 10
    assert effective["ef_construction"] == 200
    assert effective["max_neighbors"] == 32

    store.set_ef_search(400)
    assert store.hnsw_config()["ef_search"] == 400
    store.close()

    reopened = ChromaVectorStore(tmp_path / "chroma", NoEmbed(), hnsw=chroma_hnsw_config(ef_search=50))
    assert reopened.hnsw_config()["ef_search"] == 50
    assert reopened.hnsw_config()["ef_construction"] == 200  # fixed at build time
    reopened.close()


def test_faiss_accepts_read_only_memory_mapped_embeddings(tmp_path):
    from retrieval.backends import FaissVectorStore

    vectors_path = tmp_path / "vectors.npy"
    np.save(vectors_path, np.asarray([[3.0, 4.0], [0.0, 2.0]], dtype="float32"))
    read_only_vectors = np.load(vectors_path, mmap_mode="r")

    backend = FaissVectorStore(tmp_path / "faiss-mmap", embeddings=None)
    backend.add_documents(
        ["first", "second"],
        [{"document_id": "first"}, {"document_id": "second"}],
        ["first", "second"],
        embeddings=read_only_vectors,
    )

    assert backend.count() == 2
    assert backend.index.ntotal == 2
    assert read_only_vectors.flags.writeable is False


@pytest.mark.eval
@pytest.mark.skipif(os.getenv("RUN_SCALE_BENCHMARK") != "1", reason="opt-in 50K integration test")
def test_persisted_scale_indexes_prove_50k_claim():
    completed = subprocess.run(
        [sys.executable, "scripts/verify_50k_claim.py"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    evidence = json.loads(Path("benchmarks/results/claim_verification.json").read_text(encoding="utf-8"))
    assert evidence["defensible"] is True
    assert evidence["chroma_count"] >= 50_000
    assert evidence["faiss_count"] >= 50_000


def test_graded_metrics_match_hand_computed_values():
    import math

    from retrieval.scale_metrics import graded_retrieval_metrics

    # Query 1: source chunk "s" at rank 2, same-article chunk "a" at rank 1.
    # Query 2: nothing relevant retrieved.
    rankings = [["a", "s", "x"], ["x", "y", "z"]]
    relevance = [{"s": 2, "a": 1}, {"t": 2}]
    target = [{"s"}, {"t"}]
    m = graded_retrieval_metrics(rankings, relevance, target, ks=(1, 2), ndcg_k=10, mrr_k=10)
    assert m["recall_at_1"] == 0.0 and m["recall_at_2"] == 0.5
    assert m["hit_at_1"] == 0.5  # article-level hit for query 1 only
    assert m["mrr_at_10"] == 0.25  # (1/2 + 0) / 2
    dcg = (2**1 - 1) / math.log2(2) + (2**2 - 1) / math.log2(3)
    idcg = (2**2 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
    assert m["ndcg_at_10"] == round((dcg / idcg + 0.0) / 2, 4)
