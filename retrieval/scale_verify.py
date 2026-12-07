"""Programmatic evidence gate for the 50K indexing claim."""

from __future__ import annotations

import json
import os
from pathlib import Path


def verify_scale_claim(results_dir: Path, minimum_chunks: int = 50_000) -> dict:
    root = results_dir.parent
    corpus_dir = root / "corpus"
    index_root = root / "indexes"
    manifest = json.loads((corpus_dir / "corpus_manifest.json").read_text(encoding="utf-8"))
    unique_chunks = int(manifest["unique_chunks"])
    full_count = unique_chunks
    import chromadb
    import faiss

    chroma_client = chromadb.PersistentClient(path=str(index_root / f"chroma_{full_count}"))
    chroma_collection = chroma_client.get_collection("research_knowledge_base")
    chroma_count = chroma_collection.count()
    faiss_index = faiss.read_index(str(index_root / f"faiss_{full_count}" / "index.faiss"))
    faiss_records = json.loads((index_root / f"faiss_{full_count}" / "records.json").read_text(encoding="utf-8"))
    sample = chroma_collection.get(ids=[faiss_records[0]["id"]], include=["documents", "metadatas"])
    required_files = [
        results_dir / "vector_benchmark.json",
        results_dir / "vector_benchmark.csv",
        results_dir / "retrieval_quality.json",
        results_dir / "retrieval_quality.csv",
        results_dir / "corpus_manifest.json",
    ]
    evidence = {
        "minimum_chunks": minimum_chunks,
        "unique_chunks": unique_chunks,
        "chroma_count": chroma_count,
        "faiss_count": int(faiss_index.ntotal),
        "faiss_record_count": len(faiss_records),
        "sample_chunk_id": faiss_records[0]["id"],
        "sample_metadata_matches": bool(sample["ids"]) and sample["metadatas"][0] == faiss_records[0]["metadata"],
        "benchmark_files_exist": all(path.exists() for path in required_files),
    }
    sample_query = str(faiss_records[0]["metadata"].get("title") or "Wikipedia")
    application_results = {}
    from retrieval.backends import get_vector_store
    from retrieval.vectorstore import query_vectorstore

    for backend_name in ("chroma", "faiss"):
        os.environ["VECTOR_BACKEND"] = backend_name
        if backend_name == "chroma":
            os.environ["CHROMA_PERSIST_DIR"] = str(index_root / f"chroma_{full_count}")
        else:
            os.environ["FAISS_PERSIST_DIR"] = str(index_root / f"faiss_{full_count}")
        get_vector_store(reset=True)
        retrieved = query_vectorstore(sample_query, n_results=5)
        application_results[backend_name] = {
            "returned": len(retrieved),
            "real_corpus_metadata": bool(retrieved)
            and retrieved[0]["metadata"].get("dataset_name") == manifest["dataset_name"],
        }
    evidence["application_retrieval"] = application_results
    evidence["defensible"] = all(
        [
            unique_chunks >= minimum_chunks,
            chroma_count >= minimum_chunks,
            int(faiss_index.ntotal) >= minimum_chunks,
            len(faiss_records) == int(faiss_index.ntotal),
            evidence["sample_metadata_matches"],
            evidence["benchmark_files_exist"],
            all(item["real_corpus_metadata"] for item in application_results.values()),
        ]
    )
    (results_dir / "claim_verification.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    return evidence
