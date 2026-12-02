"""Interchangeable Chroma and persistent FAISS vector-store backends."""

from __future__ import annotations

import json
import os
import threading
import uuid
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document


class VectorStoreBackend(ABC):
    @abstractmethod
    def add_documents(self, texts: list[str], metadatas: list[dict] | None = None, ids: list[str] | None = None, embeddings=None, persist: bool = True) -> list[str]: ...

    @abstractmethod
    def delete_documents(self, ids: list[str] | None = None, where: dict | None = None) -> int: ...

    @abstractmethod
    def similarity_search_with_score(self, query: str, k: int = 5) -> list[tuple[Document, float]]: ...

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        return [document for document, _ in self.similarity_search_with_score(query, k)]

    @abstractmethod
    def search_ids(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Ranked (chunk id, cosine similarity) pairs."""

    @abstractmethod
    def get_records(self, ids: list[str]) -> list[dict]:
        """Records ({id, content, metadata}) in the order of ``ids``; unknown ids are skipped."""

    @abstractmethod
    def all_records(self) -> list[dict]:
        """Every record ({id, content, metadata}); used to build the BM25 index."""

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def persist(self) -> None: ...

    def health_check(self) -> dict:
        try:
            return {"status": "ready", "count": self.count()}
        except Exception as exc:
            return {"status": "unavailable", "count": 0, "detail": f"{type(exc).__name__}: {exc}"}


class FaissVectorStore(VectorStoreBackend):
    """Cosine retrieval using normalized vectors and ``IndexFlatIP``.

    Deletion is implemented as a deterministic rebuild because IndexFlatIP has
    no metadata-aware deletion. Records and their stable IDs live in JSON.
    """

    def __init__(self, persist_dir: str | Path, embeddings: Any):
        import faiss

        self.faiss = faiss
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.persist_dir / "index.faiss"
        self.records_path = self.persist_dir / "records.json"
        self.embeddings = embeddings
        self.records: list[dict] = []
        self._lock = threading.RLock()
        self.index = None
        self.load()

    def _encode_documents(self, texts: list[str]) -> np.ndarray:
        if hasattr(self.embeddings, "embed_documents"):
            values = self.embeddings.embed_documents(texts)
        else:
            values = self.embeddings(texts)
        matrix = np.asarray(values, dtype="float32")
        self.faiss.normalize_L2(matrix)
        return matrix

    def _encode_query(self, query: str) -> np.ndarray:
        if hasattr(self.embeddings, "embed_query"):
            value = self.embeddings.embed_query(query)
        else:
            value = self.embeddings([query])[0]
        matrix = np.asarray([value], dtype="float32")
        self.faiss.normalize_L2(matrix)
        return matrix

    def _rebuild(self) -> None:
        if not self.records:
            self.index = None
            return
        matrix = self._encode_documents([item["content"] for item in self.records])
        self.index = self.faiss.IndexFlatIP(matrix.shape[1])
        self.index.add(matrix)

    def add_documents(self, texts, metadatas=None, ids=None, embeddings=None, persist: bool = True) -> list[str]:
        if not texts:
            return []
        metadatas = metadatas or [{} for _ in texts]
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        if not (len(texts) == len(metadatas) == len(ids)):
            raise ValueError("texts, metadatas, and ids must have the same length")
        with self._lock:
            existing = {item["id"] for item in self.records}
            if existing.intersection(ids):
                raise ValueError("FAISS document IDs must be unique")
            self.records.extend(
                {"id": doc_id, "content": text, "metadata": metadata}
                for doc_id, text, metadata in zip(ids, texts, metadatas)
            )
            if embeddings is None:
                self._rebuild()
            else:
                # FAISS normalizes in place. Scale builds pass read-only mmap
                # slices, so materialize a writable C-contiguous batch first.
                matrix = np.array(embeddings, dtype="float32", copy=True, order="C")
                self.faiss.normalize_L2(matrix)
                if self.index is None:
                    self.index = self.faiss.IndexFlatIP(matrix.shape[1])
                if self.index.d != matrix.shape[1]:
                    raise ValueError("embedding dimensions do not match the FAISS index")
                self.index.add(matrix)
            if persist:
                self.persist()
        return ids

    def delete_documents(self, ids=None, where=None) -> int:
        ids = set(ids or [])
        before = len(self.records)
        with self._lock:
            self.records = [
                item for item in self.records
                if item["id"] not in ids
                and not (where and all(item.get("metadata", {}).get(k) == v for k, v in where.items()))
            ]
            removed = before - len(self.records)
            if removed:
                self._rebuild()
                self.persist()
        return removed

    def similarity_search_with_score(self, query: str, k: int = 5):
        with self._lock:
            if self.index is None or not self.records:
                return []
            scores, positions = self.index.search(self._encode_query(query), min(k, len(self.records)))
            return [
                (
                    Document(page_content=self.records[position]["content"], metadata=self.records[position]["metadata"]),
                    float(score),
                )
                for score, position in zip(scores[0], positions[0])
                if position >= 0
            ]

    def search_ids(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        with self._lock:
            if self.index is None or not self.records:
                return []
            scores, positions = self.index.search(self._encode_query(query), min(k, len(self.records)))
            return [(self.records[p]["id"], float(score)) for score, p in zip(scores[0], positions[0]) if p >= 0]

    def _by_id(self) -> dict:
        if getattr(self, "_id_map_size", -1) != len(self.records):
            self._id_map = {record["id"]: record for record in self.records}
            self._id_map_size = len(self.records)
        return self._id_map

    def get_records(self, ids: list[str]) -> list[dict]:
        with self._lock:
            by_id = self._by_id()
            return [by_id[item] for item in ids if item in by_id]

    def all_records(self) -> list[dict]:
        return list(self.records)

    def count(self) -> int:
        return len(self.records)

    def persist(self) -> None:
        tmp_records = self.records_path.with_suffix(".tmp")
        tmp_records.write_text(json.dumps(self.records, ensure_ascii=False), encoding="utf-8")
        tmp_records.replace(self.records_path)
        if self.index is not None:
            tmp_index = self.index_path.with_suffix(".tmp")
            self.faiss.write_index(self.index, str(tmp_index))
            tmp_index.replace(self.index_path)
        elif self.index_path.exists():
            self.index_path.unlink()

    def load(self) -> None:
        if self.records_path.exists():
            self.records = json.loads(self.records_path.read_text(encoding="utf-8"))
        if self.records and self.index_path.exists():
            self.index = self.faiss.read_index(str(self.index_path))
            if self.index.ntotal != len(self.records):
                self._rebuild()
                self.persist()
        elif self.records:
            self._rebuild()
            self.persist()


def chroma_hnsw_config(**overrides: Any) -> dict:
    """Explicit HNSW settings for Chroma.

    Library defaults changed between releases (search ef was 10 in chromadb 0.5.x
    and is 100 in 1.x), so every value is set here instead of being inherited.
    ``ef_search`` is the search beam width; ``max_neighbors`` is HNSW's M.
    """
    config = {
        "space": "cosine",
        "ef_construction": int(os.getenv("CHROMA_HNSW_EF_CONSTRUCTION", "100")),
        "max_neighbors": int(os.getenv("CHROMA_HNSW_M", "16")),
        "ef_search": int(os.getenv("CHROMA_HNSW_EF_SEARCH", "100")),
    }
    config.update({key: value for key, value in overrides.items() if value is not None})
    return config


def _chroma_embedding_adapter(embeddings: Any):
    """Wrap a LangChain-style or plain callable embedder for Chroma 1.x."""
    from chromadb.api.types import EmbeddingFunction

    class _Adapter(EmbeddingFunction):
        def __init__(self, inner: Any):
            self._inner = inner

        def __call__(self, input):
            texts = list(input)
            if hasattr(self._inner, "embed_documents"):
                return self._inner.embed_documents(texts)
            return self._inner(texts)

        def embed_query(self, input):
            return self.__call__(input)

    return _Adapter(embeddings)


class ChromaVectorStore(VectorStoreBackend):
    def __init__(
        self,
        persist_dir: str | Path,
        embeddings: Any,
        collection_name: str = "research_knowledge_base",
        hnsw: dict | None = None,
    ):
        import chromadb
        from chromadb.config import Settings

        self.client = chromadb.PersistentClient(path=str(persist_dir), settings=Settings(anonymized_telemetry=False))
        requested = hnsw or chroma_hnsw_config()
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=_chroma_embedding_adapter(embeddings),
            configuration={"hnsw": requested},
        )
        # Build-time values (space, ef_construction, M) are fixed once a collection
        # exists; the search beam can change at any time.
        if self.hnsw_config().get("ef_search") != requested["ef_search"]:
            self.set_ef_search(requested["ef_search"])

    def hnsw_config(self) -> dict:
        """The collection's effective HNSW configuration, as Chroma reports it."""
        return dict((self.collection.configuration or {}).get("hnsw") or {})

    def set_ef_search(self, ef_search: int) -> None:
        self.collection.modify(configuration={"hnsw": {"ef_search": int(ef_search)}})

    def add_documents(self, texts, metadatas=None, ids=None, embeddings=None, persist: bool = True) -> list[str]:
        del persist  # Chroma persists writes automatically.
        ids = ids or [str(uuid.uuid4()) for _ in texts]
        kwargs = {
            "documents": texts,
            "metadatas": metadatas or [{} for _ in texts],
            "ids": ids,
        }
        if embeddings is not None:
            kwargs["embeddings"] = np.asarray(embeddings, dtype="float32").tolist()
        self.collection.add(**kwargs)
        return ids

    def delete_documents(self, ids=None, where=None) -> int:
        before = self.count()
        self.collection.delete(ids=ids, where=where)
        return before - self.count()

    def similarity_search_with_score(self, query, k=5):
        if not self.count():
            return []
        result = self.collection.query(
            query_texts=[query], n_results=min(k, self.count()), include=["documents", "metadatas", "distances"]
        )
        return [
            (Document(page_content=text, metadata=meta or {}), float(1.0 - distance))
            for text, meta, distance in zip(result["documents"][0], result["metadatas"][0], result["distances"][0])
        ]

    def search_ids(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self.count():
            return []
        result = self.collection.query(query_texts=[query], n_results=min(k, self.count()), include=["distances"])
        return [(item, float(1.0 - distance)) for item, distance in zip(result["ids"][0], result["distances"][0])]

    def get_records(self, ids: list[str]) -> list[dict]:
        if not ids:
            return []
        data = self.collection.get(ids=list(ids), include=["documents", "metadatas"])
        found = {
            item: {"id": item, "content": text, "metadata": meta or {}}
            for item, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        }
        return [found[item] for item in ids if item in found]

    def all_records(self) -> list[dict]:
        data = self.collection.get(include=["documents", "metadatas"])
        return [
            {"id": item, "content": text, "metadata": meta or {}}
            for item, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def count(self) -> int:
        return self.collection.count()

    def persist(self) -> None:
        return None

    def close(self) -> None:
        """Release Chroma's shared native index handles (important on Windows)."""
        try:
            self.client._system.stop()
            from chromadb.api.client import SharedSystemClient

            SharedSystemClient.clear_system_cache()
        except Exception:
            return None


_backend: VectorStoreBackend | None = None
_backend_signature: tuple | None = None


def get_vector_store(embeddings=None, reset: bool = False) -> VectorStoreBackend:
    from retrieval.embeddings import get_embedding_function

    global _backend, _backend_signature
    name = os.getenv("VECTOR_BACKEND", "chroma").lower()
    signature = (name, os.getenv("CHROMA_PERSIST_DIR"), os.getenv("FAISS_PERSIST_DIR"), id(embeddings))
    if name not in {"chroma", "faiss"}:
        raise ValueError("VECTOR_BACKEND must be 'chroma' or 'faiss'")
    if _backend is not None and not reset and signature == _backend_signature:
        return _backend
    embeddings = embeddings or get_embedding_function()
    if name == "faiss":
        _backend = FaissVectorStore(os.getenv("FAISS_PERSIST_DIR", "./faiss_db"), embeddings)
    else:
        _backend = ChromaVectorStore(os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"), embeddings)
    _backend_signature = signature
    return _backend
