"""Compatibility facade over selectable Chroma and FAISS backends."""

from __future__ import annotations

import os
from pathlib import Path

from langchain_core.documents import Document

from retrieval.backends import ChromaVectorStore, FaissVectorStore, get_vector_store
from retrieval.chunker import semantic_chunk_documents


def _load_docx(path: str) -> list[Document]:
    from docx import Document as DocxDocument

    document = DocxDocument(path)
    text = "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())
    return [Document(page_content=text, metadata={"source": path})]


def _load_pdf(path: str) -> list[Document]:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return [
        Document(page_content=page.extract_text() or "", metadata={"source": path, "page": index})
        for index, page in enumerate(reader.pages)
    ]


def _load_documents(path: str) -> list[Document]:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    text = Path(path).read_text(encoding="utf-8")
    return [Document(page_content=text, metadata={"source": path})]


def ingest_documents(file_paths: list[str]) -> int:
    chunks = []
    for path in file_paths:
        chunks.extend(semantic_chunk_documents(_load_documents(path)))
    if not chunks:
        return 0
    get_vector_store().add_documents(
        [chunk.page_content for chunk in chunks],
        [chunk.metadata for chunk in chunks],
    )
    return len(chunks)


def query_vectorstore(query: str, n_results: int = 10) -> list[dict]:
    return [
        {
            "content": document.page_content,
            "metadata": document.metadata,
            "similarity_score": score,
            "retrieval_mode": os.getenv("VECTOR_BACKEND", "chroma").lower(),
        }
        for document, score in get_vector_store().similarity_search_with_score(query, n_results)
    ]


def _all_records() -> list[dict]:
    backend = get_vector_store()
    if isinstance(backend, FaissVectorStore):
        return list(backend.records)
    if isinstance(backend, ChromaVectorStore):
        data = backend.collection.get(include=["documents", "metadatas"])
        return [
            {"content": text, "metadata": metadata or {}}
            for text, metadata in zip(data.get("documents", []), data.get("metadatas", []))
        ]
    return []


def query_keywordstore(query: str, n_results: int = 10) -> list[dict]:
    terms = {term.casefold() for term in query.split() if len(term) > 2}
    scored = []
    for item in _all_records():
        matches = sum(term in item["content"].casefold() for term in terms)
        if matches:
            scored.append(
                {
                    **item,
                    "similarity_score": min(1.0, matches / max(len(terms), 1)),
                    "retrieval_mode": "keyword",
                }
            )
    return sorted(scored, key=lambda item: item["similarity_score"], reverse=True)[:n_results]


def list_documents() -> list[dict]:
    root = Path("data/sample_documents")
    if not root.exists():
        return []
    return [
        {"name": path.name, "path": str(path), "size_bytes": path.stat().st_size, "modified_at": path.stat().st_mtime}
        for path in root.iterdir()
        if path.is_file() and path.name != ".gitkeep"
    ]


def collection_stats() -> dict:
    backend = get_vector_store()
    sources = {str(item.get("metadata", {}).get("source")) for item in _all_records() if item.get("metadata", {}).get("source")}
    return {
        "backend": os.getenv("VECTOR_BACKEND", "chroma").lower(),
        "collection_name": "research_knowledge_base",
        "chunk_count": backend.count(),
        "document_count": len(sources),
        "uploaded_file_count": len(list_documents()),
        "status": "ready" if backend.count() else "empty",
    }


def delete_document(filename: str) -> bool:
    root = Path("data/sample_documents").resolve()
    target = (root / Path(filename).name).resolve()
    if target.parent != root or not target.exists():
        return False
    backend = get_vector_store()
    for source in (str(target), str(target.relative_to(Path.cwd()))):
        backend.delete_documents(where={"source": source})
    target.unlink()
    return True


def get_chroma_client():
    backend = get_vector_store()
    if not isinstance(backend, ChromaVectorStore):
        raise RuntimeError("The configured vector backend is not Chroma")
    return backend.client


def get_or_create_collection(client=None, collection_name="research_knowledge_base"):
    del client, collection_name
    backend = get_vector_store()
    if not isinstance(backend, ChromaVectorStore):
        raise RuntimeError("The configured vector backend is not Chroma")
    return backend.collection
