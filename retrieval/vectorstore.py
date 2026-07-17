"""
ChromaDB vector store setup, document ingestion, and semantic querying.
"""

import os
import uuid
from pathlib import Path

import chromadb
from chromadb.config import Settings
from langchain_core.documents import Document

from retrieval.chunker import semantic_chunk_documents
from retrieval.embeddings import get_embedding_function


def get_chroma_client():
    """Initialize persistent ChromaDB client."""
    return chromadb.PersistentClient(
        path=os.getenv("CHROMA_PERSIST_DIR", "./chroma_db"),
        settings=Settings(anonymized_telemetry=False),
    )


def get_or_create_collection(client, collection_name: str = "research_knowledge_base"):
    """Get existing or create new ChromaDB collection."""
    embedding_fn = get_embedding_function()
    return client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )


def _load_docx(path: str) -> list[Document]:
    from docx import Document as DocxDocument

    doc = DocxDocument(path)
    text = "\n".join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())
    return [Document(page_content=text, metadata={"source": path})]


def ingest_documents(file_paths: list[str]) -> int:
    """
    Ingest documents into ChromaDB.
    Supports: PDF, TXT, DOCX files.
    Returns number of chunks ingested.
    """
    from langchain_community.document_loaders import PyPDFLoader, TextLoader

    client = get_chroma_client()
    collection = get_or_create_collection(client)

    all_chunks = []
    for path in file_paths:
        suffix = Path(path).suffix.lower()
        if suffix == ".pdf":
            docs = PyPDFLoader(path).load()
        elif suffix == ".docx":
            docs = _load_docx(path)
        else:
            docs = TextLoader(path, encoding="utf-8").load()

        chunks = semantic_chunk_documents(docs)
        all_chunks.extend(chunks)

    if not all_chunks:
        return 0

    collection.add(
        documents=[chunk.page_content for chunk in all_chunks],
        metadatas=[chunk.metadata for chunk in all_chunks],
        ids=[str(uuid.uuid4()) for _ in all_chunks],
    )

    return len(all_chunks)


def query_vectorstore(query: str, n_results: int = 10) -> list[dict]:
    """
    Semantic search over ChromaDB collection.
    Returns top-N chunks before reranking.
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append(
            {
                "content": doc,
                "metadata": meta,
                "similarity_score": 1 - dist,
            }
        )

    return chunks


def query_keywordstore(query: str, n_results: int = 10) -> list[dict]:
    """Simple keyword fallback over stored Chroma documents."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    if collection.count() == 0:
        return []
    data = collection.get(include=["documents", "metadatas"])
    terms = {term.lower() for term in query.split() if len(term) > 2}
    scored = []
    for doc, meta in zip(data.get("documents", []), data.get("metadatas", [])):
        text = (doc or "").lower()
        score = sum(1 for term in terms if term in text)
        if score:
            scored.append(
                {
                    "content": doc,
                    "metadata": meta,
                    "similarity_score": min(1.0, score / max(len(terms), 1)),
                    "retrieval_mode": "keyword",
                }
            )
    scored.sort(key=lambda item: item["similarity_score"], reverse=True)
    return scored[:n_results]


def list_documents() -> list[dict]:
    root = Path("data/sample_documents")
    if not root.exists():
        return []
    return [
        {
            "name": path.name,
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "modified_at": path.stat().st_mtime,
        }
        for path in root.iterdir()
        if path.is_file() and path.name != ".gitkeep"
    ]


def collection_stats() -> dict:
    """Return lightweight ChromaDB collection statistics for readiness/ops views."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    chunk_count = collection.count()
    document_sources = set()
    if chunk_count:
        data = collection.get(include=["metadatas"])
        for metadata in data.get("metadatas", []):
            source = (metadata or {}).get("source")
            if source:
                document_sources.add(str(source))
    return {
        "collection_name": "research_knowledge_base",
        "chunk_count": chunk_count,
        "document_count": len(document_sources),
        "uploaded_file_count": len(list_documents()),
        "status": "ready" if chunk_count else "empty",
    }


def delete_document(filename: str) -> bool:
    root = Path("data/sample_documents").resolve()
    target = (root / Path(filename).name).resolve()
    if not str(target).startswith(str(root)) or not target.exists():
        return False
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    try:
        collection.delete(where={"source": str(target)})
        collection.delete(where={"source": str(target.relative_to(Path.cwd()))})
    except Exception:
        pass
    target.unlink()
    return True
