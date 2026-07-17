from langchain_core.documents import Document

from retrieval.chunker import semantic_chunk_documents


def test_semantic_chunk_documents_adds_metadata():
    docs = [Document(page_content="This is a test document. " * 50, metadata={"source": "test.txt"})]

    chunks = semantic_chunk_documents(docs, chunk_size=80, chunk_overlap=10)

    assert chunks
    assert chunks[0].metadata["source"] == "test.txt"
    assert "token_count" in chunks[0].metadata
