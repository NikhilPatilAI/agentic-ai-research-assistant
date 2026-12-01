from langchain_core.documents import Document

from retrieval.chunker import semantic_chunk_documents


def test_semantic_chunk_documents_adds_metadata():
    docs = [Document(page_content="This is a test document. " * 50, metadata={"source": "test.txt"})]

    chunks = semantic_chunk_documents(docs, chunk_size=80, chunk_overlap=10)

    assert chunks
    assert chunks[0].metadata["source"] == "test.txt"
    assert "token_count" in chunks[0].metadata


def test_token_count_fallback_is_refused_in_strict_mode_and_warns_once(monkeypatch, caplog):
    import pytest

    import retrieval.chunker as chunker

    def unavailable(model):
        raise OSError("vocabulary download blocked")

    monkeypatch.setattr(chunker, "_encoder", unavailable)
    monkeypatch.setattr(chunker, "_fallback_in_use", False)
    with pytest.raises(chunker.TokenizerUnavailableError):
        chunker.count_tokens("hello world", strict=True)

    with caplog.at_level("WARNING", logger="retrieval.chunker"):
        assert chunker.count_tokens("hello, world") == 3  # hello , world
        assert chunker.count_tokens("again") == 1
    assert sum("approximate token count" in record.message for record in caplog.records) == 1
    with pytest.raises(chunker.TokenizerUnavailableError):
        chunker.count_tokens("still strict", strict=True)
