"""
Semantic chunking strategy with overlap.
Uses token-aware splitting to preserve context boundaries.
"""

import functools
import logging
import re

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger("retrieval.chunker")
_fallback_in_use = False


class TokenizerUnavailableError(RuntimeError):
    """tiktoken could not load its vocabulary and an exact count was required."""


@functools.lru_cache(maxsize=4)
def _encoder(model: str):
    return tiktoken.encoding_for_model(model)


def count_tokens(text: str, model: str = "gpt-3.5-turbo", strict: bool = False) -> int:
    """Count tokens with tiktoken.

    tiktoken downloads its vocabulary on first use. If that fails, chunk boundaries computed
    with a fallback count differ from tiktoken's, so chunk IDs change. ``strict=True`` (used
    when building benchmark corpora) refuses to fall back. Otherwise the fallback is used,
    with one warning, and the download is not retried on every call.
    """
    global _fallback_in_use
    if not _fallback_in_use:
        try:
            return len(_encoder(model).encode(text))
        except Exception as exc:
            if strict:
                raise TokenizerUnavailableError(
                    f"tiktoken vocabulary for {model!r} is unavailable; chunks would not be reproducible"
                ) from exc
            _fallback_in_use = True
            logger.warning("tiktoken unavailable (%s); using an approximate token count", type(exc).__name__)
    elif strict:
        raise TokenizerUnavailableError(f"tiktoken vocabulary for {model!r} is unavailable")
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def semantic_chunk_documents(
    documents: list[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
    strict_tokenizer: bool = False,
) -> list[Document]:
    """
    Split documents into semantically coherent chunks.

    Strategy:
    - Primary split on paragraph boundaries
    - Secondary split on sentence boundaries
    - Overlap of 64 tokens to preserve cross-chunk context
    - Metadata enrichment: source, chunk_index, token_count
    """
    splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=functools.partial(count_tokens, strict=strict_tokenizer),
        is_separator_regex=False,
    )

    all_chunks = []
    for doc_idx, doc in enumerate(documents):
        chunks = splitter.split_documents([doc])
        for chunk_idx, chunk in enumerate(chunks):
            chunk.metadata.update(
                {
                    "chunk_index": chunk_idx,
                    "doc_index": doc_idx,
                    "token_count": count_tokens(chunk.page_content, strict=strict_tokenizer),
                    "source": doc.metadata.get("source", f"document_{doc_idx}"),
                }
            )
            all_chunks.append(chunk)

    return all_chunks
