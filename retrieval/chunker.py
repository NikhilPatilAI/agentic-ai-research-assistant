"""
Semantic chunking strategy with overlap.
Uses token-aware splitting to preserve context boundaries.
"""

import tiktoken
import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    """Count tokens using tiktoken for accurate chunk sizing."""
    try:
        enc = tiktoken.encoding_for_model(model)
        return len(enc.encode(text))
    except Exception:
        # Hermetic fallback for first boot/CI where tiktoken's BPE asset is not cached.
        return max(1, len(re.findall(r"\w+|[^\w\s]", text)))


def semantic_chunk_documents(
    documents: list[Document],
    chunk_size: int = 512,
    chunk_overlap: int = 64,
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
        length_function=count_tokens,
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
                    "token_count": count_tokens(chunk.page_content),
                    "source": doc.metadata.get("source", f"document_{doc_idx}"),
                }
            )
            all_chunks.append(chunk)

    return all_chunks
