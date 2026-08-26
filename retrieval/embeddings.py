"""
Local HuggingFace embedding function for ChromaDB.
"""

import os

from evaluation.call_counter import external_calls


class SentenceTransformerEmbeddingFunction:
    """Chroma-compatible embedding function backed by sentence-transformers."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.model = None

    def _model(self):
        if self.model is None:
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(self.model_name)
        return self.model

    def __call__(self, input: list[str]) -> list[list[float]]:
        external_calls.increment("embedding")
        embeddings = self._model().encode(input, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self(texts)

    def embed_query(self, text: str) -> list[float]:
        return self([text])[0]


_embedding_function = None


def get_embedding_function():
    global _embedding_function
    if _embedding_function is None:
        _embedding_function = SentenceTransformerEmbeddingFunction()
    return _embedding_function
