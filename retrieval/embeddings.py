"""
Local HuggingFace embedding function for ChromaDB.
"""

import os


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
        embeddings = self._model().encode(input, normalize_embeddings=True)
        return embeddings.tolist()


def get_embedding_function():
    return SentenceTransformerEmbeddingFunction()
