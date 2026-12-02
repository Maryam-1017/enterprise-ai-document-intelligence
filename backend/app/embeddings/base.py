"""Embedding provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Embedder(ABC):
    """Produces L2-normalised float32 vectors.

    Normalising inside the provider means cosine similarity is a plain dot
    product everywhere downstream, in Python and in SQL alike.
    """

    name: str = "base"
    model_id: str = ""
    dimension: int = 0
    semantic: bool = False  # False => lexical fallback, not a trained model

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return shape (len(texts), dimension), dtype float32, L2-normalised."""

    def embed_query(self, text: str) -> np.ndarray:
        """Return shape (dimension,). Override when a model needs a query prefix."""
        return self.embed_documents([text])[0]

    @staticmethod
    def normalize(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        # Zero vectors (empty or stopword-only text) stay zero rather than NaN;
        # they simply never match anything.
        np.divide(matrix, norms, out=matrix, where=norms > 0)
        return matrix.astype(np.float32, copy=False)

    def describe(self) -> dict[str, object]:
        return {
            "provider": self.name,
            "model": self.model_id,
            "dimension": self.dimension,
            "semantic": self.semantic,
        }


def to_bytes(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def from_bytes(raw: bytes | None, dimension: int) -> np.ndarray | None:
    if not raw:
        return None
    vector = np.frombuffer(raw, dtype=np.float32)
    if vector.size != dimension:
        return None
    return vector
