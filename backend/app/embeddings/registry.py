"""Embedder selection.

`EMBEDDING_PROVIDER=auto` (the default) prefers the real semantic model and
falls back to the built-in hashing embedder when sentence-transformers is not
installed. The fallback is logged loudly once, never silently.

Re-indexing rule: vectors from different models are not comparable. The model
id and dimension are stored on every chunk row, and the retriever ignores
chunks embedded by a different model, so switching models degrades recall
rather than returning nonsense. Re-index with `python -m scripts.reindex`.
"""

from __future__ import annotations

import logging
import threading

from app.config import get_settings
from app.embeddings.base import Embedder
from app.embeddings.hashing import HashingEmbedder

logger = logging.getLogger(__name__)
settings = get_settings()

_embedder: Embedder | None = None
_lock = threading.Lock()


def _build() -> Embedder:
    provider = settings.embedding_provider

    if provider == "hashing":
        logger.info("Embeddings: hashing fallback (explicitly configured).")
        return HashingEmbedder(dimension=settings.embedding_dim)

    if provider in ("auto", "sentence-transformers"):
        try:
            from app.embeddings.local import SentenceTransformerEmbedder

            embedder = SentenceTransformerEmbedder(settings.embedding_model)
            logger.info(
                "Embeddings: %s (dim=%d).", embedder.model_id, embedder.dimension
            )
            return embedder
        except Exception as exc:
            if provider == "sentence-transformers":
                raise RuntimeError(
                    f"EMBEDDING_PROVIDER=sentence-transformers but the model could not "
                    f"be loaded: {exc}"
                ) from exc
            logger.warning(
                "Embeddings: falling back to the built-in hashing embedder - "
                "lexical matching only, no paraphrase matching. Reason: %s. "
                "Install real embeddings with: pip install -r requirements-optional.txt",
                exc,
            )

    return HashingEmbedder(dimension=settings.embedding_dim)


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        with _lock:
            if _embedder is None:
                _embedder = _build()
    return _embedder


def reset_embedder() -> None:
    """Drop the cached embedder. Used by tests and by scripts/reindex.py."""
    global _embedder
    with _lock:
        _embedder = None
