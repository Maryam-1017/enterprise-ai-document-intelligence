"""Cross-encoder reranking - the real precision stage."""

from __future__ import annotations

import logging
import threading

from app.rag.vector_store import ScoredChunk
from app.reranking.base import Reranker

logger = logging.getLogger(__name__)

# Weights are downloaded on first construction; serialise it so concurrent
# requests do not race on the same cache directory.
_LOAD_LOCK = threading.Lock()

PREDICT_BATCH_SIZE = 16

# A cross-encoder reads the pair jointly, so a long chunk plus a long question
# can exceed the model's window. Truncating the chunk is better than letting
# the tokenizer silently drop the end: the opening of a chunk is where its
# topic sentence lives.
MAX_CHUNK_CHARS = 2000


class CrossEncoderReranker(Reranker):
    name = "cross-encoder"
    neural = True

    def __init__(self, model_id: str) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:  # pragma: no cover - exercised via registry
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it with: pip install -r requirements-optional.txt"
            ) from exc

        self.model_id = model_id
        with _LOAD_LOCK:
            logger.info("Loading reranker %s (first run downloads weights)", model_id)
            self._model = CrossEncoder(model_id, max_length=512)

    def rerank(self, query: str, chunks: list[ScoredChunk], *, top_k: int) -> list[ScoredChunk]:
        if not chunks:
            return []

        pairs = [(query, chunk.content[:MAX_CHUNK_CHARS]) for chunk in chunks]
        scores = self._model.predict(
            pairs, batch_size=PREDICT_BATCH_SIZE, show_progress_bar=False
        )

        for chunk, score in zip(chunks, scores):
            chunk.rerank_score = float(score)
            # The reranker is the last stage, so its verdict becomes `score`.
            # Note this is a logit, not a similarity: it is not bounded in
            # [0, 1] and is not comparable to a cosine score. The evidence
            # label in rag/engine.py accounts for that.
            chunk.score = float(score)

        return sorted(chunks, key=lambda c: -(c.rerank_score or 0.0))[:top_k]
