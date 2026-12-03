"""sentence-transformers embedder - the real semantic path."""

from __future__ import annotations

import logging
import threading

import numpy as np

from app.embeddings.base import Embedder

logger = logging.getLogger(__name__)

# Models that were trained with an asymmetric query prefix retrieve noticeably
# worse without it, so apply the prefix the model card specifies.
_QUERY_PREFIXES = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-large-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "intfloat/e5-base-v2": "query: ",
    "intfloat/e5-small-v2": "query: ",
}
_DOCUMENT_PREFIXES = {
    "intfloat/e5-base-v2": "passage: ",
    "intfloat/e5-small-v2": "passage: ",
}

ENCODE_BATCH_SIZE = 32

# Guards the first construction of a model, which downloads weights.
_LOAD_LOCK = threading.Lock()


class SentenceTransformerEmbedder(Embedder):
    name = "sentence-transformers"
    semantic = True

    def __init__(self, model_id: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised via registry
            raise RuntimeError(
                "sentence-transformers is not installed. "
                "Install it with: pip install -r requirements-optional.txt"
            ) from exc

        self.model_id = model_id
        # First construction downloads weights; serialise it so concurrent
        # upload workers do not race on the same cache directory.
        with _LOAD_LOCK:
            logger.info("Loading embedding model %s (first run downloads weights)", model_id)
            self._model = SentenceTransformer(model_id)
        # sentence-transformers 6 renamed this; 3.x and 4.x only have the old
        # name. Ask for the new one first and fall back, so the same source
        # runs against whichever version the host resolved.
        get_dimension = getattr(
            self._model,
            "get_embedding_dimension",
            None,
        ) or self._model.get_sentence_embedding_dimension
        self.dimension = int(get_dimension())
        self._query_prefix = _QUERY_PREFIXES.get(model_id, "")
        self._document_prefix = _DOCUMENT_PREFIXES.get(model_id, "")

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        payload = [self._document_prefix + t for t in texts] if self._document_prefix else texts
        vectors = self._model.encode(
            payload,
            batch_size=ENCODE_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return self.normalize(vectors)

    def embed_query(self, text: str) -> np.ndarray:
        vectors = self._model.encode(
            [self._query_prefix + text],
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
        return self.normalize(vectors)[0]