"""Reranker selection.

`RERANK_PROVIDER=auto` uses the built-in proximity reranker. That is a latency
decision, not a quality one - the cross-encoder ranks better and is the right
choice when you can afford it.

On the sample corpus (32 chunks, 53 answerable questions, MiniLM embeddings):

    arm                          MRR     P@1     p50 latency
    hybrid, no rerank            0.925   0.849      25 ms
    hybrid + proximity rerank    0.962   0.925      24 ms
    hybrid + cross-encoder       0.981   0.962    2052 ms

The cross-encoder wins on every quality metric and costs roughly 85x the
latency on CPU. Two seconds added to every question is a real product cost, so
`auto` takes the cheap option and leaves the better one one environment
variable away: `RERANK_PROVIDER=cross-encoder`. On a GPU that latency largely
disappears and the cross-encoder is the default worth having.

A note on how this conclusion was reached, because it changed twice. An
earlier run had the cross-encoder *losing* to the proximity heuristic. That
was an artifact of a chunking bug: text without sentence punctuation carried
its entire previous chunk forward as overlap, so the index was full of
near-identical chunks. Deduplicating them reversed the result. Measurements
are only as good as the pipeline underneath them.
"""

from __future__ import annotations

import logging
import threading

from app.config import get_settings
from app.reranking.base import NoopReranker, Reranker

logger = logging.getLogger(__name__)
settings = get_settings()

_reranker: Reranker | None = None
_lock = threading.Lock()


def build_reranker(provider: str | None = None, model_id: str | None = None) -> Reranker:
    """Construct a reranker without touching the cached singleton.

    The evaluation harness uses this to hold several arms at once.
    """
    choice = provider or settings.rerank_provider
    model = model_id or settings.rerank_model

    if choice == "none":
        return NoopReranker()

    if choice in ("auto", "lexical"):
        from app.reranking.lexical import LexicalReranker

        if choice == "auto":
            logger.info(
                "Reranker: proximity heuristic. The cross-encoder ranks better "
                "(MRR 0.981 vs 0.962) but is ~85x slower on CPU; set "
                "RERANK_PROVIDER=cross-encoder to use it."
            )
        else:
            logger.info("Reranker: proximity heuristic (explicitly configured).")
        return LexicalReranker()

    if choice == "cross-encoder":
        try:
            from app.reranking.cross_encoder import CrossEncoderReranker

            reranker = CrossEncoderReranker(model)
            logger.info("Reranker: cross-encoder %s.", reranker.model_id)
            return reranker
        except Exception as exc:
            raise RuntimeError(
                f"RERANK_PROVIDER=cross-encoder but the model could not be loaded: {exc}"
            ) from exc

    logger.warning("Unknown RERANK_PROVIDER=%r; running without reranking.", choice)
    return NoopReranker()


def get_reranker() -> Reranker:
    global _reranker
    if _reranker is None:
        with _lock:
            if _reranker is None:
                _reranker = build_reranker()
    return _reranker


def reset_reranker() -> None:
    """Drop the cached reranker. Used by tests and the evaluation harness."""
    global _reranker
    with _lock:
        _reranker = None
