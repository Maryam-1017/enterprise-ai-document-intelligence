"""Combining vector and lexical result lists.

The hard part of hybrid search is that the two scores are not comparable.
Cosine similarity is bounded in [-1, 1]; BM25 is unbounded and its scale moves
with corpus size, document length and term rarity. Adding them, or normalising
them per query with min-max, makes the weighting depend on how many results
came back and how extreme the best one was - which is why naive hybrid search
so often ranks worse than either signal alone.

Reciprocal Rank Fusion sidesteps this by throwing the scores away and keeping
only the ranks:

    RRF(d) = Σ  1 / (k + rank_i(d))

Ranks are directly comparable across any scoring scheme, the result is stable
when one retriever returns garbage, and there is no per-query normalisation to
go wrong. k = 60 is the value from Cormack et al. (2009) and is what most
implementations use; it is large enough that the difference between rank 1 and
rank 2 does not swamp agreement further down the list.

`weighted_fusion` is provided for comparison in the evaluation harness, since
"RRF beats score fusion" is a claim worth testing rather than assuming.
"""

from __future__ import annotations

from app.rag.vector_store import ScoredChunk

RRF_K = 60


def _merge(primary: ScoredChunk, other: ScoredChunk) -> ScoredChunk:
    """Fold a duplicate hit's signals into the chunk already being kept."""
    if other.vector_score is not None:
        primary.vector_score = other.vector_score
    if other.lexical_score is not None:
        primary.lexical_score = other.lexical_score
    if other.vector_rank is not None:
        primary.vector_rank = other.vector_rank
    if other.lexical_rank is not None:
        primary.lexical_rank = other.lexical_rank
    return primary


def reciprocal_rank_fusion(
    vector_hits: list[ScoredChunk],
    lexical_hits: list[ScoredChunk],
    *,
    k: int = RRF_K,
    vector_weight: float = 1.0,
    lexical_weight: float = 1.0,
) -> list[ScoredChunk]:
    """Fuse two ranked lists into one, highest fused score first."""
    merged: dict[str, ScoredChunk] = {}
    scores: dict[str, float] = {}

    for rank, chunk in enumerate(vector_hits, start=1):
        chunk.vector_rank = rank
        merged[chunk.chunk_id] = chunk
        scores[chunk.chunk_id] = vector_weight / (k + rank)

    for rank, chunk in enumerate(lexical_hits, start=1):
        chunk.lexical_rank = rank
        contribution = lexical_weight / (k + rank)
        existing = merged.get(chunk.chunk_id)
        if existing is None:
            merged[chunk.chunk_id] = chunk
            scores[chunk.chunk_id] = contribution
        else:
            _merge(existing, chunk)
            scores[chunk.chunk_id] += contribution

    ordered = sorted(merged.values(), key=lambda c: -scores[c.chunk_id])
    for chunk in ordered:
        chunk.fused_score = scores[chunk.chunk_id]
        # `score` always carries the latest stage's verdict.
        chunk.score = chunk.fused_score
    return ordered


def _normalise(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high - low < 1e-12:
        # Every score identical: a flat 1.0 preserves the list's membership
        # without inventing an ordering that the scores do not support.
        return [1.0 for _ in values]
    return [(v - low) / (high - low) for v in values]


def weighted_fusion(
    vector_hits: list[ScoredChunk],
    lexical_hits: list[ScoredChunk],
    *,
    vector_weight: float = 0.5,
    lexical_weight: float = 0.5,
) -> list[ScoredChunk]:
    """Min-max normalise each list, then take a weighted sum.

    Kept as the comparison arm for the evaluation harness. Its weakness is
    structural: normalisation is per query, so the same chunk can score very
    differently depending on what else happened to be retrieved alongside it.
    """
    merged: dict[str, ScoredChunk] = {}
    scores: dict[str, float] = {}

    for hits, weight, is_vector in (
        (vector_hits, vector_weight, True),
        (lexical_hits, lexical_weight, False),
    ):
        normalised = _normalise([c.score for c in hits])
        for rank, (chunk, value) in enumerate(zip(hits, normalised), start=1):
            if is_vector:
                chunk.vector_rank = rank
            else:
                chunk.lexical_rank = rank
            existing = merged.get(chunk.chunk_id)
            if existing is None:
                merged[chunk.chunk_id] = chunk
                scores[chunk.chunk_id] = weight * value
            else:
                _merge(existing, chunk)
                scores[chunk.chunk_id] += weight * value

    ordered = sorted(merged.values(), key=lambda c: -scores[c.chunk_id])
    for chunk in ordered:
        chunk.fused_score = scores[chunk.chunk_id]
        chunk.score = chunk.fused_score
    return ordered


FUSION_STRATEGIES = {
    "rrf": reciprocal_rank_fusion,
    "weighted": weighted_fusion,
}
