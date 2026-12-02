"""Proximity reranker - a dependency-free precision stage.

This is NOT a trained relevance model and `neural` is False. It exists so the
reranking stage is exercisable, testable and measurable offline, and so the
evaluation harness has a cheap arm to compare the cross-encoder against.

What it adds over the retrieval stage is word order, which neither upstream
signal uses:

* BM25 is a bag of words. "notice period for directors" and "directors must
  give notice of the period" score identically.
* A bi-encoder blurs exact tokens entirely.

So this scores three things the retrieval stage cannot see:

1. **Phrase hits** - contiguous runs of query terms appearing verbatim. A
   2-word run beats two scattered matches; longer runs beat shorter ones.
2. **Proximity** - the tightest window of text containing the most query
   terms. Terms answering the same question tend to sit in one sentence.
3. **Coverage** - what fraction of the question's terms appear at all.

Its honest limit: it is still lexical. It cannot tell that "time off" answers
a question about "annual leave", and it cannot tell that a passage is about
the right policy but the wrong year. A cross-encoder does both. Treat this as
a better tie-breaker, not as a substitute - and check the measured numbers in
evaluation/results/ rather than taking that on trust.
"""

from __future__ import annotations

from app.rag.lexical import tokenize
from app.rag.vector_store import ScoredChunk
from app.reranking.base import Reranker

# Relative contribution of each signal. Phrase evidence is the strongest of the
# three because a verbatim run of query terms is rarely accidental.
PHRASE_WEIGHT = 1.0
PROXIMITY_WEIGHT = 0.6
COVERAGE_WEIGHT = 0.8

# Retrieval rank still carries real information, so reranking adjusts the
# existing order rather than discarding it.
RETRIEVAL_PRIOR_WEIGHT = 0.5

# Scanning the full text of every candidate is wasted work; the signal is
# concentrated near the start of a chunk.
MAX_SCAN_TOKENS = 600


def _longest_phrase_runs(query_terms: list[str], chunk_terms: list[str]) -> float:
    """Score contiguous runs of query terms that appear verbatim in the chunk.

    Each run of length n scores n^2, so one 3-term run (9) outranks three
    isolated matches (3). Normalised by the ideal of a single full-length run.
    """
    if not query_terms or not chunk_terms:
        return 0.0

    positions: dict[str, list[int]] = {}
    for index, term in enumerate(chunk_terms):
        positions.setdefault(term, []).append(index)

    total = 0
    start = 0
    while start < len(query_terms):
        best_run = 0
        for anchor in positions.get(query_terms[start], []):
            run = 0
            while (
                start + run < len(query_terms)
                and anchor + run < len(chunk_terms)
                and chunk_terms[anchor + run] == query_terms[start + run]
            ):
                run += 1
            best_run = max(best_run, run)
        if best_run >= 2:
            total += best_run * best_run
            start += best_run
        else:
            start += 1

    ideal = len(query_terms) ** 2
    return min(1.0, total / ideal) if ideal else 0.0


def _proximity(query_terms: set[str], chunk_terms: list[str]) -> float:
    """1.0 when all query terms sit adjacently, decaying as the window widens."""
    hits = [i for i, term in enumerate(chunk_terms) if term in query_terms]
    if len(hits) < 2:
        return 0.0

    distinct_target = len(query_terms)
    best = 0.0
    # Slide a window over the hit positions, tracking the tightest span that
    # covers the most distinct query terms.
    for i, start in enumerate(hits):
        seen: set[str] = set()
        for j in range(i, len(hits)):
            seen.add(chunk_terms[hits[j]])
            span = hits[j] - start + 1
            density = len(seen) / distinct_target
            tightness = len(seen) / span
            best = max(best, density * tightness)
            if len(seen) == distinct_target:
                break
    return min(1.0, best)


class LexicalReranker(Reranker):
    name = "lexical-proximity"
    model_id = "builtin-proximity-v1"
    neural = False

    def rerank(self, query: str, chunks: list[ScoredChunk], *, top_k: int) -> list[ScoredChunk]:
        if not chunks:
            return []

        query_terms = tokenize(query)
        query_set = set(query_terms)
        if not query_set:
            return chunks[:top_k]

        count = len(chunks)
        for rank, chunk in enumerate(chunks):
            chunk_terms = tokenize(chunk.content)[:MAX_SCAN_TOKENS]

            phrase = _longest_phrase_runs(query_terms, chunk_terms)
            proximity = _proximity(query_set, chunk_terms)
            coverage = len(query_set & set(chunk_terms)) / len(query_set)
            # Keep some of the upstream ordering: position 0 contributes 1.0,
            # the last candidate contributes ~0.
            prior = 1.0 - (rank / count)

            chunk.rerank_score = (
                PHRASE_WEIGHT * phrase
                + PROXIMITY_WEIGHT * proximity
                + COVERAGE_WEIGHT * coverage
                + RETRIEVAL_PRIOR_WEIGHT * prior
            )
            chunk.score = chunk.rerank_score

        return sorted(chunks, key=lambda c: -(c.rerank_score or 0.0))[:top_k]
