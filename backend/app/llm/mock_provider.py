"""Extractive fallback provider - no API key, no network, fully deterministic.

This is not a language model and does not pretend to be one. It scores the
sentences of the retrieved context against the question and stitches the best
ones into an answer, keeping each sentence's source marker intact.

That makes it useful well beyond "something runs offline":

* Every sentence it emits is copied verbatim from a retrieved chunk, so the
  answer is grounded by construction. It is a floor for faithfulness that a
  generative provider has to beat.
* It is deterministic, so retrieval tests assert on real output instead of
  mocking the LLM away. A retrieval regression shows up as a changed answer.
* It never invents a citation, which makes it a clean control arm when
  comparing retrieval strategies in evaluation/.

Its obvious limit: it cannot synthesise, compare or rephrase. Set an API key
to get real generation.
"""

from __future__ import annotations

import re
import time
from collections import Counter

from app.llm.base import LLMProvider, LLMResponse

# Split on sentence enders OR line breaks. Tabular text - CSV rows, tables,
# bullet lists - has no terminal punctuation, so a sentence-only rule treats a
# whole chunk as one enormous "sentence". That sentence then scores terribly
# (its keyword set is huge, so query-term density is tiny) and the provider
# answers from prose elsewhere instead of the row that actually holds the fact.
# Blank lines, not every newline. Tabular text - CSV rows, tables, bullet
# lists - has no terminal punctuation, so a sentence-only rule treats a whole
# chunk as one enormous "sentence" that scores terribly and never gets picked.
# Splitting on *single* newlines is worse still: PDF extraction hard-wraps
# prose mid-sentence, so it cuts real sentences in half and loses the half
# holding the number. Measured on the sample corpus, single-newline splitting
# dropped answer correctness from 0.811 to 0.623.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n\s*\n")
_WORD_RE = re.compile(r"[a-z0-9]+")
_MARKER_RE = re.compile(r"\[(\d+)\]")

_STOPWORDS = frozenset(
    """
    a an and are as at be by do does for from has have how in is it its of on or our that the
    their there these they this to was were what when where which who why will with would you your
    """.split()
)

MAX_SENTENCES = 5
# A sentence scoring below this fraction of the best match is dropped.
RELATIVE_SCORE_FLOOR = 0.55
MIN_SENTENCE_CHARS = 30
NO_ANSWER = (
    "I could not find information about that in the documents available to you. "
    "Try rephrasing the question, or upload a document that covers it."
)


def _keywords(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall(text.lower()) if w not in _STOPWORDS and len(w) > 2}


class MockLLMProvider(LLMProvider):
    name = "extractive"
    model = "builtin-extractive-v1"
    hosted = False

    def complete(
        self,
        *,
        system: str,
        user: str,
        context_blocks: list[str],
        history: list[tuple[str, str]] | None = None,
    ) -> LLMResponse:
        # `history` is deliberately unused: this provider scores term overlap,
        # so earlier turns would dilute the current question's terms rather
        # than disambiguate them.
        started = time.perf_counter()
        query_terms = _keywords(user)

        scored: list[tuple[float, int, str, str]] = []
        for block in context_blocks:
            # build_context_blocks() puts "[n] Title (pages) - section: X" on the
            # first line and the chunk text below. Split on that newline rather
            # than just past the marker: the header has no sentence terminator,
            # so otherwise it fuses onto the first real sentence and is quoted
            # back as if it were document content.
            header, _, body = block.partition("\n")
            marker_match = _MARKER_RE.search(header)
            marker = marker_match.group(1) if marker_match else ""
            if not body:
                body = block[marker_match.end() :] if marker_match else block

            for sentence in _SENTENCE_SPLIT_RE.split(body):
                sentence = " ".join(sentence.split())
                if len(sentence) < MIN_SENTENCE_CHARS:
                    continue
                terms = _keywords(sentence)
                if not terms:
                    continue
                overlap = query_terms & terms
                if not overlap:
                    continue
                # Coverage of the question, damped by sentence length so a long
                # paragraph does not win purely by containing more words.
                coverage = len(overlap) / max(1, len(query_terms))
                density = len(overlap) / (len(terms) ** 0.5)
                scored.append((coverage * 2 + density, len(scored), sentence, marker))

        if not scored:
            return LLMResponse(
                text=NO_ANSWER,
                provider=self.name,
                model=self.model,
                prompt_tokens=sum(len(b) for b in context_blocks) // 4,
                completion_tokens=len(NO_ANSWER) // 4,
                latency_ms=int((time.perf_counter() - started) * 1000),
                grounded=True,
            )

        scored.sort(key=lambda row: (-row[0], row[1]))

        # Keep only sentences close to the best match. Without this the answer
        # is padded out to MAX_SENTENCES with whatever shared one stray word,
        # which reads as if the document says things it does not address.
        floor = scored[0][0] * RELATIVE_SCORE_FLOOR

        chosen: list[tuple[int, str, str]] = []
        seen: Counter[str] = Counter()
        for score, order, sentence, marker in scored:
            if score < floor:
                break
            fingerprint = " ".join(sorted(_keywords(sentence)))[:120]
            if seen[fingerprint]:
                continue
            seen[fingerprint] += 1
            chosen.append((order, sentence, marker))
            if len(chosen) >= MAX_SENTENCES:
                break

        # Restore reading order so the answer follows the source documents.
        chosen.sort(key=lambda row: row[0])
        lines = [f"{sentence} [{marker}]" if marker else sentence for _, sentence, marker in chosen]

        answer = (
            "Based on the documents retrieved for this question:\n\n"
            + "\n\n".join(f"- {line}" for line in lines)
        )
        return LLMResponse(
            text=answer,
            provider=self.name,
            model=self.model,
            prompt_tokens=sum(len(b) for b in context_blocks) // 4,
            completion_tokens=len(answer) // 4,
            latency_ms=int((time.perf_counter() - started) * 1000),
            grounded=True,
        )
