"""Prompt construction and the citation contract.

The grounding rules live here, in one place, so every provider answers under
identical instructions and provider choice is not an answer-quality variable.
"""

from __future__ import annotations

from app.rag.vector_store import ScoredChunk

SYSTEM_PROMPT = """\
You answer questions about an organization's internal documents.

Rules, in priority order:

1. Use ONLY the provided context. You have no other knowledge of this \
organization. Never fill a gap from general knowledge or from what seems likely.
2. Cite every factual claim with the bracketed number of the source it came \
from, like [1] or [2][3]. A sentence stating a fact with no citation is an error.
3. If the context does not contain the answer, say so plainly and name what is \
missing. A clear "the documents do not cover this" is a correct answer; a \
plausible guess is not.
4. If sources disagree, report the disagreement and cite each side rather than \
silently picking one.
5. Quote exact figures, dates, names and amounts as they appear. Do not round, \
convert or normalise them.
6. Answer in the question's language, concisely, and structure multi-part \
answers with short bullets.
"""


def format_context_block(index: int, chunk: ScoredChunk) -> str:
    """Render one retrieved chunk with the marker the model must cite."""
    pages = (
        f"page {chunk.page_start}"
        if chunk.page_start == chunk.page_end
        else f"pages {chunk.page_start}-{chunk.page_end}"
    )
    header = f"[{index}] {chunk.document_title} ({pages})"
    if chunk.section:
        header += f" - section: {chunk.section}"
    return f"{header}\n{chunk.content}"


def build_context_blocks(chunks: list[ScoredChunk]) -> list[str]:
    return [format_context_block(i, chunk) for i, chunk in enumerate(chunks, start=1)]


def build_history_preamble(history: list[tuple[str, str]], *, max_turns: int = 6) -> str:
    """Render recent turns so follow-up questions resolve their referents.

    Only the tail is kept: older turns add tokens and cost without helping, and
    they drag the retrieval query off-topic when used for rewriting.
    """
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = [f"{'User' if role == 'user' else 'Assistant'}: {content}" for role, content in recent]
    return "Earlier in this conversation:\n" + "\n".join(lines) + "\n\n"


def build_user_message(question: str, history: list[tuple[str, str]] | None = None) -> str:
    return f"{build_history_preamble(history or [])}{question}"
