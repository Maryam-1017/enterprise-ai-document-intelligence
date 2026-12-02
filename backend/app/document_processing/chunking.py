"""Cleaning and chunking.

Chunk boundaries decide retrieval quality more than almost anything else in a
RAG system, so the strategy here is deliberate:

1. Split on paragraphs, never mid-sentence, so a retrieved chunk always reads
   as coherent prose.
2. Carry a sentence-aligned overlap between neighbours, so a fact that straddles
   a boundary is complete in at least one chunk.
3. Track the page span of every chunk, because the page number is what makes a
   citation checkable.
4. Track the nearest preceding heading, which gives the LLM a sense of where in
   the document the text sits.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.config import get_settings
from app.document_processing.extractors import Page

settings = get_settings()

# Average English token is ~4 characters. Good enough for budgeting chunk size;
# exact token counts would tie chunking to one model's tokenizer.
CHARS_PER_TOKEN = 4

_HEADING_RE = re.compile(
    r"""^(?:
        \#{1,6}\s+.+                     # markdown: ## Termination
      | [A-Z][A-Z0-9\ \-/&,.()]{4,80}    # all caps: ARTICLE 4 TERMINATION
      | \d+(?:\.\d+)*\.?\s+\S.*          # numbered: 4., 3.2, 3.2.1 Notice Period
      | (?:ARTICLE|SECTION|CLAUSE|SCHEDULE|APPENDIX|EXHIBIT)\b.*
    )$""",
    re.IGNORECASE | re.VERBOSE,
)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"(\w)-\n(\w)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_ARTIFACT_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+|-\s*\d+\s*-)\s*$",
    re.IGNORECASE,
)


@dataclass(slots=True)
class Chunk:
    index: int
    content: str
    page_start: int
    page_end: int
    section: str = ""

    @property
    def token_estimate(self) -> int:
        return max(1, len(self.content) // CHARS_PER_TOKEN)


def clean_text(text: str) -> str:
    """Normalise extracted text without destroying structure."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    # PDF extraction splits hyphenated words across lines: "agree-\nment".
    text = _HYPHEN_BREAK_RE.sub(r"\1\2", text)
    text = text.replace("­", "")  # soft hyphen
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl")  # ligatures

    lines = [
        line.rstrip()
        for line in text.split("\n")
        if not _PAGE_ARTIFACT_RE.match(line)  # drop running page numbers
    ]
    text = "\n".join(lines)
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def is_heading(line: str) -> bool:
    stripped = line.strip()
    if not (3 < len(stripped) <= 120):
        return False
    if stripped.endswith((".", ",", ";")) and not stripped.startswith("#"):
        return False
    return bool(_HEADING_RE.match(stripped))


@dataclass(slots=True)
class _Block:
    text: str
    page: int
    section: str


def _blocks_from_pages(pages: list[Page]) -> list[_Block]:
    """Flatten pages into paragraph blocks, each tagged with page and section."""
    blocks: list[_Block] = []
    current_section = ""
    for page in pages:
        cleaned = clean_text(page.text)
        if not cleaned:
            continue
        for paragraph in cleaned.split("\n\n"):
            para = paragraph.strip()
            if not para:
                continue
            first_line = para.split("\n", 1)[0]
            if is_heading(first_line):
                current_section = first_line.lstrip("# ").strip()
            blocks.append(_Block(text=para, page=page.number, section=current_section))
    return blocks


def _overlap_tail(text: str, overlap_chars: int) -> str:
    """Last whole sentences of `text`, never exceeding `overlap_chars`.

    The character cap is not cosmetic. Text with no sentence punctuation - CSV
    rows, tables, bullet lists - splits into a single enormous "sentence", and
    a sentence-only rule would then carry the entire previous chunk forward as
    overlap. That duplicated whole chunks: 2.5x the source text across the
    index, five near-identical citations for one answer, and embedding spend
    on the same content over and over.
    """
    if overlap_chars <= 0 or not text:
        return ""
    sentences = _SENTENCE_END_RE.split(text)
    tail: list[str] = []
    size = 0
    for sentence in reversed(sentences):
        sentence = sentence.strip()
        if not sentence:
            continue
        if size + len(sentence) > overlap_chars:
            if tail:
                break
            # One sentence alone exceeds the budget. Take its tail by
            # characters rather than duplicating the whole chunk, preferring a
            # word boundary so the carried text stays readable.
            excerpt = sentence[-overlap_chars:]
            _, separator, remainder = excerpt.partition(" ")
            return remainder if separator and remainder else excerpt
        tail.insert(0, sentence)
        size += len(sentence) + 1
    return " ".join(tail)


def _split_oversized(block: _Block, max_chars: int) -> list[_Block]:
    """Break a single paragraph larger than one chunk, on sentence boundaries."""
    if len(block.text) <= max_chars:
        return [block]

    out: list[_Block] = []
    buffer: list[str] = []
    size = 0
    for sentence in _SENTENCE_END_RE.split(block.text):
        sentence = sentence.strip()
        if not sentence:
            continue
        # A single sentence longer than a whole chunk (tables, long clauses):
        # hard-wrap it, since there is no smaller natural boundary left.
        if len(sentence) > max_chars:
            if buffer:
                out.append(_Block(" ".join(buffer), block.page, block.section))
                buffer, size = [], 0
            for start in range(0, len(sentence), max_chars):
                out.append(_Block(sentence[start : start + max_chars], block.page, block.section))
            continue
        if size + len(sentence) > max_chars and buffer:
            out.append(_Block(" ".join(buffer), block.page, block.section))
            buffer, size = [], 0
        buffer.append(sentence)
        size += len(sentence) + 1
    if buffer:
        out.append(_Block(" ".join(buffer), block.page, block.section))
    return out


def chunk_pages(
    pages: list[Page],
    *,
    target_tokens: int | None = None,
    overlap_tokens: int | None = None,
) -> list[Chunk]:
    """Turn extracted pages into overlapping, page-aware chunks."""
    target_tokens = target_tokens or settings.chunk_target_tokens
    overlap_tokens = overlap_tokens if overlap_tokens is not None else settings.chunk_overlap_tokens
    max_chars = max(200, target_tokens * CHARS_PER_TOKEN)
    overlap_chars = max(0, min(overlap_tokens, target_tokens // 2) * CHARS_PER_TOKEN)

    blocks: list[_Block] = []
    for block in _blocks_from_pages(pages):
        blocks.extend(_split_oversized(block, max_chars))
    if not blocks:
        return []

    chunks: list[Chunk] = []
    buffer: list[str] = []
    size = 0
    page_start = blocks[0].page
    page_end = blocks[0].page
    section = blocks[0].section

    def flush() -> None:
        nonlocal buffer, size, page_start, page_end, section
        if not buffer:
            return
        content = "\n\n".join(buffer).strip()
        if content:
            chunks.append(
                Chunk(
                    index=len(chunks),
                    content=content,
                    page_start=page_start,
                    page_end=page_end,
                    section=section,
                )
            )
        buffer, size = [], 0

    for block in blocks:
        if size + len(block.text) > max_chars and buffer:
            carried = _overlap_tail("\n\n".join(buffer), overlap_chars)
            last_page = page_end
            flush()
            if carried:
                buffer, size = [carried], len(carried)
                page_start = last_page
            else:
                page_start = block.page
            section = block.section
        if not buffer:
            page_start = block.page
            section = block.section
        buffer.append(block.text)
        size += len(block.text) + 2
        page_end = block.page

    flush()
    return chunks


def chunk_text(text: str, **kwargs) -> list[Chunk]:
    """Convenience wrapper for flat text with no pagination."""
    return chunk_pages([Page(number=1, text=text)], **kwargs)
