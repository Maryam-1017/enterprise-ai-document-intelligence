"""Cleaning, chunking and the extraction pipeline."""

from __future__ import annotations

from app.document_processing.chunking import (
    CHARS_PER_TOKEN,
    chunk_pages,
    chunk_text,
    clean_text,
    is_heading,
)
from app.document_processing.extractors import Page, extract


class TestCleaning:
    def test_rejoins_hyphenated_line_breaks(self):
        assert "agreement" in clean_text("This agree-\nment is binding.")

    def test_strips_running_page_numbers(self):
        cleaned = clean_text("Real content here.\nPage 3 of 12\nMore real content.")
        assert "Page 3 of 12" not in cleaned
        assert "Real content here." in cleaned
        assert "More real content." in cleaned

    def test_collapses_excess_whitespace(self):
        assert clean_text("a    b\n\n\n\nc") == "a b\n\nc"

    def test_normalises_ligatures(self):
        assert clean_text("The ﬁnal ofﬂine report") == "The final offline report"

    def test_removes_control_characters(self):
        assert clean_text("clean\x00text\x07here") == "cleantexthere"

    def test_empty_input(self):
        assert clean_text("") == ""
        assert clean_text("   \n\n  ") == ""


class TestHeadingDetection:
    def test_recognises_headings(self):
        assert is_heading("## Termination Clause")
        assert is_heading("ARTICLE 4 TERMINATION")
        assert is_heading("3.2 Notice Period")

    def test_rejects_prose(self):
        assert not is_heading("The notice period shall be thirty days from the date of notice.")
        assert not is_heading("a")


class TestChunking:
    def test_short_document_is_one_chunk(self):
        chunks = chunk_text("A short policy statement about annual leave entitlements.")
        assert len(chunks) == 1
        assert chunks[0].page_start == chunks[0].page_end == 1

    def test_respects_target_size(self):
        text = "\n\n".join(f"Paragraph number {i} with enough words to matter here." for i in range(80))
        chunks = chunk_text(text, target_tokens=100, overlap_tokens=0)
        assert len(chunks) > 1
        limit = 100 * CHARS_PER_TOKEN
        # Allow one paragraph of slack: a chunk closes when the NEXT paragraph
        # would overflow, so the last one can cross the line slightly.
        assert all(len(c.content) <= limit * 1.5 for c in chunks)

    def test_chunks_are_indexed_contiguously(self):
        text = "\n\n".join(f"Paragraph {i} of the document body text." for i in range(60))
        chunks = chunk_text(text, target_tokens=60, overlap_tokens=10)
        assert [c.index for c in chunks] == list(range(len(chunks)))

    def test_overlap_carries_context_between_chunks(self):
        pages = [
            Page(
                number=1,
                text="\n\n".join(
                    f"Sentence block {i}. It contains a unique marker token Z{i} inside it."
                    for i in range(40)
                ),
            )
        ]
        with_overlap = chunk_pages(pages, target_tokens=80, overlap_tokens=30)
        without = chunk_pages(pages, target_tokens=80, overlap_tokens=0)
        assert len(with_overlap) >= 2
        # Overlap duplicates text, so total characters must exceed the no-overlap run.
        assert sum(len(c.content) for c in with_overlap) > sum(len(c.content) for c in without)

    def test_tracks_page_spans(self):
        pages = [Page(number=n, text=f"Content for page {n}. " * 30) for n in range(1, 6)]
        chunks = chunk_pages(pages, target_tokens=400, overlap_tokens=0)
        assert chunks
        assert min(c.page_start for c in chunks) == 1
        assert max(c.page_end for c in chunks) == 5
        for chunk in chunks:
            assert 1 <= chunk.page_start <= chunk.page_end <= 5

    def test_captures_section_headings(self):
        pages = [
            Page(
                number=1,
                text=(
                    "## Annual Leave\n\nEmployees receive 25 days of paid annual leave.\n\n"
                    "## Notice Period\n\nThe notice period is 30 days."
                ),
            )
        ]
        sections = {c.section for c in chunk_pages(pages, target_tokens=20, overlap_tokens=0)}
        assert "Annual Leave" in sections or "Notice Period" in sections

    def test_paragraph_larger_than_a_chunk_is_split(self):
        giant = " ".join(f"Sentence number {i} of a very long single paragraph." for i in range(200))
        chunks = chunk_text(giant, target_tokens=50, overlap_tokens=0)
        assert len(chunks) > 1
        assert all(c.content.strip() for c in chunks)

    def test_sentence_longer_than_a_chunk_is_hard_wrapped(self):
        chunks = chunk_text("word " * 2000, target_tokens=40, overlap_tokens=0)
        assert len(chunks) > 1

    def test_overlap_never_exceeds_its_budget(self):
        """Regression: text with no sentence punctuation duplicated whole chunks.

        CSV rows and tables split into one enormous "sentence", so a
        sentence-only overlap rule carried the entire previous chunk forward -
        2.5x the source text across the index and five near-identical
        citations for a single answer.
        """
        from app.document_processing.chunking import _overlap_tail

        unpunctuated = "; ".join(f"id: E-10{i:02d}; name: Person {i}" for i in range(40))
        for budget in (50, 100, 250):
            assert len(_overlap_tail(unpunctuated, budget)) <= budget

    def test_tabular_text_is_not_massively_duplicated(self):
        rows = "; ".join(f"id: E-10{i:02d}; name: Person {i}; dept: Eng" for i in range(40))
        chunks = chunk_text(rows, target_tokens=120, overlap_tokens=30)
        total = sum(len(c.content) for c in chunks)
        # Some duplication is the point of overlap; 2x is runaway.
        assert total < len(rows) * 1.6

    def test_prose_overlap_stays_sentence_aligned(self):
        from app.document_processing.chunking import _overlap_tail

        prose = "First sentence here. Second sentence here. Third sentence here."
        tail = _overlap_tail(prose, 40)
        assert tail.endswith(".")
        assert not tail.startswith("ence")  # not cut mid-word

    def test_empty_input_produces_no_chunks(self):
        assert chunk_text("") == []
        assert chunk_pages([]) == []
        assert chunk_pages([Page(number=1, text="   ")]) == []


class TestExtraction:
    def test_text_file(self, tmp_path):
        path = tmp_path / "policy.txt"
        path.write_text("Annual leave is 25 days per year.", encoding="utf-8")
        result = extract(path)
        assert "25 days" in result.text
        assert result.page_count == 1

    def test_csv_pairs_values_with_headers(self, tmp_path):
        path = tmp_path / "salaries.csv"
        path.write_text("name,department,salary\nJohn Smith,Engineering,5000\n", encoding="utf-8")
        text = extract(path).text
        # Each row must be self-describing once retrieved out of context.
        assert "name: John Smith" in text
        assert "department: Engineering" in text

    def test_unsupported_type_is_rejected(self, tmp_path):
        import pytest

        from app.document_processing.extractors import UnsupportedFormatError

        path = tmp_path / "archive.zip"
        path.write_bytes(b"PK\x03\x04")
        with pytest.raises(UnsupportedFormatError):
            extract(path)

    def test_non_utf8_text_still_decodes(self, tmp_path):
        path = tmp_path / "legacy.txt"
        path.write_bytes("Café notice périod".encode("cp1252"))
        assert "notice" in extract(path).text
