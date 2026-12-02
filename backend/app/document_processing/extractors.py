"""Text extraction, one adapter per file type.

Every extractor returns `list[Page]` so that page numbers survive all the way
to the citation. A format without real pages (TXT, CSV, DOCX) is still split
into synthetic pages, because a citation that says "page 14" is far more useful
to a reviewer than one that says "somewhere in this 90-page file".
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass, field
from pathlib import Path

from app.config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

# Characters per synthetic page for formats with no native pagination.
SYNTHETIC_PAGE_CHARS = 3000


@dataclass(slots=True)
class Page:
    number: int  # 1-based
    text: str
    via_ocr: bool = False


@dataclass(slots=True)
class ExtractionResult:
    pages: list[Page] = field(default_factory=list)
    used_ocr: bool = False
    detected_type: str = "unknown"

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def character_count(self) -> int:
        return sum(len(p.text) for p in self.pages)


class ExtractionError(Exception):
    """Raised when a file cannot be read at all."""


class UnsupportedFormatError(ExtractionError):
    pass


# ------------------------------------------------------------------- helpers


def _paginate(text: str, *, chars: int = SYNTHETIC_PAGE_CHARS) -> list[Page]:
    """Split flat text into synthetic pages, preferring paragraph boundaries."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chars:
        return [Page(number=1, text=text)]

    pages: list[Page] = []
    buffer: list[str] = []
    size = 0
    for paragraph in text.split("\n\n"):
        piece = paragraph.strip()
        if not piece:
            continue
        if size + len(piece) > chars and buffer:
            pages.append(Page(number=len(pages) + 1, text="\n\n".join(buffer)))
            buffer, size = [], 0
        buffer.append(piece)
        size += len(piece) + 2
    if buffer:
        pages.append(Page(number=len(pages) + 1, text="\n\n".join(buffer)))
    return pages


# ---------------------------------------------------------------- extractors


def extract_pdf(path: Path) -> ExtractionResult:
    """Extract a PDF page by page, routing sparse pages through OCR.

    A page whose text layer yields fewer than `ocr_char_threshold` characters is
    treated as scanned. That covers the common mixed case - a born-digital
    report with a handful of scanned exhibits - instead of forcing a single
    all-or-nothing decision for the whole file.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover - dependency is required
        raise ExtractionError(
            "PyMuPDF is not installed. Run: pip install -r requirements.txt"
        ) from exc

    from app.document_processing.ocr import ocr_available, ocr_pdf_page

    pages: list[Page] = []
    used_ocr = False
    try:
        with fitz.open(path) as doc:
            for index, page in enumerate(doc, start=1):
                text = page.get_text("text") or ""
                via_ocr = False
                if len(text.strip()) < settings.ocr_char_threshold:
                    if settings.ocr_enabled and ocr_available():
                        ocr_text = ocr_pdf_page(page)
                        if len(ocr_text.strip()) > len(text.strip()):
                            text, via_ocr = ocr_text, True
                            used_ocr = True
                    elif settings.ocr_enabled:
                        logger.info(
                            "Page %s of %s looks scanned but OCR is unavailable; "
                            "install pytesseract and the Tesseract binary to read it.",
                            index,
                            path.name,
                        )
                pages.append(Page(number=index, text=text.strip(), via_ocr=via_ocr))
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not read PDF: {exc}") from exc

    return ExtractionResult(pages=pages, used_ocr=used_ocr, detected_type="pdf")


def extract_docx(path: Path) -> ExtractionResult:
    try:
        import docx  # python-docx
    except ImportError as exc:  # pragma: no cover
        raise ExtractionError(
            "python-docx is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        document = docx.Document(str(path))
    except Exception as exc:
        raise ExtractionError(f"Could not read DOCX: {exc}") from exc

    blocks: list[str] = []
    for paragraph in document.paragraphs:
        line = paragraph.text.strip()
        if not line:
            continue
        style = (paragraph.style.name or "").lower() if paragraph.style else ""
        # Keep heading structure - the chunker uses it to label sections.
        blocks.append(f"## {line}" if style.startswith("heading") else line)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                blocks.append(" | ".join(cells))

    return ExtractionResult(pages=_paginate("\n\n".join(blocks)), detected_type="docx")


def extract_text(path: Path) -> ExtractionResult:
    raw = path.read_bytes()
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:  # pragma: no cover - latin-1 decodes any byte string
        raise ExtractionError("Could not decode file as text.")
    return ExtractionResult(pages=_paginate(text), detected_type="text")


def extract_csv(path: Path) -> ExtractionResult:
    """Render CSV rows as `header: value` lines.

    A bare comma-separated row embeds badly - the header is far away in the
    file, so a retrieved row loses the meaning of each column. Pairing every
    value with its header makes each row self-describing.
    """
    raw = path.read_bytes().decode("utf-8", errors="replace")
    try:
        dialect = csv.Sniffer().sniff(raw[:4096])
    except csv.Error:
        dialect = csv.excel

    reader = csv.reader(io.StringIO(raw), dialect)
    rows = list(reader)
    if not rows:
        return ExtractionResult(pages=[], detected_type="csv")

    header = [h.strip() for h in rows[0]]
    lines = [" | ".join(header)]
    for row in rows[1:]:
        pairs = [
            f"{header[i] if i < len(header) else f'column_{i + 1}'}: {value.strip()}"
            for i, value in enumerate(row)
            if value.strip()
        ]
        if pairs:
            lines.append("; ".join(pairs))

    return ExtractionResult(pages=_paginate("\n\n".join(lines)), detected_type="csv")


_EXTRACTORS = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".txt": extract_text,
    ".md": extract_text,
    ".csv": extract_csv,
}

SUPPORTED_EXTENSIONS = frozenset(_EXTRACTORS)


def extract(path: Path, *, extension: str | None = None) -> ExtractionResult:
    ext = (extension or path.suffix).lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise UnsupportedFormatError(
            f"Unsupported file type '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return extractor(path)
