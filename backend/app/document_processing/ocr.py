"""OCR for scanned pages.

Entirely optional. OCR needs both the pytesseract Python package and the
Tesseract binary on PATH; when either is missing the platform keeps working and
simply reports that scanned pages could not be read, rather than failing the
upload. Availability is cached because `get_tesseract_version()` shells out.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

# Rendering at 2x device scale roughly doubles effective DPI to ~144, which is
# where Tesseract accuracy stops improving much for ordinary business scans.
OCR_RENDER_SCALE = 2.0


@lru_cache(maxsize=1)
def ocr_available() -> bool:
    try:
        import pytesseract
    except ImportError:
        logger.debug("pytesseract is not installed; OCR disabled.")
        return False
    try:
        pytesseract.get_tesseract_version()
    except Exception as exc:
        logger.warning("Tesseract binary not found on PATH; OCR disabled (%s).", exc)
        return False
    return True


@lru_cache(maxsize=1)
def ocr_status() -> dict[str, object]:
    """Human-readable capability report, surfaced on the health endpoint."""
    try:
        import pytesseract
    except ImportError:
        return {
            "available": False,
            "reason": "pytesseract is not installed",
            "hint": "pip install pytesseract Pillow, then install the Tesseract binary",
        }
    try:
        version = str(pytesseract.get_tesseract_version())
    except Exception as exc:
        return {
            "available": False,
            "reason": f"Tesseract binary not found ({exc})",
            "hint": "Install Tesseract OCR and ensure it is on PATH",
        }
    return {"available": True, "engine": "tesseract", "version": version}


def ocr_image_bytes(data: bytes) -> str:
    if not ocr_available():
        return ""
    try:
        import io

        import pytesseract
        from PIL import Image

        with Image.open(io.BytesIO(data)) as image:
            return pytesseract.image_to_string(image) or ""
    except Exception as exc:
        logger.warning("OCR failed on image: %s", exc)
        return ""


def ocr_pdf_page(page) -> str:
    """OCR a single PyMuPDF page. Returns "" on any failure."""
    if not ocr_available():
        return ""
    try:
        import fitz

        matrix = fitz.Matrix(OCR_RENDER_SCALE, OCR_RENDER_SCALE)
        pixmap = page.get_pixmap(matrix=matrix)
        return ocr_image_bytes(pixmap.tobytes("png"))
    except Exception as exc:
        logger.warning("OCR failed on PDF page: %s", exc)
        return ""


def ocr_image_file(path: Path) -> str:
    try:
        return ocr_image_bytes(path.read_bytes())
    except OSError as exc:
        logger.warning("Could not read image %s: %s", path, exc)
        return ""
