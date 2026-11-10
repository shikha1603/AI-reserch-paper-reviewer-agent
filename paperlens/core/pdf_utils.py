"""PDF parsing and text extraction utilities for PaperLens.

Uses PyMuPDF (fitz) with automatic fallback to pypdf. Detects scanned or empty
documents and raises actionable, user-friendly exceptions.
"""

import hashlib
import io
import logging
from typing import Union, Tuple

logger = logging.getLogger("paperlens.pdf")


class PDFProcessingError(Exception):
    """Base exception for PDF processing failures."""
    pass


class ScannedPDFError(PDFProcessingError):
    """Raised when an uploaded PDF is an image scan containing negligible digital text."""
    pass


class CorruptPDFError(PDFProcessingError):
    """Raised when an uploaded PDF cannot be decoded or parsed."""
    pass


def compute_file_hash(data: Union[bytes, str]) -> str:
    """Calculates SHA-256 hash of raw bytes or text."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def extract_text_from_pdf(pdf_source: Union[str, bytes, io.BytesIO]) -> Tuple[str, int]:
    """Extracts all text from a PDF source.

    Args:
        pdf_source: File path, raw bytes, or BytesIO object.

    Returns:
        Tuple of (extracted_text, page_count).

    Raises:
        ScannedPDFError: If the document appears to be scanned with no extractable text.
        CorruptPDFError: If the file is invalid or cannot be opened.
    """
    raw_bytes: bytes
    if isinstance(pdf_source, (str, io.BytesIO)):
        if isinstance(pdf_source, str):
            with open(pdf_source, "rb") as f:
                raw_bytes = f.read()
        else:
            raw_bytes = pdf_source.getvalue()
    else:
        raw_bytes = pdf_source

    if not raw_bytes:
        raise CorruptPDFError("The provided PDF file is empty (0 bytes).")

    extracted_pages = []
    page_count = 0

    # Primary Attempt: PyMuPDF (fitz)
    try:
        import fitz
        doc = fitz.open(stream=raw_bytes, filetype="pdf")
        page_count = len(doc)
        for page in doc:
            extracted_pages.append(page.get_text())
        doc.close()
    except ImportError:
        logger.info("fitz (PyMuPDF) not installed; falling back to pypdf.")
        # Secondary Attempt: pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            page_count = len(reader.pages)
            for page in reader.pages:
                text = page.extract_text() or ""
                extracted_pages.append(text)
        except Exception as e:
            raise CorruptPDFError(f"Failed to parse PDF with pypdf: {e}") from e
    except Exception as e:
        # Fallback to pypdf if fitz encounters an error
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(raw_bytes))
            page_count = len(reader.pages)
            for page in reader.pages:
                text = page.extract_text() or ""
                extracted_pages.append(text)
        except Exception:
            raise CorruptPDFError(f"Unable to read or parse PDF document: {e}") from e

    full_text = "\n\n".join(extracted_pages).strip()

    # Detect Scanned PDF (negligible text over 1 or more pages)
    if len(full_text) < 100 and page_count >= 1:
        raise ScannedPDFError(
            f"The uploaded document contains {page_count} page(s) but less than 100 text characters. "
            "It appears to be a scanned image-based PDF. Please provide a digitally typeset PDF or an arXiv link."
        )

    return full_text, page_count
