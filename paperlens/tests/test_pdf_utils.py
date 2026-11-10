"""Unit tests for PDF extraction and error handling."""

import io
import pytest
from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, PageBreak, Spacer

from paperlens.core.pdf_utils import (
    extract_text_from_pdf,
    compute_file_hash,
    ScannedPDFError,
    CorruptPDFError
)


def test_compute_file_hash():
    h1 = compute_file_hash("Paper test content")
    h2 = compute_file_hash(b"Paper test content")
    assert h1 == h2
    assert len(h1) == 64


def test_extract_real_sample_pdf():
    pdf_path = Path(__file__).resolve().parent.parent / "samples" / "sample_paper.pdf"
    assert pdf_path.exists(), "Sample PDF should exist before running this test"

    text, page_count = extract_text_from_pdf(str(pdf_path))
    assert page_count >= 1
    assert "Speculative Dual-Stream Latent Attention" in text
    assert "ABSTRACT" in text


def test_corrupt_pdf_handling():
    with pytest.raises(CorruptPDFError):
        extract_text_from_pdf(b"This is not a valid PDF file stream")


def test_scanned_pdf_error_detection():
    # Create a 2-page completely blank PDF containing no text
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter)
    story = [Spacer(1, 100), PageBreak(), Spacer(1, 100)]
    doc.build(story)
    blank_pdf_bytes = buf.getvalue()

    with pytest.raises(ScannedPDFError):
        extract_text_from_pdf(blank_pdf_bytes)
