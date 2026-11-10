"""Generates a sample PDF research paper using ReportLab for immediate demo testing."""

from pathlib import Path
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

def generate():
    sample_dir = Path(__file__).resolve().parent
    txt_path = sample_dir / "sample_paper.txt"
    pdf_path = sample_dir / "sample_paper.pdf"

    if not txt_path.exists():
        print(f"Sample text {txt_path} not found.")
        return

    text = txt_path.read_text(encoding="utf-8")
    lines = [l.strip() for l in text.split("\n") if l.strip()]

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=54,
        rightMargin=54,
        topMargin=54,
        bottomMargin=54
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'PaperTitle',
        parent=styles['Heading1'],
        fontSize=15,
        leading=19,
        alignment=1, # Center
        textColor=colors.HexColor('#0F172A')
    )
    author_style = ParagraphStyle(
        'PaperAuthor',
        parent=styles['Normal'],
        fontSize=10,
        leading=14,
        alignment=1,
        textColor=colors.HexColor('#334155')
    )
    h1_style = ParagraphStyle(
        'PaperH1',
        parent=styles['Heading2'],
        fontSize=11,
        leading=15,
        spaceBefore=10,
        spaceAfter=4,
        textColor=colors.HexColor('#1E293B')
    )
    body_style = ParagraphStyle(
        'PaperBody',
        parent=styles['Normal'],
        fontSize=9,
        leading=12.5,
        spaceAfter=5,
        textColor=colors.HexColor('#1E293B')
    )

    story = []
    # Title
    story.append(Paragraph(lines[0], title_style))
    story.append(Spacer(1, 6))
    # Authors
    story.append(Paragraph(lines[1], author_style))
    story.append(Paragraph(lines[2], author_style))
    story.append(Spacer(1, 12))

    # Process remaining paragraphs
    paragraphs = text.split("\n\n")[2:]
    for p in paragraphs:
        p_clean = p.strip()
        if not p_clean:
            continue
        first_line = p_clean.split("\n")[0].strip()
        if any(first_line.startswith(prefix) for prefix in ["ABSTRACT", "1.", "2.", "3.", "4.", "5.", "6.", "REFERENCES"]):
            story.append(Paragraph(first_line, h1_style))
            rest = "\n".join(p_clean.split("\n")[1:]).strip()
            if rest:
                story.append(Paragraph(rest.replace("\n", " "), body_style))
        else:
            story.append(Paragraph(p_clean.replace("\n", " "), body_style))

    doc.build(story)
    print(f"Generated sample PDF at: {pdf_path}")

if __name__ == "__main__":
    generate()
