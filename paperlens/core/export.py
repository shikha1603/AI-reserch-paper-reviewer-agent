"""Export engine for PaperLens reviews.

Generates conference-ready reviews in Markdown (.md), JSON (.json),
and formatted PDF (.pdf) via ReportLab.
"""

import io
import json
from pathlib import Path
from typing import Optional, Union

from paperlens.core.schemas import FullPaperReview


def export_to_markdown(review: FullPaperReview) -> str:
    """Formats the entire multi-agent review as a clean, publication-grade Markdown document."""
    p = review.paper_metadata
    m = review.meta_review
    s = review.summary
    meth = review.methodology
    nov = review.novelty
    rep = review.reproducibility
    c = review.critic

    md = []
    md.append(f"# Conference Peer Review: {p.title}")
    md.append(f"**Authors**: {', '.join(p.authors) if p.authors else 'Anonymous / Not stated'}")
    md.append(f"**Review Style**: {review.review_style} | **Strictness**: {review.strictness.capitalize()} | **Evaluated on**: {review.created_at}")
    md.append(f"**Runtime**: {review.duration_seconds:.2f}s | **Document Hash**: `{p.file_hash[:12]}`\n")
    md.append("---\n")

    # Meta-Review Summary & Decision Banner
    md.append("## 🏆 Final Meta-Review & Recommendation")
    md.append(f"- **Recommendation**: **{m.recommendation}**")
    md.append(f"- **Overall Score**: **{m.overall_score} / 10**")
    md.append(f"- **Confidence**: **{m.confidence_score} / 5**")
    md.append(f"- **Soundness**: {m.soundness_score}/4 | **Novelty**: {m.novelty_score}/4 | **Clarity**: {m.clarity_score}/4 | **Significance**: {m.significance_score}/4\n")
    md.append(f"> **Executive Summary**: {m.executive_summary}\n")
    md.append(m.final_review_text)
    md.append("\n---\n")

    # Summary
    md.append("## 📝 Executive Summary & Claims")
    md.append(f"**Problem Statement**: {s.problem_statement}\n")
    md.append(f"**Key Idea**: {s.key_idea}\n")
    md.append(f"**150-Word Summary**:\n{s.summary}\n")
    md.append("**Claimed Contributions**:")
    for contrib in s.main_contributions:
        md.append(f"- {contrib}")
    md.append("\n---\n")

    # Methodology
    md.append("## 🔬 Technical Soundness & Methodology")
    md.append(f"**Soundness Overview**: {meth.technical_soundness_summary}\n")
    md.append(f"**Assumptions**: {meth.assumptions_assessment}\n")
    md.append(f"**Baselines & Benchmarks**: {meth.baselines_and_datasets_evaluation}\n")
    md.append(f"**Ablations & Statistics**: {meth.ablations_and_statistics}\n")
    
    md.append("### Strengths")
    for st in meth.strengths:
        md.append(f"- **{st.point}**")
        md.append(f"  > *\"{st.evidence_quote}\"* ({st.section_reference})")

    md.append("\n### Weaknesses")
    for w in meth.weaknesses:
        md.append(f"- **{w.point}**")
        md.append(f"  > *\"{w.evidence_quote}\"* ({w.section_reference})")

    md.append("\n### Rebuttal Questions for Authors")
    for q in meth.questions_for_authors:
        md.append(f"1. {q}")
    md.append("\n---\n")

    # Novelty
    md.append("## 💡 Novelty & Prior Art Assessment")
    md.append(f"- **Novelty Score**: **{nov.novelty_score} / 10**")
    md.append(f"- **Justification**: {nov.novelty_justification}\n")
    md.append(f"**Differential Analysis (Delta vs Prior Art)**:\n{nov.differential_analysis}\n")
    if nov.related_works_found:
        md.append("### Relevant External Publications")
        for rp in nov.related_works_found:
            md.append(f"- [{rp.title}]({rp.url or '#'}) ({rp.year or 'N/A'}) - *{', '.join(rp.authors[:2])} et al.*")
            md.append(f"  - {rp.relevance_summary}")
    md.append("\n---\n")

    # Reproducibility
    md.append("## 🔁 Reproducibility Audit")
    md.append(f"- **Reproducibility Score**: **{rep.reproducibility_score} / 10**")
    md.append(f"- **Code Link**: {rep.code_link_found or 'No public link found'}")
    md.append(f"- **Assessment**: {rep.reproducibility_summary}\n")
    md.append("| Aspect | Verdict | Details |")
    md.append("| :--- | :---: | :--- |")
    for item in rep.checklist:
        status_icon = "✅ Pass" if item.status == "Pass" else ("❌ Fail" if item.status == "Fail" else "⚠️ Unclear")
        clean_det = item.details.replace("|", "/")
        md.append(f"| {item.aspect} | {status_icon} | {clean_det} |")
    md.append("\n---\n")

    # Critic / Devil's Advocate
    md.append("## 😈 Devil's Advocate Critique")
    md.append(f"> {c.devil_advocate_summary}\n")
    if c.overclaimed_findings:
        md.append("**Potential Overclaims**:")
        for o in c.overclaimed_findings:
            md.append(f"- {o.point} (Quote: *\"{o.evidence_quote}\"* - {o.section_reference})")
    if c.potential_cherry_picking:
        md.append("\n**Potential Cherry-Picking**:")
        for cp in c.potential_cherry_picking:
            md.append(f"- {cp.point} (Quote: *\"{cp.evidence_quote}\"* - {cp.section_reference})")
    if c.missing_baselines_or_benchmarks:
        md.append("\n**Missing Baselines**:")
        for mb in c.missing_baselines_or_benchmarks:
            md.append(f"- {mb}")
    if c.ethical_and_societal_implications:
        md.append("\n**Ethical & Societal Risks**:")
        for eth in c.ethical_and_societal_implications:
            md.append(f"- {eth}")

    return "\n".join(md)


def export_to_json(review: FullPaperReview) -> str:
    """Exports review to formatted JSON string."""
    return json.dumps(review.model_dump(mode="json"), indent=2)


def export_to_pdf(review: FullPaperReview, output_path: Optional[Union[str, Path]] = None) -> bytes:
    """Renders structured PDF report using ReportLab.

    Args:
        review: FullPaperReview data object.
        output_path: Optional file destination.

    Returns:
        Raw PDF bytes.
    """
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=45,
        leftMargin=45,
        topMargin=45,
        bottomMargin=45
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor('#1E293B'),
        spaceAfter=6
    )
    h2_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontSize=13,
        leading=16,
        textColor=colors.HexColor('#2563EB'),
        spaceBefore=12,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        'DocBody',
        parent=styles['Normal'],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor('#334155'),
        spaceAfter=4
    )
    bold_body = ParagraphStyle(
        'DocBold',
        parent=body_style,
        fontName='Helvetica-Bold'
    )
    quote_style = ParagraphStyle(
        'DocQuote',
        parent=body_style,
        fontSize=9,
        leading=12,
        textColor=colors.HexColor('#475569'),
        leftIndent=14
    )

    story = []

    # Title & Metadata
    story.append(Paragraph(f"PaperLens Review: {review.paper_metadata.title}", title_style))
    story.append(Paragraph(
        f"<b>Format:</b> {review.review_style} &nbsp;|&nbsp; <b>Strictness:</b> {review.strictness.capitalize()} "
        f"&nbsp;|&nbsp; <b>Evaluated:</b> {review.created_at}",
        body_style
    ))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor('#2563EB'), spaceAfter=10))

    # Decision Banner Table
    m = review.meta_review
    decision_color = (
        colors.HexColor('#16A34A') if "Accept" in m.recommendation
        else (colors.HexColor('#DC2626') if "Reject" in m.recommendation else colors.HexColor('#D97706'))
    )
    
    score_table_data = [
        [
            Paragraph(f"<b>Recommendation</b><br/><font size=14 color='{decision_color.hexval()}'>{m.recommendation}</font>", body_style),
            Paragraph(f"<b>Overall Score</b><br/><font size=14>{m.overall_score} / 10</font>", body_style),
            Paragraph(f"<b>Confidence</b><br/><font size=14>{m.confidence_score} / 5</font>", body_style),
            Paragraph(f"<b>Soundness:</b> {m.soundness_score}/4<br/><b>Novelty:</b> {m.novelty_score}/4", body_style),
            Paragraph(f"<b>Clarity:</b> {m.clarity_score}/4<br/><b>Significance:</b> {m.significance_score}/4", body_style)
        ]
    ]
    t = Table(score_table_data, colWidths=[120, 95, 95, 105, 105])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
    ]))
    story.append(t)
    story.append(Spacer(1, 10))

    # Executive Summary & Meta-Review
    story.append(Paragraph("Meta-Review Synthesis", h2_style))
    story.append(Paragraph(f"<b>Executive Summary:</b> {m.executive_summary}", body_style))
    story.append(Spacer(1, 4))
    
    for para in m.final_review_text.split("\n\n"):
        clean_para = para.replace("### ", "").replace("#### ", "").replace("**", "")
        story.append(Paragraph(clean_para, body_style))

    # Paper Summary & Contributions
    s = review.summary
    story.append(Paragraph("1. Summary & Core Claims", h2_style))
    story.append(Paragraph(f"<b>Problem:</b> {s.problem_statement}", body_style))
    story.append(Paragraph(f"<b>Key Idea:</b> {s.key_idea}", body_style))
    story.append(Paragraph(f"<b>Overview:</b> {s.summary}", body_style))
    story.append(Paragraph("<b>Main Contributions:</b>", bold_body))
    for c_item in s.main_contributions:
        story.append(Paragraph(f"• {c_item}", body_style))

    # Methodology
    meth = review.methodology
    story.append(Paragraph("2. Technical Soundness & Methodology", h2_style))
    story.append(Paragraph(f"<b>Assessment:</b> {meth.technical_soundness_summary}", body_style))
    story.append(Paragraph("<b>Key Strengths:</b>", bold_body))
    for st in meth.strengths:
        story.append(Paragraph(f"• <b>{st.point}</b> - <i>\"{st.evidence_quote}\"</i> ({st.section_reference})", quote_style))
    story.append(Paragraph("<b>Key Weaknesses:</b>", bold_body))
    for w in meth.weaknesses:
        story.append(Paragraph(f"• <b>{w.point}</b> - <i>\"{w.evidence_quote}\"</i> ({w.section_reference})", quote_style))

    # Novelty & Prior Art
    nov = review.novelty
    story.append(Paragraph(f"3. Novelty & Prior Art (Score: {nov.novelty_score}/10)", h2_style))
    story.append(Paragraph(nov.novelty_justification, body_style))
    story.append(Paragraph(f"<b>Differential Delta:</b> {nov.differential_analysis}", body_style))

    # Reproducibility Audit
    rep = review.reproducibility
    story.append(Paragraph(f"4. Reproducibility Checklist (Score: {rep.reproducibility_score}/10)", h2_style))
    story.append(Paragraph(f"<b>Repository Link:</b> {rep.code_link_found or 'None detected'}", body_style))
    story.append(Paragraph(rep.reproducibility_summary, body_style))

    rep_table_data = [["Aspect", "Status", "Details"]]
    for item in rep.checklist:
        rep_table_data.append([item.aspect, item.status, item.details[:80] + ("..." if len(item.details) > 80 else "")])
    rt = Table(rep_table_data, colWidths=[150, 70, 300])
    rt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#F1F5F9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor('#1E293B')),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('FONTSIZE', (0, 0), (-1, -1), 8),
    ]))
    story.append(rt)

    # Critic / Devil's Advocate
    crit = review.critic
    story.append(Paragraph("5. Devil's Advocate Critique", h2_style))
    story.append(Paragraph(crit.devil_advocate_summary, quote_style))

    doc.build(story)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    if output_path:
        Path(output_path).write_bytes(pdf_bytes)

    return pdf_bytes
