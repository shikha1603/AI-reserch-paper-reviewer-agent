"""Views for input capture and document-style review display."""

from pathlib import Path
from typing import Tuple, Optional, Any
import streamlit as st

from paperlens import config
from paperlens.ui.components import render_scores, render_export_bar
from paperlens.ui.theme import get_verdict_class


def render_input_section() -> Tuple[Optional[Any], Optional[str], bool]:
    """Renders the quiet single-block input area and returns source data."""
    # Use st.segmented_control if available, else horizontal radio
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control(
            "Source format",
            options=["PDF", "arXiv", "Text", "Demo"],
            default="PDF",
            label_visibility="collapsed"
        )
        if not choice:
            choice = "PDF"
    else:
        choice = st.radio(
            "Source format",
            options=["PDF", "arXiv", "Text", "Demo"],
            horizontal=True,
            label_visibility="collapsed"
        )

    source_content = None
    source_type = None
    has_input = False

    if choice == "PDF":
        uploaded_file = st.file_uploader(
            "Upload research paper PDF",
            type=["pdf"],
            label_visibility="collapsed"
        )
        if uploaded_file is not None:
            source_content = uploaded_file.read()
            source_type = "pdf"
            has_input = len(source_content) > 0
            st.caption(f"{uploaded_file.name} ({len(source_content) // 1024} KB)")

    elif choice == "arXiv":
        arxiv_input = st.text_input(
            "arXiv identifier or URL",
            placeholder="e.g. 2307.08691 or https://arxiv.org/abs/2307.08691",
            label_visibility="collapsed"
        )
        if arxiv_input.strip():
            source_content = arxiv_input.strip()
            source_type = "arxiv"
            has_input = True

    elif choice == "Text":
        text_input = st.text_area(
            "Paper manuscript text",
            height=160,
            placeholder="Paste title, abstract, and sections here...",
            label_visibility="collapsed"
        )
        if text_input.strip():
            source_content = text_input.strip()
            source_type = "text"
            has_input = True

    elif choice == "Demo":
        sample_path = config.SAMPLES_DIR / "sample_paper.txt"
        st.caption("Loaded: Speculative Dual-Stream Latent Attention (Stanford CS)")
        if sample_path.exists():
            source_content = sample_path.read_text(encoding="utf-8")
            source_type = "text"
            has_input = True

    st.markdown('<div style="height: 10px;"></div>', unsafe_allow_html=True)
    submitted = st.button(
        "Review paper",
        type="primary",
        disabled=not has_input,
        use_container_width=True
    )

    return source_content, source_type, submitted


def render_review_results(review, is_mock: bool = False) -> None:
    """Renders review structured as an academic manuscript evaluation."""
    meta = review.meta_review
    paper = review.paper_metadata
    verdict_cls = get_verdict_class(meta.recommendation)

    # 1. Title & Meta Header
    authors_str = ", ".join(paper.authors) if paper.authors else "Not stated"
    mode_tag = "Mock mode (sample output)" if is_mock else "Live review"
    st.markdown(
        f'<div class="review-header-container">'
        f'  <div class="review-headline">{paper.title}</div>'
        f'  <div class="review-verdict-line">'
        f'    <span class="{verdict_cls}">{meta.recommendation.upper()}</span>'
        f'    <span class="verdict-separator">/</span>'
        f'    <span>Score {meta.overall_score}/10</span>'
        f'    <span class="verdict-separator">/</span>'
        f'    <span>Confidence {meta.confidence_score}/5</span>'
        f'    <span class="verdict-separator">/</span>'
        f'    <span>{review.review_style} ({review.strictness})</span>'
        f'    <span class="verdict-separator">/</span>'
        f'    <span>{mode_tag}</span>'
        f'  </div>'
        f'  <div style="margin-top: 6px; font-size: 13px; color: var(--muted-text);">'
        f'    Authors: {authors_str}'
        f'  </div>'
        f'</div>',
        unsafe_allow_html=True
    )

    # 2. Compact Scores Row
    render_scores(meta, review.reproducibility.reproducibility_score)

    # 3. Final Written Meta-Review First
    st.markdown("### Decision & Evaluation")
    with st.container():
        st.markdown('<span class="review-prose-anchor"></span>', unsafe_allow_html=True)
        st.markdown(meta.final_review_text)

    st.markdown('<div style="height: 24px;"></div>', unsafe_allow_html=True)

    # 4. Text-Only Analytical Tabs
    t_summary, t_method, t_novelty, t_repro, t_critic = st.tabs([
        "Summary",
        "Methodology",
        "Novelty",
        "Reproducibility",
        "Critic"
    ])

    with t_summary:
        st.markdown("#### Summary")
        st.markdown(f'<div class="review-prose">{review.summary.summary}</div>', unsafe_allow_html=True)

        st.markdown("#### Problem statement")
        st.markdown(f'<div class="review-prose">{review.summary.problem_statement}</div>', unsafe_allow_html=True)

        st.markdown("#### Key idea")
        st.markdown(f'<div class="review-prose">{review.summary.key_idea}</div>', unsafe_allow_html=True)

        st.markdown("#### Claimed contributions")
        for idx, item in enumerate(review.summary.main_contributions, 1):
            st.markdown(f"{idx}. {item}")

    with t_method:
        st.markdown("#### Technical soundness")
        st.markdown(f'<div class="review-prose">{review.methodology.technical_soundness_summary}</div>', unsafe_allow_html=True)

        st.markdown("#### Assumptions")
        st.markdown(f'<div class="review-prose">{review.methodology.assumptions_assessment}</div>', unsafe_allow_html=True)

        st.markdown("#### Baselines and benchmarks")
        st.markdown(f'<div class="review-prose">{review.methodology.baselines_and_datasets_evaluation}</div>', unsafe_allow_html=True)

        st.markdown("#### Ablations and statistics")
        st.markdown(f'<div class="review-prose">{review.methodology.ablations_and_statistics}</div>', unsafe_allow_html=True)

        st.markdown("#### Strengths")
        for item in review.methodology.strengths:
            st.markdown(
                f'<div class="evidence-paragraph">'
                f'  <div class="evidence-point">{item.point}</div>'
                f'  <div class="evidence-quote">"{item.evidence_quote}" &mdash; {item.section_reference}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.markdown("#### Weaknesses")
        for item in review.methodology.weaknesses:
            st.markdown(
                f'<div class="evidence-paragraph">'
                f'  <div class="evidence-point">{item.point}</div>'
                f'  <div class="evidence-quote">"{item.evidence_quote}" &mdash; {item.section_reference}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

        st.markdown("#### Questions for rebuttal")
        for idx, q in enumerate(review.methodology.questions_for_authors, 1):
            st.markdown(f"{idx}. {q}")

    with t_novelty:
        st.markdown(f"#### Novelty assessment (Score: {review.novelty.novelty_score}/10)")
        st.markdown(f'<div class="review-prose">{review.novelty.novelty_justification}</div>', unsafe_allow_html=True)

        st.markdown("#### Differential analysis")
        st.markdown(f'<div class="review-prose">{review.novelty.differential_analysis}</div>', unsafe_allow_html=True)

        st.markdown("#### Core novelty claims")
        for claim in review.novelty.core_claims:
            st.markdown(f"- {claim}")

        if review.novelty.related_works_found:
            st.markdown("#### Retrieved prior art")
            for idx, rw in enumerate(review.novelty.related_works_found, 1):
                year_str = f" ({rw.year})" if rw.year else ""
                auth_str = f" &middot; {', '.join(rw.authors[:2])}" if rw.authors else ""
                url_str = f' &middot; <a href="{rw.url}" target="_blank" style="color: var(--accent-color);">view paper</a>' if rw.url else ""
                st.markdown(
                    f'<div style="margin-bottom: 12px; font-size: 13.5px;">'
                    f'  <strong>[{idx}] {rw.title}</strong>{year_str}{auth_str}{url_str}'
                    f'  <div style="color: var(--muted-text); font-size: 12.5px; margin-top: 2px;">{rw.relevance_summary}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

    with t_repro:
        st.markdown(f"#### Reproducibility checklist (Score: {review.reproducibility.reproducibility_score}/10)")
        if review.reproducibility.code_link_found:
            st.markdown(f'Repository link: <a href="{review.reproducibility.code_link_found}" target="_blank" style="color: var(--accent-color);">{review.reproducibility.code_link_found}</a>', unsafe_allow_html=True)
        else:
            st.markdown('<span style="color: var(--muted-text); font-size: 13px;">No public code link detected in submission text.</span>', unsafe_allow_html=True)

        st.markdown(f'<div class="review-prose" style="margin-top: 8px;">{review.reproducibility.reproducibility_summary}</div>', unsafe_allow_html=True)

        st.markdown('<div style="height: 12px;"></div>', unsafe_allow_html=True)
        for item in review.reproducibility.checklist:
            badge_class = "badge-pass" if item.status == "Pass" else (
                "badge-fail" if item.status == "Fail" else "badge-unclear"
            )
            st.markdown(
                f'<div class="checklist-item">'
                f'  <div>'
                f'    <div class="checklist-aspect">{item.aspect}</div>'
                f'    <div class="checklist-detail">{item.details}</div>'
                f'  </div>'
                f'  <div class="checklist-badge {badge_class}">{item.status}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

    with t_critic:
        st.markdown("#### Devil's advocate critique")
        st.markdown(f'<div class="review-prose">{review.critic.devil_advocate_summary}</div>', unsafe_allow_html=True)

        if review.critic.overclaimed_findings:
            st.markdown("#### Potential overclaims")
            for o in review.critic.overclaimed_findings:
                st.markdown(
                    f'<div class="evidence-paragraph">'
                    f'  <div class="evidence-point">{o.point}</div>'
                    f'  <div class="evidence-quote">"{o.evidence_quote}" &mdash; {o.section_reference}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        if review.critic.potential_cherry_picking:
            st.markdown("#### Potential cherry-picking")
            for cp in review.critic.potential_cherry_picking:
                st.markdown(
                    f'<div class="evidence-paragraph">'
                    f'  <div class="evidence-point">{cp.point}</div>'
                    f'  <div class="evidence-quote">"{cp.evidence_quote}" &mdash; {cp.section_reference}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

        if review.critic.missing_baselines_or_benchmarks:
            st.markdown("#### Missing baselines")
            for mb in review.critic.missing_baselines_or_benchmarks:
                st.markdown(f"- {mb}")

        if review.critic.ethical_and_societal_implications:
            st.markdown("#### Ethical and societal implications")
            for eth in review.critic.ethical_and_societal_implications:
                st.markdown(f"- {eth}")

    # 5. Export bar at the end
    render_export_bar(review)
