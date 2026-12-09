"""UI components for PaperLens: headers, sidebar, scores, and quiet logs."""

from typing import Dict, Any, List
import streamlit as st

from paperlens import config
from paperlens.core.cache import clear_cache
from paperlens.core.export import export_to_markdown, export_to_json, export_to_pdf
from paperlens.ui.theme import get_verdict_class


def render_header() -> None:
    """Renders the quiet typographic wordmark."""
    st.markdown(
        '<div class="wordmark">PaperLens</div>'
        '<div class="wordmark-sub">Structured peer review for research papers.</div>',
        unsafe_allow_html=True
    )


def render_sidebar() -> Dict[str, Any]:
    """Renders minimal settings sidebar with small-caps section labels."""
    with st.sidebar:
        st.markdown('<span class="sidebar-section-label" style="margin-top: 0.25rem;">Model & Access</span>', unsafe_allow_html=True)

        has_env_key = bool(config.GEMINI_API_KEY)
        if "mock_mode" not in st.session_state:
            st.session_state["mock_mode"] = not has_env_key

        mock_mode = st.checkbox(
            "Mock mode",
            value=st.session_state["mock_mode"],
            key="mock_mode_checkbox"
        )
        st.session_state["mock_mode"] = mock_mode

        api_key = config.GEMINI_API_KEY
        if mock_mode:
            st.caption("Mock mode returns sample output. No API key needed.")
        else:
            if has_env_key:
                st.caption("API key loaded from environment.")
            else:
                if "user_api_key" not in st.session_state:
                    st.session_state["user_api_key"] = ""
                user_key = st.text_input(
                    "Gemini API key",
                    value=st.session_state["user_api_key"],
                    type="password"
                )
                st.session_state["user_api_key"] = user_key
                api_key = user_key

        models = ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
        model = st.selectbox("Model", options=models, index=models.index(config.LLM_MODEL) if config.LLM_MODEL in models else 0)

        st.markdown('<span class="sidebar-section-label">Review Protocol</span>', unsafe_allow_html=True)

        review_style = st.selectbox(
            "Style",
            options=config.REVIEW_STYLES,
            index=0
        )

        curr_strictness = st.session_state.get("strictness_selector", "balanced")
        st.markdown(
            f'<div class="slider-label-row">'
            f'  <span>Strictness</span>'
            f'  <span class="slider-value-mono">{curr_strictness}</span>'
            f'</div>',
            unsafe_allow_html=True
        )

        strictness = st.select_slider(
            "Strictness",
            options=config.STRICTNESS_LEVELS,
            value=curr_strictness,
            key="strictness_selector",
            label_visibility="collapsed"
        )

        use_cache = st.checkbox("Use local cache", value=True)

        if st.button("Clear cache", use_container_width=True):
            count = clear_cache()
            st.caption(f"Removed {count} cached reviews.")

    return {
        "api_key": api_key,
        "mock_mode": mock_mode,
        "model": model,
        "review_style": review_style,
        "strictness": strictness,
        "use_cache": use_cache,
    }


def render_scores(meta, repro_score: int) -> None:
    """Renders minimal score row with monospace numerals and thin hairline indicator bars."""
    scores = [
        ("Overall", f"{meta.overall_score}/10", (meta.overall_score / 10.0) * 100),
        ("Soundness", f"{meta.soundness_score}/4", (meta.soundness_score / 4.0) * 100),
        ("Novelty", f"{meta.novelty_score}/4", (meta.novelty_score / 4.0) * 100),
        ("Clarity", f"{meta.clarity_score}/4", (meta.clarity_score / 4.0) * 100),
        ("Significance", f"{meta.significance_score}/4", (meta.significance_score / 4.0) * 100),
        ("Reproducibility", f"{repro_score}/10", (repro_score / 10.0) * 100),
    ]

    cells_html = []
    for label, value_str, pct in scores:
        cells_html.append(
            f'<div class="score-cell">'
            f'  <span class="score-label">{label}</span>'
            f'  <span class="score-value">{value_str}</span>'
            f'  <div class="score-bar-bg"><div class="score-bar-fill" style="width: {pct:.1f}%;"></div></div>'
            f'</div>'
        )

    grid_html = f'<div class="score-grid">{"".join(cells_html)}</div>'
    st.markdown(grid_html, unsafe_allow_html=True)


def render_execution_log(entries: List[Dict[str, str]]) -> None:
    """Renders quiet monospace agent status lines."""
    if not entries:
        return

    lines_html = []
    for item in entries:
        agent = item.get("agent", "").lower()
        status = item.get("status", "").lower()
        elapsed = item.get("elapsed", "")

        status_class = "mono-log-status-done" if "done" in status else (
            "mono-log-status-failed" if "fail" in status else "mono-log-status-running"
        )

        lines_html.append(
            f'<div class="mono-log-line">'
            f'  <span class="mono-log-agent">{agent:<18}</span>'
            f'  <span class="{status_class}">{status:<10}</span>'
            f'  <span>{elapsed}</span>'
            f'</div>'
        )

    box_html = f'<div class="mono-log">{"".join(lines_html)}</div>'
    st.markdown(box_html, unsafe_allow_html=True)


def render_error(message: str) -> None:
    """Renders a single line of muted red text with a hairline left border."""
    st.markdown(f'<div class="error-notice">{message}</div>', unsafe_allow_html=True)


def render_export_bar(review) -> None:
    """Renders clean, quiet download actions."""
    st.markdown('<div class="export-bar"><span>Download review:</span>', unsafe_allow_html=True)

    paper_hash = review.paper_metadata.file_hash[:8]
    md_data = export_to_markdown(review)
    json_data = export_to_json(review)
    pdf_bytes = export_to_pdf(review)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button(
            label="Markdown (.md)",
            data=md_data,
            file_name=f"review_{paper_hash}.md",
            mime="text/markdown",
            use_container_width=True
        )
    with c2:
        st.download_button(
            label="JSON (.json)",
            data=json_data,
            file_name=f"review_{paper_hash}.json",
            mime="application/json",
            use_container_width=True
        )
    with c3:
        st.download_button(
            label="PDF (.pdf)",
            data=pdf_bytes,
            file_name=f"review_{paper_hash}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
