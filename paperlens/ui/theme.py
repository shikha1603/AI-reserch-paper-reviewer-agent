"""Theme tokens and style injection for PaperLens."""

from pathlib import Path
import streamlit as st

TOKENS = {
    "light": {
        "bg": "#FAFAF8",
        "surface": "#FFFFFF",
        "text": "#1A1A1A",
        "muted_text": "#6B6B6B",
        "hairline": "#E6E6E1",
        "accent": "#1F3A5F",
        "accent_text": "#FFFFFF",
        "accept": "#2F6B4F",
        "borderline": "#8A6D1F",
        "reject": "#8C3B3B",
    },
    "dark": {
        "bg": "#121212",
        "surface": "#1C1C1C",
        "text": "#EDEDED",
        "muted_text": "#9A9A9A",
        "hairline": "#2E2E2E",
        "accent": "#8FB0DA",
        "accent_text": "#121212",
        "accept": "#68B684",
        "borderline": "#D4B35D",
        "reject": "#E07070",
    }
}

CSS_PATH = Path(__file__).resolve().parent / "styles.css"


def inject_theme() -> None:
    """Injects custom minimal styles and Google Fonts."""
    if CSS_PATH.exists():
        css = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def get_verdict_class(recommendation: str) -> str:
    """Returns CSS class for recommendation text."""
    rec = recommendation.lower()
    if "accept" in rec:
        return "verdict-text-accept"
    if "reject" in rec:
        return "verdict-text-reject"
    return "verdict-text-borderline"
