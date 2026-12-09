"""PaperLens: AI Research Paper Reviewer - Streamlit application."""

from pathlib import Path
import sys
import time

# Ensure project and parent directory are on sys.path
BASE_DIR = Path(__file__).resolve().parent
for p in [str(BASE_DIR), str(BASE_DIR.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st

from paperlens.core.orchestrator import Orchestrator
from paperlens.core.pdf_utils import ScannedPDFError, CorruptPDFError
from paperlens.llm.client import LLMClient
from paperlens.ui.theme import inject_theme
from paperlens.ui.components import render_header, render_sidebar, render_execution_log, render_error
from paperlens.ui.views import render_input_section, render_review_results

# Page configuration
st.set_page_config(
    page_title="PaperLens",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Inject calm typography and minimal CSS
inject_theme()

# Wordmark header
render_header()

# Sidebar settings
settings = render_sidebar()

# Input area
source_content, source_type, submitted = render_input_section()

# Execution and state management
if submitted:
    if not source_content:
        render_error("Upload a PDF or enter an arXiv ID to begin.")
    else:
        log_placeholder = st.empty()
        log_entries = []
        start_time = time.time()

        def on_pipeline_progress(agent: str, message: str, percent: int) -> None:
            elapsed = f"{time.time() - start_time:.1f}s"
            status = "done" if percent == 100 else ("running" if percent > 5 else "queued")

            # Update existing entry or append
            found = False
            for entry in log_entries:
                if entry["agent"] == agent:
                    entry["status"] = "done" if "completed" in message.lower() or "synthesized" in message.lower() or percent >= 95 else "running"
                    entry["elapsed"] = elapsed
                    found = True
                    break

            if not found:
                log_entries.append({
                    "agent": agent,
                    "status": "running",
                    "elapsed": elapsed
                })

            with log_placeholder:
                render_execution_log(log_entries)

        if not settings["mock_mode"] and not settings["api_key"]:
            log_placeholder.empty()
            render_error("Enter a Gemini API key in the sidebar or enable Mock mode.")
        else:
            try:
                llm_client = LLMClient(
                    model=settings["model"],
                    api_key=settings["api_key"],
                    mock_mode=settings["mock_mode"]
                )
                orchestrator = Orchestrator(llm_client=llm_client, use_cache=settings["use_cache"])

                review = orchestrator.review_paper(
                    source=source_content,
                    source_type=source_type,
                    style=settings["review_style"],
                    strictness=settings["strictness"],
                    on_progress=on_pipeline_progress
                )
                st.session_state["review"] = review
                st.session_state["review_is_mock"] = settings["mock_mode"]
                log_placeholder.empty()

            except ScannedPDFError:
                log_placeholder.empty()
                render_error("This PDF has no text layer. It may be a scanned image.")
            except CorruptPDFError:
                log_placeholder.empty()
                render_error("The uploaded document could not be read or parsed.")
            except Exception as e:
                log_placeholder.empty()
                msg = str(e)
                if "rate limit" in msg.lower() or "429" in msg:
                    render_error("The API rate limit was reached. Try again in a minute.")
                elif "401" in msg or "authentication" in msg.lower():
                    render_error("Authentication failed. Check that your configured API key is valid.")
                else:
                    render_error(f"Review could not be completed: {msg}")

# Display results
if "review" in st.session_state:
    render_review_results(
        st.session_state["review"],
        is_mock=st.session_state.get("review_is_mock", False),
    )
