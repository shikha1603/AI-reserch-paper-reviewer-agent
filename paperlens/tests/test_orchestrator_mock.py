"""End-to-end integration test of the multi-agent pipeline in mock mode."""

from pathlib import Path
from paperlens.core.orchestrator import Orchestrator
from paperlens.core.export import export_to_markdown, export_to_json, export_to_pdf
from paperlens.llm.client import LLMClient


def test_orchestrator_mock_pipeline():
    sample_txt_path = Path(__file__).resolve().parent.parent / "samples" / "sample_paper.txt"
    raw_text = sample_txt_path.read_text(encoding="utf-8")

    llm_client = LLMClient(mock_mode=True)
    orchestrator = Orchestrator(llm_client=llm_client, use_cache=False)

    progress_events = []
    def track_progress(agent: str, msg: str, pct: int):
        progress_events.append((agent, pct))

    review = orchestrator.review_paper(
        source=raw_text,
        source_type="text",
        style="NeurIPS",
        strictness="balanced",
        on_progress=track_progress
    )

    # Validate progress updates occurred across agents
    agents_fired = {ev[0] for ev in progress_events}
    assert "ParserAgent" in agents_fired
    assert "SummarizerAgent" in agents_fired or "Orchestrator" in agents_fired
    assert "CriticAgent" in agents_fired
    assert "MetaReviewerAgent" in agents_fired

    # Validate pipeline outputs
    assert review.paper_metadata.title
    assert review.summary.summary
    assert len(review.methodology.strengths) >= 1
    assert len(review.methodology.weaknesses) >= 1
    assert review.novelty.novelty_score >= 1
    assert len(review.reproducibility.checklist) == 5
    assert review.critic.devil_advocate_summary
    assert review.meta_review.overall_score >= 1
    assert review.meta_review.recommendation in ["Strong Accept", "Accept", "Borderline", "Reject", "Strong Reject"]

    # Validate exports
    md_content = export_to_markdown(review)
    assert "# Conference Peer Review:" in md_content
    assert "## 🏆 Final Meta-Review & Recommendation" in md_content

    json_str = export_to_json(review)
    assert '"overall_score"' in json_str

    pdf_bytes = export_to_pdf(review)
    assert len(pdf_bytes) > 1000
    assert pdf_bytes.startswith(b"%PDF")
