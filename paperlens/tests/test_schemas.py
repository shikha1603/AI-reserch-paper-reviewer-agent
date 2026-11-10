"""Unit tests for PaperLens Pydantic v2 schemas."""

import pytest
from pydantic import ValidationError

from paperlens.core.schemas import (
    EvidenceItem,
    ParsedPaper,
    SummarizerOutput,
    MethodologyOutput,
    NoveltyOutput,
    RelatedPaper,
    ReproducibilityItem,
    ReproducibilityOutput,
    CriticOutput,
    MetaReviewOutput
)
from paperlens.llm.mock import (
    get_mock_summarizer,
    get_mock_methodology,
    get_mock_novelty,
    get_mock_reproducibility,
    get_mock_critic,
    get_mock_meta_review
)


def test_evidence_item_validation():
    item = EvidenceItem(
        point="Sound theoretical convergence",
        evidence_quote="Theorem 1 guarantees epsilon bound",
        section_reference="Section 3.2"
    )
    assert item.point == "Sound theoretical convergence"
    assert "Theorem 1" in item.evidence_quote


def test_parsed_paper_validation():
    paper = ParsedPaper(
        title="Test Attention",
        authors=["Alice", "Bob"],
        abstract="A novel approach to attention.",
        sections={"Introduction": "Text here", "Method": "Formulation"},
        full_text="Test Attention\nAlice, Bob\nAbstract: A novel approach...",
        raw_char_count=100,
        source_type="text",
        file_hash="abc123hash"
    )
    assert paper.title == "Test Attention"
    assert len(paper.authors) == 2
    assert "Method" in paper.sections


def test_summarizer_mock_conforms_to_schema():
    mock = get_mock_summarizer("Speculative Dual-Stream Latent Attention")
    assert isinstance(mock, SummarizerOutput)
    assert len(mock.summary.split()) > 20
    assert len(mock.main_contributions) >= 1
    assert mock.problem_statement


def test_methodology_mock_and_bounds():
    mock = get_mock_methodology(strictness="balanced")
    assert isinstance(mock, MethodologyOutput)
    assert len(mock.strengths) >= 1
    assert len(mock.weaknesses) >= 1
    assert len(mock.questions_for_authors) >= 1


def test_novelty_score_bounds():
    mock = get_mock_novelty(strictness="balanced")
    assert isinstance(mock, NoveltyOutput)
    assert 1 <= mock.novelty_score <= 10
    assert len(mock.core_claims) >= 1

    # Out of range should fail
    with pytest.raises(ValidationError):
        NoveltyOutput(
            core_claims=["Claim 1"],
            related_works_found=[],
            novelty_score=15,  # Invalid: > 10
            novelty_justification="Over the top",
            differential_analysis="Different"
        )


def test_reproducibility_checklist():
    mock = get_mock_reproducibility()
    assert isinstance(mock, ReproducibilityOutput)
    assert 1 <= mock.reproducibility_score <= 10
    assert len(mock.checklist) == 5
    for item in mock.checklist:
        assert item.status in ["Pass", "Fail", "Unclear"]


def test_critic_output():
    mock = get_mock_critic()
    assert isinstance(mock, CriticOutput)
    assert mock.devil_advocate_summary
    assert len(mock.missing_baselines_or_benchmarks) >= 1


def test_meta_reviewer_scores_and_recommendation():
    mock = get_mock_meta_review(style="NeurIPS", strictness="balanced")
    assert isinstance(mock, MetaReviewOutput)
    assert 1 <= mock.overall_score <= 10
    assert 1 <= mock.confidence_score <= 5
    assert 1 <= mock.soundness_score <= 4
    assert 1 <= mock.novelty_score <= 4
    assert 1 <= mock.clarity_score <= 4
    assert 1 <= mock.significance_score <= 4
    assert mock.recommendation in ["Strong Accept", "Accept", "Borderline", "Reject", "Strong Reject"]
    assert len(mock.final_review_text) > 100
