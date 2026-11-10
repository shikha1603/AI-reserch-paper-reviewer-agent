"""Pydantic v2 schemas for PaperLens.

Defines all structured data contracts, agent output models, validation rules,
and overall pipeline review objects.
"""

from typing import List, Dict, Optional, Literal
from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """An analytical point grounded in concrete textual evidence from the paper."""
    point: str = Field(..., description="The concise assessment or observation.")
    evidence_quote: str = Field(..., description="Direct quote or specific paraphrase from the paper.")
    section_reference: str = Field(..., description="The section name or location where this appears (e.g., 'Section 4.2').")


class ParsedPaper(BaseModel):
    """Structured representation of an extracted research paper."""
    title: str = Field(..., description="Paper title.")
    authors: List[str] = Field(default_factory=list, description="Extracted authors.")
    abstract: str = Field(..., description="Paper abstract.")
    sections: Dict[str, str] = Field(
        default_factory=dict,
        description="Dictionary mapping section names (e.g. Introduction, Method) to text."
    )
    full_text: str = Field(..., description="Full raw or concatenated body text.")
    raw_char_count: int = Field(default=0, description="Total characters in extracted paper.")
    source_type: Literal["pdf", "arxiv", "text"] = Field(..., description="Source medium.")
    file_hash: str = Field(..., description="SHA-256 hash of paper contents for caching.")


class SummarizerOutput(BaseModel):
    """Output schema for the SummarizerAgent."""
    summary: str = Field(
        ...,
        description="Comprehensive ~150-word summary of the paper's core premise, approach, and findings."
    )
    problem_statement: str = Field(
        ...,
        description="Clear articulation of the research problem or gap being addressed."
    )
    key_idea: str = Field(
        ...,
        description="The primary conceptual or algorithmic insight proposed."
    )
    main_contributions: List[str] = Field(
        ...,
        min_length=1,
        description="Bullet list of explicit main contributions claiming priority."
    )


class MethodologyOutput(BaseModel):
    """Output schema for the MethodologyAgent."""
    technical_soundness_summary: str = Field(
        ...,
        description="Detailed critique of mathematical/architectural correctness and experimental design."
    )
    assumptions_assessment: str = Field(
        ...,
        description="Evaluation of stated or implicit theoretical and empirical assumptions."
    )
    baselines_and_datasets_evaluation: str = Field(
        ...,
        description="Evaluation of baseline competitiveness, dataset representative scale, and benchmarks."
    )
    ablations_and_statistics: str = Field(
        ...,
        description="Assessment of ablation studies, error bars, random seed trials, and statistical significance."
    )
    strengths: List[EvidenceItem] = Field(
        ...,
        min_length=1,
        description="Concrete technical strengths supported by paper evidence."
    )
    weaknesses: List[EvidenceItem] = Field(
        ...,
        min_length=1,
        description="Concrete technical weaknesses or gaps supported by paper evidence."
    )
    questions_for_authors: List[str] = Field(
        ...,
        min_length=1,
        description="Specific technical questions for author rebuttal."
    )


class RelatedPaper(BaseModel):
    """Metadata of an external paper identified during related work retrieval."""
    title: str = Field(..., description="Title of the related paper.")
    authors: List[str] = Field(default_factory=list, description="Authors list.")
    year: Optional[int] = Field(None, description="Publication year.")
    url: Optional[str] = Field(None, description="ArXiv or Semantic Scholar URL.")
    relevance_summary: str = Field(..., description="How this paper relates to the target submission.")


class NoveltyOutput(BaseModel):
    """Output schema for the NoveltyAgent."""
    core_claims: List[str] = Field(
        ...,
        min_length=1,
        description="3 to 5 core claims or delta points asserted by the paper."
    )
    related_works_found: List[RelatedPaper] = Field(
        default_factory=list,
        description="Related papers retrieved from arXiv or Semantic Scholar."
    )
    novelty_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Novelty score from 1 (incremental/trivial) to 10 (groundbreaking paradigm shift)."
    )
    novelty_justification: str = Field(
        ...,
        description="Detailed reasoning for the novelty score, referencing related prior art."
    )
    differential_analysis: str = Field(
        ...,
        description="What is genuinely novel versus what is standard practice or straightforward combination."
    )


class ReproducibilityItem(BaseModel):
    """Individual item on the reproducibility checklist."""
    aspect: str = Field(..., description="Aspect evaluated (e.g., Code, Hyperparameters, Hardware).")
    status: Literal["Pass", "Fail", "Unclear"] = Field(..., description="Verdict status.")
    details: str = Field(..., description="Specific observation or reference from the paper text.")


class ReproducibilityOutput(BaseModel):
    """Output schema for the ReproducibilityAgent."""
    code_link_found: Optional[str] = Field(
        None,
        description="Public repository link (e.g., GitHub, anonymous repo) if provided."
    )
    checklist: List[ReproducibilityItem] = Field(
        ...,
        description="Structured checklist across reproducibility dimensions."
    )
    reproducibility_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Overall reproducibility score (1 to 10)."
    )
    reproducibility_summary: str = Field(
        ...,
        description="Summary of ease of replication and missing artifacts."
    )


class CriticOutput(BaseModel):
    """Output schema for the CriticAgent (devil's advocate)."""
    overclaimed_findings: List[EvidenceItem] = Field(
        default_factory=list,
        description="Claims that exceed the empirical or theoretical proof presented."
    )
    potential_cherry_picking: List[EvidenceItem] = Field(
        default_factory=list,
        description="Evidence of selective metric reporting, favorable subset tests, or omitted comparisons."
    )
    missing_baselines_or_benchmarks: List[str] = Field(
        default_factory=list,
        description="Crucial modern or competitive baselines that should have been evaluated."
    )
    ethical_and_societal_implications: List[str] = Field(
        default_factory=list,
        description="Potential harms, dual-use risks, carbon compute costs, or dataset bias considerations."
    )
    unaddressed_limitations: List[EvidenceItem] = Field(
        default_factory=list,
        description="Failure modes, edge cases, or theoretical bounds not adequately discussed by the authors."
    )
    devil_advocate_summary: str = Field(
        ...,
        description="A rigorous dissenting critique outlining why this paper might be rejected."
    )


class MetaReviewOutput(BaseModel):
    """Output schema for the MetaReviewerAgent."""
    overall_score: int = Field(
        ...,
        ge=1,
        le=10,
        description="Final overall assessment score (1: Strong Reject to 10: Award Quality)."
    )
    confidence_score: int = Field(
        ...,
        ge=1,
        le=5,
        description="Meta-reviewer confidence (1: low to 5: expert/certain)."
    )
    soundness_score: int = Field(
        ...,
        ge=1,
        le=4,
        description="Technical soundness (1: poor, 2: fair, 3: good, 4: excellent)."
    )
    novelty_score: int = Field(
        ...,
        ge=1,
        le=4,
        description="Novelty / Contribution (1: poor, 2: fair, 3: good, 4: excellent)."
    )
    clarity_score: int = Field(
        ...,
        ge=1,
        le=4,
        description="Clarity and presentation (1: poor, 2: fair, 3: good, 4: excellent)."
    )
    significance_score: int = Field(
        ...,
        ge=1,
        le=4,
        description="Community impact & significance (1: poor, 2: fair, 3: good, 4: excellent)."
    )
    recommendation: Literal[
        "Strong Accept",
        "Accept",
        "Borderline",
        "Reject",
        "Strong Reject"
    ] = Field(..., description="Final conference verdict recommendation.")
    executive_summary: str = Field(
        ...,
        description="High-level synthesis of consensus and key trade-offs."
    )
    final_review_text: str = Field(
        ...,
        description="Comprehensive 300-500 word narrative conference review formatted in Markdown."
    )
    key_strengths_summary: List[str] = Field(
        ...,
        min_length=1,
        description="Top synthesized strengths."
    )
    key_weaknesses_summary: List[str] = Field(
        ...,
        min_length=1,
        description="Top synthesized weaknesses and areas requiring improvement."
    )


class FullPaperReview(BaseModel):
    """Aggregate payload containing complete multi-agent review analysis."""
    paper_metadata: ParsedPaper
    review_style: str
    strictness: str
    summary: SummarizerOutput
    methodology: MethodologyOutput
    novelty: NoveltyOutput
    reproducibility: ReproducibilityOutput
    critic: CriticOutput
    meta_review: MetaReviewOutput
    created_at: str
    duration_seconds: float
