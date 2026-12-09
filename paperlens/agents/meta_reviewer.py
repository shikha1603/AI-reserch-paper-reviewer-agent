"""MetaReviewerAgent for PaperLens.

Acts as Senior Area Chair / Meta-Reviewer synthesizing evaluations from
all specialized agents into final calibrated scores, recommendation, and a
300-500 word narrative conference review.
"""

from typing import Optional
from paperlens.agents.base import Agent
from paperlens.core.schemas import (
    ParsedPaper,
    SummarizerOutput,
    MethodologyOutput,
    NoveltyOutput,
    ReproducibilityOutput,
    CriticOutput,
    MetaReviewOutput,
)
from paperlens.llm.client import LLMClient


class MetaReviewerAgent(Agent):
    """Synthesizes agent dossiers into a final calibrated conference review."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(
            name="MetaReviewerAgent",
            prompt_filename="meta_reviewer.txt",
            output_schema=MetaReviewOutput,
            llm_client=llm_client,
        )

    def synthesize(
        self,
        paper: ParsedPaper,
        summary: SummarizerOutput,
        methodology: MethodologyOutput,
        novelty: NoveltyOutput,
        reproducibility: ReproducibilityOutput,
        critic: CriticOutput,
        style: str = "NeurIPS",
        strictness: str = "balanced",
    ) -> MetaReviewOutput:
        """Generates comprehensive meta-review from upstream agent deliverables."""
        dossier = (
            f"=== SUBMISSION DOSSIER ===\n"
            f"Title: {paper.title}\n"
            f"Authors: {', '.join(paper.authors) if paper.authors else 'Unknown'}\n\n"
            f"--- 1. SUMMARY ---\n"
            f"Summary: {summary.summary}\n"
            f"Problem: {summary.problem_statement}\n"
            f"Key Idea: {summary.key_idea}\n"
            f"Contributions:\n" + "\n".join(f"  * {c}" for c in summary.main_contributions) + "\n\n"
            f"--- 2. METHODOLOGY & TECHNICAL SOUNDNESS ---\n"
            f"Soundness: {methodology.technical_soundness_summary}\n"
            f"Assumptions: {methodology.assumptions_assessment}\n"
            f"Baselines & Datasets: {methodology.baselines_and_datasets_evaluation}\n"
            f"Ablations & Statistics: {methodology.ablations_and_statistics}\n"
            f"Strengths:\n"
            + "\n".join(
                f"  * {s.point} (Evidence: {s.evidence_quote} in {s.section_reference})"
                for s in methodology.strengths
            )
            + "\nWeaknesses:\n"
            + "\n".join(
                f"  * {w.point} (Evidence: {w.evidence_quote} in {w.section_reference})"
                for w in methodology.weaknesses
            )
            + "\nQuestions for Authors:\n"
            + "\n".join(f"  * {q}" for q in methodology.questions_for_authors)
            + "\n\n"
            f"--- 3. NOVELTY & PRIOR ART ---\n"
            f"Novelty Score (1-10): {novelty.novelty_score}\n"
            f"Core Claims: {'; '.join(novelty.core_claims)}\n"
            f"Differential Analysis: {novelty.differential_analysis}\n"
            f"Justification: {novelty.novelty_justification}\n"
            f"Prior Art Found: {len(novelty.related_works_found)} related papers\n\n"
            f"--- 4. REPRODUCIBILITY ---\n"
            f"Score (1-10): {reproducibility.reproducibility_score}\n"
            f"Code Link: {reproducibility.code_link_found or 'None'}\n"
            f"Summary: {reproducibility.reproducibility_summary}\n"
            f"Checklist Overview:\n"
            + "\n".join(
                f"  * {item.aspect}: [{item.status}] {item.details}"
                for item in reproducibility.checklist
            )
            + "\n\n"
            f"--- 5. CRITIC / DEVIL'S ADVOCATE ---\n"
            f"Dissenting Summary: {critic.devil_advocate_summary}\n"
            f"Overclaims:\n" + "\n".join(f"  * {o.point}" for o in critic.overclaimed_findings) + "\n"
            f"Cherry Picking:\n" + "\n".join(f"  * {c.point}" for c in critic.potential_cherry_picking) + "\n"
            f"Unaddressed Limitations:\n"
            + "\n".join(f"  * {u.point}" for u in critic.unaddressed_limitations)
            + "\n"
            f"Missing Baselines: {', '.join(critic.missing_baselines_or_benchmarks)}\n"
            f"Ethical/Societal Risks: {', '.join(critic.ethical_and_societal_implications)}\n"
        )

        return self.run(
            input_data=dossier,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "style": style, "strictness": strictness},
        )
