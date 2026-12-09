"""CriticAgent (Devil's Advocate) for PaperLens.

Uncompromisingly interrogates paper claims, uncovers cherry-picking,
missing baselines, overclaims, ethical risks, and unacknowledged failure modes.
"""

from typing import Optional
from paperlens.agents.base import Agent
from paperlens.core.schemas import (
    ParsedPaper,
    CriticOutput,
    SummarizerOutput,
    MethodologyOutput,
)
from paperlens.llm.client import LLMClient


class CriticAgent(Agent):
    """Devil's advocate peer reviewer challenging assertions and finding hidden blind spots."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(
            name="CriticAgent",
            prompt_filename="critic.txt",
            output_schema=CriticOutput,
            llm_client=llm_client,
        )

    def analyze(
        self,
        paper: ParsedPaper,
        summary: Optional[SummarizerOutput] = None,
        methodology: Optional[MethodologyOutput] = None,
        style: str = "NeurIPS",
        strictness: str = "balanced",
        retrieved_context: Optional[str] = None,
    ) -> CriticOutput:
        """Executes adversarial critique."""
        prior_context = ""
        if summary:
            prior_context += (
                "CORE CLAIMS IDENTIFIED:\n"
                + "\n".join(f"- {c}" for c in summary.main_contributions)
                + "\n\n"
            )
        if methodology:
            prior_context += (
                "PRELIMINARY WEAKNESSES IDENTIFIED:\n"
                + "\n".join(f"- {w.point}" for w in methodology.weaknesses)
                + "\n\n"
            )

        section_context = self.resolve_sections(
            paper,
            ["Introduction", "Experiments", "Results", "Limitations", "Conclusion"],
            max_chars=14000,
        )
        if retrieved_context:
            section_context += f"\n\nRETRIEVED CRITICAL SECTIONS:\n{retrieved_context}\n"

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"{prior_context}"
            f"PAPER SECTIONS:\n{section_context}\n"
        )

        return self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "strictness": strictness},
        )
