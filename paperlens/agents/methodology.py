"""MethodologyAgent for PaperLens.

Evaluates mathematical, algorithmic, and empirical validity, assumptions,
baselines, and ablation studies.
"""

from typing import Optional
from paperlens.agents.base import Agent
from paperlens.core.schemas import ParsedPaper, MethodologyOutput
from paperlens.llm.client import LLMClient


class MethodologyAgent(Agent):
    """Evaluates technical soundness, baselines, ablations, and empirical rigor."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(
            name="MethodologyAgent",
            prompt_filename="methodology.txt",
            output_schema=MethodologyOutput,
            llm_client=llm_client,
        )

    def analyze(
        self,
        paper: ParsedPaper,
        style: str = "NeurIPS",
        strictness: str = "balanced",
        retrieved_context: Optional[str] = None,
    ) -> MethodologyOutput:
        """Executes methodology evaluation."""
        core_content = self.resolve_sections(
            paper,
            ["Method", "Experiments", "Results", "Appendix"],
            max_chars=16000,
        )
        if retrieved_context:
            core_content += f"\n\nRETRIEVED SALIENT CHUNKS:\n{retrieved_context}\n"

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"{core_content}"
        )

        return self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "strictness": strictness},
        )
