"""SummarizerAgent for PaperLens.

Synthesizes a 150-word paper summary, core problem statement, key idea,
and prioritized contribution list.
"""

from typing import Optional
from paperlens.agents.base import Agent
from paperlens.core.schemas import ParsedPaper, SummarizerOutput
from paperlens.llm.client import LLMClient


class SummarizerAgent(Agent):
    """Generates structured executive summary and contributions list."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(
            name="SummarizerAgent",
            prompt_filename="summarizer.txt",
            output_schema=SummarizerOutput,
            llm_client=llm_client,
        )

    def analyze(
        self,
        paper: ParsedPaper,
        style: str = "NeurIPS",
        strictness: str = "balanced",
    ) -> SummarizerOutput:
        """Executes summarization on the parsed paper."""
        body_context = self.resolve_sections(
            paper,
            ["Introduction", "Method", "Results", "Conclusion"],
            max_chars=10000,
        )

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"AUTHORS: {', '.join(paper.authors) if paper.authors else 'Not explicitly stated'}\n\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"KEY PAPER SECTIONS:\n{body_context}\n"
        )

        return self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title},
        )
