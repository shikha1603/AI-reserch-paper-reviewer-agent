"""ReproducibilityAgent for PaperLens.

Evaluates adherence to the ML reproducibility checklist, checks for public
code links, hyperparameter tables, seeds, datasets, and hardware specifications.
"""

import re
from typing import Optional
from paperlens.agents.base import Agent
from paperlens.core.schemas import ParsedPaper, ReproducibilityOutput
from paperlens.llm.client import LLMClient


class ReproducibilityAgent(Agent):
    """Audits replication viability and artifact completeness."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(
            name="ReproducibilityAgent",
            prompt_filename="reproducibility.txt",
            output_schema=ReproducibilityOutput,
            llm_client=llm_client,
        )

    def analyze(
        self,
        paper: ParsedPaper,
        style: str = "NeurIPS",
        strictness: str = "balanced",
        retrieved_context: Optional[str] = None,
    ) -> ReproducibilityOutput:
        """Executes reproducibility review."""
        found_code_urls = re.findall(
            r"https?://(?:www\.)?(?:github\.com|gitlab\.com|huggingface\.co|anonymous\.4open\.science)/[^\s\)\],>]+",
            paper.full_text,
        )
        detected_code_url = found_code_urls[0].rstrip(".") if found_code_urls else None

        repro_context = self.resolve_sections(
            paper,
            ["Experiments", "Method", "Results", "Appendix"],
            max_chars=13000,
        )
        if retrieved_context:
            repro_context += f"\n\nRETRIEVED REPRODUCIBILITY CHUNKS:\n{retrieved_context}\n"

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"DETECTED CODE URL IN TEXT: {detected_code_url or 'None explicitly identified'}\n\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"IMPLEMENTATION & EXPERIMENTAL CONTEXT:\n{repro_context}\n"
        )

        res = self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "strictness": strictness},
        )

        if not res.code_link_found and detected_code_url:
            res.code_link_found = detected_code_url

        return res
