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
            llm_client=llm_client
        )

    def analyze(
        self,
        paper: ParsedPaper,
        style: str = "NeurIPS",
        strictness: str = "balanced"
    ) -> ReproducibilityOutput:
        """Executes reproducibility review."""
        # Heuristic search for GitHub or code links across full text
        found_code_urls = re.findall(
            r"https?://(?:www\.)?(?:github\.com|gitlab\.com|anonymous\.4open\.science)/[^\s\)\],]+",
            paper.full_text
        )
        detected_code_url = found_code_urls[0] if found_code_urls else None

        # Build focused text snippet containing experiments, implementation details, and appendix
        exp_text = paper.sections.get("Experiments", "")[:5000]
        method_text = paper.sections.get("Method", "")[:4000]
        results_text = paper.sections.get("Results", "")[:3000]

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"DETECTED CODE URL IN TEXT: {detected_code_url or 'None explicitly identified'}\n\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"METHOD / SETUP EXCERPT:\n{method_text}\n\n"
            f"EXPERIMENTS & IMPLEMENTATION DETAILS:\n{exp_text}\n\n"
            f"RESULTS & REPRODUCIBILITY NOTES:\n{results_text}\n"
        )

        res = self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "strictness": strictness}
        )

        # Fallback detected code URL if model omitted it
        if not res.code_link_found and detected_code_url:
            res.code_link_found = detected_code_url

        return res
