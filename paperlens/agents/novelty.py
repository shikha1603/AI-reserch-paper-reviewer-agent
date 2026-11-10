"""NoveltyAgent for PaperLens.

Queries arXiv and Semantic Scholar for related literature and benchmarks
the submission's novelty delta against external prior art.
"""

from typing import Optional, List
from paperlens.agents.base import Agent
from paperlens.core.schemas import ParsedPaper, NoveltyOutput, RelatedPaper
from paperlens.core.arxiv_utils import search_related_papers
from paperlens.llm.client import LLMClient


class NoveltyAgent(Agent):
    """Assesses originality, novelty delta, and claims against retrieved prior art."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        super().__init__(
            name="NoveltyAgent",
            prompt_filename="novelty.txt",
            output_schema=NoveltyOutput,
            llm_client=llm_client
        )

    def analyze(
        self,
        paper: ParsedPaper,
        style: str = "NeurIPS",
        strictness: str = "balanced"
    ) -> NoveltyOutput:
        """Executes novelty assessment with live or mocked related literature retrieval."""
        # Query arXiv and Semantic Scholar for related papers
        related_papers: List[RelatedPaper] = []
        try:
            related_papers = search_related_papers(
                title=paper.title,
                abstract=paper.abstract,
                max_results=4
            )
        except Exception:
            pass

        # Format related literature context
        related_str = ""
        if related_papers:
            for p in related_papers:
                auth_str = ", ".join(p.authors[:3])
                related_str += f"- Title: {p.title} ({p.year or 'N/A'})\n  Authors: {auth_str}\n  URL: {p.url or 'N/A'}\n  Summary: {p.relevance_summary}\n\n"
        else:
            related_str = "No external literature retrieved or offline mode active."

        rel_work_section = paper.sections.get("Related Work", "")[:3500]
        intro_section = paper.sections.get("Introduction", "")[:3500]

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"PAPER'S OWN RELATED WORK SECTION:\n{rel_work_section}\n\n"
            f"PAPER INTRODUCTION CLAIMS:\n{intro_section}\n\n"
            f"EXTERNAL RETRIEVED PRIOR ART (arXiv / Semantic Scholar):\n{related_str}\n"
        )

        res = self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "strictness": strictness}
        )

        # Merge fetched papers into output if LLM missed them
        if not res.related_works_found and related_papers:
            res.related_works_found = related_papers

        return res
