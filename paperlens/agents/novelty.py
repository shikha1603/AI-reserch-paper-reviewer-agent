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
            llm_client=llm_client,
        )

    def analyze(
        self,
        paper: ParsedPaper,
        style: str = "NeurIPS",
        strictness: str = "balanced",
        retrieved_context: Optional[str] = None,
    ) -> NoveltyOutput:
        """Executes novelty assessment with live or mocked related literature retrieval."""
        related_papers: List[RelatedPaper] = []
        try:
            related_papers = search_related_papers(
                title=paper.title,
                abstract=paper.abstract,
                max_results=4,
            )
        except Exception:
            pass

        if related_papers:
            related_str = "\n\n".join(
                f"- Title: {p.title} ({p.year or 'N/A'})\n"
                f"  Authors: {', '.join(p.authors[:3])}\n"
                f"  URL: {p.url or 'N/A'}\n"
                f"  Summary: {p.relevance_summary}"
                for p in related_papers
            )
        else:
            related_str = "No external literature retrieved (network offline or API unavailable)."

        paper_context = self.resolve_sections(
            paper,
            ["Related Work", "Introduction", "Method"],
            max_chars=10000,
        )
        if retrieved_context:
            paper_context += f"\n\nRETRIEVED SALIENT CHUNKS:\n{retrieved_context}\n"

        prompt_input = (
            f"PAPER TITLE: {paper.title}\n"
            f"ABSTRACT:\n{paper.abstract}\n\n"
            f"PAPER CLAIMS & RELATED WORK CONTEXT:\n{paper_context}\n\n"
            f"EXTERNAL RETRIEVED PRIOR ART (arXiv / Semantic Scholar):\n{related_str}\n"
        )

        res = self.run(
            input_data=prompt_input,
            style=style,
            strictness=strictness,
            context_hints={"title": paper.title, "strictness": strictness},
        )

        if not res.related_works_found and related_papers:
            res.related_works_found = related_papers

        return res
