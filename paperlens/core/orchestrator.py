"""Pipeline Orchestrator for PaperLens.

Coordinates the multi-agent peer review workflow:
1. Ingests and parses inputs (PDF, arXiv, or raw text) via ParserAgent.
2. Checks mode-isolated cache (mock vs live model).
3. Checks token budget and runs targeted RAG retrieval for all analytical agents.
4. Dispatches Summarizer, Methodology, Novelty, and Reproducibility agents in parallel.
5. Executes the Critic (devil's advocate) agent with aggregated findings.
6. Invokes the MetaReviewerAgent for calibrated scoring and narrative review.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import io
import logging
import time
from typing import Callable, Optional, Union

from paperlens import config
from paperlens.agents.parser_agent import ParserAgent
from paperlens.agents.summarizer import SummarizerAgent
from paperlens.agents.methodology import MethodologyAgent
from paperlens.agents.novelty import NoveltyAgent
from paperlens.agents.reproducibility import ReproducibilityAgent
from paperlens.agents.critic import CriticAgent
from paperlens.agents.meta_reviewer import MetaReviewerAgent
from paperlens.core import pdf_utils, arxiv_utils, cache
from paperlens.core.retrieval import PaperRetriever
from paperlens.core.schemas import ParsedPaper, FullPaperReview
from paperlens.llm.client import LLMClient

logger = logging.getLogger("paperlens.orchestrator")

ProgressCallback = Callable[[str, str, int], None]


class Orchestrator:
    """Manages the lifecycle, concurrency, RAG routing, and caching of the review pipeline."""

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        use_cache: bool = True,
    ):
        self.llm_client = llm_client or LLMClient()
        self.use_cache = use_cache

        self.parser_agent = ParserAgent(self.llm_client)
        self.summarizer_agent = SummarizerAgent(self.llm_client)
        self.methodology_agent = MethodologyAgent(self.llm_client)
        self.novelty_agent = NoveltyAgent(self.llm_client)
        self.reproducibility_agent = ReproducibilityAgent(self.llm_client)
        self.critic_agent = CriticAgent(self.llm_client)
        self.meta_reviewer_agent = MetaReviewerAgent(self.llm_client)

    def _cache_mode_key(self) -> str:
        """Returns a mode-specific key so mock cache never collides with live LLM reviews."""
        if self.llm_client.mock_mode:
            return "mock"
        return f"live_{self.llm_client.provider}_{self.llm_client.model}"

    def review_paper(
        self,
        source: Union[str, bytes, io.BytesIO],
        source_type: str = "pdf",
        style: str = config.DEFAULT_REVIEW_STYLE,
        strictness: str = config.DEFAULT_STRICTNESS,
        on_progress: Optional[ProgressCallback] = None,
    ) -> FullPaperReview:
        """Executes the complete multi-agent review pipeline."""

        def emit_progress(agent: str, msg: str, pct: int) -> None:
            if on_progress:
                try:
                    on_progress(agent, msg, pct)
                except Exception as exc:
                    logger.debug("Progress callback exception: %s", exc)

        start_time = time.time()
        emit_progress("System", "Ingesting paper input...", 5)

        if source_type == "arxiv":
            emit_progress("ParserAgent", f"Downloading arXiv document ({source})...", 10)
            arxiv_id = arxiv_utils.extract_arxiv_id(str(source)) or str(source)
            pdf_bytes = arxiv_utils.download_arxiv_pdf(arxiv_id)
            raw_text, _ = pdf_utils.extract_text_from_pdf(pdf_bytes)
            resolved_source_type = "arxiv"
        elif source_type == "pdf":
            emit_progress("ParserAgent", "Extracting text from PDF...", 10)
            raw_text, _ = pdf_utils.extract_text_from_pdf(source)
            resolved_source_type = "pdf"
        else:
            raw_text = str(source)
            resolved_source_type = "text"

        emit_progress("ParserAgent", "Segmenting sections and extracting metadata...", 15)
        parsed_paper: ParsedPaper = self.parser_agent.parse(raw_text, source_type=resolved_source_type)

        mode_key = self._cache_mode_key()
        if self.use_cache:
            cached = cache.get_cached_review(parsed_paper.file_hash, style, strictness, mode_key=mode_key)
            if cached:
                emit_progress("System", "Loaded cached review.", 100)
                return cached

        # Context budget & targeted RAG retrieval for long papers
        est_tokens = len(parsed_paper.full_text) // 4
        retrieved_method = None
        retrieved_novelty = None
        retrieved_repro = None
        retrieved_critic = None

        if est_tokens > config.MAX_CONTEXT_TOKENS:
            emit_progress("RAG Retriever", f"Indexing long paper (~{est_tokens} tokens)...", 22)
            retriever = PaperRetriever()
            retriever.build_from_sections(parsed_paper.sections)
            retrieved_method = retriever.retrieve(
                "methodology mathematical formulation theorem proof baselines datasets ablations statistical significance",
                top_k=config.TOP_K_CHUNKS,
            )
            retrieved_novelty = retriever.retrieve(
                "related work prior art contributions novelty comparison existing methods",
                top_k=config.TOP_K_CHUNKS,
            )
            retrieved_repro = retriever.retrieve(
                "github code repository hyperparameters learning rate batch size optimizer gpu hardware random seed dataset split",
                top_k=config.TOP_K_CHUNKS,
            )
            retrieved_critic = retriever.retrieve(
                "limitations failure cases edge cases ethical societal bias compute cost error analysis",
                top_k=config.TOP_K_CHUNKS,
            )
            emit_progress("RAG Retriever", "Extracted targeted context chunks.", 28)

        emit_progress("Orchestrator", "Running core review agents in parallel...", 30)

        summary_res = None
        method_res = None
        novelty_res = None
        repro_res = None

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_agent = {
                executor.submit(self.summarizer_agent.analyze, parsed_paper, style, strictness): "SummarizerAgent",
                executor.submit(self.methodology_agent.analyze, parsed_paper, style, strictness, retrieved_method): "MethodologyAgent",
                executor.submit(self.novelty_agent.analyze, parsed_paper, style, strictness, retrieved_novelty): "NoveltyAgent",
                executor.submit(self.reproducibility_agent.analyze, parsed_paper, style, strictness, retrieved_repro): "ReproducibilityAgent",
            }

            completed_count = 0
            for future in as_completed(future_to_agent):
                agent_name = future_to_agent[future]
                completed_count += 1
                progress_pct = 30 + int((completed_count / 4.0) * 35)
                res = future.result()
                if agent_name == "SummarizerAgent":
                    summary_res = res
                    emit_progress("SummarizerAgent", "Completed executive summary.", progress_pct)
                elif agent_name == "MethodologyAgent":
                    method_res = res
                    emit_progress("MethodologyAgent", "Completed methodology audit.", progress_pct)
                elif agent_name == "NoveltyAgent":
                    novelty_res = res
                    emit_progress("NoveltyAgent", "Completed novelty check.", progress_pct)
                elif agent_name == "ReproducibilityAgent":
                    repro_res = res
                    emit_progress("ReproducibilityAgent", "Completed reproducibility audit.", progress_pct)

        assert summary_res and method_res and novelty_res and repro_res

        emit_progress("CriticAgent", "Running devil's advocate critique...", 72)
        critic_res = self.critic_agent.analyze(
            paper=parsed_paper,
            summary=summary_res,
            methodology=method_res,
            style=style,
            strictness=strictness,
            retrieved_context=retrieved_critic,
        )
        emit_progress("CriticAgent", "Completed adversarial critique.", 82)

        emit_progress("MetaReviewerAgent", "Synthesizing final review and scores...", 88)
        meta_res = self.meta_reviewer_agent.synthesize(
            paper=parsed_paper,
            summary=summary_res,
            methodology=method_res,
            novelty=novelty_res,
            reproducibility=repro_res,
            critic=critic_res,
            style=style,
            strictness=strictness,
        )
        emit_progress("MetaReviewerAgent", f"Completed decision: {meta_res.recommendation}", 96)

        duration = round(time.time() - start_time, 2)
        full_review = FullPaperReview(
            paper_metadata=parsed_paper,
            review_style=style,
            strictness=strictness,
            summary=summary_res,
            methodology=method_res,
            novelty=novelty_res,
            reproducibility=repro_res,
            critic=critic_res,
            meta_review=meta_res,
            created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            duration_seconds=duration,
        )

        if self.use_cache:
            cache.save_cached_review(full_review, mode_key=mode_key)

        emit_progress("System", f"Completed in {duration}s", 100)
        return full_review
