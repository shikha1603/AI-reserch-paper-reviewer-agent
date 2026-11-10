"""Pipeline Orchestrator for PaperLens.

Coordinates the multi-agent peer review workflow:
1. Ingests and parses inputs (PDF, arXiv, or raw text) via ParserAgent.
2. Checks token budget and initializes RAG retrieval if needed.
3. Dispatches Summarizer, Methodology, Novelty, and Reproducibility agents in parallel.
4. Executes the Critic (devil's advocate) agent with aggregated findings.
5. Invokes the MetaReviewerAgent for calibrated scoring and narrative review.
6. Emits live progress callbacks and handles caching.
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
        use_cache: bool = True
    ):
        self.llm_client = llm_client or LLMClient()
        self.use_cache = use_cache

        # Initialize sub-agents
        self.parser_agent = ParserAgent(self.llm_client)
        self.summarizer_agent = SummarizerAgent(self.llm_client)
        self.methodology_agent = MethodologyAgent(self.llm_client)
        self.novelty_agent = NoveltyAgent(self.llm_client)
        self.reproducibility_agent = ReproducibilityAgent(self.llm_client)
        self.critic_agent = CriticAgent(self.llm_client)
        self.meta_reviewer_agent = MetaReviewerAgent(self.llm_client)

    def review_paper(
        self,
        source: Union[str, bytes, io.BytesIO],
        source_type: str = "pdf",  # "pdf", "arxiv", "text"
        style: str = config.DEFAULT_REVIEW_STYLE,
        strictness: str = config.DEFAULT_STRICTNESS,
        on_progress: Optional[ProgressCallback] = None
    ) -> FullPaperReview:
        """Executes the complete multi-agent review pipeline.

        Args:
            source: PDF bytes/path, arXiv URL/ID string, or pasted text.
            source_type: One of 'pdf', 'arxiv', or 'text'.
            style: Review tone/format ("NeurIPS", "ICLR", "ACL", "Friendly mentor").
            strictness: Bar strictness ("lenient", "balanced", "harsh").
            on_progress: Optional callback accepting (agent_name, status_message, percent).

        Returns:
            FullPaperReview containing all structured analyses and final scores.
        """
        def emit_progress(agent: str, msg: str, pct: int):
            if on_progress:
                try:
                    on_progress(agent, msg, pct)
                except Exception as e:
                    logger.debug(f"Progress callback exception: {e}")

        start_time = time.time()
        emit_progress("System", "Ingesting and resolving paper input...", 5)

        # 1. Ingestion & Raw Text Extraction
        raw_text = ""
        resolved_source_type = source_type

        if source_type == "arxiv":
            emit_progress("ParserAgent", f"Downloading arXiv document ({source})...", 10)
            arxiv_id = arxiv_utils.extract_arxiv_id(str(source)) or str(source)
            pdf_bytes = arxiv_utils.download_arxiv_pdf(arxiv_id)
            raw_text, _ = pdf_utils.extract_text_from_pdf(pdf_bytes)
            resolved_source_type = "arxiv"
        elif source_type == "pdf":
            emit_progress("ParserAgent", "Extracting text from PDF via PyMuPDF...", 10)
            raw_text, _ = pdf_utils.extract_text_from_pdf(source)
            resolved_source_type = "pdf"
        else:
            raw_text = str(source)
            resolved_source_type = "text"

        # 2. Structural Parsing
        emit_progress("ParserAgent", "Segmenting sections and identifying metadata...", 15)
        parsed_paper: ParsedPaper = self.parser_agent.parse(raw_text, source_type=resolved_source_type)

        # 3. Cache Validation
        if self.use_cache:
            cached = cache.get_cached_review(parsed_paper.file_hash, style, strictness)
            if cached:
                emit_progress("System", "Found cached review! Loading results instantly...", 100)
                return cached

        # 4. Context Budget & RAG Check
        est_tokens = len(parsed_paper.full_text) // 4
        retrieved_method_context = None

        if est_tokens > config.MAX_CONTEXT_TOKENS:
            emit_progress("RAG Retriever", f"Paper exceeds token budget (~{est_tokens} tokens). Building vector index...", 22)
            retriever = PaperRetriever()
            retriever.build_from_sections(parsed_paper.sections)
            retrieved_method_context = retriever.retrieve(
                "Methodology mathematical formulation experimental setup ablation studies baselines",
                top_k=config.TOP_K_CHUNKS
            )
            emit_progress("RAG Retriever", "Extracted salient context chunks.", 28)

        # 5. Parallel Execution: Agents 2 - 5
        emit_progress("Orchestrator", "Dispatching Summarizer, Methodology, Novelty, and Reproducibility agents in parallel...", 30)

        summary_res = None
        method_res = None
        novelty_res = None
        repro_res = None

        def run_summarizer():
            return self.summarizer_agent.analyze(parsed_paper, style=style, strictness=strictness)

        def run_methodology():
            return self.methodology_agent.analyze(
                parsed_paper,
                style=style,
                strictness=strictness,
                retrieved_context=retrieved_method_context
            )

        def run_novelty():
            return self.novelty_agent.analyze(parsed_paper, style=style, strictness=strictness)

        def run_reproducibility():
            return self.reproducibility_agent.analyze(parsed_paper, style=style, strictness=strictness)

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_to_agent = {
                executor.submit(run_summarizer): "SummarizerAgent",
                executor.submit(run_methodology): "MethodologyAgent",
                executor.submit(run_novelty): "NoveltyAgent",
                executor.submit(run_reproducibility): "ReproducibilityAgent"
            }

            completed_count = 0
            for future in as_completed(future_to_agent):
                agent_name = future_to_agent[future]
                completed_count += 1
                progress_pct = 30 + int((completed_count / 4.0) * 35)  # 30% to 65%
                res = future.result()
                if agent_name == "SummarizerAgent":
                    summary_res = res
                    emit_progress("SummarizerAgent", "Synthesized core contributions and problem statement.", progress_pct)
                elif agent_name == "MethodologyAgent":
                    method_res = res
                    emit_progress("MethodologyAgent", "Completed technical soundness & ablation audit.", progress_pct)
                elif agent_name == "NoveltyAgent":
                    novelty_res = res
                    emit_progress("NoveltyAgent", "Evaluated novelty delta against prior art.", progress_pct)
                elif agent_name == "ReproducibilityAgent":
                    repro_res = res
                    emit_progress("ReproducibilityAgent", "Audited reproducibility checklist.", progress_pct)

        # Ensure all parallel agents returned results
        assert summary_res and method_res and novelty_res and repro_res

        # 6. Critic Agent (Devil's Advocate)
        emit_progress("CriticAgent", "Running Devil's Advocate interrogation (finding subtle flaws & overclaims)...", 72)
        critic_res = self.critic_agent.analyze(
            paper=parsed_paper,
            summary=summary_res,
            methodology=method_res,
            style=style,
            strictness=strictness
        )
        emit_progress("CriticAgent", "Devil's Advocate critique complete.", 82)

        # 7. Meta-Reviewer Agent
        emit_progress("MetaReviewerAgent", "Synthesizing agent dossiers and calibrating final conference score...", 88)
        meta_res = self.meta_reviewer_agent.synthesize(
            paper=parsed_paper,
            summary=summary_res,
            methodology=method_res,
            novelty=novelty_res,
            reproducibility=repro_res,
            critic=critic_res,
            style=style,
            strictness=strictness
        )
        emit_progress("MetaReviewerAgent", f"Final decision: {meta_res.recommendation} ({meta_res.overall_score}/10)", 96)

        # 8. Assembly & Caching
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
            duration_seconds=duration
        )

        if self.use_cache:
            cache.save_cached_review(full_review)

        emit_progress("System", f"Review successfully generated in {duration}s!", 100)
        return full_review
