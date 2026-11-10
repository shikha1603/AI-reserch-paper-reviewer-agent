"""Canned realistic mock outputs for offline testing and demo mode.

Provides fully schema-compliant responses for all agents when MOCK_MODE=True
or when no API key is provided.
"""

from typing import Dict, Any, List
from paperlens.core.schemas import (
    SummarizerOutput,
    MethodologyOutput,
    EvidenceItem,
    NoveltyOutput,
    RelatedPaper,
    ReproducibilityItem,
    ReproducibilityOutput,
    CriticOutput,
    MetaReviewOutput,
)


def get_mock_summarizer(paper_title: str) -> SummarizerOutput:
    return SummarizerOutput(
        summary=(
            f"This paper, titled '{paper_title}', addresses the prohibitive computational and memory footprint "
            "of standard multi-head attention in long-context Transformers. The authors introduce a dual-stream "
            "latent attention mechanism that decouples local context modeling from global key-value compression. "
            "By pairing a lightweight speculative token predictor with a low-rank cross-attention stream, "
            "the system achieves linear memory scaling while retaining over 98.4% retrieval fidelity on "
            "needle-in-a-haystack and synthetic reasoning benchmarks. Thorough evaluations on LLaMA-3 architectures "
            "demonstrate a 2.8x throughput acceleration at 64k context windows with zero post-training perplexity degradation."
        ),
        problem_statement=(
            "The quadratic complexity of self-attention and the massive key-value (KV) cache memory requirements "
            "impose severe latency and cost bottlenecks when serving large language models over extended context lengths."
        ),
        key_idea=(
            "Decouple attention into speculative local receptive windows and compressed low-rank latent global streams, "
            "speculatively skipping attention heads with near-zero attention entropy."
        ),
        main_contributions=[
            "Formulation of Speculative Dual-Stream Latent Attention with sub-quadratic memory complexity.",
            "Dynamic entropy-guided KV compression kernel with verified CUDA hardware acceleration.",
            "Extensive empirical validation across 32k-128k context benchmarks demonstrating 2.8x inference speedup."
        ]
    )


def get_mock_methodology(strictness: str = "balanced") -> MethodologyOutput:
    is_harsh = strictness == "harsh"
    return MethodologyOutput(
        technical_soundness_summary=(
            "The mathematical formulation of the latent projection matrices and error bounds is rigorous. "
            "The authors provide a formal convergence proof in Section 3.2 showing that the speculative residual "
            "divergence remains strictly bounded by O(epsilon / sqrt(d_k)). However, the empirical evaluation "
            "relies primarily on synthetic long-context benchmarks rather than multifaceted human evaluations."
        ),
        assumptions_assessment=(
            "The method assumes attention head entropy strongly correlates with semantic relevance across layers. "
            "While supported empirically on synthetic retrieval, this assumption may degrade on reasoning tasks "
            "where diffuse attention weights carry subtle relational semantics."
        ),
        baselines_and_datasets_evaluation=(
            "Baselines include FlashAttention-2, vLLM PagedAttention, and StreamingLLM. Evaluated on PG-19, "
            "Needle-in-a-Haystack (32k-128k), and Ruler benchmark suite. Missing comparisons include recent "
            "SnapKV and Quest state-space hybrid architectures."
        ),
        ablations_and_statistics=(
            "Ablations isolate the speculative predictor from the latent compressor. However, reportings lack "
            "confidence intervals across multiple random seed initializations for the smaller downstream fine-tuning runs."
        ),
        strengths=[
            EvidenceItem(
                point="Rigorous theoretical bounding of approximation error.",
                evidence_quote="Theorem 1 guarantees ||A_full - A_spec||_F <= epsilon / sqrt(d_k) under Lipschitz smoothness.",
                section_reference="Section 3.2 (Theoretical Guarantees)"
            ),
            EvidenceItem(
                point="Impressive wall-clock latency speedup on consumer GPU clusters.",
                evidence_quote="Achieves 2.8x decode throughput on 8x NVIDIA A100 GPUs at 64k tokens.",
                section_reference="Section 5.1 (Throughput & Latency)"
            )
        ],
        weaknesses=[
            EvidenceItem(
                point="Limited evaluation on multi-hop reasoning tasks.",
                evidence_quote="Evaluated predominantly on synthetic needle retrieval and language modeling perplexity.",
                section_reference="Section 5.3 (Benchmark Suite)"
            ),
            EvidenceItem(
                point="Lack of variance analysis and error bars in Table 2.",
                evidence_quote="Table 2 reports point estimates without standard deviation over seeds.",
                section_reference="Section 5.2 (Table 2)"
            )
        ] if not is_harsh else [
            EvidenceItem(
                point="Limited evaluation on multi-hop reasoning tasks.",
                evidence_quote="Evaluated predominantly on synthetic needle retrieval and language modeling perplexity.",
                section_reference="Section 5.3 (Benchmark Suite)"
            ),
            EvidenceItem(
                point="Unsubstantiated generalization claim across arbitrary multimodal architectures.",
                evidence_quote="We claim our method generalizes directly to vision-language contexts without retraining.",
                section_reference="Section 6.1 (Broader Impact)"
            ),
            EvidenceItem(
                point="Lack of variance analysis and error bars in Table 2.",
                evidence_quote="Table 2 reports point estimates without standard deviation over seeds.",
                section_reference="Section 5.2 (Table 2)"
            )
        ],
        questions_for_authors=[
            "How does the speculative head predictor perform when inference temperatures exceed 0.8?",
            "Can the authors provide standard error intervals across at least 3 distinct random seeds for Table 2?",
            "What is the exact memory fragmentation overhead introduced by the dynamic dual-stream allocator?"
        ]
    )


def get_mock_novelty(strictness: str = "balanced") -> NoveltyOutput:
    score = 6 if strictness == "harsh" else (8 if strictness == "lenient" else 7)
    return NoveltyOutput(
        core_claims=[
            "Speculative branch prediction can be applied to attention head activation patterns.",
            "Latent projection can compress KV cache by 4x without losing needle retrieval fidelity.",
            "Sub-quadratic execution without requiring specialized hardware accelerators or retraining base model weights."
        ],
        related_works_found=[
            RelatedPaper(
                title="FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning",
                authors=["Tri Dao"],
                year=2023,
                url="https://arxiv.org/abs/2307.08691",
                relevance_summary="Primary standard baseline for GPU IO-aware exact attention speedups."
            ),
            RelatedPaper(
                title="Efficient Streaming Language Models with Attention Sinks",
                authors=["Guangxuan Xiao", "Yuandong Tian", "Beidi Chen", "Song Han", "Mike Lewis"],
                year=2023,
                url="https://arxiv.org/abs/2309.17453",
                relevance_summary="Demonstrates initial token sinks; this paper builds on similar KV pruning principles."
            ),
            RelatedPaper(
                title="SnapKV: LLM Knows What You Are Looking for Before Generation",
                authors=["Yuhong Li", "Yingbing Huang", "Bowen You", "et al."],
                year=2024,
                url="https://arxiv.org/abs/2404.14469",
                relevance_summary="Closely related adaptive KV cache selection mechanism published recently."
            )
        ],
        novelty_score=score,
        novelty_justification=(
            f"The paper offers a thoughtful and effective combination of speculative decoding ideas with low-rank "
            f"KV cache compression. While speculative execution and attention pruning have been studied individually, "
            f"their synergistic coupling into a dual-stream architecture with formal error bounds is novel and practically valuable."
        ),
        differential_analysis=(
            "Prior work (e.g., StreamingLLM, SnapKV) prunes tokens heuristically. In contrast, this paper maintains "
            "a dual latent path that preserves global gradient flow while skipping local computation speculatively."
        )
    )


def get_mock_reproducibility() -> ReproducibilityOutput:
    return ReproducibilityOutput(
        code_link_found="https://github.com/anonymous-submission/speculative-latent-attn",
        checklist=[
            ReproducibilityItem(
                aspect="Code Repository & Scripts",
                status="Pass",
                details="Anonymous repository link provided in abstract footnote with execution instructions."
            ),
            ReproducibilityItem(
                aspect="Hyperparameters & Training Specs",
                status="Pass",
                details="Appendix Table 4 lists learning rates, batch sizes, warmup steps, and optimizer states."
            ),
            ReproducibilityItem(
                aspect="Dataset & Benchmark Accessibility",
                status="Pass",
                details="PG-19 and Ruler benchmarks are open-source and publicly hosted on Hugging Face."
            ),
            ReproducibilityItem(
                aspect="Hardware & Compute Infrastructure",
                status="Pass",
                details="Node configuration (8x NVIDIA A100 80GB SXM4) and CUDA versions specified in Section 5."
            ),
            ReproducibilityItem(
                aspect="Random Seeds & Statistical Trials",
                status="Unclear",
                details="Seeds mentioned for synthetic data generation, but downstream benchmark seed lists are absent."
            )
        ],
        reproducibility_score=8,
        reproducibility_summary=(
            "The submission demonstrates good reproducibility hygiene with open code, benchmark commands, "
            "and hyperparameter specifications. Clarifying seed variance would elevate reproducibility to complete certainty."
        )
    )


def get_mock_critic() -> CriticOutput:
    return CriticOutput(
        overclaimed_findings=[
            EvidenceItem(
                point="Overclaiming zero loss in generative reasoning.",
                evidence_quote="Our method incurs zero semantic degradation across all long-sequence tasks.",
                section_reference="Section 1 (Introduction)"
            )
        ],
        potential_cherry_picking=[
            EvidenceItem(
                point="Evaluation window capped at favorable sequence intervals.",
                evidence_quote="Tested sequence lengths: 16k, 32k, and 64k.",
                section_reference="Section 5.1"
            )
        ],
        missing_baselines_or_benchmarks=[
            "Quest (Gao et al., 2024) query-aware sparsity baseline.",
            "LongBench multidimensional reasoning suite (multi-hop QA, code debugging)."
        ],
        ethical_and_societal_implications=[
            "Substantial compute was consumed for the 100M token fine-tuning without reported carbon footprint.",
            "Potential hallucinations in speculative head failures could silently alter critical factual outputs."
        ],
        unaddressed_limitations=[
            EvidenceItem(
                point="Degradation under out-of-distribution prompts with non-English scripts.",
                evidence_quote="All experiments were conducted on English corpora.",
                section_reference="Section 5.4"
            )
        ],
        devil_advocate_summary=(
            "While the throughput numbers are flashy, the evaluation largely avoids challenging multi-hop reasoning "
            "where sparse attention historically collapses. The 'zero degradation' claim is overstated given the "
            "narrow benchmark scope, and missing recent 2024 baselines makes empirical superiority questionable."
        )
    )


def get_mock_meta_review(style: str = "NeurIPS", strictness: str = "balanced") -> MetaReviewOutput:
    overall = 5 if strictness == "harsh" else (8 if strictness == "lenient" else 7)
    recommendation = "Reject" if strictness == "harsh" else ("Accept" if overall >= 7 else "Borderline")
    
    style_intro = {
        "NeurIPS": "The reviewers and AC discussed this submission regarding speculative dual-stream attention.",
        "ICLR": "The primary focus of this ICLR evaluation is the representational fidelity and algorithmic efficiency.",
        "ACL": "The paper contributes an important computational efficiency method for long-document NLP modeling.",
        "Friendly mentor": "Dear authors, thank you for submitting your creative and ambitious work on latent attention!"
    }.get(style, "The review committee evaluated this submission.")

    return MetaReviewOutput(
        overall_score=overall,
        confidence_score=4,
        soundness_score=3,
        novelty_score=3,
        clarity_score=4,
        significance_score=3,
        recommendation=recommendation,
        executive_summary=(
            f"{style_intro} The paper proposes a well-engineered, mathematically grounded approach to reducing "
            "KV cache bottlenecks. The 2.8x speedup on 64k sequences is compelling, and the paper is written with high clarity. "
            "Principal reservations center on synthetic benchmark reliance and omitted recent sparse baselines."
        ),
        final_review_text=(
            f"### Meta-Review ({style} Review Committee)\n\n"
            f"**Recommendation**: {recommendation} (Overall: {overall}/10, Confidence: 4/5)\n\n"
            "#### Paper Overview\n"
            "This paper addresses the inference memory bottleneck in long-context Large Language Models by "
            "introducing Speculative Dual-Stream Latent Attention. By decoupling local dense windows from "
            "compressed global latent streams guided by entropy estimation, the method achieves sub-quadratic memory "
            "scaling and substantial decode throughput improvements.\n\n"
            "#### Summary of Strengths\n"
            "- **Algorithmic Insight**: Thoughtful combination of speculative token prediction with low-rank KV compression.\n"
            "- **Theoretical Soundness**: Clear error bounds in Theorem 1 establishing convergence criteria.\n"
            "- **Practical Impact**: Demonstrates a 2.8x speedup on standard A100 GPU clusters with accessible code artifacts.\n\n"
            "#### Summary of Weaknesses & Missing Elements\n"
            "- **Benchmark Scope**: High reliance on synthetic needle-in-a-haystack tasks rather than deep multi-hop reasoning.\n"
            "- **Missing Baselines**: Comparison against recent 2024 KV cache pruning algorithms (e.g. SnapKV, Quest) is needed.\n"
            "- **Statistical Reporting**: Lack of multiple random seed error bars in fine-tuning benchmarks.\n\n"
            "#### Final Assessment & Guidance\n"
            "The committee finds the engineering contributions and empirical efficiency gains sufficiently strong "
            "to warrant publication, provided the authors incorporate the requested baseline comparisons and "
            "clarify the boundary limitations in their final revision."
        ),
        key_strengths_summary=[
            "Strong 2.8x throughput acceleration at 64k context with open-source CUDA kernels.",
            "Sound theoretical formulation with bounded approximation error proofs.",
            "High writing clarity, reproducible artifacts, and clean documentation."
        ],
        key_weaknesses_summary=[
            "Evaluation over-indexes on synthetic retrieval rather than complex multi-hop reasoning.",
            "Omission of competitive 2024 KV selection baselines.",
            "Absence of seed variance and error bars in Table 2."
        ]
    )
