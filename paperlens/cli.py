"""Command-line interface for PaperLens: AI Research Paper Reviewer.

Enables automated terminal review generation from PDFs, arXiv IDs, or text files
with export to Markdown, JSON, or PDF.
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root and parent to sys.path
BASE_DIR = Path(__file__).resolve().parent
for p in [str(BASE_DIR), str(BASE_DIR.parent)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from paperlens import config
from paperlens.core.orchestrator import Orchestrator
from paperlens.core.export import export_to_markdown, export_to_json, export_to_pdf
from paperlens.core.pdf_utils import ScannedPDFError, CorruptPDFError
from paperlens.llm.client import LLMClient


def setup_cli_logging(verbose: bool = False):
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S"
    )


def main():
    parser = argparse.ArgumentParser(
        description="PaperLens: AI Multi-Agent Research Paper Reviewer",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --pdf samples/sample_paper.pdf --style NeurIPS --out review.md
  python cli.py --arxiv 2307.08691 --style ICLR --strictness harsh --out review.pdf
  python cli.py --mock --pdf samples/sample_paper.pdf --out review.json
        """
    )

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pdf", type=str, help="Path to local PDF research paper.")
    group.add_argument("--arxiv", type=str, help="arXiv paper ID or URL (e.g., 2307.08691).")
    group.add_argument("--text", type=str, help="Path to text or markdown paper file.")

    parser.add_argument(
        "--style",
        type=str,
        default=config.DEFAULT_REVIEW_STYLE,
        choices=config.REVIEW_STYLES,
        help="Review style / conference rubric (default: NeurIPS)."
    )
    parser.add_argument(
        "--strictness",
        type=str,
        default=config.DEFAULT_STRICTNESS,
        choices=config.STRICTNESS_LEVELS,
        help="Review strictness level (default: balanced)."
    )
    parser.add_argument(
        "--out",
        type=str,
        default="review.md",
        help="Output destination path (default: review.md)."
    )
    parser.add_argument(
        "--format",
        type=str,
        default=None,
        choices=["md", "json", "pdf"],
        help="Explicit export format (auto-inferred from --out if omitted)."
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Force offline mock mode without calling LLM APIs."
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass hash-based cache."
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable detailed debug logs."
    )

    args = parser.parse_args()
    setup_cli_logging(args.verbose)

    # Incur mock mode if flag or missing key
    is_mock = args.mock or config.MOCK_MODE
    llm_client = LLMClient(mock_mode=is_mock)
    orchestrator = Orchestrator(llm_client=llm_client, use_cache=not args.no_cache)

    print("\n" + "=" * 65)
    print("  PaperLens: AI Research Paper Reviewer Agent")
    print(f"  Style: {args.style} | Strictness: {args.strictness.capitalize()} | Mock Mode: {is_mock}")
    print("=" * 65 + "\n")

    # Progress listener for CLI
    def cli_progress(agent: str, msg: str, pct: int):
        bar_len = 24
        filled = int(bar_len * pct / 100)
        bar = "█" * filled + "░" * (bar_len - filled)
        sys.stdout.write(f"\r[{bar}] {pct:3d}% | {agent[:16]:<16} | {msg[:35]:<35}")
        sys.stdout.flush()
        if pct >= 100:
            sys.stdout.write("\n")

    # Determine input source
    try:
        if args.pdf:
            pdf_path = Path(args.pdf)
            if not pdf_path.exists():
                print(f"\n[Error] PDF file not found: {args.pdf}", file=sys.stderr)
                sys.exit(1)
            review = orchestrator.review_paper(
                source=str(pdf_path),
                source_type="pdf",
                style=args.style,
                strictness=args.strictness,
                on_progress=cli_progress
            )
        elif args.arxiv:
            review = orchestrator.review_paper(
                source=args.arxiv,
                source_type="arxiv",
                style=args.style,
                strictness=args.strictness,
                on_progress=cli_progress
            )
        else:
            txt_path = Path(args.text)
            if not txt_path.exists():
                print(f"\n[Error] Text file not found: {args.text}", file=sys.stderr)
                sys.exit(1)
            text_content = txt_path.read_text(encoding="utf-8")
            review = orchestrator.review_paper(
                source=text_content,
                source_type="text",
                style=args.style,
                strictness=args.strictness,
                on_progress=cli_progress
            )

    except ScannedPDFError as spe:
        print(f"\n\n[Scanned PDF Warning]: {spe}", file=sys.stderr)
        sys.exit(2)
    except CorruptPDFError as cpe:
        print(f"\n\n[Corrupt PDF Error]: {cpe}", file=sys.stderr)
        sys.exit(2)
    except Exception as e:
        print(f"\n\n[Review Generation Failed]: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

    # Determine export format
    out_path = Path(args.out)
    fmt = (args.format or out_path.suffix.lstrip(".").lower()) or "md"

    if fmt == "json":
        content = export_to_json(review)
        out_path.write_text(content, encoding="utf-8")
    elif fmt == "pdf":
        export_to_pdf(review, output_path=out_path)
    else:
        content = export_to_markdown(review)
        out_path.write_text(content, encoding="utf-8")

    # Print summary card
    m = review.meta_review
    print("\n" + "-" * 65)
    print(f"  PAPER: {review.paper_metadata.title}")
    print(f"  RECOMMENDATION : {m.recommendation.upper()}")
    print(f"  OVERALL SCORE  : {m.overall_score} / 10  (Confidence: {m.confidence_score} / 5)")
    print(f"  DIMENSIONS     : Soundness {m.soundness_score}/4 | Novelty {m.novelty_score}/4 | Clarity {m.clarity_score}/4 | Significance {m.significance_score}/4")
    print(f"  REPRODUCIBILITY: {review.reproducibility.reproducibility_score} / 10")
    print(f"  EXPORTED TO    : {out_path.resolve()} ({fmt.upper()})")
    print("-" * 65 + "\n")


if __name__ == "__main__":
    main()
