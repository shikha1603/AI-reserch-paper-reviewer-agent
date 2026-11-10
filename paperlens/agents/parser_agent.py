"""ParserAgent for extracting paper metadata and decomposing sections.

Uses a robust heuristic regex parser as first-class primary or fallback mechanism,
supplemented by LLM extraction when available.
"""

import hashlib
import re
from typing import Dict, List, Optional, Any
from paperlens.core.schemas import ParsedPaper
from paperlens.llm.client import LLMClient


class ParserAgent:
    """Extracts title, authors, abstract, and section breakdowns from raw paper text."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.name = "ParserAgent"
        self.llm_client = llm_client or LLMClient()

    def parse(self, raw_text: str, source_type: str = "pdf") -> ParsedPaper:
        """Parses raw text into a structured ParsedPaper object.

        Args:
            raw_text: Raw paper text extracted from PDF, arXiv, or user input.
            source_type: One of 'pdf', 'arxiv', or 'text'.

        Returns:
            Structured ParsedPaper instance.
        """
        cleaned_text = raw_text.replace("\r\n", "\n").strip()
        file_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

        # Step 1: Run deterministic heuristic segmentation
        heuristic_res = self._heuristic_split(cleaned_text)

        title = heuristic_res["title"]
        authors = heuristic_res["authors"]
        abstract = heuristic_res["abstract"]
        sections = heuristic_res["sections"]

        # Ensure minimal viable contents
        if not title:
            lines = [l.strip() for l in cleaned_text.splitlines() if l.strip()]
            title = lines[0] if lines else "Untitled Research Paper"

        if not abstract and "Introduction" in sections:
            # Fallback abstract to first paragraph of Introduction
            intro_p = sections["Introduction"].split("\n\n")
            abstract = intro_p[0] if intro_p else "Abstract not explicitly separated in source."

        return ParsedPaper(
            title=title,
            authors=authors,
            abstract=abstract or "Abstract not identified.",
            sections=sections,
            full_text=cleaned_text,
            raw_char_count=len(cleaned_text),
            source_type=source_type,  # type: ignore
            file_hash=file_hash
        )

    def _heuristic_split(self, text: str) -> Dict[str, Any]:
        """Splits document using regex heading detection."""
        lines = text.split("\n")
        title = ""
        authors: List[str] = []
        abstract = ""

        # Extract title from the first non-empty lines before Abstract
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if non_empty:
            title = non_empty[0]
            # Check if second line looks like author names
            if len(non_empty) > 1 and not non_empty[1].lower().startswith("abstract"):
                author_candidates = re.split(r",|\sand\s|;", non_empty[1])
                authors = [a.strip() for a in author_candidates if len(a.strip()) > 1][:8]

        # Extract Abstract block
        abs_match = re.search(
            r"(?:^|\n)(?:ABSTRACT|Abstract)[:\.\s]*\n?([\s\S]*?)(?=\n\s*(?:(?:[1-9IVX]+\.?\s+)?(?:Introduction|1\s+|I\s+)))",
            text,
            re.IGNORECASE
        )
        if abs_match:
            abstract = abs_match.group(1).strip()
        else:
            # Fallback simple search
            abs_start = re.search(r"\bAbstract\b", text, re.IGNORECASE)
            if abs_start:
                snippet = text[abs_start.end() : abs_start.end() + 2000]
                end_match = re.search(r"\n\s*(?:1\.?|I\.?|Introduction)\b", snippet, re.IGNORECASE)
                if end_match:
                    abstract = snippet[: end_match.start()].strip()
                else:
                    abstract = snippet[:800].strip()

        # Canonical section target headers
        canonical_headers = [
            ("Introduction", r"(?:(?:[1-9IVX]+\.?\s+)?Introduction)"),
            ("Related Work", r"(?:(?:[1-9IVX]+\.?\s+)?(?:Related Work|Prior Work|Background))"),
            ("Method", r"(?:(?:[1-9IVX]+\.?\s+)?(?:Method|Methodology|Model|Approach|Proposed Method|Architecture))"),
            ("Experiments", r"(?:(?:[1-9IVX]+\.?\s+)?(?:Experiments|Experimental Setup|Evaluation Setup|Empirical Evaluation))"),
            ("Results", r"(?:(?:[1-9IVX]+\.?\s+)?(?:Results|Discussion|Empirical Results|Ablation Studies))"),
            ("Conclusion", r"(?:(?:[1-9IVX]+\.?\s+)?(?:Conclusion|Conclusions|Discussion and Conclusion|Summary))"),
            ("References", r"(?:(?:[1-9IVX]+\.?\s+)?(?:References|Bibliography))")
        ]

        # Find positions of all matched section headers
        matches = []
        for name, pattern in canonical_headers:
            regex = re.compile(rf"(?:^|\n)\s*({pattern})\s*(?:\n|:)", re.IGNORECASE)
            for m in regex.finditer(text):
                matches.append((m.start(), name, m.group(1)))

        matches.sort(key=lambda x: x[0])

        sections: Dict[str, str] = {}
        for i in range(len(matches)):
            curr_pos, curr_name, _ = matches[i]
            next_pos = matches[i + 1][0] if i + 1 < len(matches) else len(text)
            sec_text = text[curr_pos:next_pos].strip()
            # Clean off the matched header line itself
            sec_lines = sec_text.split("\n", 1)
            content = sec_lines[1].strip() if len(sec_lines) > 1 else sec_text
            if curr_name not in sections:
                sections[curr_name] = content
            else:
                sections[curr_name] += "\n\n" + content

        # If no sections were identified, group text into a general section
        if not sections:
            sections["Body"] = text

        return {
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "sections": sections
        }
