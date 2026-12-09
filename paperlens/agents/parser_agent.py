"""ParserAgent for extracting paper metadata and decomposing sections.

Combines PDF text normalization, multi-pattern academic heading segmentation,
and LLM-assisted metadata extraction (when running in live mode).
"""

import hashlib
import logging
import re
from typing import Dict, List, Optional, Any

from pydantic import BaseModel, Field

from paperlens import config
from paperlens.core.schemas import ParsedPaper
from paperlens.llm.client import LLMClient

logger = logging.getLogger("paperlens.parser")


class _MetadataExtraction(BaseModel):
    """Structured metadata extracted by LLM for ambiguous PDF headers."""
    title: str = Field(..., description="Exact paper title.")
    authors: List[str] = Field(default_factory=list, description="List of author names.")
    abstract: str = Field(..., description="Full paper abstract.")


_NOISE_LINE_PATTERNS = [
    re.compile(r"^arXiv:\d{4}\.\d+(?:v\d+)?\s*(\[[^\]]+\])?\s*(\d{1,2}\s+\w+\s+\d{4})?$", re.IGNORECASE),
    re.compile(r"^(Preprint|Under review|Published as a conference paper|Workshop paper).*$", re.IGNORECASE),
    re.compile(r"^\d{1,3}$"),  # bare page numbers
]


def clean_extracted_text(raw_text: str) -> str:
    """Normalizes line endings, repairs hyphenated wraps, and strips arXiv stamps."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Repair word-\nnext line-break hyphenation common in two-column PDFs
    text = re.sub(r"([A-Za-z]{2,})-\n([a-z]{2,})", r"\1\2", text)

    cleaned_lines: List[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if any(pat.match(stripped) for pat in _NOISE_LINE_PATTERNS):
            continue
        cleaned_lines.append(line)

    normalized = "\n".join(cleaned_lines)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


class ParserAgent:
    """Extracts title, authors, abstract, and section breakdowns from raw paper text."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.name = "ParserAgent"
        self.llm_client = llm_client or LLMClient()

    def parse(self, raw_text: str, source_type: str = "pdf") -> ParsedPaper:
        """Parses raw text into a structured ParsedPaper object."""
        cleaned_text = clean_extracted_text(raw_text)
        file_hash = hashlib.sha256(cleaned_text.encode("utf-8")).hexdigest()

        heuristic_res = self._heuristic_split(cleaned_text)
        title = heuristic_res["title"]
        authors = heuristic_res["authors"]
        abstract = heuristic_res["abstract"]
        sections = heuristic_res["sections"]

        # In live mode, refine title/authors/abstract with LLM to handle two-column PDF layouts
        if not self.llm_client.mock_mode and len(cleaned_text) > 100:
            try:
                prompt_path = config.PROMPTS_DIR / "parser.txt"
                sys_prompt = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else None
                header_slice = cleaned_text[:5500]
                meta = self.llm_client.generate(
                    prompt=(
                        "Extract the exact title, authors list (names only, no emails/affiliations), "
                        "and abstract from the beginning of this research paper:\n\n"
                        f"{header_slice}"
                    ),
                    schema_class=_MetadataExtraction,
                    system_prompt=sys_prompt,
                    temperature=0.0,
                )
                if meta.title and len(meta.title.strip()) > 3:
                    title = meta.title.strip()
                if meta.authors:
                    authors = [a.strip() for a in meta.authors if a.strip()]
                if meta.abstract and len(meta.abstract.strip()) > 30:
                    abstract = meta.abstract.strip()
            except Exception as exc:
                logger.warning("LLM metadata extraction failed (%s); keeping heuristic metadata.", exc)

        if not title:
            lines = [ln.strip() for ln in cleaned_text.splitlines() if ln.strip()]
            title = lines[0] if lines else "Untitled Research Paper"

        if not abstract and "Introduction" in sections:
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
            file_hash=file_hash,
        )

    def _heuristic_split(self, text: str) -> Dict[str, Any]:
        """Splits document using academic section heading detection."""
        lines = text.split("\n")
        non_empty = [ln.strip() for ln in lines if ln.strip()]

        title = ""
        authors: List[str] = []
        abstract = ""

        # Find where Abstract or Section 1 begins to bound title/authors header block
        abs_header = re.search(r"(?:^|\n)\s*ABSTRACT\b", text, re.IGNORECASE)
        intro_header = re.search(r"(?:^|\n)\s*(?:1\.?\s+|I\.?\s+)?INTRODUCTION\b", text, re.IGNORECASE)
        header_end = len(text)
        if abs_header:
            header_end = abs_header.start()
        elif intro_header:
            header_end = intro_header.start()

        header_lines = [ln.strip() for ln in text[: min(header_end, 2000)].split("\n") if ln.strip()]
        if header_lines:
            # Accumulate title lines until an email, affiliation, or comma-separated author line
            title_parts = [header_lines[0]]
            idx = 1
            while idx < len(header_lines) and idx < 3:
                ln = header_lines[idx]
                if "@" in ln or "university" in ln.lower() or "institute" in ln.lower() or "," in ln:
                    break
                if len(ln.split()) >= 2 and len(title_parts[0].split()) < 14 and not re.search(r"\d", ln):
                    # Heuristic: second line could still be wrapped title if short and no commas
                    if idx == 1 and len(header_lines) > 2 and ("," in header_lines[2] or "@" in header_lines[2]):
                        title_parts.append(ln)
                        idx += 1
                        continue
                break
            title = " ".join(title_parts)

            # Extract candidate author names from lines after title
            author_lines = [
                ln for ln in header_lines[idx:]
                if "@" not in ln
                and "http" not in ln.lower()
                and not re.match(r"^(department|school|faculty|university|institute|google|meta|microsoft|stanford|mit)\b", ln, re.IGNORECASE)
            ]
            if author_lines:
                raw_auth = re.sub(r"[∗†‡§¶\d]+", "", author_lines[0])
                candidates = re.split(r",|\sand\s|;", raw_auth)
                authors = [a.strip() for a in candidates if 1 < len(a.strip()) < 50][:10]
        elif non_empty:
            title = non_empty[0]

        # Extract Abstract block
        abs_match = re.search(
            r"(?:^|\n)\s*ABSTRACT[:\.\s]*\n?([\s\S]*?)(?=\n\s*(?:(?:[1-9IVX]+\.?\s+)?(?:INTRODUCTION|Keywords|1\s+Introduction|I\.\s+Introduction)\b))",
            text,
            re.IGNORECASE,
        )
        if abs_match:
            abstract = abs_match.group(1).strip()
        elif abs_header:
            snippet = text[abs_header.end() : abs_header.end() + 2500].lstrip(" .:\n")
            end_match = re.search(r"\n\s*(?:1\.?\s+|I\.?\s+)?INTRODUCTION\b", snippet, re.IGNORECASE)
            abstract = snippet[: end_match.start()].strip() if end_match else snippet[:1200].strip()

        # Canonical section target headers (supports numbered, Roman numeral, and bare headings)
        num_prefix = r"(?:(?:[1-9]\d?(?:\.\d+)?|[IVX]+)\.?\s+)?"
        canonical_headers = [
            ("Introduction", rf"{num_prefix}(?:Introduction|Overview)"),
            ("Related Work", rf"{num_prefix}(?:Related\s+Work|Prior\s+Work|Background(?:\s+and\s+Related\s+Work)?|Literature\s+Review)"),
            ("Method", rf"{num_prefix}(?:Method|Methodology|Methods|Model|Approach|Proposed\s+Method|Architecture|Framework|Problem\s+Formulation)"),
            ("Experiments", rf"{num_prefix}(?:Experiments|Experimental\s+Setup|Experimental\s+Evaluation|Evaluation(?:\s+Setup)?|Empirical\s+Evaluation|Implementation\s+Details)(?:\s+(?:and|&)\s+(?:Evaluation|Benchmarks|Setup|Analysis|Results))?"),
            ("Results", rf"{num_prefix}(?:Results(?:\s+and\s+Discussion)?|Discussion|Empirical\s+Results|Findings|Ablation\s+Studies?|Analysis)"),
            ("Limitations", rf"{num_prefix}(?:Limitations|Broader\s+Impact|Ethical\s+Considerations|Ethics\s+Statement)"),
            ("Conclusion", rf"{num_prefix}(?:Conclusions?|Discussion\s+and\s+Conclusions?|Summary(?:\s+and\s+Future\s+Work)?)"),
            ("References", rf"(?:(?:[1-9]\d?|[IVX]+)\.?\s+)?(?:References|Bibliography)"),
            ("Appendix", rf"(?:Appendix(?:\s+[A-Z0-9]+)?|Supplementary\s+Material)"),
        ]

        matches = []
        for name, pattern in canonical_headers:
            # Match headings at start of line, optionally followed by whitespace/colon before newline or end
            regex = re.compile(rf"(?:^|\n)\s*({pattern})\s*:?\s*(?=\n|$)", re.IGNORECASE)
            for m in regex.finditer(text):
                matches.append((m.start(), m.end(), name, m.group(1)))

        matches.sort(key=lambda x: x[0])

        # Deduplicate overlapping matches at the same position
        deduped = []
        last_pos = -1
        for m in matches:
            if m[0] > last_pos + 2:
                deduped.append(m)
                last_pos = m[0]

        sections: Dict[str, str] = {}
        for i, (curr_start, curr_end, curr_name, _) in enumerate(deduped):
            next_start = deduped[i + 1][0] if i + 1 < len(deduped) else len(text)
            content = text[curr_end:next_start].strip()
            if not content:
                continue
            if curr_name not in sections:
                sections[curr_name] = content
            else:
                sections[curr_name] += "\n\n" + content

        if not sections:
            sections["Body"] = text

        return {
            "title": title,
            "authors": authors,
            "abstract": abstract,
            "sections": sections,
        }
