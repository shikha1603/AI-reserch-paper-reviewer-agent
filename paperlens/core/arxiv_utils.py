"""ArXiv and Semantic Scholar integration utilities for PaperLens.

Handles arXiv ID parsing, PDF retrieval, and related-work bibliographic search
with direct Atom XML fallback when the `arxiv` SDK is not installed.
"""

import logging
import re
from typing import List, Optional
import xml.etree.ElementTree as ET

import requests
from paperlens.core.schemas import RelatedPaper

logger = logging.getLogger("paperlens.arxiv")

_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "to", "towards",
    "using", "via", "with", "efficient", "novel", "approach", "method",
}


def extract_arxiv_id(query: str) -> Optional[str]:
    """Extracts clean arXiv ID from URL or raw identifier string."""
    cleaned = query.strip()
    match = re.search(
        r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)",
        cleaned,
        re.IGNORECASE,
    )
    return match.group(1) if match else None


def download_arxiv_pdf(arxiv_id: str, timeout: int = 25) -> bytes:
    """Downloads PDF bytes from arXiv servers."""
    clean_id = extract_arxiv_id(arxiv_id) or arxiv_id.strip()
    url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    headers = {"User-Agent": "PaperLens-Research-Reviewer/1.0"}
    logger.info("Downloading arXiv PDF from: %s", url)

    resp = requests.get(url, headers=headers, timeout=timeout)
    if resp.status_code != 200 or len(resp.content) < 500:
        alt_url = f"https://export.arxiv.org/pdf/{clean_id}.pdf"
        resp = requests.get(alt_url, headers=headers, timeout=timeout)
        resp.raise_for_status()

    return resp.content


def _build_search_query(title: str, abstract: str = "") -> str:
    """Extracts salient technical terms from title and abstract for bibliographic search."""
    tokens = re.findall(r"[a-zA-Z0-9\-]{2,}", title.lower())
    keywords = [t for t in tokens if t not in _STOP_WORDS]
    if len(keywords) < 3 and abstract:
        abs_tokens = re.findall(r"[a-zA-Z0-9\-]{3,}", abstract[:500].lower())
        for t in abs_tokens:
            if t not in _STOP_WORDS and t not in keywords:
                keywords.append(t)
            if len(keywords) >= 7:
                break
    return " ".join(keywords[:7]) if keywords else title[:100]


def search_arxiv(query: str, max_results: int = 3) -> List[RelatedPaper]:
    """Queries arXiv API (via `arxiv` package or Atom REST API fallback)."""
    results: List[RelatedPaper] = []
    try:
        import arxiv

        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        client = arxiv.Client()
        for r in client.results(search):
            results.append(
                RelatedPaper(
                    title=r.title.strip().replace("\n", " "),
                    authors=[a.name for a in r.authors],
                    year=r.published.year if r.published else None,
                    url=r.entry_id,
                    relevance_summary=((r.summary or "")[:220].replace("\n", " ").strip() + "..."),
                )
            )
        return results
    except ImportError:
        logger.info("`arxiv` package not installed; querying export.arxiv.org Atom API directly.")
    except Exception as exc:
        logger.warning("arXiv SDK search failed (%s); trying direct Atom API.", exc)

    # Direct Atom API fallback using requests + ElementTree
    try:
        api_url = "https://export.arxiv.org/api/query"
        params = {
            "search_query": f"all:{query}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
        }
        resp = requests.get(api_url, params=params, headers={"User-Agent": "PaperLens/1.0"}, timeout=10)
        if resp.status_code == 200:
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            root = ET.fromstring(resp.text)
            for entry in root.findall("atom:entry", ns):
                title_el = entry.find("atom:title", ns)
                summary_el = entry.find("atom:summary", ns)
                id_el = entry.find("atom:id", ns)
                pub_el = entry.find("atom:published", ns)
                authors = [
                    a.findtext("atom:name", default="", namespaces=ns).strip()
                    for a in entry.findall("atom:author", ns)
                ]
                year = int(pub_el.text[:4]) if pub_el is not None and pub_el.text else None
                title_txt = (title_el.text or "").replace("\n", " ").strip() if title_el is not None else "Untitled"
                sum_txt = (summary_el.text or "").replace("\n", " ").strip() if summary_el is not None else ""
                results.append(
                    RelatedPaper(
                        title=re.sub(r"\s+", " ", title_txt),
                        authors=[a for a in authors if a],
                        year=year,
                        url=id_el.text.strip() if id_el is not None and id_el.text else None,
                        relevance_summary=re.sub(r"\s+", " ", sum_txt)[:220] + "...",
                    )
                )
    except Exception as exc:
        logger.warning("Direct arXiv Atom API query failed: %s", exc)

    return results


def search_semantic_scholar(query: str, max_results: int = 3) -> List[RelatedPaper]:
    """Queries Semantic Scholar Graph API for related papers."""
    results: List[RelatedPaper] = []
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query[:120],
        "limit": max_results,
        "fields": "title,authors,year,url,abstract",
    }
    headers = {"User-Agent": "PaperLens/1.0"}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=8)
        if resp.status_code == 200:
            data = resp.json()
            for item in data.get("data", []):
                authors = [a.get("name", "") for a in item.get("authors", [])]
                abstract = item.get("abstract") or "Related academic publication."
                results.append(
                    RelatedPaper(
                        title=item.get("title", "Unknown Title"),
                        authors=authors,
                        year=item.get("year"),
                        url=item.get("url") or f"https://www.semanticscholar.org/paper/{item.get('paperId')}",
                        relevance_summary=abstract[:220] + "...",
                    )
                )
    except Exception as exc:
        logger.warning("Semantic Scholar query encountered exception: %s", exc)

    return results


def search_related_papers(title: str, abstract: str = "", max_results: int = 4) -> List[RelatedPaper]:
    """Aggregates deduplicated search results across arXiv and Semantic Scholar."""
    query = _build_search_query(title, abstract)
    papers = search_arxiv(query, max_results=max_results)

    if len(papers) < max_results:
        s2_papers = search_semantic_scholar(query, max_results=max_results - len(papers))
        seen_titles = {p.title.lower() for p in papers}
        for sp in s2_papers:
            if sp.title.lower() not in seen_titles:
                papers.append(sp)
                seen_titles.add(sp.title.lower())

    return papers[:max_results]
