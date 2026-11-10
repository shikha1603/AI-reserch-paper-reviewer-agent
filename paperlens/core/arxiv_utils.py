"""ArXiv and Semantic Scholar integration utilities for PaperLens.

Handles arXiv ID parsing, PDF retrieval, and related-work semantic search.
"""

import logging
import re
from typing import List, Optional
import requests
from paperlens.core.schemas import RelatedPaper

logger = logging.getLogger("paperlens.arxiv")


def extract_arxiv_id(query: str) -> Optional[str]:
    """Extracts clean arXiv ID from URL or raw identifier string.

    Examples:
        - "https://arxiv.org/abs/2301.12345" -> "2301.12345"
        - "https://arxiv.org/pdf/2301.12345v2.pdf" -> "2301.12345v2"
        - "2301.12345" -> "2301.12345"
        - "hep-th/9901001" -> "hep-th/9901001"
    """
    cleaned = query.strip()
    match = re.search(r"(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)", cleaned, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def download_arxiv_pdf(arxiv_id: str, timeout: int = 25) -> bytes:
    """Downloads PDF bytes from arXiv export servers.

    Args:
        arxiv_id: Standard arXiv ID (e.g., "2301.12345").
        timeout: HTTP request timeout in seconds.

    Returns:
        Raw PDF file bytes.
    """
    clean_id = extract_arxiv_id(arxiv_id) or arxiv_id.strip()
    url = f"https://arxiv.org/pdf/{clean_id}.pdf"
    headers = {"User-Agent": "PaperLens-Research-Reviewer/1.0 (academic tool)"}
    logger.info(f"Downloading arXiv PDF from: {url}")

    resp = requests.get(url, headers=headers, timeout=timeout)
    if resp.status_code != 200 or len(resp.content) < 500:
        # Fallback to export URL
        alt_url = f"https://export.arxiv.org/pdf/{clean_id}.pdf"
        resp = requests.get(alt_url, headers=headers, timeout=timeout)
        resp.raise_for_status()

    return resp.content


def search_arxiv(query: str, max_results: int = 3) -> List[RelatedPaper]:
    """Queries arXiv API for related publications."""
    results: List[RelatedPaper] = []
    # Try using official arxiv package if installed
    try:
        import arxiv
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )
        client = arxiv.Client()
        for r in client.results(search):
            authors = [a.name for a in r.authors]
            year = r.published.year if r.published else None
            results.append(
                RelatedPaper(
                    title=r.title.strip(),
                    authors=authors,
                    year=year,
                    url=r.entry_id,
                    relevance_summary=(r.summary or "")[:200].strip() + "..."
                )
            )
        return results
    except Exception as e:
        logger.warning(f"ArXiv client search failed ({e}); falling back to Semantic Scholar.")
        return results


def search_semantic_scholar(query: str, max_results: int = 3) -> List[RelatedPaper]:
    """Queries Semantic Scholar Graph API for related papers."""
    results: List[RelatedPaper] = []
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query[:120],  # keep query concise
        "limit": max_results,
        "fields": "title,authors,year,url,abstract"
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
                        relevance_summary=abstract[:200] + "..."
                    )
                )
    except Exception as e:
        logger.warning(f"Semantic Scholar query encountered exception: {e}")

    return results


def search_related_papers(title: str, abstract: str = "", max_results: int = 3) -> List[RelatedPaper]:
    """Aggregates search results across arXiv and Semantic Scholar."""
    # Clean query from title
    clean_title = re.sub(r"[^a-zA-Z0-9\s]", " ", title)
    query = " ".join(clean_title.split()[:8])

    papers = search_arxiv(query, max_results=max_results)
    if len(papers) < max_results:
        s2_papers = search_semantic_scholar(query, max_results=max_results - len(papers))
        papers.extend(s2_papers)

    return papers[:max_results]
