"""File hash caching layer for PaperLens.

Prevents redundant API calls and processing by storing validated FullPaperReview
objects keyed by content SHA-256 hash, review style, and strictness.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from paperlens import config
from paperlens.core.schemas import FullPaperReview

logger = logging.getLogger("paperlens.cache")


def _get_cache_path(file_hash: str, style: str, strictness: str) -> Path:
    """Generates unique file path for cache entry."""
    safe_style = style.replace(" ", "_").lower()
    filename = f"{file_hash}_{safe_style}_{strictness}.json"
    return config.CACHE_DIR / filename


def get_cached_review(file_hash: str, style: str, strictness: str) -> Optional[FullPaperReview]:
    """Retrieves cached FullPaperReview if present and valid."""
    path = _get_cache_path(file_hash, style, strictness)
    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        review = FullPaperReview.model_validate(data)
        logger.info(f"Loaded cached review for hash {file_hash[:8]} ({style}, {strictness})")
        return review
    except Exception as e:
        logger.warning(f"Failed to load cached review ({path}): {e}. Discarding invalid entry.")
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        return None


def save_cached_review(review: FullPaperReview) -> Path:
    """Saves FullPaperReview to local cache."""
    file_hash = review.paper_metadata.file_hash
    path = _get_cache_path(file_hash, review.review_style, review.strictness)
    try:
        data = review.model_dump(mode="json")
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info(f"Saved review to cache: {path.name}")
        return path
    except Exception as e:
        logger.error(f"Error saving review to cache: {e}")
        return path


def clear_cache() -> int:
    """Removes all cached reviews from disk."""
    count = 0
    for p in config.CACHE_DIR.glob("*.json"):
        try:
            p.unlink()
            count += 1
        except Exception:
            pass
    return count
