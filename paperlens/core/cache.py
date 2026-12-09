"""File hash caching layer for PaperLens.

Prevents redundant API calls by storing validated FullPaperReview objects keyed
by content SHA-256 hash, review style, strictness, and execution mode (mock vs live model).
"""

import json
import logging
import re
from pathlib import Path
from typing import Optional

from paperlens import config
from paperlens.core.schemas import FullPaperReview

logger = logging.getLogger("paperlens.cache")


def _get_cache_path(file_hash: str, style: str, strictness: str, mode_key: str = "default") -> Path:
    """Generates unique file path for cache entry."""
    safe_style = style.replace(" ", "_").lower()
    safe_mode = re.sub(r"[^a-zA-Z0-9_\-]", "_", mode_key.lower())
    filename = f"{file_hash}_{safe_style}_{strictness}_{safe_mode}.json"
    return config.CACHE_DIR / filename


def get_cached_review(
    file_hash: str,
    style: str,
    strictness: str,
    mode_key: str = "default",
) -> Optional[FullPaperReview]:
    """Retrieves cached FullPaperReview if present and valid."""
    path = _get_cache_path(file_hash, style, strictness, mode_key)
    if not path.exists():
        return None

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        review = FullPaperReview.model_validate(data)
        logger.info("Loaded cached review for hash %s (%s, %s, %s)", file_hash[:8], style, strictness, mode_key)
        return review
    except Exception as exc:
        logger.warning("Failed to load cached review (%s): %s. Discarding invalid entry.", path, exc)
        try:
            path.unlink(missing_ok=True)
        except Exception:
            pass
        return None


def save_cached_review(review: FullPaperReview, mode_key: str = "default") -> Path:
    """Saves FullPaperReview to local cache."""
    file_hash = review.paper_metadata.file_hash
    path = _get_cache_path(file_hash, review.review_style, review.strictness, mode_key)
    try:
        data = review.model_dump(mode="json")
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        logger.info("Saved review to cache: %s", path.name)
        return path
    except Exception as exc:
        logger.error("Error saving review to cache: %s", exc)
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
