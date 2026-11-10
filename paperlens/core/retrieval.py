"""Chunking and vector retrieval (RAG) module for PaperLens.

Implements semantic search over long research papers using SentenceTransformers
and FAISS. Falls back gracefully to lexical/keyword retrieval if dependencies
are unavailable or paper is within context limits.
"""

import logging
import math
import re
from typing import List, Dict, Optional, Tuple

from paperlens import config

logger = logging.getLogger("paperlens.retrieval")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
    """Splits text into overlapping sliding window chunks, respecting paragraph breaks."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    paragraphs = text.split("\n\n")
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for p in paragraphs:
        p_len = len(p)
        if current_len + p_len > chunk_size and current_chunk:
            chunk_str = "\n\n".join(current_chunk)
            chunks.append(chunk_str)
            # Maintain overlap by retaining the trailing paragraph if reasonable
            if len(current_chunk) > 1 and len(current_chunk[-1]) < overlap:
                current_chunk = [current_chunk[-1], p]
                current_len = len(current_chunk[0]) + p_len
            else:
                current_chunk = [p]
                current_len = p_len
        else:
            current_chunk.append(p)
            current_len += p_len

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return chunks


class PaperRetriever:
    """Manages chunk embedding, indexing with FAISS, and semantic query retrieval."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[Dict[str, str]] = []  # dict with 'section', 'text'
        self.use_dense: bool = False
        self._embedder = None
        self._index = None

        # Check for sentence_transformers & faiss availability
        try:
            import faiss
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self._faiss = faiss
            self.use_dense = True
        except Exception as e:
            logger.info(f"Dense RAG dependencies not fully loaded ({e}). Using lexical fallback retriever.")
            self.use_dense = False

    def build_from_sections(self, sections: Dict[str, str]) -> None:
        """Indexes sections and prepares similarity index."""
        self.chunks.clear()

        for sec_name, sec_content in sections.items():
            if not sec_content.strip():
                continue
            sec_chunks = chunk_text(sec_content, self.chunk_size, self.chunk_overlap)
            for c in sec_chunks:
                self.chunks.append({
                    "section": sec_name,
                    "text": c
                })

        if not self.chunks:
            return

        if self.use_dense and self._embedder:
            try:
                import numpy as np
                texts = [f"Section: {c['section']}\n{c['text']}" for c in self.chunks]
                embeddings = self._embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                dimension = embeddings.shape[1]
                self._index = self._faiss.IndexFlatIP(dimension)
                self._index.add(embeddings.astype(np.float32))
            except Exception as e:
                logger.warning(f"Failed to build FAISS dense index ({e}). Switching to lexical scoring.")
                self.use_dense = False

    def retrieve(self, query: str, top_k: int = config.TOP_K_CHUNKS) -> str:
        """Retrieves top-k most relevant chunks for a given query."""
        if not self.chunks:
            return ""

        top_k = min(top_k, len(self.chunks))

        if self.use_dense and self._index and self._embedder:
            try:
                import numpy as np
                q_emb = self._embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
                distances, indices = self._index.search(q_emb.astype(np.float32), top_k)
                selected_chunks = [self.chunks[idx] for idx in indices[0] if 0 <= idx < len(self.chunks)]
                return self._format_chunks(selected_chunks)
            except Exception as e:
                logger.warning(f"Dense search failed ({e}); falling back to lexical search.")

        # Lexical Fallback: Simple TF-IDF / term overlap scoring
        return self._lexical_retrieve(query, top_k)

    def _lexical_retrieve(self, query: str, top_k: int) -> str:
        """Scores chunks using token overlap and query term frequencies."""
        q_tokens = set(re.findall(r"\w+", query.lower()))
        scores: List[Tuple[float, Dict[str, str]]] = []

        for chunk in self.chunks:
            chunk_tokens = re.findall(r"\w+", chunk["text"].lower())
            chunk_set = set(chunk_tokens)
            overlap = len(q_tokens.intersection(chunk_set))
            # Weight slightly by section title relevance
            if any(qt in chunk["section"].lower() for qt in q_tokens):
                overlap += 3
            scores.append((float(overlap), chunk))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_chunks = [c for _, c in scores[:top_k]]
        return self._format_chunks(top_chunks)

    def _format_chunks(self, chunks: List[Dict[str, str]]) -> str:
        """Formats chunks into an excerpt string."""
        formatted = []
        for i, c in enumerate(chunks, 1):
            formatted.append(f"--- Chunk {i} [{c['section']}] ---\n{c['text']}")
        return "\n\n".join(formatted)
