"""Chunking and vector retrieval (RAG) module for PaperLens.

Implements semantic search over long research papers using SentenceTransformers
and FAISS, with a BM25-style TF-IDF lexical fallback when dense vector
dependencies are unavailable.
"""

from collections import Counter
import logging
import math
import re
from typing import List, Dict, Tuple

from paperlens import config

logger = logging.getLogger("paperlens.retrieval")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> List[str]:
    """Splits text into overlapping sliding-window chunks, respecting paragraph breaks."""
    if len(text) <= chunk_size:
        return [text] if text.strip() else []

    paragraphs = text.split("\n\n")
    chunks: List[str] = []
    current_chunk: List[str] = []
    current_len = 0

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        p_len = len(p)

        # Split oversized single paragraphs by sentence boundaries
        if p_len > chunk_size and not current_chunk:
            start = 0
            while start < p_len:
                end = min(start + chunk_size, p_len)
                chunks.append(p[start:end])
                if end == p_len:
                    break
                start = max(end - overlap, start + 1)
            continue

        if current_len + p_len > chunk_size and current_chunk:
            chunks.append("\n\n".join(current_chunk))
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
    """Manages chunk embedding, FAISS indexing, and BM25-fallback query retrieval."""

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[Dict[str, str]] = []
        self.use_dense: bool = False
        self._embedder = None
        self._index = None
        self._doc_freqs: Counter = Counter()
        self._chunk_tokens: List[Counter] = []
        self._avg_dl: float = 1.0

        try:
            import faiss
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            self._faiss = faiss
            self.use_dense = True
        except Exception as exc:
            logger.info("Dense RAG unavailable (%s); using BM25 lexical retriever.", exc)
            self.use_dense = False

    def build_from_sections(self, sections: Dict[str, str]) -> None:
        """Indexes sections and prepares dense or lexical similarity structures."""
        self.chunks.clear()
        self._doc_freqs.clear()
        self._chunk_tokens.clear()

        for sec_name, sec_content in sections.items():
            if not sec_content.strip():
                continue
            for c in chunk_text(sec_content, self.chunk_size, self.chunk_overlap):
                self.chunks.append({"section": sec_name, "text": c})

        if not self.chunks:
            return

        # Precompute lexical statistics for BM25 fallback
        total_len = 0
        for c in self.chunks:
            tokens = re.findall(r"[a-z0-9]{2,}", f"{c['section']} {c['text']}".lower())
            tf = Counter(tokens)
            self._chunk_tokens.append(tf)
            total_len += len(tokens)
            for term in tf:
                self._doc_freqs[term] += 1
        self._avg_dl = max(total_len / len(self.chunks), 1.0)

        if self.use_dense and self._embedder:
            try:
                import numpy as np

                texts = [f"Section: {c['section']}\n{c['text']}" for c in self.chunks]
                embeddings = self._embedder.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
                dimension = embeddings.shape[1]
                self._index = self._faiss.IndexFlatIP(dimension)
                self._index.add(embeddings.astype(np.float32))
            except Exception as exc:
                logger.warning("Failed to build FAISS dense index (%s); switching to BM25.", exc)
                self.use_dense = False

    def retrieve(self, query: str, top_k: int = config.TOP_K_CHUNKS) -> str:
        """Retrieves top-k most relevant chunks for a given query."""
        if not self.chunks:
            return ""

        top_k = min(top_k, len(self.chunks))

        if self.use_dense and self._index is not None and self._embedder is not None:
            try:
                import numpy as np

                q_emb = self._embedder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
                _, indices = self._index.search(q_emb.astype(np.float32), top_k)
                selected = [self.chunks[idx] for idx in indices[0] if 0 <= idx < len(self.chunks)]
                if selected:
                    return self._format_chunks(selected)
            except Exception as exc:
                logger.warning("Dense search failed (%s); falling back to BM25.", exc)

        return self._bm25_retrieve(query, top_k)

    def _bm25_retrieve(self, query: str, top_k: int, k1: float = 1.5, b: float = 0.75) -> str:
        """Scores chunks using BM25 TF-IDF ranking."""
        q_terms = re.findall(r"[a-z0-9]{2,}", query.lower())
        num_docs = len(self.chunks)
        scores: List[Tuple[float, int]] = []

        for idx, tf in enumerate(self._chunk_tokens):
            dl = sum(tf.values())
            score = 0.0
            for term in q_terms:
                df = self._doc_freqs.get(term, 0)
                if df == 0:
                    continue
                idf = math.log((num_docs - df + 0.5) / (df + 0.5) + 1.0)
                freq = tf.get(term, 0)
                denom = freq + k1 * (1.0 - b + b * (dl / self._avg_dl))
                score += idf * ((freq * (k1 + 1.0)) / max(denom, 1e-6))
            scores.append((score, idx))

        scores.sort(key=lambda x: x[0], reverse=True)
        top_chunks = [self.chunks[idx] for _, idx in scores[:top_k]]
        return self._format_chunks(top_chunks)

    def _format_chunks(self, chunks: List[Dict[str, str]]) -> str:
        """Formats chunks into an excerpt string."""
        return "\n\n".join(
            f"--- Excerpt {i} [{c['section']}] ---\n{c['text']}"
            for i, c in enumerate(chunks, 1)
        )
