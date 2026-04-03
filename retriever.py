"""
Two-stage retrieval pipeline.

Stage 1 — Vector Search
  Query ChromaDB with the user's question; retrieve top TOP_K_VECTOR chunks
  using cosine similarity on sentence-transformer embeddings.

Stage 2 — Cross-Encoder Re-ranking
  Feed every (query, chunk) pair through a CrossEncoder to get a precise
  relevance score, re-sort, and keep only the top TOP_K_RERANK chunks.

Why two stages?
  Bi-encoders (sentence-transformers) encode query and document independently —
  fast but they miss fine-grained token-level interactions.
  Cross-encoders evaluate the pair jointly (full attention across both texts),
  producing much higher-precision scores at the cost of speed.
  Limiting cross-encoder input to 20 candidates keeps latency acceptable while
  dramatically improving answer precision.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from sentence_transformers import CrossEncoder

from config import (
    RERANKER_MODEL,
    TOP_K_VECTOR,
    TOP_K_RERANK,
    RELEVANCE_THRESHOLD,
)
from ingestion import get_collection
from models import ChunkResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------
_cross_encoder: CrossEncoder | None = None


def init_retriever() -> None:
    """Load the CrossEncoder model once at startup."""
    global _cross_encoder
    logger.info("Loading CrossEncoder model '%s' …", RERANKER_MODEL)
    _cross_encoder = CrossEncoder(RERANKER_MODEL)
    logger.info("CrossEncoder ready.")


def _get_cross_encoder() -> CrossEncoder:
    if _cross_encoder is None:
        raise RuntimeError("Retriever not initialised. Call init_retriever() first.")
    return _cross_encoder


# ---------------------------------------------------------------------------
# Retrieval helpers
# ---------------------------------------------------------------------------

def _vector_search(query: str, n_results: int) -> List[ChunkResult]:
    """
    Stage 1: query ChromaDB for the top-n most similar chunks.
    Returns a flat list of ChunkResult (score = cosine distance, lower ≠ better here;
    we will override scores in stage 2).
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    # Don't request more results than what's in the collection
    n_results = min(n_results, total)

    results = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    chunks: List[ChunkResult] = []
    docs = results["documents"][0]       # type: ignore[index]
    metas = results["metadatas"][0]      # type: ignore[index]
    distances = results["distances"][0]  # type: ignore[index]

    for doc, meta, dist in zip(docs, metas, distances):
        chunks.append(
            ChunkResult(
                text=doc,
                filename=meta.get("source_filename", "unknown"),
                page=int(meta.get("page_number", 0)),
                score=float(1 - dist),  # convert cosine distance → similarity
            )
        )

    return chunks


def _rerank(query: str, candidates: List[ChunkResult], top_k: int) -> List[ChunkResult]:
    """
    Stage 2: score every (query, chunk_text) pair with the CrossEncoder,
    re-sort by score descending, and return the top_k highest-scoring chunks.
    """
    if not candidates:
        return []

    ce = _get_cross_encoder()
    pairs = [(query, c.text) for c in candidates]
    scores: List[float] = ce.predict(pairs).tolist()  # type: ignore[union-attr]

    # Attach cross-encoder scores and sort
    for chunk, score in zip(candidates, scores):
        chunk.score = score

    ranked = sorted(candidates, key=lambda c: c.score, reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def retrieve(query: str, top_k: Optional[int] = None) -> List[ChunkResult]:
    """
    Full two-stage retrieval for a user query.

    Returns up to `top_k` (default: TOP_K_RERANK) chunks ordered by
    cross-encoder relevance score descending.
    """
    k = top_k if top_k is not None else TOP_K_RERANK

    # Stage 1
    candidates = _vector_search(query, n_results=TOP_K_VECTOR)
    if not candidates:
        logger.info("Vector search returned 0 results — corpus may be empty.")
        return []

    # Stage 2
    reranked = _rerank(query, candidates, top_k=k)
    logger.info(
        "Retrieval complete: %d candidates → %d final chunks (top score=%.3f)",
        len(candidates),
        len(reranked),
        reranked[0].score if reranked else float("nan"),
    )
    return reranked


def is_relevant(chunks: List[ChunkResult]) -> bool:
    """
    Return True if the best chunk's cross-encoder score meets the relevance threshold.
    Used by the generator to decide whether to attempt an answer or return a refusal.
    """
    if not chunks:
        return False
    return chunks[0].score >= RELEVANCE_THRESHOLD


def broad_retrieve(n_chunks: int = 30) -> List[ChunkResult]:
    """
    Retrieve a diverse cross-section of the corpus for the /insights endpoint.
    Uses a generic query designed to surface varied content from different documents.
    Falls back to a direct ChromaDB sample if the collection is too small.
    """
    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    n = min(n_chunks, total)

    # Use a generic analytical query that surfaces varied top-level content
    generic_query = (
        "main findings conclusions summary key topics important results overview"
    )
    candidates = _vector_search(generic_query, n_results=min(TOP_K_VECTOR * 2, n))

    # For insights we want breadth, not depth — deduplicate by page+file
    seen: set[tuple[str, int]] = set()
    diverse: List[ChunkResult] = []
    for c in candidates:
        key = (c.filename, c.page)
        if key not in seen:
            seen.add(key)
            diverse.append(c)
        if len(diverse) >= n:
            break

    return diverse
