"""
Pydantic models for all API request and response payloads.
Keeping them in one place makes the contract easy to audit.
"""

from __future__ import annotations

from typing import List, Optional
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Shared / internal
# ---------------------------------------------------------------------------

class Citation(BaseModel):
    filename: str = Field(..., description="Source PDF filename")
    page: int = Field(..., description="1-based page number within the PDF")


class ChunkResult(BaseModel):
    """Internal transfer object — one retrieved and re-ranked chunk."""
    text: str
    filename: str
    page: int
    score: float = Field(..., description="Cross-encoder relevance score")


# ---------------------------------------------------------------------------
# /ingest
# ---------------------------------------------------------------------------

class FileIngestResult(BaseModel):
    filename: str
    status: str                          # "success" | "skipped" | "error"
    chunks_added: int = 0
    pages_processed: int = 0
    detail: Optional[str] = None         # human-readable reason for skip/error


class IngestResponse(BaseModel):
    total_files: int
    successful: int
    skipped: int
    failed: int
    results: List[FileIngestResult]


# ---------------------------------------------------------------------------
# /query
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000,
                       description="Natural-language question to answer from the corpus")
    top_k: Optional[int] = Field(
        default=None,
        ge=1, le=20,
        description="Override the number of final context chunks (default: TOP_K_RERANK from config)"
    )


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    chunks_used: int
    relevance_scores: List[float] = Field(
        default_factory=list,
        description="Cross-encoder scores of the chunks that were fed to the LLM"
    )


# ---------------------------------------------------------------------------
# /insights
# ---------------------------------------------------------------------------

class InsightsRequest(BaseModel):
    topic: Optional[str] = Field(
        default=None,
        max_length=500,
        description="Optional focus topic; omit for a broad corpus-wide analysis"
    )


class InsightsResponse(BaseModel):
    insights: List[str] = Field(..., min_length=3, max_length=3)
    next_steps: List[str] = Field(..., min_length=3, max_length=3)
    sources_analyzed: int
    topic: Optional[str] = None


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------

class HealthResponse(BaseModel):
    status: str
    collection_name: str
    documents_indexed: int
    llm_provider: str
