"""
Document Intelligence REST API — entry point.

Endpoints:
  POST /ingest          Upload 1-50 PDFs; extract, chunk, and index them.
  POST /query           Ask a question; receive a cited answer.
  POST /insights        Get 3 key insights + 3 next steps from the indexed corpus.
  GET  /health          System health check with corpus stats.

Start the server:
  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import COLLECTION_NAME, get_llm_provider
from ingestion import init_ingestion, get_collection, ingest_files
from retriever import init_retriever, retrieve, broad_retrieve
from generator import generate_answer, generate_insights
from models import (
    HealthResponse,
    IngestResponse,
    InsightsRequest,
    InsightsResponse,
    QueryRequest,
    QueryResponse,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan: load models once at startup
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=== Document Intelligence API — startup ===")
    logger.info("LLM provider: %s", get_llm_provider())
    init_ingestion()   # opens ChromaDB + prepares text splitter
    init_retriever()   # loads CrossEncoder
    logger.info("=== All systems ready ===")
    yield
    logger.info("=== Shutting down ===")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Document Intelligence API",
    description=(
        "Production-grade RAG pipeline with two-stage retrieval "
        "(vector search + cross-encoder re-ranking) and high-precision citations."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Global exception handler
# ---------------------------------------------------------------------------
@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    logger.exception("Unhandled exception on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": f"Internal server error: {type(exc).__name__}: {exc}"},
    )


# ---------------------------------------------------------------------------
# /health
# ---------------------------------------------------------------------------
@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["System"],
)
def health_check() -> HealthResponse:
    """Returns API status, collection stats, and active LLM provider."""
    try:
        collection = get_collection()
        doc_count = collection.count()
    except RuntimeError:
        doc_count = -1

    return HealthResponse(
        status="ok",
        collection_name=COLLECTION_NAME,
        documents_indexed=doc_count,
        llm_provider=get_llm_provider(),
    )


# ---------------------------------------------------------------------------
# /ingest
# ---------------------------------------------------------------------------
@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_200_OK,
    summary="Upload and index PDFs",
    tags=["Ingestion"],
    responses={
        422: {"description": "Validation error (e.g. no files, too many files)"},
    },
)
async def ingest_endpoint(
    files: List[UploadFile] = File(..., description="1-50 PDF files to index"),
) -> IngestResponse:
    """
    Upload between 1 and 50 PDF files.

    - Each file is validated (size, magic bytes, readability).
    - Text is extracted per-page via PyMuPDF.
    - Pages are chunked (size=600, overlap=100) with metadata attached
      (`source_filename`, `page_number`).
    - Chunks are upserted into ChromaDB — re-uploading the same file is safe
      (idempotent via stable chunk IDs).

    Returns a per-file status report. A failed file does **not** abort the batch.
    """
    return await ingest_files(files)


# ---------------------------------------------------------------------------
# /query
# ---------------------------------------------------------------------------
@app.post(
    "/query",
    response_model=QueryResponse,
    summary="Ask a question against indexed documents",
    tags=["Query"],
    responses={
        404: {"description": "No documents have been indexed yet"},
    },
)
def query_endpoint(body: QueryRequest) -> QueryResponse:
    """
    Two-stage retrieval + LLM answer with citations.

    **Stage 1** — ChromaDB vector search: top-20 chunks.
    **Stage 2** — CrossEncoder re-ranking: top-5 chunks kept.
    **Generation** — LLM answers strictly from context; refuses off-topic queries.

    Response includes:
    - `answer`: the LLM-generated answer
    - `citations`: list of `{filename, page}` objects
    - `relevance_scores`: cross-encoder scores for transparency
    """
    try:
        collection = get_collection()
        if collection.count() == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No documents indexed yet. Upload PDFs via POST /ingest first.",
            )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    chunks = retrieve(body.query, top_k=body.top_k)
    return generate_answer(body.query, chunks)


# ---------------------------------------------------------------------------
# /insights
# ---------------------------------------------------------------------------
@app.post(
    "/insights",
    response_model=InsightsResponse,
    summary="Extract key insights and next steps from indexed corpus",
    tags=["Insights"],
)
def insights_endpoint(body: InsightsRequest = InsightsRequest()) -> InsightsResponse:
    """
    Broad retrieval across all indexed documents followed by LLM analysis.

    Returns:
    - `insights`: 3 high-value findings grounded in the corpus
    - `next_steps`: 3 concrete, actionable recommendations
    - `sources_analyzed`: number of chunks fed to the LLM

    Optionally pass a `topic` string to focus the analysis.
    """
    chunks = broad_retrieve(n_chunks=30)
    return generate_insights(chunks, topic=body.topic)
