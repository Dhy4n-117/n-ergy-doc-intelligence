"""
PDF ingestion pipeline.

Flow per file:
  1. Validate (size, MIME, readability)
  2. Extract text page-by-page with PyMuPDF
  3. Chunk each page with RecursiveCharacterTextSplitter
  4. Attach source_filename + page_number metadata to every chunk
  5. Upsert chunks into ChromaDB (idempotent on re-upload)
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import List, Tuple

import fitz  # PyMuPDF
import chromadb
from chromadb.utils import embedding_functions
from fastapi import UploadFile, HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import (
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    MAX_FILES_PER_REQUEST,
    MAX_FILE_SIZE_BYTES,
)
from models import FileIngestResult, IngestResponse

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Module-level singletons (initialised once at app startup via init_ingestion)
# ---------------------------------------------------------------------------
_chroma_client: chromadb.PersistentClient | None = None
_collection: chromadb.Collection | None = None
_splitter: RecursiveCharacterTextSplitter | None = None


def init_ingestion() -> None:
    """
    Called once from FastAPI's lifespan.
    Initialises the ChromaDB client, embedding function, collection, and splitter.
    """
    global _chroma_client, _collection, _splitter

    logger.info("Initialising ChromaDB persistent client at '%s'", CHROMA_PERSIST_DIR)
    _chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)

    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )
    _collection = _chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=ef,
        metadata={"hnsw:space": "cosine"},
    )
    logger.info(
        "ChromaDB collection '%s' ready (%d chunks already indexed)",
        COLLECTION_NAME,
        _collection.count(),
    )

    _splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    logger.info("Text splitter ready (chunk_size=%d, overlap=%d)", CHUNK_SIZE, CHUNK_OVERLAP)


def get_collection() -> chromadb.Collection:
    if _collection is None:
        raise RuntimeError("Ingestion subsystem not initialised. Call init_ingestion() first.")
    return _collection


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _stable_chunk_id(filename: str, page: int, chunk_index: int) -> str:
    """
    Deterministic chunk ID — re-uploading the same file produces the same IDs,
    so ChromaDB's upsert silently deduplicates without throwing errors.
    """
    raw = f"{filename}::{page}::{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()


def _extract_pages(pdf_bytes: bytes, filename: str) -> List[Tuple[int, str]]:
    """
    Open a PDF from raw bytes and return [(page_number, text), ...].
    Page numbers are 1-based.

    Raises ValueError on corrupt / unreadable PDFs.
    """
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"Cannot open PDF '{filename}': {exc}") from exc

    pages: List[Tuple[int, str]] = []
    for page_idx in range(len(doc)):
        page = doc.load_page(page_idx)
        text = page.get_text("text")
        # Collapse excessive whitespace but keep paragraph breaks
        text = re.sub(r"[ \t]+", " ", text).strip()
        if text:
            pages.append((page_idx + 1, text))  # 1-based

    doc.close()
    return pages


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def ingest_files(files: List[UploadFile]) -> IngestResponse:
    """
    Process up to MAX_FILES_PER_REQUEST PDF uploads and store chunks in ChromaDB.
    Returns a detailed per-file report.
    """
    if not files:
        raise HTTPException(status_code=422, detail="No files provided.")

    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(
            status_code=422,
            detail=f"Too many files. Maximum allowed per request: {MAX_FILES_PER_REQUEST}.",
        )

    collection = get_collection()
    results: List[FileIngestResult] = []

    for upload in files:
        filename = upload.filename or "unknown.pdf"
        result = await _process_single_file(upload, filename, collection)
        results.append(result)
        logger.info(
            "Processed '%s': status=%s, chunks=%d", filename, result.status, result.chunks_added
        )

    successful = sum(1 for r in results if r.status == "success")
    skipped = sum(1 for r in results if r.status == "skipped")
    failed = sum(1 for r in results if r.status == "error")

    return IngestResponse(
        total_files=len(files),
        successful=successful,
        skipped=skipped,
        failed=failed,
        results=results,
    )


async def _process_single_file(
    upload: UploadFile,
    filename: str,
    collection: chromadb.Collection,
) -> FileIngestResult:
    """
    Validate, extract, chunk, and upsert a single uploaded PDF.
    All errors are caught and surfaced as FileIngestResult (status="error" or "skipped")
    so one bad file does not abort the whole batch.
    """
    # --- 1. Read bytes ---
    try:
        pdf_bytes = await upload.read()
    except Exception as exc:
        return FileIngestResult(filename=filename, status="error", detail=f"Read error: {exc}")

    # --- 2. Size guard ---
    if len(pdf_bytes) > MAX_FILE_SIZE_BYTES:
        return FileIngestResult(
            filename=filename,
            status="error",
            detail=f"File exceeds size limit ({MAX_FILE_SIZE_BYTES // 1_048_576} MB).",
        )

    if len(pdf_bytes) == 0:
        return FileIngestResult(filename=filename, status="error", detail="File is empty (0 bytes).")

    # --- 3. Basic MIME check (PDF magic bytes) ---
    if not pdf_bytes.startswith(b"%PDF"):
        return FileIngestResult(
            filename=filename, status="error", detail="Not a valid PDF file (missing %PDF header)."
        )

    # --- 4. Extract text ---
    try:
        pages = _extract_pages(pdf_bytes, filename)
    except ValueError as exc:
        return FileIngestResult(filename=filename, status="error", detail=str(exc))

    if not pages:
        return FileIngestResult(
            filename=filename,
            status="skipped",
            detail="PDF contains no extractable text (may be image-only or encrypted).",
        )

    # --- 5. Chunk + build ChromaDB batch ---
    ids: List[str] = []
    texts: List[str] = []
    metadatas: List[dict] = []

    chunk_global_idx = 0
    for page_number, page_text in pages:
        chunks = _splitter.split_text(page_text)  # type: ignore[union-attr]
        for chunk_text in chunks:
            chunk_text = chunk_text.strip()
            if not chunk_text:
                continue
            cid = _stable_chunk_id(filename, page_number, chunk_global_idx)
            ids.append(cid)
            texts.append(chunk_text)
            metadatas.append(
                {
                    "source_filename": filename,
                    "page_number": page_number,
                }
            )
            chunk_global_idx += 1

    if not ids:
        return FileIngestResult(
            filename=filename,
            status="skipped",
            detail="All extracted text was whitespace or below minimum chunk size.",
        )

    # --- 6. Upsert into ChromaDB (idempotent) ---
    # ChromaDB accepts batches; split into ≤5000-item sub-batches for safety
    BATCH = 5000
    for i in range(0, len(ids), BATCH):
        collection.upsert(
            ids=ids[i : i + BATCH],
            documents=texts[i : i + BATCH],
            metadatas=metadatas[i : i + BATCH],
        )

    return FileIngestResult(
        filename=filename,
        status="success",
        chunks_added=len(ids),
        pages_processed=len(pages),
    )
