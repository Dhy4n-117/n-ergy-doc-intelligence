"""
Central configuration — all tuneable constants and environment-driven settings live here.
Override any value via environment variable before starting the server.
"""

import os

# ---------------------------------------------------------------------------
# ChromaDB
# ---------------------------------------------------------------------------
CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
COLLECTION_NAME: str = os.getenv("COLLECTION_NAME", "documents")

# ---------------------------------------------------------------------------
# Embedding & Re-ranking models
# ---------------------------------------------------------------------------
# Short name used by chromadb's SentenceTransformerEmbeddingFunction
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Full HuggingFace path used directly by sentence-transformers CrossEncoder
RERANKER_MODEL: str = os.getenv(
    "RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "600"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))

# ---------------------------------------------------------------------------
# Retrieval pipeline
# ---------------------------------------------------------------------------
TOP_K_VECTOR: int = int(os.getenv("TOP_K_VECTOR", "20"))   # Stage-1 candidates
TOP_K_RERANK: int = int(os.getenv("TOP_K_RERANK", "5"))    # Stage-2 final context

# Cross-encoder scores below this are treated as "not relevant to corpus"
# ms-marco scores are unbounded; empirically < -2 = poor match
RELEVANCE_THRESHOLD: float = float(os.getenv("RELEVANCE_THRESHOLD", "-2.0"))

# ---------------------------------------------------------------------------
# Upload limits
# ---------------------------------------------------------------------------
MAX_FILES_PER_REQUEST: int = int(os.getenv("MAX_FILES_PER_REQUEST", "50"))
MAX_FILE_SIZE_BYTES: int = int(os.getenv("MAX_FILE_SIZE_MB", "50")) * 1024 * 1024

# ---------------------------------------------------------------------------
# LLM provider  (auto-detected from env; falls back to "mock")
# ---------------------------------------------------------------------------
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_MODEL: str = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")

OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "")
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3.1")


def get_llm_provider() -> str:
    """Return the active LLM provider string based on available credentials."""
    if OPENAI_API_KEY:
        return "openai"
    if ANTHROPIC_API_KEY:
        return "anthropic"
    if OLLAMA_BASE_URL:
        return "ollama"
    return "mock"
