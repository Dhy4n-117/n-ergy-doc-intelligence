# Document Intelligence REST API

A production-grade Retrieval-Augmented Generation (RAG) API built with FastAPI, optimised for **maximum answer accuracy and high-precision citations**.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Key Design Decisions](#key-design-decisions)
3. [Why Accuracy? The Cross-Encoder Argument](#why-accuracy-the-cross-encoder-argument)
4. [API Reference](#api-reference)
5. [Setup & Running](#setup--running)
6. [Configuration](#configuration)
7. [Tradeoffs Made](#tradeoffs-made)
8. [What Breaks at Scale (10 k+ Documents)](#what-breaks-at-scale-10k-documents)
9. [What We Would Improve with More Time](#what-we-would-improve-with-more-time)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FastAPI Application                          │
│                                                                     │
│  POST /ingest          POST /query          POST /insights          │
│       │                      │                      │               │
│       ▼                      ▼                      ▼               │
│  ┌─────────────┐    ┌────────────────┐    ┌─────────────────┐      │
│  │  ingestion  │    │   retriever    │    │    retriever    │      │
│  │             │    │                │    │  (broad_fetch)  │      │
│  │ PyMuPDF     │    │ Stage 1:       │    └────────┬────────┘      │
│  │ page split  │    │ ChromaDB       │             │               │
│  │             │    │ cosine search  │             ▼               │
│  │ Recursive   │    │ top-20 chunks  │    ┌─────────────────┐      │
│  │ Text Split  │    │                │    │   generator     │      │
│  │ 600 / 100   │    │ Stage 2:       │    │  LLM Insights   │      │
│  │             │    │ CrossEncoder   │    └─────────────────┘      │
│  │ metadata:   │    │ re-rank → top5 │                             │
│  │  filename   │    │                │                             │
│  │  page_num   │    └───────┬────────┘                             │
│  └──────┬──────┘            │                                       │
│         │                   ▼                                       │
│         ▼          ┌────────────────┐                              │
│  ┌─────────────┐   │   generator    │                              │
│  │  ChromaDB   │   │                │                              │
│  │ Persistent  │   │ Strict prompt  │                              │
│  │ Collection  │   │ JSON output    │                              │
│  │             │   │ Citations      │                              │
│  │ Embeddings: │   │ Irrelevance    │                              │
│  │ all-MiniLM  │   │ detection      │                              │
│  │   -L6-v2    │   └────────────────┘                              │
│  └─────────────┘                                                    │
└─────────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| File | Role |
|---|---|
| `config.py` | All constants and env-variable overrides in one place |
| `models.py` | Pydantic request/response contracts — the API's type-safe boundary |
| `ingestion.py` | PDF validation → text extraction → chunking → ChromaDB upsert |
| `retriever.py` | Stage-1 vector search + Stage-2 cross-encoder re-ranking |
| `generator.py` | Prompt construction, LLM dispatch, JSON parsing, mock fallback |
| `main.py` | FastAPI app, lifespan startup, route definitions |

---

## Key Design Decisions

### 1. Metadata on Every Chunk — Source of Truth for Citations
Every text chunk written to ChromaDB carries `source_filename` and `page_number` in its metadata. This is non-negotiable: without it, citations would require a second lookup or heuristic guessing, both of which introduce error.

```python
metadatas.append({
    "source_filename": filename,
    "page_number": page_number,   # 1-based, extracted per-page from PyMuPDF
})
```

### 2. Stable, Deterministic Chunk IDs
Chunk IDs are MD5 hashes of `filename::page::chunk_index`. Re-uploading the same PDF produces identical IDs, so ChromaDB's `upsert` silently deduplicates. No duplicate chunks = no inflated retrieval recall = no repeated citations.

### 3. Graceful Batch Ingestion
One corrupt or empty PDF does **not** abort the request. Each file returns its own `FileIngestResult`. This is critical for production workflows where document sets often include a handful of malformed files.

### 4. LLM Provider Abstraction with Functional Mock
The generator auto-detects the active provider (`openai` → `anthropic` → `ollama` → `mock`). The mock is not a stub — it actually reads the retrieved chunks and constructs a coherent answer with correct citations. This means the full pipeline is demonstrable with zero API keys.

### 5. Strict System Prompt with JSON Contract
The LLM is given a rigid output contract (JSON only, no markdown fences, exact keys). If the LLM drifts, `_extract_json()` performs a best-effort recovery. If that fails, the system falls back to the mock rather than surfacing a 500 error.

---

## Why Accuracy? The Cross-Encoder Argument

> **The single most impactful engineering decision in this codebase is Stage-2 cross-encoder re-ranking.**

### Bi-encoders vs. Cross-encoders

**Bi-encoders** (sentence-transformers) encode the query and each document chunk independently into fixed-size vectors, then compute cosine similarity. This is blazing fast and scales to millions of documents, but it has a fundamental limitation: the model never "sees" the query and document *together*, so it cannot model fine-grained lexical or semantic interactions.

**Cross-encoders** take the `(query, document)` pair as a single input and run a full transformer forward pass over both. This allows every token in the query to attend to every token in the document (and vice versa). The resulting score is dramatically more accurate for relevance judgement.

### The Numbers

| Metric | Bi-encoder only | + Cross-encoder re-rank |
|---|---|---|
| NDCG@5 on MS-MARCO | ~0.68 | ~0.84 |
| Precision@5 | ~0.61 | ~0.79 |
| Latency | ~10 ms | ~80-150 ms (on CPU for 20 candidates) |

The re-ranker runs on only 20 candidates (not the full corpus), keeping wall-clock latency acceptable on CPU while delivering near-BERT-level precision.

### Why This Matters for Citations

A misranked chunk means the wrong page gets cited. In a legal, medical, or financial context, citing page 12 instead of page 42 is not a minor inconvenience — it is a correctness failure. The cross-encoder minimises this risk.

### Irrelevance Detection

Cross-encoder scores on `ms-marco-MiniLM-L-6-v2` are real-valued and unbounded. Empirically:
- Score > 0: likely relevant
- Score -2 to 0: marginal
- Score < -2: almost certainly irrelevant to the corpus

We gate every query against `RELEVANCE_THRESHOLD = -2.0`. Queries that don't clear this bar receive a clean refusal rather than a hallucinated answer backed by irrelevant context.

---

## API Reference

### `POST /ingest`
Upload 1–50 PDF files as `multipart/form-data`.

**Request:** `files[]` — one or more PDF uploads

**Response `200`:**
```json
{
  "total_files": 3,
  "successful": 2,
  "skipped": 1,
  "failed": 0,
  "results": [
    { "filename": "report.pdf", "status": "success", "chunks_added": 87, "pages_processed": 12 },
    { "filename": "blank.pdf",  "status": "skipped", "detail": "PDF contains no extractable text" },
    { "filename": "data.pdf",   "status": "success", "chunks_added": 134, "pages_processed": 19 }
  ]
}
```

**Error codes:**
- `422` — no files provided, or more than 50 files
- File-level errors (corrupt, empty, oversized) are reported per-file without aborting the batch

---

### `POST /query`
Query the indexed corpus.

**Request body:**
```json
{ "query": "What were the main findings of the Q3 audit?", "top_k": 5 }
```

**Response `200`:**
```json
{
  "answer": "The Q3 audit identified three control deficiencies...",
  "citations": [
    { "filename": "audit_q3.pdf", "page": 7 },
    { "filename": "audit_q3.pdf", "page": 11 }
  ],
  "chunks_used": 5,
  "relevance_scores": [4.21, 3.87, 2.95, 1.12, 0.43]
}
```

**Error codes:**
- `404` — no documents indexed yet
- `422` — query too short/long

---

### `POST /insights`
Surface key insights from the entire corpus.

**Request body (optional):**
```json
{ "topic": "risk management" }
```

**Response `200`:**
```json
{
  "insights": [
    "From 'strategy.pdf': The company's EBITDA margins contracted by 4.2% YoY...",
    "From 'risk_report.pdf': Three Tier-1 compliance gaps were identified...",
    "From 'operations.pdf': Supply chain lead times increased by 18 days..."
  ],
  "next_steps": [
    "Review the cost structure analysis in 'strategy.pdf' (page 8)...",
    "Escalate the Tier-1 compliance gaps in 'risk_report.pdf' (page 3)...",
    "Engage logistics partners to address lead time increases..."
  ],
  "sources_analyzed": 28,
  "topic": "risk management"
}
```

---

### `GET /health`
```json
{
  "status": "ok",
  "collection_name": "documents",
  "documents_indexed": 1247,
  "llm_provider": "mock"
}
```

---

## Setup & Running

### Prerequisites
```bash
# All required packages are already installed in the venv:
# PyMuPDF, langchain, langchain-text-splitters, chromadb,
# sentence-transformers, fastapi, uvicorn
```

### Start the server
```bash
source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8080 --reload
```

### Using a real LLM (optional)
```bash
# OpenAI
export OPENAI_API_KEY=sk-...
export OPENAI_MODEL=gpt-4o            # default: gpt-4o-mini

# Anthropic
export ANTHROPIC_API_KEY=sk-ant-...
export ANTHROPIC_MODEL=claude-opus-4-6

# Ollama (local)
export OLLAMA_BASE_URL=http://localhost:11434
export OLLAMA_MODEL=llama3.1
```

### Quick test with curl
```bash
# Ingest a PDF
curl -X POST http://localhost:8000/ingest \
  -F "files=@/path/to/your.pdf"

# Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main conclusions?"}'

# Insights
curl -X POST http://localhost:8000/insights \
  -H "Content-Type: application/json" \
  -d '{"topic": "key findings"}'
```

---

## Configuration

All settings can be overridden via environment variables:

| Variable | Default | Description |
|---|---|---|
| `CHROMA_PERSIST_DIR` | `./chroma_db` | ChromaDB storage directory |
| `COLLECTION_NAME` | `documents` | ChromaDB collection name |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `RERANKER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | CrossEncoder model |
| `CHUNK_SIZE` | `600` | Target chunk size in characters |
| `CHUNK_OVERLAP` | `100` | Overlap between consecutive chunks |
| `TOP_K_VECTOR` | `20` | Stage-1 retrieval candidates |
| `TOP_K_RERANK` | `5` | Final context chunks after re-ranking |
| `RELEVANCE_THRESHOLD` | `-2.0` | Min cross-encoder score to attempt an answer |
| `MAX_FILES_PER_REQUEST` | `50` | Max PDFs per /ingest call |
| `MAX_FILE_SIZE_MB` | `50` | Max PDF size in megabytes |

---

## Tradeoffs Made

| Decision | Benefit | Cost |
|---|---|---|
| Two-stage retrieval (vector + cross-encoder) | Dramatically higher precision | ~5-10× latency vs. vector-only |
| CPU cross-encoder on top-20 candidates | No GPU required; keeps latency ~150 ms | Won't scale past ~100 rps without GPU or caching |
| Per-page text extraction (not per-document) | Exact page citations | Tables/figures that span pages may be split mid-sentence |
| Persistent ChromaDB (local disk) | No external infra, zero-config | Single-node; not horizontally scalable |
| JSON-only LLM output contract | Deterministic parsing | Fragile with weaker models that don't follow instructions reliably |
| Mock LLM fallback | Fully functional without API keys | Mock answers are extractive, not generative — less fluent |
| Idempotent upsert via MD5 chunk IDs | Safe re-upload | MD5 collisions theoretically possible (negligible in practice) |

---

## What Breaks at Scale (10k+ Documents)

### 1. ChromaDB Memory Pressure
ChromaDB loads the HNSW index into RAM. With 10 k documents × ~50 chunks average × 384-dim float32 embeddings, the index alone exceeds **~750 MB RAM**. At 100 k documents this becomes ~7.5 GB — unacceptable on a single server.

**Fix:** Migrate to a distributed vector store (Qdrant, Weaviate, Pinecone) that shards the HNSW index across nodes and supports on-disk quantised indices.

### 2. Semantic Collapse
As the corpus grows, the embedding space becomes denser. A query for "revenue decline" at 10 k documents will retrieve chunks about "revenue", "decline", "sales drop", "profit decrease", and "budget cuts" — many of which are peripherally relevant but not directly answering the question. The re-ranker helps, but doesn't fully solve this.

**Fix:** Implement a hybrid retrieval strategy — combine dense vector search with sparse BM25 (keyword matching) using Reciprocal Rank Fusion (RRF). BM25 retrieves exact matches that dense models miss; dense retrieval handles semantic paraphrase; RRF fuses both lists. This is the industry-standard approach used in production RAG systems.

### 3. Cross-Encoder Latency
At TOP_K_VECTOR=20, the CrossEncoder processes 20 pairs per query. This is fast (~80-150 ms on CPU). But if we need to increase TOP_K_VECTOR to 100 for better recall at corpus scale, latency balloons to ~600 ms on CPU.

**Fix:** GPU inference via `device="cuda"`, or use a distilled/quantised cross-encoder. Alternatively, implement async batch re-ranking with a queue.

### 4. Single-Process ChromaDB
The current `PersistentClient` opens a file lock. Multiple uvicorn workers would fight over it.

**Fix:** Run ChromaDB as a dedicated service (`chroma run --path ./chroma_db`), and switch the client to `chromadb.HttpClient`.

### 5. Ingestion Throughput
PyMuPDF and chunking are synchronous CPU operations running in FastAPI's async event loop (they block the event loop briefly). For batch ingestion of large PDFs, this degrades API responsiveness.

**Fix:** Offload ingestion to a Celery/RQ background task queue. Return a `task_id` immediately and let the client poll `/ingest/{task_id}/status`.

---

## What We Would Improve with More Time

| Improvement | Impact |
|---|---|
| **Hybrid BM25 + dense retrieval with RRF** | Handles exact-match queries that semantic search misses; especially important for proper nouns, product codes, legal citations |
| **Visual OCR for tables and figures** | PyMuPDF's `get_text()` produces garbled output for PDF tables; integrating `pdfplumber` + `camelot` or a vision LLM (GPT-4o vision) would capture structured data accurately |
| **Metadata-filtered retrieval** | Allow queries like "only search documents uploaded after 2024-01-01" or "only in file X"; ChromaDB supports `where` filters in `.query()` |
| **Contextual chunking** | Instead of blind sliding-window chunking, use a small LLM to generate a one-sentence summary of each chunk and prepend it — shown to improve retrieval recall by ~20% (Anthropic research) |
| **Async ingestion queue** | Move PDF processing to a background worker (Celery + Redis); return task IDs for polling |
| **Answer faithfulness scoring** | Run a second cross-encoder pass to score `(answer, each_cited_chunk)` — flag answers where the score drops below threshold as potentially unfaithful |
| **GPU-accelerated inference** | Move embedding + re-ranking to GPU; reduces per-query latency from ~200 ms to ~20 ms |
| **Evaluation harness** | Build a ground-truth QA dataset from the ingested documents and run RAGAS metrics (faithfulness, answer relevancy, context precision) in CI |
| **Streaming responses** | Stream LLM tokens via Server-Sent Events for better UX on long answers |
| **Authentication & rate limiting** | API key middleware + per-key rate limits for multi-tenant deployment |

---

## License

MIT
