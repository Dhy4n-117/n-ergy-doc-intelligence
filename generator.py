"""
Answer generation layer.

Responsibilities:
  • Build structured prompts from retrieved chunks.
  • Call the configured LLM provider (OpenAI / Anthropic / Ollama / Mock).
  • Parse the LLM's JSON response into typed Pydantic models.
  • Detect and gracefully handle irrelevant queries (no hallucination contract).
  • Generate corpus-wide insights for the /insights endpoint.

LLM provider selection (in priority order):
  1. OpenAI   — if OPENAI_API_KEY is set
  2. Anthropic — if ANTHROPIC_API_KEY is set
  3. Ollama   — if OLLAMA_BASE_URL is set
  4. Mock     — deterministic fallback, useful for CI / development

All real-LLM paths use LangChain's LCEL chains with structured output prompts.
The mock path constructs a faithful response directly from the retrieved chunks
so the API is fully functional without any external API key.
"""

from __future__ import annotations

import json
import logging
import re
import textwrap
from typing import List

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from config import (
    OPENAI_API_KEY, OPENAI_MODEL,
    ANTHROPIC_API_KEY, ANTHROPIC_MODEL,
    OLLAMA_BASE_URL, OLLAMA_MODEL,
    get_llm_provider,
)
from models import ChunkResult, Citation, QueryResponse, InsightsResponse

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

QUERY_SYSTEM = """\
You are a precise, citation-driven document analysis assistant.

STRICT OPERATING RULES — you MUST follow all of them:
1. Answer ONLY using information explicitly present in the provided Context Chunks.
2. If the question is completely unrelated to the documents, output EXACTLY:
   {{"answer": "I cannot answer this question as it falls outside the scope of the provided documents.", "citations": []}}
3. If the context is insufficient to fully answer, say so honestly — do not infer or hallucinate.
4. Every factual claim in your answer MUST trace back to a specific chunk.
5. Deduplicate citations — list each (filename, page) pair only once.
6. Be concise, factual, and professional.

You MUST respond with ONLY valid JSON — no markdown fences, no prose outside the JSON:
{{
  "answer": "<your answer>",
  "citations": [
    {{"filename": "<exact filename>", "page": <integer>}},
    ...
  ]
}}\
"""

QUERY_HUMAN = """\
Context Chunks:
{context}

Question: {question}

Respond with the JSON format specified above.\
"""

INSIGHTS_SYSTEM = """\
You are a strategic intelligence analyst reviewing document excerpts.

RULES:
1. Ground every insight and action in the provided excerpts — no external knowledge.
2. Insights must be specific (quote or paraphrase evidence, cite file/page).
3. Next steps must be actionable, concrete, and directly derivable from the insights.
4. Output ONLY valid JSON — no markdown, no explanation outside the JSON.

Required format:
{{
  "insights": [
    "<Insight 1 with evidence>",
    "<Insight 2 with evidence>",
    "<Insight 3 with evidence>"
  ],
  "next_steps": [
    "<Action 1>",
    "<Action 2>",
    "<Action 3>"
  ]
}}\
"""

INSIGHTS_HUMAN = """\
Document Excerpts:
{context}

Analyse these excerpts and return exactly 3 key insights and 3 actionable next steps.\
"""

# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _build_context_string(chunks: List[ChunkResult]) -> str:
    """Format chunks into a numbered context block for the LLM."""
    parts = []
    for i, c in enumerate(chunks, 1):
        header = f"[{i}] Source: {c.filename}, Page {c.page}"
        body = textwrap.fill(c.text, width=120)
        parts.append(f"{header}\n{body}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# JSON parsing helpers
# ---------------------------------------------------------------------------

def _extract_json(raw: str) -> dict:
    """
    Best-effort extraction of a JSON object from an LLM response string.
    Handles responses wrapped in markdown code fences.
    """
    # Strip markdown fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw.strip())

    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass

    # Try extracting the first {...} block
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from LLM response: {raw[:300]!r}")


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def _get_llm():
    """
    Return a LangChain-compatible chat model for the active provider.
    Falls back gracefully — callers should check provider via get_llm_provider()
    before calling this for the mock path.
    """
    provider = get_llm_provider()

    if provider == "openai":
        from langchain_openai import ChatOpenAI  # type: ignore
        return ChatOpenAI(model=OPENAI_MODEL, temperature=0, api_key=OPENAI_API_KEY)

    if provider == "anthropic":
        from langchain_anthropic import ChatAnthropic  # type: ignore
        return ChatAnthropic(model=ANTHROPIC_MODEL, temperature=0, api_key=ANTHROPIC_API_KEY)

    if provider == "ollama":
        from langchain_ollama import ChatOllama  # type: ignore
        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)

    raise ValueError(f"No real LLM configured for provider '{provider}'")


def _call_llm(system_prompt: str, human_prompt: str, context: str, **kwargs: str) -> str:
    """Build a LangChain LCEL chain and invoke it. Returns raw string output."""
    llm = _get_llm()
    prompt = ChatPromptTemplate.from_messages(
        [("system", system_prompt), ("human", human_prompt)]
    )
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({"context": context, **kwargs})


# ---------------------------------------------------------------------------
# Mock LLM  (no API key required — fully functional for demos)
# ---------------------------------------------------------------------------

def _mock_query_response(query: str, chunks: List[ChunkResult]) -> dict:
    """
    Deterministically synthesise a query response from the retrieved chunks.
    Extracts the most informative sentence from each chunk and assembles
    a multi-sentence answer with proper citations.
    """
    if not chunks:
        return {
            "answer": "I cannot answer this question as it falls outside the scope of the provided documents.",
            "citations": [],
        }

    answer_parts: List[str] = []
    citations_raw: List[dict] = []
    seen_citations: set[tuple[str, int]] = set()

    for i, c in enumerate(chunks):
        # Pick the longest sentence as the most information-dense
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", c.text) if len(s.strip()) > 20]
        best = max(sentences, key=len) if sentences else c.text[:200]
        best = best[:300]  # cap length

        if i == 0:
            answer_parts.append(f"Based on the documents: {best}")
        else:
            answer_parts.append(f"Additionally, {best}")

        key = (c.filename, c.page)
        if key not in seen_citations:
            seen_citations.add(key)
            citations_raw.append({"filename": c.filename, "page": c.page})

    answer_text = " ".join(answer_parts)
    sources_list = [f"{c['filename']} p.{c['page']}" for c in citations_raw]
    sources_str = ", ".join(sources_list)
    final_response = f"{answer_text} (Sources: {sources_str})"
    return {"answer": final_response, "citations": citations_raw}


def _mock_insights_response(chunks: List[ChunkResult]) -> dict:
    """
    Build a deterministic insights response from broad retrieval chunks.
    Groups chunks by source file, extracts key sentences, and structures
    3 insights + 3 next steps.
    """
    # Group by file for richer insights
    by_file: dict[str, List[ChunkResult]] = {}
    for c in chunks:
        by_file.setdefault(c.filename, []).append(c)

    insights: List[str] = []
    next_steps: List[str] = []

    for filename, file_chunks in list(by_file.items())[:3]:
        # Best (longest meaningful sentence) from each file's top chunk
        sample = file_chunks[0].text
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", sample) if len(s.strip()) > 30]
        best = max(sentences, key=len)[:280] if sentences else sample[:280]
        insights.append(f"From '{filename}': {best}")
        next_steps.append(
            f"Review and act on the findings in '{filename}' "
            f"(page {file_chunks[0].page}) regarding: {best[:80]}…"
        )

    # Pad to exactly 3 if fewer than 3 distinct source files
    while len(insights) < 3:
        idx = len(insights) + 1
        insights.append(f"Insight {idx}: Insufficient document coverage for additional distinct insights.")
        next_steps.append(f"Next step {idx}: Ingest more documents to enable richer analysis.")

    return {"insights": insights[:3], "next_steps": next_steps[:3]}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def generate_answer(query: str, chunks: List[ChunkResult]) -> QueryResponse:
    """
    Generate a cited answer to `query` from the provided re-ranked chunks.

    Irrelevant-query gate: if the top chunk's cross-encoder score is below the
    relevance threshold (set in config), we return a refusal without calling
    the LLM at all — avoiding hallucinated answers.
    """
    from retriever import is_relevant  # local import to avoid circular at module load

    if not is_relevant(chunks):
        logger.info("Query deemed irrelevant (no chunks or scores below threshold).")
        return QueryResponse(
            answer=(
                "I cannot answer this question as it falls outside the scope of "
                "the provided documents, or no relevant content has been indexed yet."
            ),
            citations=[],
            chunks_used=0,
            relevance_scores=[c.score for c in chunks],
        )

    provider = get_llm_provider()
    context_str = _build_context_string(chunks)

    if provider == "mock":
        raw_dict = _mock_query_response(query, chunks)
    else:
        try:
            raw_str = _call_llm(
                system_prompt=QUERY_SYSTEM,
                human_prompt=QUERY_HUMAN,
                context=context_str,
                question=query,
            )
            raw_dict = _extract_json(raw_str)
        except Exception as exc:
            logger.error("LLM call failed: %s", exc)
            # Graceful degradation — fall back to mock
            logger.warning("Falling back to mock response due to LLM error.")
            raw_dict = _mock_query_response(query, chunks)

    # Build typed response
    citations = [
        Citation(filename=c["filename"], page=int(c["page"]))
        for c in raw_dict.get("citations", [])
    ]

    return QueryResponse(
        answer=raw_dict.get("answer", ""),
        citations=citations,
        chunks_used=len(chunks),
        relevance_scores=[c.score for c in chunks],
    )


def generate_insights(chunks: List[ChunkResult], topic: str | None = None) -> InsightsResponse:
    """
    Analyse a broad sample of corpus chunks and surface 3 insights + 3 next steps.
    """
    if not chunks:
        return InsightsResponse(
            insights=[
                "No documents have been indexed yet.",
                "Please upload PDFs via the /ingest endpoint.",
                "Once documents are indexed, insights will be generated automatically.",
            ],
            next_steps=[
                "Upload one or more PDFs to the /ingest endpoint.",
                "Ensure documents contain extractable text (not image-only PDFs).",
                "Re-call /insights after successful ingestion.",
            ],
            sources_analyzed=0,
            topic=topic,
        )

    provider = get_llm_provider()
    context_str = _build_context_string(chunks)

    # Add topic focus if provided
    if topic:
        context_str = f"Focus topic: {topic}\n\n{context_str}"

    if provider == "mock":
        raw_dict = _mock_insights_response(chunks)
    else:
        try:
            raw_str = _call_llm(
                system_prompt=INSIGHTS_SYSTEM,
                human_prompt=INSIGHTS_HUMAN,
                context=context_str,
            )
            raw_dict = _extract_json(raw_str)
        except Exception as exc:
            logger.error("LLM insights call failed: %s", exc)
            logger.warning("Falling back to mock insights.")
            raw_dict = _mock_insights_response(chunks)

    insights = raw_dict.get("insights", [])[:3]
    next_steps = raw_dict.get("next_steps", [])[:3]

    # Ensure exactly 3 items in each list
    while len(insights) < 3:
        insights.append("Insufficient content to generate additional insights.")
    while len(next_steps) < 3:
        next_steps.append("Ingest more documents to enable richer analysis.")

    return InsightsResponse(
        insights=insights,
        next_steps=next_steps,
        sources_analyzed=len(chunks),
        topic=topic,
    )
