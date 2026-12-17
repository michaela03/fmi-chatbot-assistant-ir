"""FastAPI backend exposing the Hybrid RAG pipeline for the FMI React web UI."""

from __future__ import annotations

import json
import os
import time
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

try:
    from src.config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_K,
        EMBEDDING_MODEL_NAME,
        LLM_MODEL,
        OPENAI_API_KEY,
        PROCESSED_DATA_DIR,
        PROJECT_ROOT,
        RERANKER_MODEL_NAME,
    )
    from src.generator import GroundedGenerator, format_citation_label
    from src.reranker import CrossEncoderReranker
    from src.retriever import DEFAULT_TOP_N_PER_CHANNEL, HybridRetriever
except ModuleNotFoundError:
    from config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_K,
        EMBEDDING_MODEL_NAME,
        LLM_MODEL,
        OPENAI_API_KEY,
        PROCESSED_DATA_DIR,
        PROJECT_ROOT,
        RERANKER_MODEL_NAME,
    )
    from generator import GroundedGenerator, format_citation_label
    from reranker import CrossEncoderReranker
    from retriever import DEFAULT_TOP_N_PER_CHANNEL, HybridRetriever

DOC_LABELS: dict[str, str] = {
    "PODSU": "ПОДСУ — Правилник за образователните дейности",
    "PUDSU": "ПУДСУ — Правилник за устройството и дейността на СУ",
    "STIPENDII": "Правила за отпускане на стипендии",
    "OBSHTEZHITIYA": "Правилник за студентските общежития",
    "ECTS_KREDITI": "Процедура за ECTS кредити",
}


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=10)
    rrf_k: int = Field(default=DEFAULT_RRF_K, ge=1, le=200)
    use_reranker: bool = True
    document_filter: Optional[str] = None


class ChunkPayload(BaseModel):
    chunk_id: str
    doc_name: str
    chapter: str
    section: str
    article: str
    paragraph: str
    citation_label: str
    content: str
    rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    dense_rank: Optional[int] = None
    dense_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class ChatResponse(BaseModel):
    answer: str
    citations: list[str]
    used_chunks: list[ChunkPayload]
    mode: str
    timings: dict[str, float]


def _has_openai_key() -> bool:
    key = (os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY).strip()
    return bool(key and key != "your_openai_api_key_here")


def _index_files_status(index_dir: Path = PROCESSED_DATA_DIR) -> dict[str, bool]:
    return {
        "bm25.pkl": (index_dir / "bm25.pkl").is_file(),
        "faiss.index": (index_dir / "faiss.index").is_file(),
        "chunks_metadata.json": (index_dir / "chunks_metadata.json").is_file(),
    }


def _format_paragraph(paragraph: str) -> str:
    value = paragraph.strip()
    if not value:
        return ""
    if value.lower().startswith("ал."):
        return value
    return f"ал. {value}"


def _serialize_chunk(chunk: dict[str, Any]) -> ChunkPayload:
    doc = str(chunk.get("doc_name") or chunk.get("document") or "").strip()
    return ChunkPayload(
        chunk_id=str(chunk.get("chunk_id", "")),
        doc_name=doc,
        chapter=str(chunk.get("chapter", "")).strip(),
        section=str(chunk.get("section", "")).strip(),
        article=str(chunk.get("article", "")).strip(),
        paragraph=_format_paragraph(str(chunk.get("paragraph", ""))),
        citation_label=format_citation_label(chunk),
        content=str(chunk.get("content", "")).strip(),
        rank=chunk.get("rank"),
        bm25_rank=chunk.get("bm25_rank"),
        bm25_score=chunk.get("bm25_score"),
        dense_rank=chunk.get("dense_rank"),
        dense_score=chunk.get("dense_score"),
        rrf_score=chunk.get("rrf_score"),
        rerank_score=chunk.get("rerank_score"),
    )


def _build_retrieval_only_response(chunks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    if not chunks:
        return "В предоставените университетски правилници липсва информация по този въпрос.", []

    citations: list[str] = []
    lines = ["Открити са следните най-релевантни разпоредби в университетските правилници:"]
    for chunk in chunks:
        label = format_citation_label(chunk) or f"[{chunk.get('chunk_id', '')}]"
        citations.append(label)
        text = str(chunk.get("content", "")).strip()
        if len(text) > 360:
            text = f"{text[:357]}..."
        lines.append(f"{label} {text}")

    return "\n\n".join(lines), list(dict.fromkeys(citations))


@lru_cache(maxsize=2)
def get_hybrid_retriever(index_dir_str: str, model_name: str) -> HybridRetriever:
    return HybridRetriever(
        index_dir=index_dir_str,
        model_name=model_name,
        rrf_k=DEFAULT_RRF_K,
        top_n_per_channel=DEFAULT_TOP_N_PER_CHANNEL,
    )


@lru_cache(maxsize=2)
def get_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=model_name)


app = FastAPI(
    title="FMI Chatbot Assistant API",
    version="0.1.0",
    description="Two-Way Hybrid RAG API for FMI and Sofia University regulations.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    files = _index_files_status(PROCESSED_DATA_DIR)
    ready = all(files.values())
    total_chunks = 0
    documents: list[dict[str, Any]] = []

    if files["chunks_metadata.json"]:
        metadata = json.loads(
            (PROCESSED_DATA_DIR / "chunks_metadata.json").read_text(encoding="utf-8")
        )
        total_chunks = len(metadata)
        counts: dict[str, int] = {}
        for item in metadata:
            doc = str(item.get("doc_name") or item.get("document") or "OTHER")
            counts[doc] = counts.get(doc, 0) + 1
        for doc_code in sorted(counts):
            documents.append(
                {
                    "code": doc_code,
                    "label": DOC_LABELS.get(doc_code, doc_code),
                    "chunks": counts[doc_code],
                }
            )

    return {
        "indexes_ready": ready,
        "index_files": files,
        "total_chunks": total_chunks,
        "documents": documents,
        "llm_configured": _has_openai_key(),
        "models": {
            "embedding": EMBEDDING_MODEL_NAME,
            "reranker": RERANKER_MODEL_NAME,
            "llm": LLM_MODEL,
        },
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Въпросът не може да бъде празен.")

    files = _index_files_status(PROCESSED_DATA_DIR)
    if not all(files.values()):
        raise HTTPException(
            status_code=503,
            detail=(
                "Индексите все още не са изградени. "
                "Стартирайте `python src/build_index.py`."
            ),
        )

    t_ret = time.perf_counter()
    retriever = get_hybrid_retriever(str(PROCESSED_DATA_DIR), EMBEDDING_MODEL_NAME)
    candidate_pool = max(10, request.top_k)
    if request.document_filter:
        candidate_pool = max(30, candidate_pool * 3)

    candidates = retriever.retrieve(
        query,
        top_k=candidate_pool,
        rrf_k=request.rrf_k,
    )
    if request.document_filter:
        candidates = [
            c
            for c in candidates
            if (c.get("doc_name") or c.get("document")) == request.document_filter
        ][: max(10, request.top_k)]
    retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

    rerank_ms = 0.0
    if request.use_reranker and candidates:
        t_rerank = time.perf_counter()
        reranker = get_reranker(RERANKER_MODEL_NAME)
        final_chunks = reranker.rerank(query, candidates, top_k=request.top_k)
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
    else:
        final_chunks = candidates[: request.top_k]

    generation_ms = 0.0
    if _has_openai_key():
        t_gen = time.perf_counter()
        try:
            generator = GroundedGenerator(model_name=LLM_MODEL)
            result = generator.generate(query, final_chunks)
        except RuntimeError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        answer = result["answer"]
        citations = result["citations"]
        mode = "grounded_llm"
    else:
        answer, citations = _build_retrieval_only_response(final_chunks)
        mode = "retrieval_only"

    return ChatResponse(
        answer=answer,
        citations=citations,
        used_chunks=[_serialize_chunk(c) for c in final_chunks],
        mode=mode,
        timings={
            "retrieval_ms": round(retrieval_ms, 1),
            "rerank_ms": round(rerank_ms, 1),
            "generation_ms": round(generation_ms, 1),
        },
    )


FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"
if FRONTEND_DIST.is_dir():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend")
