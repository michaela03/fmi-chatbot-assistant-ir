"""CLI tool for testing retrieval modes and grounded generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

try:
    from src.config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_K,
        EMBEDDING_MODEL_NAME,
        LLM_MODEL,
        PROCESSED_DATA_DIR,
        RERANKER_MODEL_NAME,
    )
    from src.generator import GroundedGenerator
    from src.reranker import CrossEncoderReranker
    from src.retriever import (
        DEFAULT_TOP_N_PER_CHANNEL,
        BM25Retriever,
        DenseFAISSRetriever,
        HybridRetriever,
    )
except ModuleNotFoundError:
    from config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_K,
        EMBEDDING_MODEL_NAME,
        LLM_MODEL,
        PROCESSED_DATA_DIR,
        RERANKER_MODEL_NAME,
    )
    from generator import GroundedGenerator
    from reranker import CrossEncoderReranker
    from retriever import (
        DEFAULT_TOP_N_PER_CHANNEL,
        BM25Retriever,
        DenseFAISSRetriever,
        HybridRetriever,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test retrieval queries against BM25, FAISS, Hybrid RRF, or Full Pipeline."
    )
    parser.add_argument("query", type=str, help="Student question to search.")
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid", "full"],
        default="full",
        help="Retrieval mode to run (default: full).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Directory containing built BM25 and FAISS indexes.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of final chunks to return (default: 3).",
    )
    parser.add_argument(
        "--top-n-per-channel",
        type=int,
        default=DEFAULT_TOP_N_PER_CHANNEL,
        help="Candidates fetched per channel before RRF fusion (default: 20).",
    )
    parser.add_argument(
        "--rrf-k",
        type=int,
        default=DEFAULT_RRF_K,
        help="Reciprocal Rank Fusion constant k (default: 60).",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=EMBEDDING_MODEL_NAME,
        help="SentenceTransformer model name for dense retrieval.",
    )
    parser.add_argument(
        "--reranker-model",
        type=str,
        default=RERANKER_MODEL_NAME,
        help="Cross-Encoder model name for full mode re-ranking.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Generate a grounded LLM answer with mandatory statutory citations.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default=LLM_MODEL,
        help="LLM model name used when --generate is set.",
    )
    parser.add_argument(
        "--full-text",
        action="store_true",
        help="Print full chunk text instead of a truncated preview.",
    )
    return parser.parse_args(argv)


def validate_index_files(index_dir: Path, mode: str) -> None:
    """Verify required index files exist before initializing retrievers."""
    required = ["chunks_metadata.json"]
    if mode in ("bm25", "hybrid", "full"):
        required.append("bm25.pkl")
    if mode in ("dense", "hybrid", "full"):
        required.append("faiss.index")

    missing = [name for name in required if not (index_dir / name).is_file()]
    if missing:
        missing_str = ", ".join(missing)
        raise FileNotFoundError(
            f"Missing index file(s) in '{index_dir}': {missing_str}. "
            "Build the indexes first with: python src/build_index.py"
        )


def _format_paragraph(paragraph: str) -> str:
    value = paragraph.strip()
    if not value:
        return ""
    if value.lower().startswith("ал."):
        return value
    return f"ал. {value}"


def format_chunk_entry(chunk: dict[str, Any], full_text: bool = False) -> str:
    """Format a retrieved chunk into a readable terminal block."""
    doc = chunk.get("doc_name") or chunk.get("document") or "Unknown"
    chapter = str(chunk.get("chapter", "")).strip()
    section = str(chunk.get("section", "")).strip()
    article = str(chunk.get("article", "")).strip()
    paragraph = _format_paragraph(str(chunk.get("paragraph", "")))

    location_parts = [part for part in (doc, chapter, section, article, paragraph) if part]
    location = " | ".join(location_parts)

    score_parts = [f"score={float(chunk.get('score', 0.0)):.4f}"]
    if chunk.get("bm25_rank") is not None:
        score_parts.append(f"bm25_rank={chunk['bm25_rank']}")
    if chunk.get("dense_rank") is not None:
        score_parts.append(f"dense_rank={chunk['dense_rank']}")
    if chunk.get("rrf_score") is not None:
        score_parts.append(f"rrf={float(chunk['rrf_score']):.4f}")
    if chunk.get("rerank_score") is not None:
        score_parts.append(f"rerank={float(chunk['rerank_score']):.4f}")

    content = str(chunk.get("content", "")).strip()
    if not full_text and len(content) > 300:
        content = f"{content[:297]}..."

    lines = [
        f"[{chunk.get('rank', '-')}] {chunk.get('chunk_id', 'unknown')} ({', '.join(score_parts)})",
        f"    Location: {location}",
        f"    Text: {content}",
    ]
    return "\n".join(lines)


def run_query(
    query: str,
    mode: str = "full",
    index_dir: Path = PROCESSED_DATA_DIR,
    top_k: int = DEFAULT_TOP_K,
    top_n_per_channel: int = DEFAULT_TOP_N_PER_CHANNEL,
    rrf_k: int = DEFAULT_RRF_K,
    embedding_model: str = EMBEDDING_MODEL_NAME,
    reranker_model: str = RERANKER_MODEL_NAME,
    generate: bool = False,
    llm_model: str = LLM_MODEL,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Execute the requested retrieval pipeline and optional grounded generation."""
    validate_index_files(index_dir, mode)
    metadata_path = index_dir / "chunks_metadata.json"

    if mode == "bm25":
        retriever = BM25Retriever(index_dir / "bm25.pkl", metadata_path)
        results = retriever.retrieve(query, top_n=top_k)
    elif mode == "dense":
        retriever = DenseFAISSRetriever(
            index_dir / "faiss.index",
            metadata_path,
            model_name=embedding_model,
        )
        results = retriever.retrieve(query, top_n=top_k)
    elif mode == "hybrid":
        retriever = HybridRetriever(
            index_dir=index_dir,
            model_name=embedding_model,
            rrf_k=rrf_k,
            top_n_per_channel=top_n_per_channel,
        )
        results = retriever.retrieve(query, top_k=top_k)
    else:
        retriever = HybridRetriever(
            index_dir=index_dir,
            model_name=embedding_model,
            rrf_k=rrf_k,
            top_n_per_channel=top_n_per_channel,
        )
        candidates = retriever.retrieve(query, top_k=max(10, top_k))
        reranker = CrossEncoderReranker(model_name=reranker_model)
        results = reranker.rerank(query, candidates, top_k=top_k)

    generated: dict[str, Any] | None = None
    if generate:
        generator = GroundedGenerator(model_name=llm_model)
        generated = generator.generate(query, results)

    return results, generated


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        results, generated = run_query(
            query=args.query,
            mode=args.mode,
            index_dir=args.index_dir,
            top_k=args.top_k,
            top_n_per_channel=args.top_n_per_channel,
            rrf_k=args.rrf_k,
            embedding_model=args.embedding_model,
            reranker_model=args.reranker_model,
            generate=args.generate,
            llm_model=args.llm_model,
        )
    except (FileNotFoundError, ValueError, RuntimeError, NotImplementedError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Query: {args.query}")
    print(f"Mode : {args.mode} | Returned: {len(results)}")
    print("=" * 72)

    if not results:
        print("No matching regulation chunks found.")
    else:
        for chunk in results:
            print(format_chunk_entry(chunk, full_text=args.full_text))
            print("-" * 72)

    if generated is not None:
        print("\nGrounded Answer:")
        print(generated.get("answer", ""))
        citations = generated.get("citations") or []
        if citations:
            print("\nCitations:", ", ".join(citations))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
