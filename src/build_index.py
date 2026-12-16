"""CLI pipeline to parse regulation PDFs and build BM25 and FAISS indexes."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

try:
    from src.parser import chunk_by_articles, clean_legal_text, extract_text_from_pdf
except ModuleNotFoundError:
    from parser import chunk_by_articles, clean_legal_text, extract_text_from_pdf

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build BM25 and FAISS dense indexes from university regulation PDFs."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw_regulations",
        help="Directory containing source regulation PDFs.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory to save chunks_metadata.json, bm25.pkl, and faiss.index.",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        help="SentenceTransformer model name for dense embeddings.",
    )
    return parser.parse_args()


def build_indexes(
    input_dir: Path,
    output_dir: Path,
    embedding_model_name: str,
) -> dict[str, Any]:
    start_time = time.perf_counter()

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {input_dir}")

    all_chunks: list[dict[str, Any]] = []

    for pdf_path in pdf_files:
        raw_text = extract_text_from_pdf(str(pdf_path))
        cleaned_text = clean_legal_text(raw_text)
        doc_chunks = chunk_by_articles(cleaned_text, doc_name=pdf_path.stem)
        non_empty = [c for c in doc_chunks if c.get("content", "").strip()]
        all_chunks.extend(non_empty)
        print(f"Parsed {pdf_path.name}: {len(non_empty)} chunks")

    if not all_chunks:
        raise ValueError("No chunks were extracted from the input PDFs.")

    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "chunks_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    tokenized_corpus = [chunk.get("clean_tokens", []) for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_path = output_dir / "bm25.pkl"
    with bm25_path.open("wb") as f:
        pickle.dump(bm25, f)

    model = SentenceTransformer(embedding_model_name)
    texts = [chunk["content"] for chunk in all_chunks]
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)
    faiss.normalize_L2(embeddings)

    dim = int(embeddings.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss_path = output_dir / "faiss.index"
    faiss.write_index(index, str(faiss_path))

    elapsed = time.perf_counter() - start_time
    stats = {
        "total_pdfs": len(pdf_files),
        "total_chunks": len(all_chunks),
        "embedding_dim": dim,
        "embedding_model": embedding_model_name,
        "faiss_ntotal": int(index.ntotal),
        "bm25_corpus_size": len(tokenized_corpus),
        "build_time_sec": round(elapsed, 2),
    }
    return stats


def main() -> None:
    args = parse_args()
    stats = build_indexes(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        embedding_model_name=args.embedding_model,
    )
    print("\n=== Index Build Complete ===")
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
