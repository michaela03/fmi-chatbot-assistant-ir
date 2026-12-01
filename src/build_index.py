"""CLI pipeline to parse regulation PDFs and build BM25 + FAISS indexes.

Track implementation in Issue #5 ([T05]).
"""

from __future__ import annotations

import argparse
from pathlib import Path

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


def main() -> None:
    args = parse_args()
    # TODO(#5): Scan args.input_dir for PDFs, parse chunks via src/parser.py,
    #           save chunks_metadata.json, build BM25Okapi -> bm25.pkl,
    #           and build FAISS IndexFlatIP -> faiss.index.
    raise NotImplementedError(f"TODO(#5): Implement index building pipeline for {args.input_dir}")


if __name__ == "__main__":
    main()
