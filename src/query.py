"""CLI tool to test retrieval and grounded generation on university regulations.

Track implementation in Issue #8 ([T08]).
"""

from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test retrieval queries against BM25, FAISS, Hybrid RRF, or Full Pipeline."
    )
    parser.add_argument("query", type=str, help="Student question to search.")
    parser.add_argument(
        "--mode",
        choices=["bm25", "dense", "hybrid", "full"],
        default="full",
        help="Retrieval mode to run.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing built indexes.",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to return.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO(#8): Connect retriever, reranker, and optional generator based on args.mode.
    raise NotImplementedError(f"TODO(#8): Implement CLI query runner for mode='{args.mode}'")


if __name__ == "__main__":
    main()
