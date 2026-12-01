"""Quantitative IR benchmark comparing BM25, Dense FAISS, Hybrid RRF, and Cross-Encoder Rerank.

Track implementation in Issue #13 ([T13]).
"""

from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    """Compute Recall@k (hit rate in top-k retrieved chunks)."""
    # TODO(#13): Implement Recall@3.
    raise NotImplementedError("TODO(#13): Implement recall_at_k")


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Compute Reciprocal Rank for MRR."""
    # TODO(#13): Implement Reciprocal Rank.
    raise NotImplementedError("TODO(#13): Implement reciprocal_rank")


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    """Compute NDCG@k."""
    # TODO(#13): Implement multi-grade NDCG@5.
    raise NotImplementedError("TODO(#13): Implement ndcg_at_k")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run quantitative IR benchmark (Recall@3, MRR, NDCG@5) across 4 pipeline configs."
    )
    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "ground_truth_40.json",
        help="Path to annotated ground truth JSON file.",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Directory containing bm25.pkl, faiss.index, and chunks_metadata.json.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=PROJECT_ROOT / "data" / "evaluation" / "benchmark_results.csv",
        help="Path to export CSV benchmark results.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # TODO(#13): Run all 4 configurations (BM25, Dense FAISS, Hybrid RRF, Full Pipeline),
    #            print an ASCII comparison table, and export results to args.output_csv.
    raise NotImplementedError(f"TODO(#13): Implement evaluation benchmark using {args.ground_truth}")


if __name__ == "__main__":
    main()
