"""Quantitative IR benchmark (Recall@3, MRR, NDCG@5)."""

from __future__ import annotations

import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 3) -> float:
    raise NotImplementedError


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    raise NotImplementedError


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 5) -> float:
    raise NotImplementedError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run quantitative IR benchmark (Recall@3, MRR, NDCG@5) across 4 pipeline configs."
        )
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
    parse_args()
    raise NotImplementedError


if __name__ == "__main__":
    main()
