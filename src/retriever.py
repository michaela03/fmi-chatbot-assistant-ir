"""Dual-channel retrieval (BM25 + Dense FAISS) and Reciprocal Rank Fusion."""

from __future__ import annotations

from typing import Any


class BM25Retriever:
    def __init__(self, bm25_path: str, metadata_path: str) -> None:
        self.bm25_path = bm25_path
        self.metadata_path = metadata_path

    def retrieve(self, query: str, top_n: int = 10) -> list[dict[str, Any]]:
        raise NotImplementedError


class DenseFAISSRetriever:
    def __init__(self, faiss_path: str, metadata_path: str, model_name: str) -> None:
        self.faiss_path = faiss_path
        self.metadata_path = metadata_path
        self.model_name = model_name

    def retrieve(self, query: str, top_n: int = 10) -> list[dict[str, Any]]:
        raise NotImplementedError


def reciprocal_rank_fusion(
    bm25_ranks: list[dict[str, Any]],
    dense_ranks: list[dict[str, Any]],
    k: int = 60,
) -> list[dict[str, Any]]:
    raise NotImplementedError
