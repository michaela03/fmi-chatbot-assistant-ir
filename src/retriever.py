"""Dual-channel retrieval (BM25 + Dense FAISS) and Reciprocal Rank Fusion (RRF).

Track implementation in Issues #6 ([T06]) and #7 ([T07]).
"""

from __future__ import annotations

from typing import Any


class BM25Retriever:
    """Sparse lexical retriever backed by Okapi BM25."""

    def __init__(self, bm25_path: str, metadata_path: str) -> None:
        self.bm25_path = bm25_path
        self.metadata_path = metadata_path
        # TODO(#6): Load bm25.pkl and chunks_metadata.json.

    def retrieve(self, query: str, top_n: int = 10) -> list[dict[str, Any]]:
        """Tokenize query and return top-N chunks with BM25 scores."""
        # TODO(#6): Implement BM25 retrieval.
        raise NotImplementedError("TODO(#6): Implement BM25Retriever.retrieve")


class DenseFAISSRetriever:
    """Dense vector retriever backed by SentenceTransformers and FAISS."""

    def __init__(self, faiss_path: str, metadata_path: str, model_name: str) -> None:
        self.faiss_path = faiss_path
        self.metadata_path = metadata_path
        self.model_name = model_name
        # TODO(#6): Load faiss.index, chunks_metadata.json, and SentenceTransformer.

    def retrieve(self, query: str, top_n: int = 10) -> list[dict[str, Any]]:
        """Embed query and return top-N chunks with cosine similarity scores."""
        # TODO(#6): Implement dense FAISS retrieval.
        raise NotImplementedError("TODO(#6): Implement DenseFAISSRetriever.retrieve")


def reciprocal_rank_fusion(
    bm25_ranks: list[dict[str, Any]],
    dense_ranks: list[dict[str, Any]],
    k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse BM25 and Dense FAISS rankings using RRF: sum(1 / (k + rank))."""
    # TODO(#7): Implement Reciprocal Rank Fusion and return candidates sorted descending.
    raise NotImplementedError("TODO(#7): Implement reciprocal_rank_fusion")
