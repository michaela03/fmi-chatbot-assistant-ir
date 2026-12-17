"""Dual-channel retrieval (BM25 + Dense FAISS) and Reciprocal Rank Fusion."""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

try:
    from src.config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_N,
        EMBEDDING_MODEL_NAME,
        PROCESSED_DATA_DIR,
    )
except ModuleNotFoundError:
    from config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_N,
        EMBEDDING_MODEL_NAME,
        PROCESSED_DATA_DIR,
    )

DEFAULT_MODEL_NAME = EMBEDDING_MODEL_NAME
DEFAULT_TOP_N_PER_CHANNEL = 20


def tokenize_bg(text: str) -> list[str]:
    """Tokenize Bulgarian and Latin text into lowercase alphanumeric tokens."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    """Sparse lexical retriever backed by a persisted Okapi BM25 index."""

    def __init__(
        self,
        bm25_path: str | Path,
        metadata_path: str | Path,
    ) -> None:
        with Path(bm25_path).open("rb") as f:
            self.bm25 = pickle.load(f)

        with Path(metadata_path).open("r", encoding="utf-8") as f:
            self.metadata: list[dict[str, Any]] = json.load(f)

    def retrieve(
        self,
        query: str,
        top_n: int = 10,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip() or top_n <= 0:
            return []

        tokens = tokenize_bg(query)

        if not tokens:
            return []

        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_n]

        results: list[dict[str, Any]] = []

        for rank, idx in enumerate(top_indices, start=1):
            score = float(scores[idx])

            if score <= 0.0:
                continue

            item = dict(self.metadata[int(idx)])
            item["score"] = score
            item["rank"] = rank

            results.append(item)

        return results


class DenseFAISSRetriever:
    """Dense semantic retriever backed by SentenceTransformers and FAISS."""

    def __init__(
        self,
        faiss_path: str | Path,
        metadata_path: str | Path,
        model_name: str = DEFAULT_MODEL_NAME,
    ) -> None:
        self.index = faiss.read_index(str(faiss_path))

        with Path(metadata_path).open("r", encoding="utf-8") as f:
            self.metadata: list[dict[str, Any]] = json.load(f)

        self.model = SentenceTransformer(model_name)

    def retrieve(
        self,
        query: str,
        top_n: int = 10,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip() or top_n <= 0:
            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        query_vec = np.asarray(query_embedding, dtype=np.float32)

        k = min(top_n, self.index.ntotal)

        if k <= 0:
            return []

        scores, indices = self.index.search(query_vec, k)

        results: list[dict[str, Any]] = []

        for rank in range(1, len(indices[0]) + 1):
            score = scores[0][rank - 1]
            idx_int = int(indices[0][rank - 1])

            if idx_int < 0 or idx_int >= len(self.metadata):
                continue

            item = dict(self.metadata[idx_int])
            item["score"] = float(score)
            item["rank"] = rank

            results.append(item)

        return results


def _extract_channel_score(item: dict[str, Any], channel_key: str) -> float | None:
    raw_score = item.get(channel_key, item.get("score"))
    return float(raw_score) if raw_score is not None else None


def reciprocal_rank_fusion(
    bm25_ranks: list[dict[str, Any]],
    dense_ranks: list[dict[str, Any]],
    k: int = DEFAULT_RRF_K,
    top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Fuse BM25 and Dense FAISS rankings using Reciprocal Rank Fusion (RRF)."""
    if k <= 0:
        raise ValueError("RRF constant k must be a positive integer.")

    if top_k is not None and top_k <= 0:
        return []

    fused_scores: dict[str, float] = {}
    merged_chunks: dict[str, dict[str, Any]] = {}

    bm25_seen: set[str] = set()
    bm25_pos = 0
    for item in bm25_ranks:
        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in bm25_seen:
            continue
        bm25_seen.add(chunk_id)
        bm25_pos += 1

        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + bm25_pos)
        entry = merged_chunks.get(chunk_id)
        if entry is None:
            entry = dict(item)
            entry["bm25_rank"] = None
            entry["bm25_score"] = None
            entry["dense_rank"] = None
            entry["dense_score"] = None
            merged_chunks[chunk_id] = entry

        entry["bm25_rank"] = bm25_pos
        entry["bm25_score"] = _extract_channel_score(item, "bm25_score")

    dense_seen: set[str] = set()
    dense_pos = 0
    for item in dense_ranks:
        chunk_id = item.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in dense_seen:
            continue
        dense_seen.add(chunk_id)
        dense_pos += 1

        fused_scores[chunk_id] = fused_scores.get(chunk_id, 0.0) + 1.0 / (k + dense_pos)
        entry = merged_chunks.get(chunk_id)
        if entry is None:
            entry = dict(item)
            entry["bm25_rank"] = None
            entry["bm25_score"] = None
            entry["dense_rank"] = None
            entry["dense_score"] = None
            merged_chunks[chunk_id] = entry

        entry["dense_rank"] = dense_pos
        entry["dense_score"] = _extract_channel_score(item, "dense_score")

    def _sort_key(chunk_id: str) -> tuple[float, int, str]:
        entry = merged_chunks[chunk_id]
        channel_ranks = [
            r for r in (entry["bm25_rank"], entry["dense_rank"]) if r is not None
        ]
        best_rank = min(channel_ranks) if channel_ranks else 0
        return (-fused_scores[chunk_id], best_rank, chunk_id)

    sorted_ids = sorted(fused_scores, key=_sort_key)
    if top_k is not None:
        sorted_ids = sorted_ids[:top_k]

    results: list[dict[str, Any]] = []
    for final_rank, chunk_id in enumerate(sorted_ids, start=1):
        entry = merged_chunks[chunk_id]
        score = float(fused_scores[chunk_id])
        entry["rrf_score"] = score
        entry["score"] = score
        entry["rank"] = final_rank
        results.append(entry)

    return results


class HybridRetriever:
    """Two-way hybrid retriever combining BM25, Dense FAISS, and RRF."""

    def __init__(
        self,
        index_dir: str | Path = PROCESSED_DATA_DIR,
        model_name: str = DEFAULT_MODEL_NAME,
        rrf_k: int = DEFAULT_RRF_K,
        top_n_per_channel: int = DEFAULT_TOP_N_PER_CHANNEL,
        bm25_retriever: BM25Retriever | None = None,
        dense_retriever: DenseFAISSRetriever | None = None,
    ) -> None:
        if rrf_k <= 0:
            raise ValueError("RRF constant rrf_k must be a positive integer.")
        if top_n_per_channel <= 0:
            raise ValueError("top_n_per_channel must be a positive integer.")

        base_dir = Path(index_dir)
        metadata_path = base_dir / "chunks_metadata.json"

        self.bm25_retriever = (
            bm25_retriever
            if bm25_retriever is not None
            else BM25Retriever(base_dir / "bm25.pkl", metadata_path)
        )
        self.dense_retriever = (
            dense_retriever
            if dense_retriever is not None
            else DenseFAISSRetriever(
                base_dir / "faiss.index",
                metadata_path,
                model_name=model_name,
            )
        )
        self.rrf_k = rrf_k
        self.top_n_per_channel = top_n_per_channel

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_N,
        top_n_per_channel: int | None = None,
        rrf_k: int | None = None,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip() or top_k <= 0:
            return []

        pool_size = (
            self.top_n_per_channel if top_n_per_channel is None else top_n_per_channel
        )
        effective_k = self.rrf_k if rrf_k is None else rrf_k

        if pool_size <= 0:
            raise ValueError("top_n_per_channel must be a positive integer.")

        bm25_results = self.bm25_retriever.retrieve(query, top_n=pool_size)
        dense_results = self.dense_retriever.retrieve(query, top_n=pool_size)

        return reciprocal_rank_fusion(
            bm25_results,
            dense_results,
            k=effective_k,
            top_k=top_k,
        )
