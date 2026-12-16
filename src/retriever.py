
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

DEFAULT_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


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

        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0], strict=True),
            start=1,
        ):
            idx_int = int(idx)

            if idx_int < 0 or idx_int >= len(self.metadata):
                continue

            item = dict(self.metadata[idx_int])
            item["score"] = float(score)
            item["rank"] = rank

            results.append(item)

        return results


def reciprocal_rank_fusion(
    bm25_ranks: list[dict[str, Any]],
    dense_ranks: list[dict[str, Any]],
    k: int = 60,
) -> list[dict[str, Any]]:
    raise NotImplementedError
