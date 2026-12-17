"""Second-stage Cross-Encoder neural re-ranking."""

from __future__ import annotations

from typing import Any

try:
    from src.config import DEFAULT_TOP_K, RERANKER_MODEL_NAME
except ModuleNotFoundError:
    from config import DEFAULT_TOP_K, RERANKER_MODEL_NAME


class CrossEncoderReranker:
    """Re-ranks top-K hybrid candidates using joint query-document Cross-Encoder scoring."""

    def __init__(
        self,
        model_name: str = RERANKER_MODEL_NAME,
        max_length: int = 512,
        model: Any | None = None,
    ) -> None:
        if max_length <= 0:
            raise ValueError("max_length must be a positive integer.")

        self.model_name = model_name
        self.max_length = max_length
        self._model = model

    @property
    def model(self) -> Any:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self.model_name, max_length=self.max_length)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        if not query or not query.strip() or not candidates or top_k <= 0:
            return []

        pairs = [(query, str(chunk.get("content", ""))) for chunk in candidates]
        raw_scores = self.model.predict(pairs)
        scores = [float(s) for s in raw_scores]

        if len(scores) != len(candidates):
            raise ValueError("Cross-Encoder returned a mismatched number of scores.")

        indexed_scored: list[tuple[int, float, dict[str, Any]]] = []
        for idx in range(len(candidates)):
            item = dict(candidates[idx])
            score = scores[idx]
            item["rerank_score"] = score
            item["score"] = score
            indexed_scored.append((idx, score, item))

        indexed_scored.sort(key=lambda entry: (-entry[1], entry[0]))

        top_results: list[dict[str, Any]] = []
        for rank, (_, _, item) in enumerate(indexed_scored[:top_k], start=1):
            item["rank"] = rank
            top_results.append(item)

        return top_results
