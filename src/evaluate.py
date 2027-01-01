import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Добавяне на коренната папка на проекта към sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import EVALUATION_DIR, PROCESSED_DATA_DIR
from src.reranker import CrossEncoderReranker
from src.retriever import HybridRetriever


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """Изчислява основните IR метрики: Recall@3, MRR, NDCG@5."""

    recall_at_3 = 0.0
    mrr_sum = 0.0
    ndcg_at_5_sum = 0.0
    total = len(results)

    if total == 0:
        return {
            "Recall@3": 0.0,
            "MRR": 0.0,
            "NDCG@5": 0.0,
        }

    for res in results:
        retrieved_ids = res["retrieved_chunk_ids"]
        expected_ids = set(res["relevant_chunk_ids"])

        # Recall@3 (Дали поне 1 верен чанк е в Top-3)
        top_3 = set(retrieved_ids[:3])

        if top_3.intersection(expected_ids):
            recall_at_3 += 1.0

        # Mean Reciprocal Rank (MRR)
        rr = 0.0

        for rank, cid in enumerate(retrieved_ids, start=1):
            if cid in expected_ids:
                rr = 1.0 / rank
                break

        mrr_sum += rr

        # Discounted Cumulative Gain (NDCG@5)
        dcg = 0.0

        idcg = sum(
            1.0 / (i + 1)
            for i in range(min(len(expected_ids), 5))
        )

        for rank, cid in enumerate(retrieved_ids[:5], start=1):
            if cid in expected_ids:
                dcg += 1.0 / math.log2(rank + 1)

        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_at_5_sum += ndcg

    return {
        "Recall@3": round(recall_at_3 / total, 4),
        "MRR": round(mrr_sum / total, 4),
        "NDCG@5": round(ndcg_at_5_sum / total, 4),
    }


def run_evaluation(gt_path: Path, index_dir: Path):
    """Пуска пълната оценка върху Ground Truth данните."""

    if not gt_path.exists():
        raise FileNotFoundError(
            f"Липсва Ground Truth файл: {gt_path}"
        )

    with open(gt_path, encoding="utf-8") as f:
        gt_data = json.load(f)

    print(f"📊 Заредени {len(gt_data)} въпроса от {gt_path}")
    print("🔄 Зареждане на Hybrid Retriever и Reranker...")

    retriever = HybridRetriever(index_dir=index_dir)
    reranker = CrossEncoderReranker()

    eval_results = []
    failed_queries = []

    for item in gt_data:
        qid = item["id"]
        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        # 1. Търсене през хибридния ретривър (BM25 + FAISS + RRF)
        candidates = retriever.retrieve(question, top_k=10)

        # 2. Втора степен: Реранкиране с Cross-Encoder
        ranked_chunks = reranker.rerank(
            question,
            candidates,
            top_k=5,
        )

        retrieved_ids = [c["chunk_id"] for c in ranked_chunks]

        eval_results.append(
            {
                "id": qid,
                "question": question,
                "relevant_chunk_ids": relevant_ids,
                "retrieved_chunk_ids": retrieved_ids,
            }
        )

        # Отбелязваме заявките, които нямат съвпадение в Top-3
        top_3 = set(retrieved_ids[:3])

        if not top_3.intersection(set(relevant_ids)):
            failed_queries.append(
                {
                    "id": qid,
                    "question": question,
                    "expected": relevant_ids,
                    "got_top3": retrieved_ids[:3],
                }
            )

    metrics = calculate_metrics(eval_results)

    print("\n" + "=" * 50)
    print("📈 РЕЗУЛТАТИ ОТ ЕВАЛУАЦИЯТА:")
    print("=" * 50)

    for k, v in metrics.items():
        print(f" • {k}: {v}")

    print("=" * 50)

    if failed_queries:
        print(
            f"\n⚠️ Идентифицирани {len(failed_queries)} "
            "въпроса извън Top-3 за анализ (Issue #14):"
        )

        for fq in failed_queries:
            print(f" [# {fq['id']}] {fq['question']}")
            print(f" Очаквани: {fq['expected']}")
            print(f" Върнати Top-3: {fq['got_top3']}\n")

    return metrics, failed_queries


def parse_args(args: list[str] | None = None) -> argparse.Namespace:
    """Парсва аргументите от командния ред за евалуацията."""

    parser = argparse.ArgumentParser(
        description="Run IR evaluation pipeline"
    )

    parser.add_argument(
        "--ground-truth",
        type=Path,
        default=EVALUATION_DIR / "ground_truth_40.json",
        help="Path to ground truth JSON file",
    )

    parser.add_argument(
        "--index",
        type=Path,
        default=PROCESSED_DATA_DIR,
        help="Path to processed index directory",
    )

    return parser.parse_args(args)


def main():
    args = parse_args()
    run_evaluation(args.ground_truth, args.index)


if __name__ == "__main__":
    main()