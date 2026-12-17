"""Centralized application configuration and paths."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_REGULATIONS_DIR = DATA_DIR / "raw_regulations"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EVALUATION_DIR = DATA_DIR / "evaluation"

GROUND_TRUTH_PATH = EVALUATION_DIR / "ground_truth_40.json"
BENCHMARK_CSV_PATH = EVALUATION_DIR / "benchmark_results.csv"

CHUNKS_METADATA_PATH = PROCESSED_DATA_DIR / "chunks_metadata.json"
BM25_INDEX_PATH = PROCESSED_DATA_DIR / "bm25.pkl"
FAISS_INDEX_PATH = PROCESSED_DATA_DIR / "faiss.index"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

DEFAULT_RRF_K = 60
DEFAULT_TOP_N = 10
DEFAULT_TOP_K = 3
