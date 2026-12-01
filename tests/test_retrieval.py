"""Starter smoke tests verifying repository scaffolding and module imports.

Add module-specific unit tests as you implement Issues #3, #5, #6, #7, #9, #10, and #13.
"""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_project_directories_exist() -> None:
    for rel_path in (
        "data/raw_regulations",
        "data/processed",
        "data/evaluation",
        "presentation",
        "src",
        "tests",
    ):
        assert (PROJECT_ROOT / rel_path).is_dir()


def test_ground_truth_template_is_valid_json() -> None:
    gt_path = PROJECT_ROOT / "data" / "evaluation" / "ground_truth_40.json"
    assert gt_path.exists()
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) >= 2
    for item in data:
        for key in ("id", "question", "category", "target_article", "expected_chunk_id"):
            assert key in item


def test_src_modules_import_cleanly() -> None:
    import src.build_index
    import src.evaluate
    import src.generator
    import src.parser
    import src.query
    import src.reranker
    import src.retriever

    assert hasattr(src.parser, "chunk_by_articles")
    assert hasattr(src.retriever, "reciprocal_rank_fusion")
    assert hasattr(src.reranker, "CrossEncoderReranker")
    assert hasattr(src.generator, "GroundedGenerator")
    assert hasattr(src.build_index, "parse_args")
    assert hasattr(src.evaluate, "parse_args")
    assert hasattr(src.query, "parse_args")
