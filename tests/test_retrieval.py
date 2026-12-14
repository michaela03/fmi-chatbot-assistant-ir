"""Starter smoke tests for project structure and module imports."""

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


def test_ground_truth_40_schema() -> None:
    gt_path = PROJECT_ROOT / "data" / "evaluation" / "ground_truth_40.json"
    raw_dir = PROJECT_ROOT / "data" / "raw_regulations"
    assert gt_path.exists()

    data = json.loads(gt_path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 40

    required_str_fields = (
        "question",
        "category",
        "query_style",
        "source_document",
        "target_article",
        "expected_chunk_id",
        "ground_truth_summary",
    )
    allowed_styles = {"lexical", "colloquial", "multi_clause"}

    ids: list[int] = []
    normalized_questions: set[str] = set()
    styles_seen: set[str] = set()
    docs_seen: set[str] = set()

    for item in data:
        assert isinstance(item, dict)
        assert isinstance(item.get("id"), int)
        ids.append(item["id"])

        for field in required_str_fields:
            value = item.get(field)
            assert isinstance(value, str) and value.strip(), f"Missing or empty {field} in {item}"

        question = item["question"].strip()
        assert any("а" <= ch.lower() <= "я" for ch in question), f"Not Bulgarian: {question}"
        norm_q = " ".join(question.lower().split())
        assert norm_q not in normalized_questions, f"Duplicate question: {question}"
        normalized_questions.add(norm_q)

        style = item["query_style"]
        assert style in allowed_styles, f"Invalid query_style: {style}"
        styles_seen.add(style)

        source_doc = item["source_document"]
        assert (raw_dir / source_doc).is_file(), f"Missing regulation PDF: {source_doc}"
        docs_seen.add(source_doc)

        rel_ids = item.get("relevant_chunk_ids")
        assert isinstance(rel_ids, list) and len(rel_ids) >= 1
        assert all(isinstance(cid, str) and cid.strip() for cid in rel_ids)
        assert len(rel_ids) == len(set(rel_ids)), f"Duplicate relevant_chunk_ids in id={item['id']}"
        assert item["expected_chunk_id"] in rel_ids
        if style == "multi_clause":
            assert len(rel_ids) >= 2, f"multi_clause entry id={item['id']} needs >=2 chunks"

    assert ids == list(range(1, 41))
    assert styles_seen == allowed_styles

    available_pdfs = {p.name for p in raw_dir.glob("*.pdf")}
    assert available_pdfs, "Expected regulation PDFs in data/raw_regulations/"
    assert docs_seen == available_pdfs, (
        f"Uncovered PDFs: {available_pdfs - docs_seen}"
    )


def test_src_modules_import_cleanly() -> None:
    import src.build_index
    import src.config
    import src.evaluate
    import src.generator
    import src.parser
    import src.query
    import src.reranker
    import src.retriever

    assert hasattr(src.config, "PROJECT_ROOT")
    assert hasattr(src.parser, "chunk_by_articles")
    assert hasattr(src.retriever, "reciprocal_rank_fusion")
    assert hasattr(src.reranker, "CrossEncoderReranker")
    assert hasattr(src.generator, "GroundedGenerator")
    assert hasattr(src.build_index, "parse_args")
    assert hasattr(src.evaluate, "parse_args")
    assert hasattr(src.query, "parse_args")
