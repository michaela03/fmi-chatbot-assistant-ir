"""Starter smoke tests for project structure and module imports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.app import (
    EXAMPLE_QUESTIONS,
    build_retrieval_only_answer,
    format_answer_with_badges,
    get_index_status,
)
from src.generator import (
    NO_INFO_RESPONSE,
    SYSTEM_PROMPT,
    GroundedGenerator,
    extract_citations,
    format_citation_label,
    format_context_chunks,
)
from src.query import format_chunk_entry, validate_index_files
from src.query import main as query_main
from src.query import parse_args as parse_query_args
from src.reranker import CrossEncoderReranker
from src.retriever import HybridRetriever, reciprocal_rank_fusion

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
    assert docs_seen == available_pdfs, f"Uncovered PDFs: {available_pdfs - docs_seen}"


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
    assert hasattr(src.retriever, "HybridRetriever")
    assert hasattr(src.reranker, "CrossEncoderReranker")
    assert hasattr(src.generator, "GroundedGenerator")
    assert hasattr(src.build_index, "parse_args")
    assert hasattr(src.evaluate, "parse_args")
    assert hasattr(src.query, "parse_args")


def test_rrf_formula_and_provenance() -> None:
    bm25_ranks = [
        {"chunk_id": "A", "content": "chunk A", "score": 10.5, "rank": 1},
        {"chunk_id": "B", "content": "chunk B", "score": 7.2, "rank": 2},
    ]
    dense_ranks = [
        {"chunk_id": "B", "content": "chunk B", "score": 0.91, "rank": 1},
        {"chunk_id": "C", "content": "chunk C", "score": 0.84, "rank": 2},
    ]

    fused = reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=60)

    assert [c["chunk_id"] for c in fused] == ["B", "A", "C"]
    assert [c["rank"] for c in fused] == [1, 2, 3]

    b = fused[0]
    assert b["bm25_rank"] == 2
    assert b["bm25_score"] == pytest.approx(7.2)
    assert b["dense_rank"] == 1
    assert b["dense_score"] == pytest.approx(0.91)
    assert b["rrf_score"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert b["score"] == pytest.approx(b["rrf_score"])

    a = fused[1]
    assert a["bm25_rank"] == 1
    assert a["bm25_score"] == pytest.approx(10.5)
    assert a["dense_rank"] is None
    assert a["dense_score"] is None
    assert a["rrf_score"] == pytest.approx(1.0 / 61.0)

    c = fused[2]
    assert c["bm25_rank"] is None
    assert c["bm25_score"] is None
    assert c["dense_rank"] == 2
    assert c["dense_score"] == pytest.approx(0.84)
    assert c["rrf_score"] == pytest.approx(1.0 / 62.0)

    assert "rrf_score" not in bm25_ranks[0]
    assert "rrf_score" not in dense_ranks[0]


def test_rrf_custom_k_changes_score_weighting() -> None:
    bm25_ranks = [{"chunk_id": "A", "score": 5.0}, {"chunk_id": "B", "score": 4.0}]
    dense_ranks = [{"chunk_id": "B", "score": 0.9}, {"chunk_id": "A", "score": 0.8}]

    fused_k30 = reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=30)
    expected = 1.0 / 31.0 + 1.0 / 32.0
    assert fused_k30[0]["rrf_score"] == pytest.approx(expected)
    assert fused_k30[1]["rrf_score"] == pytest.approx(expected)


def test_rrf_disjoint_sets_and_deterministic_tie_breaking() -> None:
    bm25_ranks = [
        {"chunk_id": "PODSU_Art_10_Para_1", "score": 8.0},
        {"chunk_id": "PODSU_Art_20_Para_1", "score": 4.0},
    ]
    dense_ranks = [
        {"chunk_id": "ECTS_Art_5_Para_1", "score": 0.88},
        {"chunk_id": "STIPENDII_Art_3_Para_1", "score": 0.77},
    ]

    fused = reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=60)

    assert [c["chunk_id"] for c in fused] == [
        "ECTS_Art_5_Para_1",
        "PODSU_Art_10_Para_1",
        "PODSU_Art_20_Para_1",
        "STIPENDII_Art_3_Para_1",
    ]
    assert fused[0]["rrf_score"] == pytest.approx(fused[1]["rrf_score"])
    assert fused[2]["rrf_score"] == pytest.approx(fused[3]["rrf_score"])


def test_rrf_tie_break_prefers_better_best_channel_rank() -> None:
    bm25_ranks = [
        {"chunk_id": "Z_RANK1_SINGLE", "score": 9.0},
        {"chunk_id": "B2", "score": 5.0},
        {"chunk_id": "B3", "score": 4.0},
        {"chunk_id": "A_RANK4_BOTH", "score": 3.0},
    ]
    dense_ranks = [
        {"chunk_id": "D1", "score": 0.95},
        {"chunk_id": "D2", "score": 0.90},
        {"chunk_id": "D3", "score": 0.85},
        {"chunk_id": "A_RANK4_BOTH", "score": 0.80},
    ]

    fused = reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=2)

    by_id = {c["chunk_id"]: c for c in fused}
    assert by_id["Z_RANK1_SINGLE"]["rrf_score"] == pytest.approx(1.0 / 3.0)
    assert by_id["A_RANK4_BOTH"]["rrf_score"] == pytest.approx(1.0 / 6.0 + 1.0 / 6.0)
    z_rank = by_id["Z_RANK1_SINGLE"]["rank"]
    a_rank = by_id["A_RANK4_BOTH"]["rank"]
    assert z_rank < a_rank


def test_rrf_prevents_duplicates_within_and_across_channels() -> None:
    bm25_ranks = [
        {"chunk_id": "DUP", "score": 9.0},
        {"chunk_id": "DUP", "score": 1.0},
        {"chunk_id": "ONLY_BM25", "score": 5.0},
    ]
    dense_ranks = [
        {"chunk_id": "DUP", "score": 0.92},
        {"chunk_id": "DUP", "score": 0.10},
        {"chunk_id": "ONLY_DENSE", "score": 0.80},
    ]

    fused = reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=60)

    chunk_ids = [c["chunk_id"] for c in fused]
    assert len(chunk_ids) == len(set(chunk_ids)) == 3
    assert fused[0]["chunk_id"] == "DUP"
    assert fused[0]["bm25_rank"] == 1
    assert fused[0]["bm25_score"] == pytest.approx(9.0)
    assert fused[0]["dense_rank"] == 1
    assert fused[0]["dense_score"] == pytest.approx(0.92)
    assert fused[0]["rrf_score"] == pytest.approx(2.0 / 61.0)


def test_rrf_top_k_truncation_and_edge_cases() -> None:
    bm25_ranks = [{"chunk_id": f"B{i}", "score": float(10 - i)} for i in range(5)]
    dense_ranks = [{"chunk_id": f"D{i}", "score": 0.9 - 0.1 * i} for i in range(5)]

    assert len(reciprocal_rank_fusion(bm25_ranks, dense_ranks, top_k=3)) == 3
    assert len(reciprocal_rank_fusion(bm25_ranks, dense_ranks, top_k=20)) == 10
    assert reciprocal_rank_fusion(bm25_ranks, dense_ranks, top_k=0) == []
    assert reciprocal_rank_fusion([], []) == []

    with pytest.raises(ValueError, match="positive"):
        reciprocal_rank_fusion(bm25_ranks, dense_ranks, k=0)


def test_hybrid_retriever_merges_channels_with_provenance() -> None:
    class StubRetriever:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self.items = items
            self.calls: list[tuple[str, int]] = []

        def retrieve(self, query: str, top_n: int = 10) -> list[dict[str, Any]]:
            self.calls.append((query, top_n))
            return self.items[:top_n]

    bm25_stub = StubRetriever(
        [
            {"chunk_id": "PODSU_Art_42_Para_1", "score": 11.0, "rank": 1},
            {"chunk_id": "PODSU_Art_42_Para_2", "score": 9.5, "rank": 2},
            {"chunk_id": "PODSU_Art_18_Para_3", "score": 4.2, "rank": 3},
        ]
    )
    dense_stub = StubRetriever(
        [
            {"chunk_id": "PODSU_Art_42_Para_2", "score": 0.94, "rank": 1},
            {"chunk_id": "PUDSU_Art_10_Para_1", "score": 0.81, "rank": 2},
            {"chunk_id": "PODSU_Art_42_Para_1", "score": 0.79, "rank": 3},
        ]
    )

    hybrid = HybridRetriever(
        bm25_retriever=bm25_stub,  # type: ignore[arg-type]
        dense_retriever=dense_stub,  # type: ignore[arg-type]
        rrf_k=60,
        top_n_per_channel=20,
    )

    results = hybrid.retrieve("Колко изпита мога да влача?", top_k=2)

    assert bm25_stub.calls == [("Колко изпита мога да влача?", 20)]
    assert dense_stub.calls == [("Колко изпита мога да влача?", 20)]
    assert len(results) == 2
    assert results[0]["chunk_id"] == "PODSU_Art_42_Para_2"
    assert results[0]["bm25_rank"] == 2
    assert results[0]["dense_rank"] == 1
    assert results[0]["rrf_score"] == pytest.approx(1.0 / 62.0 + 1.0 / 61.0)
    assert len({r["chunk_id"] for r in results}) == len(results)

    assert hybrid.retrieve("   ", top_k=5) == []
    assert hybrid.retrieve("изпит", top_k=0) == []

    with pytest.raises(ValueError, match="rrf_k"):
        HybridRetriever(
            bm25_retriever=bm25_stub,  # type: ignore[arg-type]
            dense_retriever=dense_stub,  # type: ignore[arg-type]
            rrf_k=0,
        )
    with pytest.raises(ValueError, match="top_n_per_channel"):
        HybridRetriever(
            bm25_retriever=bm25_stub,  # type: ignore[arg-type]
            dense_retriever=dense_stub,  # type: ignore[arg-type]
            top_n_per_channel=0,
        )


def test_query_cli_arg_parsing_and_missing_index_handling(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    args = parse_query_args(
        ["Колко изпита мога да влача?", "--mode", "hybrid", "--top-k", "5", "--full-text"]
    )
    assert args.mode == "hybrid"
    assert args.top_k == 5
    assert args.full_text is True

    with pytest.raises(FileNotFoundError, match="build_index.py"):
        validate_index_files(tmp_path, "hybrid")

    exit_code = query_main(["тест", "--mode", "bm25", "--index-dir", str(tmp_path)])
    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Missing index file" in captured.err


def test_query_format_chunk_entry_truncation_and_full_text() -> None:
    long_content = "А" * 400
    chunk = {
        "rank": 1,
        "chunk_id": "PODSU_Art_42_Para_2",
        "doc_name": "PODSU",
        "chapter": "Глава трета",
        "article": "Чл. 42",
        "paragraph": "2",
        "score": 0.0325,
        "bm25_rank": 2,
        "dense_rank": 1,
        "rrf_score": 0.0325,
        "content": long_content,
    }

    truncated = format_chunk_entry(chunk, full_text=False)
    assert "PODSU_Art_42_Para_2" in truncated
    assert "PODSU | Глава трета | Чл. 42 | ал. 2" in truncated
    assert "bm25_rank=2" in truncated
    assert "dense_rank=1" in truncated
    assert "..." in truncated

    full = format_chunk_entry(chunk, full_text=True)
    assert long_content in full


def test_cross_encoder_reranker_sorts_and_preserves_provenance() -> None:
    class StubCrossEncoder:
        def __init__(self) -> None:
            self.received_pairs: list[tuple[str, str]] = []

        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            self.received_pairs = pairs
            return [0.15, 0.92, 0.45, 0.88]

    stub = StubCrossEncoder()
    candidates = [
        {"chunk_id": "C0", "content": "text 0", "rrf_score": 0.032, "bm25_rank": 1},
        {"chunk_id": "C1", "content": "text 1", "rrf_score": 0.025, "bm25_rank": 3},
        {"chunk_id": "C2", "content": "text 2", "rrf_score": 0.020, "bm25_rank": 4},
        {"chunk_id": "C3", "content": "text 3", "rrf_score": 0.015, "bm25_rank": 5},
    ]

    reranker = CrossEncoderReranker(model=stub)
    top_3 = reranker.rerank("Колко изпита мога да влача?", candidates, top_k=3)

    assert len(stub.received_pairs) == 4
    assert [c["chunk_id"] for c in top_3] == ["C1", "C3", "C2"]
    assert [c["rank"] for c in top_3] == [1, 2, 3]
    assert top_3[0]["rerank_score"] == pytest.approx(0.92)
    assert top_3[0]["score"] == pytest.approx(0.92)
    assert top_3[0]["bm25_rank"] == 3
    assert "rerank_score" not in candidates[0]


def test_cross_encoder_reranker_edge_cases() -> None:
    class StubCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return [0.7 for _ in pairs]

    reranker = CrossEncoderReranker(model=StubCrossEncoder(), max_length=512)

    assert reranker.rerank("въпрос", [], top_k=3) == []
    assert reranker.rerank("   ", [{"chunk_id": "C0", "content": "abc"}], top_k=3) == []
    assert reranker.rerank("въпрос", [{"chunk_id": "C0", "content": "abc"}], top_k=0) == []

    long_chunk = {"chunk_id": "LONG_1", "content": "дума " * 1000}
    res = reranker.rerank("въпрос", [long_chunk], top_k=3)
    assert len(res) == 1
    assert res[0]["chunk_id"] == "LONG_1"
    assert res[0]["rank"] == 1

    with pytest.raises(ValueError, match="max_length"):
        CrossEncoderReranker(max_length=0)


def test_generator_context_and_citation_formatting() -> None:
    chunks = [
        {
            "chunk_id": "PODSU_Art_57_Para_2",
            "doc_name": "PODSU",
            "chapter": "Глава девета",
            "section": "",
            "article": "Чл. 57",
            "paragraph": "2",
            "content": "Студентът записва незаверения семестър за следващата учебна година.",
        }
    ]

    assert format_citation_label(chunks[0]) == "[PODSU, Чл. 57, ал. 2]"
    formatted = format_context_chunks(chunks)
    assert "Източник 1 | PODSU | Глава девета | Чл. 57 | ал. 2" in formatted
    assert "Цитат: [PODSU, Чл. 57, ал. 2]" in formatted
    assert "записва незаверения семестър" in formatted

    inline = extract_citations(
        "При незаверен семестър се прекъсва [PODSU, Чл. 57, ал. 2] ([PODSU, Чл. 57, ал. 2]).",
        chunks,
    )
    assert inline == ["[PODSU, Чл. 57, ал. 2]"]

    fallback = extract_citations("Отговор без квадратни скоби.", chunks)
    assert fallback == ["[PODSU, Чл. 57, ал. 2]"]


def test_grounded_generator_in_domain_and_abstention() -> None:
    class MockResponse:
        def __init__(self, content: str) -> None:
            self.content = content

    class MockLLM:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.last_messages: list[tuple[str, str]] = []

        def invoke(self, messages: list[tuple[str, str]]) -> MockResponse:
            self.last_messages = messages
            return MockResponse(self.reply)

    chunks = [
        {
            "chunk_id": "PODSU_Art_57_Para_2",
            "doc_name": "PODSU",
            "article": "Чл. 57",
            "paragraph": "2",
            "content": "Студентът записва незаверения семестър за следващата учебна година.",
        }
    ]

    in_domain_llm = MockLLM(
        "Студентът прекъсва и записва незаверения семестър [PODSU, Чл. 57, ал. 2]."
    )
    gen = GroundedGenerator(llm=in_domain_llm)
    res = gen.generate("Какво следва при незаверен семестър?", chunks)

    assert in_domain_llm.last_messages[0] == ("system", SYSTEM_PROMPT)
    assert "PODSU" in in_domain_llm.last_messages[1][1]
    assert res["citations"] == ["[PODSU, Чл. 57, ал. 2]"]
    assert res["used_chunks"] == chunks

    abstention_llm = MockLLM(NO_INFO_RESPONSE)
    abstain_gen = GroundedGenerator(llm=abstention_llm)
    abstain_res = abstain_gen.generate("Колко струва кафето в стола?", chunks)
    assert abstain_res["answer"] == NO_INFO_RESPONSE
    assert abstain_res["citations"] == []

    empty_res = gen.generate("Въпрос без контекст?", [])
    assert empty_res == {"answer": NO_INFO_RESPONSE, "citations": [], "used_chunks": []}


def test_grounded_generator_api_key_and_error_handling() -> None:
    missing_key_gen = GroundedGenerator(api_key="your_openai_api_key_here")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        _ = missing_key_gen.llm

    class FailingLLM:
        def invoke(self, messages: list[tuple[str, str]]) -> Any:
            raise TimeoutError("request timed out")

    failing_gen = GroundedGenerator(llm=FailingLLM())
    chunks = [{"chunk_id": "C1", "doc_name": "PODSU", "article": "Чл. 1", "content": "Текст"}]
    with pytest.raises(RuntimeError, match="TimeoutError"):
        failing_gen.generate("Въпрос?", chunks)


def test_app_ui_helpers_and_examples(tmp_path: Path) -> None:
    assert len(EXAMPLE_QUESTIONS) >= 4

    empty_status = get_index_status(tmp_path)
    assert empty_status == {
        "bm25.pkl": False,
        "faiss.index": False,
        "chunks_metadata.json": False,
    }

    (tmp_path / "bm25.pkl").write_bytes(b"stub")
    partial_status = get_index_status(tmp_path)
    assert partial_status["bm25.pkl"] is True
    assert partial_status["faiss.index"] is False

    sample_answer = "Отговор [PODSU, Чл. 57, ал. 2] и <script>alert(1)</script>."
    html_out = format_answer_with_badges(sample_answer)
    assert "<span " in html_out
    assert "[PODSU, Чл. 57, ал. 2]" in html_out
    assert "<script>" not in html_out

    fallback_text, citations = build_retrieval_only_answer(
        [
            {
                "chunk_id": "PODSU_Art_57_Para_2",
                "doc_name": "PODSU",
                "article": "Чл. 57",
                "paragraph": "2",
                "content": "Текст на разпоредбата.",
            }
        ]
    )
    assert "[PODSU, Чл. 57, ал. 2]" in fallback_text
    assert citations == ["[PODSU, Чл. 57, ал. 2]"]
