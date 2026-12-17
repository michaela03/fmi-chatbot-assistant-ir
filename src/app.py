"""Streamlit web application for the FMI & Sofia University Hybrid RAG Assistant."""

from __future__ import annotations

import html
import os
import re
import time
from pathlib import Path
from typing import Any

import streamlit as st

try:
    from src.config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_K,
        EMBEDDING_MODEL_NAME,
        LLM_MODEL,
        OPENAI_API_KEY,
        PROCESSED_DATA_DIR,
        RERANKER_MODEL_NAME,
    )
    from src.generator import GroundedGenerator, format_citation_label
    from src.reranker import CrossEncoderReranker
    from src.retriever import DEFAULT_TOP_N_PER_CHANNEL, HybridRetriever
except ModuleNotFoundError:
    from config import (
        DEFAULT_RRF_K,
        DEFAULT_TOP_K,
        EMBEDDING_MODEL_NAME,
        LLM_MODEL,
        OPENAI_API_KEY,
        PROCESSED_DATA_DIR,
        RERANKER_MODEL_NAME,
    )
    from generator import GroundedGenerator, format_citation_label
    from reranker import CrossEncoderReranker
    from retriever import DEFAULT_TOP_N_PER_CHANNEL, HybridRetriever

INDEX_DIR = PROCESSED_DATA_DIR

CITATION_BADGE_RE = re.compile(
    r"(\[[^\]]*(?:Чл\.\s*\d+|§\s*\d+|ал\.\s*\d+|PODSU|PUDSU|STIPENDII|OBSHTEZHITIYA|ECTS_KREDITI)[^\]]*\])"
)

EXAMPLE_QUESTIONS: tuple[str, ...] = (
    "Какво следва при незаверен семестър по дисциплина?",
    "Колко изпита мога да влача за записване в по-горен курс?",
    "Какви са условията за кандидатстване за стипендия за успех?",
    "Кои студенти се настаняват с предимство в студентско общежитие?",
    "Колко струва кафето в студентския стол?",
)


def get_index_status(index_dir: Path = INDEX_DIR) -> dict[str, bool]:
    """Check whether the required persisted index files exist on disk."""
    return {
        "bm25.pkl": (index_dir / "bm25.pkl").is_file(),
        "faiss.index": (index_dir / "faiss.index").is_file(),
        "chunks_metadata.json": (index_dir / "chunks_metadata.json").is_file(),
    }


def _format_paragraph(paragraph: str) -> str:
    value = paragraph.strip()
    if not value:
        return ""
    if value.lower().startswith("ал."):
        return value
    return f"ал. {value}"


def format_answer_with_badges(answer: str) -> str:
    """Highlight inline statutory citations such as [PODSU, Чл. 57, ал. 2] as styled badges."""
    escaped = html.escape(answer)

    def _badge(match: re.Match[str]) -> str:
        text = match.group(1)
        return (
            '<span style="background-color:#e0f2fe;color:#0369a1;padding:2px 6px;'
            f'border-radius:4px;font-weight:600;font-size:0.9em;">{text}</span>'
        )

    return CITATION_BADGE_RE.sub(_badge, escaped).replace("\n", "<br>")


def build_retrieval_only_answer(chunks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    """Build a readable retrieval-only fallback answer when OPENAI_API_KEY is not configured."""
    if not chunks:
        return "Не бяха открити релевантни нормативни разпоредби.", []

    citations: list[str] = []
    lines = [
        "Не е зададен OPENAI_API_KEY (режим само на търсене). "
        "Най-релевантните открити разпоредби са:"
    ]
    for chunk in chunks:
        label = format_citation_label(chunk) or f"[{chunk.get('chunk_id', '')}]"
        citations.append(label)
        snippet = str(chunk.get("content", "")).strip()
        if len(snippet) > 350:
            snippet = f"{snippet[:347]}..."
        lines.append(f"- {label}: {snippet}")

    return "\n".join(lines), list(dict.fromkeys(citations))


@st.cache_resource(show_spinner="Зареждане на Hybrid Retriever (BM25 + FAISS)...")
def load_hybrid_retriever(
    index_dir_str: str,
    embedding_model: str,
    rrf_k: int,
) -> HybridRetriever:
    return HybridRetriever(
        index_dir=index_dir_str,
        model_name=embedding_model,
        rrf_k=rrf_k,
        top_n_per_channel=DEFAULT_TOP_N_PER_CHANNEL,
    )


@st.cache_resource(show_spinner="Зареждане на Cross-Encoder модела...")
def load_reranker(reranker_model: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name=reranker_model)


def render_sidebar() -> dict[str, Any]:
    """Render sidebar index status, model configuration, and debug controls."""
    with st.sidebar:
        st.header("Настройки и Статус")
        st.subheader("Статус на индексите")

        status = get_index_status(INDEX_DIR)
        for filename, exists in status.items():
            state = "Loaded" if exists else "Missing"
            st.markdown(f"- `{filename}`: **{state}**")

        indexes_ready = all(status.values())
        if not indexes_ready:
            st.warning(
                "Липсват индекси в `data/processed/`. Стартирайте:\n\n"
                "`python src/build_index.py`"
            )

        st.divider()
        st.subheader("Конфигурация на моделите")
        embedding_model = st.text_input("Embedding модел", value=EMBEDDING_MODEL_NAME)
        reranker_model = st.text_input("Cross-Encoder модел", value=RERANKER_MODEL_NAME)
        llm_model = st.text_input("LLM модел", value=LLM_MODEL)

        use_reranker = st.toggle("Cross-Encoder преподреждане", value=True)
        top_k = st.slider(
            "Брой разпоредби (Top-K)",
            min_value=1,
            max_value=10,
            value=DEFAULT_TOP_K,
        )
        rrf_k = st.number_input(
            "RRF константа (k)",
            min_value=1,
            max_value=200,
            value=DEFAULT_RRF_K,
        )
        debug_mode = st.toggle("Debug режим (рангове, scores, латентност)", value=False)

        if st.button("Изчисти историята на чата", use_container_width=True):
            st.session_state["messages"] = []
            st.session_state["pending_query"] = None
            st.rerun()

        return {
            "indexes_ready": indexes_ready,
            "embedding_model": embedding_model,
            "reranker_model": reranker_model,
            "llm_model": llm_model,
            "use_reranker": use_reranker,
            "top_k": int(top_k),
            "rrf_k": int(rrf_k),
            "debug_mode": debug_mode,
        }


def render_citation_pills(citations: list[str]) -> None:
    if not citations:
        return
    pills = " ".join(
        '<span style="background-color:#f1f5f9;color:#1e293b;padding:2px 8px;'
        f'border-radius:12px;font-size:0.85em;margin-right:4px;">{html.escape(c)}</span>'
        for c in citations
    )
    st.markdown(pills, unsafe_allow_html=True)


def render_chunks_expander(
    chunks: list[dict[str, Any]],
    debug_mode: bool,
    timings: dict[str, float] | None = None,
) -> None:
    """Display verbatim retrieved statutory provisions and optional debug metrics."""
    if not chunks:
        return

    with st.expander("Виж цитирания нормативен текст"):
        if debug_mode and timings:
            st.caption(
                f"Latency: retrieval={timings.get('retrieval_ms', 0.0):.1f} ms | "
                f"rerank={timings.get('rerank_ms', 0.0):.1f} ms | "
                f"generation={timings.get('generation_ms', 0.0):.1f} ms"
            )

        for chunk in chunks:
            doc = str(chunk.get("doc_name") or chunk.get("document") or "").strip()
            chapter = str(chunk.get("chapter", "")).strip()
            section = str(chunk.get("section", "")).strip()
            article = str(chunk.get("article", "")).strip()
            paragraph = _format_paragraph(str(chunk.get("paragraph", "")))

            title_parts = [p for p in (doc, article, paragraph) if p]
            st.markdown(f"**[{', '.join(title_parts)}]**")
            hierarchy = " | ".join(p for p in (chapter, section) if p)
            if hierarchy:
                st.caption(hierarchy)

            st.write(str(chunk.get("content", "")).strip())

            if debug_mode:
                debug_payload = {
                    "chunk_id": chunk.get("chunk_id"),
                    "rank": chunk.get("rank"),
                    "bm25_rank": chunk.get("bm25_rank"),
                    "bm25_score": chunk.get("bm25_score"),
                    "dense_rank": chunk.get("dense_rank"),
                    "dense_score": chunk.get("dense_score"),
                    "rrf_score": chunk.get("rrf_score"),
                    "rerank_score": chunk.get("rerank_score"),
                }
                st.json(debug_payload)

            st.divider()


def render_quick_start_examples() -> None:
    """Display clickable sample student questions on the welcome screen."""
    st.subheader("Примерни въпроси")
    cols = st.columns(2)
    for idx, question in enumerate(EXAMPLE_QUESTIONS):
        with cols[idx % 2]:
            if st.button(question, key=f"example_q_{idx}", use_container_width=True):
                st.session_state["pending_query"] = question
                st.rerun()


def execute_query(user_query: str, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run hybrid retrieval, optional cross-encoder reranking, and grounded LLM generation."""
    t_ret = time.perf_counter()
    retriever = load_hybrid_retriever(
        str(INDEX_DIR),
        cfg["embedding_model"],
        cfg["rrf_k"],
    )
    candidates = retriever.retrieve(
        user_query,
        top_k=max(10, cfg["top_k"]),
    )
    retrieval_ms = (time.perf_counter() - t_ret) * 1000.0

    rerank_ms = 0.0
    if cfg["use_reranker"]:
        t_rerank = time.perf_counter()
        reranker = load_reranker(cfg["reranker_model"])
        final_chunks = reranker.rerank(user_query, candidates, top_k=cfg["top_k"])
        rerank_ms = (time.perf_counter() - t_rerank) * 1000.0
    else:
        final_chunks = candidates[: cfg["top_k"]]

    generation_ms = 0.0
    api_key = os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY
    if api_key and api_key.strip() not in ("", "your_openai_api_key_here"):
        t_gen = time.perf_counter()
        generator = GroundedGenerator(model_name=cfg["llm_model"], api_key=api_key)
        result = generator.generate(user_query, final_chunks)
        generation_ms = (time.perf_counter() - t_gen) * 1000.0
        answer = result["answer"]
        citations = result["citations"]
    else:
        answer, citations = build_retrieval_only_answer(final_chunks)

    return {
        "role": "assistant",
        "content": answer,
        "citations": citations,
        "used_chunks": final_chunks,
        "timings": {
            "retrieval_ms": retrieval_ms,
            "rerank_ms": rerank_ms,
            "generation_ms": generation_ms,
        },
    }


def main() -> None:
    st.set_page_config(
        page_title="FMI Chatbot Assistant",
        layout="wide",
    )

    st.title("FMI & Sofia University Administrative Assistant")
    st.caption(
        "Two-Way Hybrid RAG (Okapi BM25 + FAISS Dense Search + RRF + Cross-Encoder) "
        "върху университетските правилници (PODSU, PUDSU, STIPENDII, OBSHTEZHITIYA, ECTS)."
    )

    cfg = render_sidebar()

    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "pending_query" not in st.session_state:
        st.session_state["pending_query"] = None

    if not st.session_state["messages"]:
        render_quick_start_examples()

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                st.markdown(format_answer_with_badges(msg["content"]), unsafe_allow_html=True)
                render_citation_pills(msg.get("citations", []))
                render_chunks_expander(
                    msg.get("used_chunks", []),
                    cfg["debug_mode"],
                    msg.get("timings"),
                )
            else:
                st.markdown(msg["content"])

    typed_query = st.chat_input("Задайте въпрос относно правилниците на СУ / ФМИ...")
    user_query = typed_query or st.session_state.pop("pending_query", None)
    if not user_query:
        return

    st.session_state["messages"].append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        if not cfg["indexes_ready"]:
            error_msg = (
                "Индексите не са изградени. Поставете PDF правилниците в "
                "`data/raw_regulations/` и изпълнете `python src/build_index.py`."
            )
            st.error(error_msg)
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": error_msg,
                    "citations": [],
                    "used_chunks": [],
                    "timings": {},
                }
            )
            return

        try:
            with st.spinner("Търсене в правилниците и генериране на отговор..."):
                assistant_msg = execute_query(user_query, cfg)

            st.markdown(
                format_answer_with_badges(assistant_msg["content"]),
                unsafe_allow_html=True,
            )
            render_citation_pills(assistant_msg["citations"])
            render_chunks_expander(
                assistant_msg["used_chunks"],
                cfg["debug_mode"],
                assistant_msg["timings"],
            )
            st.session_state["messages"].append(assistant_msg)
        except Exception as exc:
            st.error(f"Грешка при обработката на заявката: {exc}")


if __name__ == "__main__":
    main()
