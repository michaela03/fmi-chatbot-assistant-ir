"""Streamlit web application for the FMI & Sofia University Hybrid RAG Assistant.

Track implementation in Issue #11 ([T11]).
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    st.set_page_config(
        page_title="FMI Chatbot Assistant (Hybrid RAG)",
        page_icon="🎓",
        layout="wide",
    )

    st.title("🎓 FMI & Sofia University Administrative Assistant")
    st.caption("Two-Way Hybrid RAG (BM25 + FAISS + RRF + Cross-Encoder)")

    with st.sidebar:
        st.header("Index Status")
        for filename in ("bm25.pkl", "faiss.index", "chunks_metadata.json"):
            exists = (INDEX_DIR / filename).exists()
            st.markdown(f"{'✅' if exists else '❌'} `{filename}`")

        # TODO(#11): Add model config, top-k slider, and debug toggle.

    st.info(
        "Starter UI shell ready. Implement retrieval, reranking, grounded generation, "
        "citation badges, and expandable legal text excerpts as you complete the project tickets."
    )
    # TODO(#11): Add chat history, answer cards with [Чл. X, ал. Y] badges,
    #            and 'Виж цитирания нормативен текст' expander.


if __name__ == "__main__":
    main()
