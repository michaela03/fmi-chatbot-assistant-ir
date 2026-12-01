"""Streamlit web application for the FMI & Sofia University Hybrid RAG Assistant."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    st.set_page_config(
        page_title="FMI Chatbot Assistant",
        layout="wide",
    )

    st.title("FMI & Sofia University Administrative Assistant")
    st.caption("Two-Way Hybrid RAG (BM25 + FAISS + RRF + Cross-Encoder)")

    with st.sidebar:
        st.header("Index Status")
        for filename in ("bm25.pkl", "faiss.index", "chunks_metadata.json"):
            status = "Loaded" if (INDEX_DIR / filename).exists() else "Missing"
            st.markdown(f"- `{filename}`: {status}")


if __name__ == "__main__":
    main()
