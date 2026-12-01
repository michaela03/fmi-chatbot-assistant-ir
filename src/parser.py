"""Hierarchical legal PDF parser (Document -> Глава -> Раздел -> Член -> Алинея).

Track implementation in Issue #3 ([T03]).
"""

from __future__ import annotations

from typing import Any


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract raw text from a regulation PDF using PyMuPDF (fitz) or pypdf."""
    # TODO(#3): Implement PDF text extraction with header/footer cleanup.
    raise NotImplementedError("TODO(#3): Implement extract_text_from_pdf")


def clean_legal_text(text: str) -> str:
    """Normalize whitespace, remove line-break hyphenation, and unify quotes."""
    # TODO(#3): Implement legal text normalization.
    raise NotImplementedError("TODO(#3): Implement clean_legal_text")


def chunk_by_articles(text: str, doc_name: str) -> list[dict[str, Any]]:
    """Split legal text into statutory chunks preserving Chapter/Section/Article/Paragraph."""
    # TODO(#3): Split by articles (e.g. r'(Чл\\.\\s*\\d+[\\.\\s]*)') and paragraphs ((1), (2), ...).
    raise NotImplementedError("TODO(#3): Implement chunk_by_articles")
