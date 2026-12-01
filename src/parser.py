"""Hierarchical legal PDF parser."""

from __future__ import annotations

from typing import Any


def extract_text_from_pdf(pdf_path: str) -> str:
    raise NotImplementedError


def clean_legal_text(text: str) -> str:
    raise NotImplementedError


def chunk_by_articles(text: str, doc_name: str) -> list[dict[str, Any]]:
    raise NotImplementedError
