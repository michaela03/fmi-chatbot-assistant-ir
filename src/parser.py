"""Hierarchical legal PDF parser for Sofia University regulations."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import pymupdf

BG_STOPWORDS = frozenset(
    {
        "и",
        "в",
        "на",
        "за",
        "с",
        "със",
        "от",
        "до",
        "по",
        "при",
        "през",
        "под",
        "над",
        "след",
        "преди",
        "или",
        "но",
        "а",
        "че",
        "да",
        "не",
        "се",
        "си",
        "са",
        "е",
        "бе",
        "би",
        "бъде",
        "бъдат",
        "като",
        "които",
        "който",
        "която",
        "което",
        "тези",
        "този",
        "тази",
        "това",
        "тях",
        "им",
        "му",
        "й",
        "ги",
        "го",
        "я",
        "ни",
        "ви",
        "към",
        "във",
        "чрез",
        "освен",
        "между",
        "срещу",
        "според",
        "съгласно",
        "относно",
        "чл",
        "ал",
        "т",
        "бр",
        "стр",
    }
)

_PAGE_NUM_RE = re.compile(r"^(?:стр\.?\s*)?\d+(?:\s*(?:от|/)\s*\d+)?\.?$", re.IGNORECASE)
_TOC_LINE_RE = re.compile(r".*\.{4,}\s*\d+\s*$")
_SPACED_HEADING_RE = re.compile(r"^(?:[А-ЯA-Z]\s+){3,}[А-ЯA-Z](?:\s+[А-ЯA-Z0-9IVX]+)*$")
_AMENDMENT_NOTE_RE = re.compile(
    r"\((?:Нов|Изм|Доп|Отм|Попр)\.?\s*[-–—][^)]*\)",
    re.IGNORECASE,
)
_CHAPTER_RE = re.compile(
    r"^(Глава\s+(?:първа|втора|трета|четвърта|пета|шеста|седма|осма|девета|десета|\d+|[IVXLCDM]+)\b.*)",
    re.IGNORECASE,
)
_SECTION_RE = re.compile(
    r"^(Раздел\s+(?:първи|втори|трети|четвърти|пети|шести|седми|осми|\d+|[IVXLCDM]+)\b.*)",
    re.IGNORECASE,
)
_TRANSITIONAL_RE = re.compile(
    r"^((?:ПРЕХОДНИ|ЗАКЛЮЧИТЕЛНИ|ДОПЪЛНИТЕЛНИ)\s+(?:И\s+ЗАКЛЮЧИТЕЛНИ\s+)?РАЗПОРЕДБИ.*)$",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(r"^Чл\.\s*(\d+[а-яА-Яa-zA-Z]?)\.?\s*(.*)$")
_PARAGRAPH_SIGN_RE = re.compile(r"^§\s*(\d+[а-яА-Яa-zA-Z]?)\.?\s*(.*)$")
_SUBPARA_RE = re.compile(r"^\((\d+[а-яА-Яa-zA-Z]?)\)\s*(.*)$")
_NUMBERED_ITEM_RE = re.compile(r"^(\d+(?:\.\d+)*)\.\s+(.*)$")


def _tokenize_bg(text: str) -> list[str]:
    tokens = re.findall(r"[а-яА-Яa-zA-Z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 1 and t not in BG_STOPWORDS]


def _collapse_spaced_letters(line: str) -> str:
    """Turn 'Р А З Д Е Л I' into 'РАЗДЕЛ I'."""
    if not _SPACED_HEADING_RE.match(line):
        return line
    parts = re.split(r"\s{2,}", line)
    collapsed = ["".join(part.split()) for part in parts]
    return " ".join(collapsed)


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a PDF, removing headers/footers, page numbers, and TOC lines."""
    doc = pymupdf.open(pdf_path)
    pages_lines: list[list[str]] = []
    line_freq: Counter[str] = Counter()

    for page in doc:
        raw = page.get_text("text")
        raw = raw.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        pages_lines.append(lines)
        for line in set(lines):
            if len(line) > 5 and not line.startswith("Чл.") and not line.startswith("§"):
                line_freq[line] += 1

    num_pages = len(pages_lines)
    repeated_threshold = max(3, int(num_pages * 0.4)) if num_pages >= 5 else num_pages + 1
    repeated_lines = {line for line, count in line_freq.items() if count >= repeated_threshold}

    cleaned_pages: list[str] = []
    in_toc = False

    for lines in pages_lines:
        kept: list[str] = []
        for line in lines:
            if line in repeated_lines:
                continue
            if _PAGE_NUM_RE.match(line):
                continue
            if line.upper() == "СЪДЪРЖАНИЕ":
                in_toc = True
                continue
            if _TOC_LINE_RE.match(line):
                continue
            if in_toc and (
                _CHAPTER_RE.match(line) or _SECTION_RE.match(line) or _NUMBERED_ITEM_RE.match(line)
            ):
                in_toc = False
            if in_toc:
                continue
            kept.append(line)
        if kept:
            cleaned_pages.append("\n".join(kept))

    return "\n\n".join(cleaned_pages)


def clean_legal_text(text: str) -> str:
    """Normalize whitespace, de-hyphenate line breaks, and strip amendment noise."""
    text = text.replace("\u200b", "").replace("\ufeff", "").replace("\xa0", " ")
    text = re.sub(r"([а-яА-Яa-zA-Z])-\s*\n\s*([а-яa-z])", r"\1\2", text)
    text = _AMENDMENT_NOTE_RE.sub("", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        if not line:
            continue
        line = _collapse_spaced_letters(line)
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def _make_unique_id(base_id: str, seen: set[str]) -> str:
    if base_id not in seen:
        seen.add(base_id)
        return base_id
    suffix = 2
    while f"{base_id}_{suffix}" in seen:
        suffix += 1
    unique_id = f"{base_id}_{suffix}"
    seen.add(unique_id)
    return unique_id


def _chunk_numbered_fallback(
    lines: list[str],
    doc_name: str,
    seen_ids: set[str],
) -> list[dict[str, Any]]:
    """Fallback chunker for procedures/rules structured by sections and numbered items."""
    chunks: list[dict[str, Any]] = []
    chapter = ""
    section = ""
    current_item: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer or current_item is None:
            buffer = []
            return
        content = " ".join(buffer).strip()
        if content:
            base_id = f"{doc_name}_Item_{current_item.replace('.', '_')}"
            chunk_id = _make_unique_id(base_id, seen_ids)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_name": doc_name,
                    "chapter": chapter,
                    "section": section,
                    "article": current_item,
                    "paragraph": "1",
                    "content": content,
                    "clean_tokens": _tokenize_bg(content),
                }
            )
        buffer = []

    for line in lines:
        if m_sec := _SECTION_RE.match(line):
            flush()
            section = m_sec.group(1)
            current_item = None
            continue
        if m_ch := _CHAPTER_RE.match(line):
            flush()
            chapter = m_ch.group(1)
            section = ""
            current_item = None
            continue
        if m_item := _NUMBERED_ITEM_RE.match(line):
            flush()
            current_item = m_item.group(1)
            rest = m_item.group(2).strip()
            if rest:
                buffer.append(rest)
            continue
        if current_item is not None:
            buffer.append(line)

    flush()
    return chunks


def chunk_by_articles(text: str, doc_name: str) -> list[dict[str, Any]]:
    """Split cleaned legal text into hierarchical article/paragraph chunks."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]

    has_articles = any(_ARTICLE_RE.match(line) or _PARAGRAPH_SIGN_RE.match(line) for line in lines)

    seen_ids: set[str] = set()
    if not has_articles:
        return _chunk_numbered_fallback(lines, doc_name, seen_ids)

    chunks: list[dict[str, Any]] = []
    chapter = ""
    section = ""
    current_art: str | None = None
    current_is_para_sign = False
    current_para: str = "1"
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if current_art is None or not buffer:
            buffer = []
            return
        content = " ".join(buffer).strip()
        if content:
            if current_is_para_sign:
                base_id = f"{doc_name}_Sec_{current_art}_Para_{current_para}"
                art_label = f"§ {current_art}"
            else:
                base_id = f"{doc_name}_Art_{current_art}_Para_{current_para}"
                art_label = f"Чл. {current_art}"
            chunk_id = _make_unique_id(base_id, seen_ids)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "doc_name": doc_name,
                    "chapter": chapter,
                    "section": section,
                    "article": art_label,
                    "paragraph": current_para,
                    "content": content,
                    "clean_tokens": _tokenize_bg(content),
                }
            )
        buffer = []

    for line in lines:
        if m_ch := _CHAPTER_RE.match(line):
            flush()
            chapter = m_ch.group(1)
            section = ""
            current_art = None
            continue
        if m_tr := _TRANSITIONAL_RE.match(line):
            flush()
            chapter = m_tr.group(1)
            section = ""
            current_art = None
            continue
        if m_sec := _SECTION_RE.match(line):
            flush()
            section = m_sec.group(1)
            current_art = None
            continue
        if m_art := _ARTICLE_RE.match(line):
            flush()
            current_art = m_art.group(1)
            current_is_para_sign = False
            rest = m_art.group(2).strip()
            if m_sub := _SUBPARA_RE.match(rest):
                current_para = m_sub.group(1)
                if m_sub.group(2).strip():
                    buffer.append(m_sub.group(2).strip())
            else:
                current_para = "1"
                if rest:
                    buffer.append(rest)
            continue
        if m_ps := _PARAGRAPH_SIGN_RE.match(line):
            flush()
            current_art = m_ps.group(1)
            current_is_para_sign = True
            rest = m_ps.group(2).strip()
            if m_sub := _SUBPARA_RE.match(rest):
                current_para = m_sub.group(1)
                if m_sub.group(2).strip():
                    buffer.append(m_sub.group(2).strip())
            else:
                current_para = "1"
                if rest:
                    buffer.append(rest)
            continue
        if current_art is not None:
            if m_sub := _SUBPARA_RE.match(line):
                if buffer:
                    flush()
                current_para = m_sub.group(1)
                if m_sub.group(2).strip():
                    buffer.append(m_sub.group(2).strip())
            else:
                buffer.append(line)

    flush()
    return chunks
