"""Grounded LLM response generation with mandatory statutory citations."""

from __future__ import annotations

import os
import re
from typing import Any

try:
    from src.config import LLM_MODEL, OPENAI_API_KEY
except ModuleNotFoundError:
    from config import LLM_MODEL, OPENAI_API_KEY

NO_INFO_RESPONSE = "В предоставените университетски правилници липсва информация по този въпрос."

SYSTEM_PROMPT = (
    "You are the official administrative AI assistant for Sofia University / FMI. "
    "Answer the student's question ONLY using the provided legal chunks. "
    "Respond clearly and concisely in Bulgarian. "
    "You MUST cite the exact Regulation name, Article, and Paragraph in brackets, "
    "for example [PODSU, Чл. 57, ал. 2]. "
    "Never invent rules, deadlines, or numeric thresholds not explicitly present in the context. "
    "If the answer cannot be found in the provided provisions, reply with ONLY this exact text: "
    f"'{NO_INFO_RESPONSE}'"
)

_CITATION_PATTERN = re.compile(
    r"\[[^\]]*(?:Чл\.\s*\d+|§\s*\d+|ал\.\s*\d+|PODSU|PUDSU|STIPENDII|OBSHTEZHITIYA|ECTS_KREDITI)[^\]]*\]"
)


def _format_paragraph(paragraph: str) -> str:
    value = paragraph.strip()
    if not value:
        return ""
    if value.lower().startswith("ал."):
        return value
    return f"ал. {value}"


def format_citation_label(chunk: dict[str, Any]) -> str:
    """Build a standardized bracketed statutory citation from chunk metadata."""
    doc = str(chunk.get("doc_name") or chunk.get("document") or "").strip()
    article = str(chunk.get("article", "")).strip()
    paragraph = _format_paragraph(str(chunk.get("paragraph", "")))
    parts = [part for part in (doc, article, paragraph) if part]
    return f"[{', '.join(parts)}]" if parts else ""


def format_context_chunks(chunks: list[dict[str, Any]]) -> str:
    """Format retrieved statutory chunks as structured context for the LLM prompt."""
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        doc = str(chunk.get("doc_name") or chunk.get("document") or "Неизвестен правилник").strip()
        chapter = str(chunk.get("chapter", "")).strip()
        section = str(chunk.get("section", "")).strip()
        article = str(chunk.get("article", "")).strip()
        paragraph = _format_paragraph(str(chunk.get("paragraph", "")))
        content = str(chunk.get("content", "")).strip()

        header_parts = [f"Източник {idx}", doc]
        for field in (chapter, section, article, paragraph):
            if field:
                header_parts.append(field)

        citation_tag = format_citation_label(chunk)
        header = " | ".join(header_parts)
        sections.append(f"[{header}]\nЦитат: {citation_tag}\nТекст: {content}")

    return "\n\n---\n\n".join(sections)


def extract_citations(answer: str, chunks: list[dict[str, Any]]) -> list[str]:
    """Extract statutory citations from the answer or fall back to chunk metadata."""
    found = [match.strip() for match in _CITATION_PATTERN.findall(answer)]
    if found:
        return list(dict.fromkeys(found))

    fallback = [format_citation_label(chunk) for chunk in chunks]
    return list(dict.fromkeys(label for label in fallback if label))


class GroundedGenerator:
    """Generates strictly grounded answers with mandatory statutory citations."""

    def __init__(
        self,
        model_name: str = LLM_MODEL,
        temperature: float = 0.0,
        timeout: float = 30.0,
        max_retries: int = 2,
        api_key: str | None = None,
        llm: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = api_key if api_key is not None else (
            os.getenv("OPENAI_API_KEY") or OPENAI_API_KEY
        )
        self._llm = llm

    @property
    def llm(self) -> Any:
        if self._llm is None:
            if not self.api_key or self.api_key.strip() in ("", "your_openai_api_key_here"):
                raise RuntimeError(
                    "OPENAI_API_KEY is not configured. Copy .env.example to .env and set a valid "
                    "API key."
                )
            from langchain_openai import ChatOpenAI

            self._llm = ChatOpenAI(
                model=self.model_name,
                temperature=self.temperature,
                timeout=self.timeout,
                max_retries=self.max_retries,
                api_key=self.api_key,
            )
        return self._llm

    def generate(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """Generate a grounded Bulgarian answer strictly constrained to retrieved chunks."""
        if not query or not query.strip() or not chunks:
            return {
                "answer": NO_INFO_RESPONSE,
                "citations": [],
                "used_chunks": [],
            }

        context_str = format_context_chunks(chunks)
        user_prompt = (
            f"Предоставени нормативни текстове:\n\n{context_str}\n\n"
            f"Въпрос на студента: {query.strip()}\n\n"
            "Отговори само въз основа на горните разпоредби и задължително цитирай "
            "точния правилник, член и алинея в квадратни скоби. "
            f"Ако отговорът липсва, напиши само: {NO_INFO_RESPONSE}"
        )

        messages = [
            ("system", SYSTEM_PROMPT),
            ("human", user_prompt),
        ]

        try:
            response = self.llm.invoke(messages)
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(
                f"LLM generation failed ({type(exc).__name__}): {exc}"
            ) from exc

        answer_text = (
            response.content if hasattr(response, "content") else str(response)
        ).strip()

        if not answer_text or NO_INFO_RESPONSE in answer_text:
            return {
                "answer": NO_INFO_RESPONSE,
                "citations": [],
                "used_chunks": chunks,
            }

        citations = extract_citations(answer_text, chunks)
        return {
            "answer": answer_text,
            "citations": citations,
            "used_chunks": chunks,
        }
