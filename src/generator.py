"""Grounded LLM response generation with statutory citations."""

from __future__ import annotations

from typing import Any

NO_INFO_RESPONSE = "В предоставените университетски правилници липсва информация по този въпрос."

SYSTEM_PROMPT = (
    "You are the official administrative AI assistant for Sofia University / FMI. "
    "Answer the student's question ONLY using the provided legal chunks. "
    "You MUST cite the exact Regulation name, Article, and Paragraph. "
    "If the answer cannot be found in the provided provisions, state clearly: "
    f"'{NO_INFO_RESPONSE}'"
)


class GroundedGenerator:
    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        self.model_name = model_name

    def generate(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        raise NotImplementedError
