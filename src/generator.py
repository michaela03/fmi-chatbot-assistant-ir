"""Grounded LLM answer generation with mandatory statutory citations.

Track implementation in Issue #10 ([T10]).
"""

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
    """Generates strictly grounded answers with statutory citations."""

    def __init__(self, model_name: str = "gpt-4o-mini") -> None:
        self.model_name = model_name
        # TODO(#10): Load OPENAI_API_KEY via python-dotenv and initialize LLM client.

    def generate(self, query: str, chunks: list[dict[str, Any]]) -> dict[str, Any]:
        """Return {'answer': str, 'citations': list[str], 'used_chunks': list[dict]}."""
        # TODO(#10): Format top-3 chunks as context, invoke LLM with SYSTEM_PROMPT,
        #            and extract statutory citations.
        raise NotImplementedError("TODO(#10): Implement GroundedGenerator.generate")
