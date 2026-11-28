"""Shared settings for the RAG retrieval and response pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RAGSettings:
    """Runtime defaults that callers may override where the API allows it."""

    retrieval_limit: int = 5
    sibling_context_fraction: float = 1 / 3
    max_output_tokens: int = 700
    openai_model: str = "gpt-4.1-mini"


RAG_SETTINGS = RAGSettings()
