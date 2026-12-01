"""Shared settings for the RAG retrieval and response pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RAGSettings:
    """Runtime defaults that callers may override where the API allows it."""

    retrieval_limit: int = 5
    retrieval_candidate_limit: int = 20
    rrf_rank_constant: int = 60
    sibling_context_fraction: float = 1 / 3
    max_input_tokens: int = 7300
    max_output_tokens: int = 700
    openai_model: str = "gpt-4.1-mini"


RAG_SETTINGS = RAGSettings()
