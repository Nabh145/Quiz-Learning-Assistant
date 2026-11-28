"""Canonical settings for PDF parsing, chunking, and embeddings."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ChunkingSettings:
    """Immutable defaults for building retrieval chunks."""

    token_budget: int = 400
    overlap_tokens: int = 40
    token_tolerance_fraction: float = 0.01


CHUNKING_SETTINGS = ChunkingSettings()


PARSER_SETTINGS: dict[str, object] = {
    "name": "Docling",
    "do_ocr": False,
    "do_table_structure": False,
    "do_formula_enrichment": True,
}

EMBEDDING_MODEL_SETTINGS: dict[str, object] = {
    "provider": "Hugging Face",
    "model": "BAAI/bge-small-en-v1.5",
    "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    "dimensions": 384,
    "input_limit": 512,
    "normalize": True,
}
