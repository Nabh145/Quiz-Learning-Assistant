"""Log OpenAI request latency, token usage, and estimated model cost."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any


# USD per 1M tokens. These are the GPT-4.1 mini standard rates used by the
# Learning_Python metrics example; other model rates can be added explicitly.
MODEL_RATES_USD_PER_MILLION: dict[str, dict[str, float]] = {
    "gpt-4.1-mini": {
        "input": 0.40,
        "cached_input": 0.10,
        "output": 1.60,
    },
}


def _rates_for_model(model: str) -> dict[str, float] | None:
    """Return configured rates for a model or its dated snapshot name."""
    for model_name, rates in MODEL_RATES_USD_PER_MILLION.items():
        if model == model_name or model.startswith(f"{model_name}-"):
            return rates
    return None


def estimate_cost_usd(model: str, usage: Any) -> float | None:
    """Estimate token charges only when rates for the selected model are known."""
    rates = _rates_for_model(model)
    if rates is None or usage is None:
        return None

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    input_details = getattr(usage, "input_tokens_details", None)
    cached_tokens = getattr(input_details, "cached_tokens", 0) or 0
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        return None
    if not isinstance(cached_tokens, int) or not 0 <= cached_tokens <= input_tokens:
        cached_tokens = 0

    uncached_tokens = input_tokens - cached_tokens
    return (
        uncached_tokens * rates["input"]
        + cached_tokens * rates["cached_input"]
        + output_tokens * rates["output"]
    ) / 1_000_000


@dataclass(frozen=True, slots=True)
class RequestMetrics:
    model: str
    elapsed_seconds: float
    uncached_input_tokens: int | None
    cached_input_tokens: int | None
    output_tokens: int | None
    estimated_cost_usd: float | None


def log_response_metrics(
    logger: logging.Logger,
    *,
    model: str,
    elapsed_seconds: float,
    usage: Any,
) -> RequestMetrics:
    """Log and return the measurements for one provider request."""
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    input_details = getattr(usage, "input_tokens_details", None)
    cached_tokens = getattr(input_details, "cached_tokens", None)
    if not isinstance(input_tokens, int) or input_tokens < 0:
        input_tokens = None
    if not isinstance(output_tokens, int) or output_tokens < 0:
        output_tokens = None
    if input_tokens is None or not isinstance(cached_tokens, int) or not 0 <= cached_tokens <= input_tokens:
        cached_tokens = None
    uncached_tokens = input_tokens - cached_tokens if cached_tokens is not None else None
    estimated_cost = (
        estimate_cost_usd(model, usage)
        if uncached_tokens is not None and output_tokens is not None
        else None
    )
    metrics = RequestMetrics(
        model, elapsed_seconds, uncached_tokens, cached_tokens, output_tokens, estimated_cost
    )
    logger.info("OpenAI request metrics: %s", metrics)
    return metrics
