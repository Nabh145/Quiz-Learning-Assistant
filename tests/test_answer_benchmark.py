import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from oqm_verifier.rag import RAG_pipeline
from oqm_verifier.rag.benchmark import BenchmarkCase, compare_evidence_sources
from oqm_verifier.rag.RAG_retrieval import EvidenceContext


PASSAGE = EvidenceContext(
    evidence_id="e1", chunk_id=None, chunk_ordinal=None, formula_id=None,
    document_version_id=UUID(int=1), source_sha256="hash", document_name="test.pdf",
    document_title=None, section_heading=None, page_numbers=(1,), item_refs=("item1",),
    source_ordinals=(1,), text="Example evidence", source_spans=(),
    context_type="semantic", cosine_distance=None,
)
CASE = BenchmarkCase("Example question?", "Example answer.", "supported", (PASSAGE,))
USAGE = SimpleNamespace(
    input_tokens=100, output_tokens=20,
    input_tokens_details=SimpleNamespace(cached_tokens=30),
)


def response(citation):
    return SimpleNamespace(
        output_text=json.dumps({
            "verdict": "supported", "explanation": "The passage supports the answer.",
            "evidence_ids": [citation],
        }),
        usage=USAGE,
    )


def test_benchmark_compares_sources_and_skips_payment_without_evidence(monkeypatch):
    monkeypatch.setattr(RAG_pipeline, "retrieve_context", lambda *args, **kwargs: [])
    client = Mock()
    client.responses.create.return_value = response("e1")

    labeled, retrieved = compare_evidence_sources(
        Mock(), [CASE], client=client, model="gpt-4.1-mini",
    )

    assert labeled.cases[0].verdict_matches
    assert labeled.token_totals() == {
        "uncached_input_tokens": 70, "cached_input_tokens": 30, "output_tokens": 20,
    }
    assert labeled.average_cost_per_question_usd == pytest.approx(0.000063)
    assert retrieved.cases[0].result.evaluation.verdict == "unable to determine"
    assert retrieved.average_cost_per_question_usd == 0
    client.responses.create.assert_called_once()


def test_failed_cases_keep_completed_usage_and_flag_unknown_cost(monkeypatch):
    monkeypatch.setattr(RAG_pipeline, "retrieve_context", lambda *args, **kwargs: [PASSAGE])
    client = Mock()
    client.responses.create.side_effect = [response("unknown"), RuntimeError("request failed")]

    labeled, retrieved = compare_evidence_sources(
        Mock(), [CASE], client=client, model="gpt-4.1-mini",
    )

    assert labeled.cases[0].result is None
    assert "unknown evidence reference" in labeled.cases[0].error
    assert labeled.known_spend_usd == pytest.approx(0.000063)
    assert retrieved.cases[0].result is None
    assert "request failed" in retrieved.cases[0].error
    assert retrieved.average_cost_per_question_usd is None


def test_required_prompt_over_budget_stops_before_model_call(monkeypatch):
    monkeypatch.setattr(RAG_pipeline, "retrieve_context", lambda *args, **kwargs: [PASSAGE])
    client = Mock()

    with pytest.raises(ValueError, match="exceed the model input budget"):
        RAG_pipeline.evaluate_answer(
            Mock(), "word " * 8000, CASE.proposed_answer, client=client,
        )

    client.responses.create.assert_not_called()
