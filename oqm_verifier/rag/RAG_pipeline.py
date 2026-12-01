"""Connect curated-corpus retrieval to answer evaluation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

from oqm_verifier.rag.RAG_retrieval import EvidenceContext, retrieve_context
from oqm_verifier.storage.database import Database
from oqm_verifier.rag.llm_response import AnswerEvaluation, evaluate_answer_with_llm, prepare_evidence
from oqm_verifier.rag.rag_settings import RAG_SETTINGS
from oqm_verifier.rag.request_metrics import RequestMetrics


@dataclass(frozen=True, slots=True)
class RAGResult:
    """Assessment plus the evidence passages and citations supplied to the model."""

    evaluation: AnswerEvaluation
    evidence: tuple[EvidenceContext, ...]


def evaluate_answer(
    database: Database | None,
    question: str,
    proposed_answer: str,
    *,
    limit: int = RAG_SETTINGS.retrieval_limit,
    client=None,
    model: str | None = None,
    evidence_source: Callable[[str], Sequence[EvidenceContext]] | None = None,
    on_request: Callable[[RequestMetrics], None] | None = None,
) -> RAGResult:
    """Retrieve from active READY versions, then assess the proposed answer."""
    if not question.strip():
        raise ValueError("Question must not be empty.")
    if not proposed_answer.strip():
        raise ValueError("Proposed answer must not be empty.")
    if evidence_source is None:
        if database is None:
            raise ValueError("A database is required for default retrieval.")
        evidence = retrieve_context(database, question, limit=limit)
    else:
        evidence = evidence_source(question)
    if not evidence:
        return RAGResult(
            evaluation=AnswerEvaluation(
                verdict="unable to determine",
                explanation="No relevant passages were retrieved from the selected sources.",
                evidence_ids=(),
            ),
            evidence=(),
        )
    evidence = prepare_evidence(question, proposed_answer, evidence, model=model)
    evaluation = evaluate_answer_with_llm(
        question, proposed_answer, evidence, client=client, model=model, on_request=on_request
    )
    return RAGResult(evaluation=evaluation, evidence=tuple(evidence))
