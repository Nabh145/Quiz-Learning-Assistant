"""Connect curated-corpus retrieval to answer evaluation."""

from __future__ import annotations

from dataclasses import dataclass

from oqm_verifier.rag.RAG_retrieval import EvidenceContext, retrieve_context
from oqm_verifier.storage.database import Database
from oqm_verifier.rag.llm_response import AnswerEvaluation, evaluate_answer_with_llm
from oqm_verifier.rag.rag_settings import RAG_SETTINGS


@dataclass(frozen=True, slots=True)
class RAGResult:
    """Assessment plus the evidence passages and citations supplied to the model."""

    evaluation: AnswerEvaluation
    evidence: tuple[EvidenceContext, ...]


def evaluate_answer(
    database: Database,
    question: str,
    proposed_answer: str,
    *,
    limit: int = RAG_SETTINGS.retrieval_limit,
    client=None,
    model: str | None = None,
) -> RAGResult:
    """Retrieve from active READY versions, then assess the proposed answer."""
    if not proposed_answer.strip():
        raise ValueError("Proposed answer must not be empty.")
    evidence = retrieve_context(database, question, limit=limit)
    if not evidence:
        return RAGResult(
            evaluation=AnswerEvaluation(
                verdict="unable to determine",
                explanation="No relevant passages were retrieved from the selected sources.",
                evidence_ids=(),
            ),
            evidence=(),
        )
    evaluation = evaluate_answer_with_llm(
        question, proposed_answer, evidence, client=client, model=model
    )
    return RAGResult(evaluation=evaluation, evidence=tuple(evidence))
