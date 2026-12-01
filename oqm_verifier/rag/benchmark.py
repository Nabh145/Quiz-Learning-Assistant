"""Compare verifier behavior with labeled and retrieved evidence."""

from dataclasses import dataclass
from functools import partial
from statistics import mean
from time import perf_counter
from typing import Sequence

from oqm_verifier.rag.RAG_pipeline import RAGResult, evaluate_answer
from oqm_verifier.rag.RAG_retrieval import EvidenceContext
from oqm_verifier.rag.request_metrics import RequestMetrics
from oqm_verifier.storage.database import Database


@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    question: str
    proposed_answer: str
    expected_verdict: str
    labeled_evidence: tuple[EvidenceContext, ...]


@dataclass(frozen=True, slots=True)
class CaseResult:
    case: BenchmarkCase
    result: RAGResult | None
    error: str | None
    seconds: float
    requests: tuple[RequestMetrics, ...]

    @property
    def verdict_matches(self) -> bool:
        return self.result is not None and (
            self.result.evaluation.verdict == self.case.expected_verdict
        )

    @property
    def known_cost_usd(self) -> float:
        return sum(
            request.estimated_cost_usd
            for request in self.requests
            if request.estimated_cost_usd is not None
        )

    @property
    def cost_complete(self) -> bool:
        return all(request.estimated_cost_usd is not None for request in self.requests)


@dataclass(frozen=True, slots=True)
class BenchmarkRun:
    cases: tuple[CaseResult, ...]

    @property
    def known_spend_usd(self) -> float:
        return sum(case.known_cost_usd for case in self.cases)

    @property
    def average_cost_per_question_usd(self) -> float | None:
        if not self.cases or not all(case.cost_complete for case in self.cases):
            return None
        return mean(case.known_cost_usd for case in self.cases)

    def token_totals(self) -> dict[str, int | None]:
        requests = [request for case in self.cases for request in case.requests]
        totals: dict[str, int | None] = {}
        for field in ("uncached_input_tokens", "cached_input_tokens", "output_tokens"):
            counts = [getattr(request, field) for request in requests]
            totals[field] = None if None in counts else sum(counts)
        return totals


def _run_cases(cases: Sequence[BenchmarkCase], evaluate, *, labeled: bool) -> BenchmarkRun:
    results = []
    for case in cases:
        requests: list[RequestMetrics] = []

        def labeled_evidence(_question: str) -> tuple[EvidenceContext, ...]:
            return case.labeled_evidence

        start = perf_counter()
        try:
            result = evaluate(
                question=case.question,
                proposed_answer=case.proposed_answer,
                evidence_source=labeled_evidence if labeled else None,
                on_request=requests.append,
            )
        except Exception as error:
            results.append(CaseResult(
                case, None, f"{type(error).__name__}: {error}",
                perf_counter() - start, tuple(requests),
            ))
        else:
            results.append(CaseResult(case, result, None, perf_counter() - start, tuple(requests)))
    return BenchmarkRun(tuple(results))


def compare_evidence_sources(
    database: Database,
    cases: Sequence[BenchmarkCase],
    *,
    client=None,
    model: str | None = None,
) -> tuple[BenchmarkRun, BenchmarkRun]:
    """Return the labeled-evidence run followed by the normal retrieval run."""
    evaluate = partial(evaluate_answer, database, client=client, model=model)
    return _run_cases(cases, evaluate, labeled=True), _run_cases(cases, evaluate, labeled=False)
