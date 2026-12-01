"""Retrieve hybrid search passages and provenance-preserving sibling context."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import math
from typing import Literal, Sequence
from uuid import UUID

import spacy
from spacy.util import compile_infix_regex, compile_suffix_regex
from sqlalchemy import Text, and_, cast, func, literal_column, or_, select

from oqm_verifier.paths import PROJECT_DIR
from oqm_verifier.storage.database import Database
from oqm_verifier.storage.db_models import (
    Chunk,
    ChunkSourceSpan,
    Document,
    DocumentVersion,
    Formula,
    FormulaSourceSpan,
)
from oqm_verifier.ingest.ingestion import BgeEmbedder
from oqm_verifier.ingest.ingestion_settings import EMBEDDING_MODEL_SETTINGS
from oqm_verifier.rag.rag_settings import RAG_SETTINGS


_SENTENCE_ENDINGS = (".", "!", "?", "।", "॥")
_SENTENCE_NLP = spacy.blank("xx")
# Split Hindi stops even when there is no space between sentences.
_SENTENCE_NLP.tokenizer.infix_finditer = compile_infix_regex(
    (*_SENTENCE_NLP.Defaults.infixes, r"[।॥]")
).finditer
_SENTENCE_NLP.tokenizer.suffix_search = compile_suffix_regex(
    (*_SENTENCE_NLP.Defaults.suffixes, r"[।॥]")
).search
_SENTENCE_NLP.add_pipe("sentencizer", config={"punct_chars": list(_SENTENCE_ENDINGS)})


@dataclass(frozen=True, slots=True)
class EvidenceContext:
    """A retrieved passage or neighboring excerpt with PDF provenance."""

    evidence_id: str
    chunk_id: UUID | None
    chunk_ordinal: int | None
    formula_id: UUID | None
    document_version_id: UUID
    source_sha256: str
    document_name: str
    document_title: str | None
    section_heading: str | None
    page_numbers: tuple[int, ...]
    item_refs: tuple[str, ...]
    source_ordinals: tuple[int, ...]
    text: str
    source_spans: tuple[ChunkSourceSpan | FormulaSourceSpan, ...]
    context_type: Literal["semantic", "keyword", "sibling", "formula"]
    cosine_distance: float | None
    completed: EvidenceContext | None = None


@dataclass(frozen=True, slots=True)
class _SourceVersion:
    """Database metadata for one active, ready version in the source corpus."""

    document_name: str
    source_sha256: str
    document_version_id: UUID
    title: str | None


def _source_truth_hashes() -> list[bytes]:
    source_directory = PROJECT_DIR / "source_truth"
    if not source_directory.is_dir():
        raise FileNotFoundError(f"Source PDF directory does not exist: {source_directory}")

    hashes: list[bytes] = []
    seen: set[bytes] = set()
    pdf_paths = sorted(
        (
            path
            for path in source_directory.iterdir()
            if path.is_file() and path.suffix.lower() == ".pdf"
        ),
        key=lambda path: path.name.casefold(),
    )
    for pdf_path in pdf_paths:
        with pdf_path.open("rb") as pdf_file:
            source_hash = hashlib.file_digest(pdf_file, "sha256").digest()
        if source_hash not in seen:
            seen.add(source_hash)
            hashes.append(source_hash)
    return hashes


def _active_ready_versions(
    database: Database, *, database_only: bool = False
) -> list[_SourceVersion]:
    source_hashes = None if database_only else _source_truth_hashes()
    if source_hashes == []:
        return []

    with database.session() as session:
        statement = (
            select(
                Document.document_name,
                Document.source_sha256,
                DocumentVersion.document_version_id,
                DocumentVersion.title,
            )
            .join(
                DocumentVersion,
                DocumentVersion.source_sha256 == Document.source_sha256,
            )
            .where(
                DocumentVersion.status == "READY",
                DocumentVersion.is_active.is_(True),
            )
        )
        if source_hashes is not None:
            statement = statement.where(Document.source_sha256.in_(source_hashes))
        rows = session.execute(statement).all()
        return [
            _SourceVersion(
                document_name=document_name,
                source_sha256=source_sha256.hex(),
                document_version_id=version_id,
                title=title,
            )
            for document_name, source_sha256, version_id, title in rows
        ]


@lru_cache(maxsize=2)
def _embedder(revision: str) -> BgeEmbedder:
    return BgeEmbedder(revision)


def _clip_source_spans(
    spans: Sequence[ChunkSourceSpan], start: int, end: int
) -> tuple[ChunkSourceSpan, ...]:
    """Map a chunk-text excerpt back to clipped original item/page spans."""
    clipped: list[ChunkSourceSpan] = []
    for span in spans:
        span_start = span["chunk_start"]
        span_end = span["chunk_end"]
        excerpt_start = max(span_start, start)
        excerpt_end = min(span_end, end)
        if excerpt_start >= excerpt_end:
            continue
        mapped = dict(span)
        item_offset = excerpt_start - span_start
        mapped["item_start"] = span["item_start"] + item_offset
        mapped["item_end"] = mapped["item_start"] + (excerpt_end - excerpt_start)
        mapped["chunk_start"] = excerpt_start - start
        mapped["chunk_end"] = excerpt_end - start
        clipped.append(mapped)  # type: ignore[arg-type]
    return tuple(clipped)


def _pages_from_spans(
    spans: Sequence[ChunkSourceSpan | FormulaSourceSpan],
) -> tuple[int, ...]:
    return tuple(sorted({
        span["page"]
        for span in spans
        if isinstance(span.get("page"), int) and span["page"] > 0
    }))


def _excerpt_bounds(
    tokenizer, text: str, side: Literal["preceding", "following"]
) -> tuple[int, int]:
    """Take contiguous sentences from the nearest edge within the token limit."""
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = encoded.get("offset_mapping")
    if not offsets:
        return (0, 0)
    fraction = RAG_SETTINGS.sibling_context_fraction
    if not 0 < fraction <= 1:
        raise ValueError("Sibling context fraction must be greater than 0 and at most 1.")
    target_tokens = max(1, math.ceil(len(offsets) * fraction))
    # Tokenizer offsets are (start_character, end_character) pairs.
    window_start = offsets[-target_tokens][0] if side == "preceding" else 0
    window_end = offsets[target_tokens - 1][1] if side == "following" else len(text)

    sentences = list(_SENTENCE_NLP(text).sents)
    if side == "preceding":
        sentences.reverse()

    excerpt_start, excerpt_end = 0, 0
    for sentence in sentences:
        raw_text = sentence.text
        sentence_start = sentence.start_char + len(raw_text) - len(raw_text.lstrip())
        sentence_end = sentence.start_char + len(raw_text.rstrip())
        if sentence_start >= sentence_end:
            continue
        if sentence_start < window_start or sentence_end > window_end:
            break
        # The chunk tokenizer can leave a trailing fragment at the stored edge.
        if not raw_text.rstrip(" \t\r\n\"'”’»)]}").endswith(_SENTENCE_ENDINGS):
            break
        if excerpt_start == excerpt_end:
            excerpt_start, excerpt_end = sentence_start, sentence_end
        elif side == "preceding":
            excerpt_start = sentence_start
        else:
            excerpt_end = sentence_end
    return excerpt_start, excerpt_end


def _remove_edge_overlap(
    excerpt: str,
    side: Literal["preceding", "following"],
    semantic_texts: Sequence[str],
) -> str:
    """Drop exact source overlap already present in a full semantic hit."""
    duplicate_length = 0
    for semantic_text in semantic_texts:
        maximum = min(len(excerpt), len(semantic_text))
        for overlap_length in range(maximum, 0, -1):
            if side == "preceding":
                matches = excerpt.endswith(semantic_text[:overlap_length])
            else:
                matches = excerpt.startswith(semantic_text[-overlap_length:])
            if matches:
                duplicate_length = max(duplicate_length, overlap_length)
                break
    if not duplicate_length:
        return excerpt
    if side == "preceding":
        return excerpt[:-duplicate_length]
    return excerpt[duplicate_length:]


def _complete_leading_item(item: EvidenceContext, previous: Chunk) -> EvidenceContext | None:
    """Restore a missing source-item prefix without repeating the stored tail."""
    if not item.source_spans:
        return None
    first = item.source_spans[0]
    missing = first["item_start"]
    if first.get("chunk_start") != 0 or missing == 0:
        return None
    for span in previous.source_spans or []:
        if (
            span["item_ref"] != first["item_ref"]
            or span["page"] != first["page"]
            or span["item_start"] != 0
            or span["item_end"] < first["item_end"]
        ):
            continue
        offset = span["chunk_start"]
        end = offset + missing
        if previous.chunk_text[end:offset + first["item_end"]] != item.text[:first["chunk_end"]]:
            continue
        prefix = previous.chunk_text[offset:end]
        spans = _clip_source_spans([span], offset, end)
        shifted = tuple(
            dict(source, chunk_start=source["chunk_start"] + missing,
                 chunk_end=source["chunk_end"] + missing)
            for source in item.source_spans
        )
        return replace(item, text=prefix + item.text, source_spans=(*spans, *shifted))
    return None


def remove_completed_overlap(
    evidence: EvidenceContext, completed: EvidenceContext
) -> EvidenceContext | None:
    """Remove redundant occurrences of the restored item from another chunk."""
    if evidence.document_version_id != completed.document_version_id or evidence.formula_id:
        return evidence
    first = completed.source_spans[0]
    restored_end = completed.source_spans[1]["item_end"]
    redundant = []
    for span in evidence.source_spans:
        if span["item_ref"] == first["item_ref"] and span["page"] == first["page"]:
            shared_end = min(span["item_end"], restored_end)
            if shared_end > span["item_start"]:
                start = span["chunk_start"]
                redundant.append((start, start + shared_end - span["item_start"]))
    if not redundant:
        return evidence

    cursor = 0
    pieces = []
    spans = []
    size = 0
    for start, end in sorted([*redundant, (len(evidence.text), len(evidence.text))]):
        if cursor < start:
            pieces.append(evidence.text[cursor:start])
            for span in _clip_source_spans(evidence.source_spans, cursor, start):
                spans.append(dict(
                    span, chunk_start=span["chunk_start"] + size,
                    chunk_end=span["chunk_end"] + size,
                ))
            size += start - cursor
        cursor = max(cursor, end)
    text = "".join(pieces)
    if not text.strip():
        return None
    return replace(
        evidence,
        text=text,
        source_spans=tuple(spans),
        page_numbers=_pages_from_spans(spans),
        item_refs=tuple(dict.fromkeys(span["item_ref"] for span in spans)),
        source_ordinals=tuple(sorted({span["source_ordinal"] for span in spans})),
        completed=None,
    )


def retrieve_context(
    database: Database,
    question: str,
    *,
    limit: int = RAG_SETTINGS.retrieval_limit,
    hybrid: bool = True,
    document_names: Sequence[str] | None = None,
    candidate_limit: int = RAG_SETTINGS.retrieval_candidate_limit,
    database_only: bool = False,
) -> list[EvidenceContext]:
    """Retrieve from active READY versions within the requested scope."""
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")
    if limit < 1:
        raise ValueError("Retrieval limit must be at least 1.")

    if candidate_limit < 1:
        raise ValueError("Candidate limit must be at least 1.")

    source_versions = (
        _active_ready_versions(database, database_only=True)
        if database_only else _active_ready_versions(database)
    )
    if document_names is not None:
        names = set(document_names)
        source_versions = [version for version in source_versions if version.document_name in names]
    if not source_versions:
        return []
    versions_by_id = {
        source_version.document_version_id: source_version
        for source_version in source_versions
    }
    version_ids = list(versions_by_id)
    revision = str(EMBEDDING_MODEL_SETTINGS["revision"])
    query_vector = _embedder(revision).embed_passage(question)
    if len(query_vector) != int(EMBEDDING_MODEL_SETTINGS["dimensions"]):
        raise RuntimeError("The query embedding dimension does not match the stored vectors.")

    distance = Chunk.embedding.cosine_distance(query_vector).label("cosine_distance")
    scope = (
        Chunk.document_version_id.in_(version_ids),
        Chunk.chunk_kind == "searchable",
    )
    search_limit = max(limit, candidate_limit) if hybrid else limit
    semantic = (
        select(Chunk, distance)
        .where(*scope)
        .order_by(distance, Chunk.ordinal, Chunk.chunk_id)
        .limit(search_limit)
    )

    with database.session() as session:
        rows = session.execute(semantic).all()
        if hybrid:
            # Normalize and quote tokens in PostgreSQL before changing AND to OR.
            # Natural-language questions can match passages containing only some terms.
            english = literal_column("'english'")
            normalized = func.plainto_tsquery(english, question)
            query = func.to_tsquery(english, func.replace(cast(normalized, Text), " & ", " | "))
            keyword_rank = func.ts_rank_cd(Chunk.search_tsv, query)
            keyword = (
                select(Chunk)
                .where(*scope, Chunk.search_tsv.bool_op("@@")(query))
                .order_by(keyword_rank.desc(), Chunk.ordinal, Chunk.chunk_id)
                .limit(search_limit)
            )
            keyword_chunks = session.scalars(keyword).all()
            candidates = {chunk.chunk_id: (chunk, score) for chunk, score in rows}
            scores: dict[UUID, float] = {}
            for ranking in ([chunk for chunk, _ in rows], keyword_chunks):
                for rank, chunk in enumerate(ranking, start=1):
                    candidates.setdefault(chunk.chunk_id, (chunk, None))
                    scores[chunk.chunk_id] = scores.get(chunk.chunk_id, 0.0) + (
                        1 / (RAG_SETTINGS.rrf_rank_constant + rank)
                    )
            ranked_ids = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
            rows = [candidates[chunk_id] for chunk_id in ranked_ids[:limit]]

        top_chunk_ids = {chunk.chunk_id for chunk, _ in rows}
        top_texts = [chunk.chunk_text for chunk, _ in rows]

        # A parent identifies one section's children. Resolve only those exact
        # version/parent groups so expansion cannot cross documents or sections.
        parent_groups = {
            (chunk.document_version_id, chunk.parent_chunk_id)
            for chunk, _ in rows
            if chunk.parent_chunk_id is not None
        }
        siblings = []
        if parent_groups:
            group_filter = or_(*[
                and_(
                    Chunk.document_version_id == version_id,
                    Chunk.parent_chunk_id == parent_id,
                )
                for version_id, parent_id in parent_groups
            ])
            siblings = session.scalars(
                select(Chunk)
                .where(group_filter)
                .where(Chunk.chunk_kind == "searchable")
                .order_by(Chunk.document_version_id, Chunk.parent_chunk_id, Chunk.ordinal)
            ).all()

    semantic_evidence: list[EvidenceContext] = []
    for rank, (chunk, cosine_distance) in enumerate(rows, start=1):
        source_version = versions_by_id[chunk.document_version_id]
        spans = tuple(chunk.source_spans or [])
        semantic_evidence.append(EvidenceContext(
            evidence_id=f"E{rank}",
            chunk_id=chunk.chunk_id,
            chunk_ordinal=chunk.ordinal,
            formula_id=None,
            document_version_id=source_version.document_version_id,
            source_sha256=source_version.source_sha256,
            document_name=source_version.document_name,
            document_title=source_version.title,
            section_heading=chunk.section_heading,
            page_numbers=_pages_from_spans(spans),
            item_refs=tuple(dict.fromkeys(
                span["item_ref"] for span in spans if span.get("item_ref")
            )),
            source_ordinals=tuple(sorted({
                span["source_ordinal"]
                for span in spans
                if isinstance(span.get("source_ordinal"), int)
            })),
            text=chunk.chunk_text,
            source_spans=spans,
            context_type="keyword" if cosine_distance is None else "semantic",
            cosine_distance=float(cosine_distance) if cosine_distance is not None else None,
        ))

    # Group chunks by version and parent so neighbor lookup stays within one section.
    groups: dict[tuple[UUID, UUID], list[Chunk]] = {}
    for sibling in siblings:
        if sibling.parent_chunk_id is not None:
            groups.setdefault(
                (sibling.document_version_id, sibling.parent_chunk_id), []
            ).append(sibling)

    for index, (hit, _) in enumerate(rows):
        group = groups.get((hit.document_version_id, hit.parent_chunk_id), [])
        previous = next(
            (left for left, right in zip(group, group[1:]) if right.chunk_id == hit.chunk_id),
            None,
        )
        item = semantic_evidence[index]
        if previous is not None and previous.chunk_id not in top_chunk_ids:
            semantic_evidence[index] = replace(
                item, completed=_complete_leading_item(item, previous)
            )

    # Keep one excerpt per neighbor chunk even if multiple top hits share it.
    # The first hit seen decides which side's excerpt is kept.
    neighbors: dict[UUID, tuple[Chunk, _SourceVersion, Literal["preceding", "following"]]] = {}
    for hit, _ in rows:
        if hit.parent_chunk_id is None:
            continue
        source_version = versions_by_id[hit.document_version_id]
        group = groups.get((source_version.document_version_id, hit.parent_chunk_id), [])
        position = next(
            (index for index, item in enumerate(group) if item.chunk_id == hit.chunk_id),
            None,
        )
        if position is None:
            continue
        if position > 0:
            neighbor = group[position - 1]
            if neighbor.chunk_id not in top_chunk_ids:
                neighbors.setdefault(
                    neighbor.chunk_id,
                    (neighbor, source_version, "preceding"),
                )
        if position + 1 < len(group):
            neighbor = group[position + 1]
            if neighbor.chunk_id not in top_chunk_ids:
                neighbors.setdefault(
                    neighbor.chunk_id,
                    (neighbor, source_version, "following"),
                )

    sibling_evidence: list[EvidenceContext] = []
    tokenizer = _embedder(revision).tokenizer
    for sibling, source_version, side in neighbors.values():
        start, end = _excerpt_bounds(tokenizer, sibling.chunk_text, side)
        excerpt = sibling.chunk_text[start:end]
        excerpt = _remove_edge_overlap(excerpt, side, top_texts)
        if not excerpt.strip():
            continue
        # If overlap was removed, adjust the chunk-local excerpt boundary too.
        if side == "preceding":
            end = start + len(excerpt)
        else:
            start = end - len(excerpt)
        spans = _clip_source_spans(sibling.source_spans or [], start, end)
        sibling_evidence.append(EvidenceContext(
            evidence_id="",
            chunk_id=sibling.chunk_id,
            chunk_ordinal=sibling.ordinal,
            formula_id=None,
            document_version_id=source_version.document_version_id,
            source_sha256=source_version.source_sha256,
            document_name=source_version.document_name,
            document_title=source_version.title,
            section_heading=sibling.section_heading,
            page_numbers=_pages_from_spans(spans),
            item_refs=tuple(dict.fromkeys(
                span["item_ref"] for span in spans if span.get("item_ref")
            )),
            source_ordinals=tuple(sorted({
                span["source_ordinal"]
                for span in spans
                if isinstance(span.get("source_ordinal"), int)
            })),
            text=excerpt,
            source_spans=spans,
            context_type="sibling",
            cosine_distance=None,
        ))

    sibling_evidence.sort(
        key=lambda item: (
            item.source_sha256,
            item.document_version_id.hex,
            item.chunk_ordinal,
        )
    )
    sibling_evidence = [
        replace(item, evidence_id=f"E{len(semantic_evidence) + index}")
        for index, item in enumerate(sibling_evidence, start=1)
    ]

    # Formula rows remain indivisible evidence. Their optional chunk link is
    # the ingestion-time association to a hit or eligible neighbor, even when
    # that neighbor contributes no text excerpt.
    context_chunk_ids = top_chunk_ids | set(neighbors)
    formula_evidence: list[EvidenceContext] = []
    if context_chunk_ids:
        with database.session() as session:
            formula_rows = session.execute(
                select(Formula)
                .where(Formula.chunk_id.in_(context_chunk_ids))
            ).all()
        seen_formula_ids: set[UUID] = set()
        for (formula,) in formula_rows:
            if formula.formula_id in seen_formula_ids:
                continue
            seen_formula_ids.add(formula.formula_id)
            source_version = versions_by_id[formula.document_version_id]
            spans = tuple(formula.source_spans or [])
            formula_text = (
                f"Reviewed formula (LaTeX): {formula.reviewed_latex}"
                if formula.reviewed_latex
                else f"Formula (LaTeX): {formula.raw_latex}"
            )
            formula_evidence.append(EvidenceContext(
                evidence_id="",
                chunk_id=formula.chunk_id,
                chunk_ordinal=None,
                formula_id=formula.formula_id,
                document_version_id=source_version.document_version_id,
                source_sha256=source_version.source_sha256,
                document_name=source_version.document_name,
                document_title=source_version.title,
                section_heading=formula.section_heading,
                page_numbers=_pages_from_spans(spans),
                item_refs=(formula.source_item_ref,),
                source_ordinals=(formula.source_ordinal,),
                text=formula_text,
                source_spans=spans,
                context_type="formula",
                cosine_distance=None,
            ))

    formula_evidence.sort(
        key=lambda item: (
            item.source_sha256,
            item.document_version_id.hex,
            item.page_numbers,
            item.formula_id.hex if item.formula_id else "",
        )
    )
    formula_evidence = [
        replace(
            item,
            evidence_id=f"E{len(semantic_evidence) + len(sibling_evidence) + index}",
        )
        for index, item in enumerate(formula_evidence, start=1)
    ]
    return [*semantic_evidence, *sibling_evidence, *formula_evidence]
