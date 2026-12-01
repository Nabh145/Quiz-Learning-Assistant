"""Regression tests for retrieval context and sentence-aware excerpts."""

import re
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
from sqlalchemy.engine.result import IteratorResult, SimpleResultMetaData

import oqm_verifier.rag.RAG_retrieval as retrieval
from oqm_verifier.rag.RAG_retrieval import _clip_source_spans, _excerpt_bounds
from oqm_verifier.storage.db_models import Chunk, Formula


def tokenizer(text, *, add_special_tokens, return_offsets_mapping):
    assert not add_special_tokens and return_offsets_mapping
    return {"offset_mapping": [
        match.span() for match in re.finditer(r"[^\s.!?।॥]+|[.!?।॥]", text)
    ]}


@pytest.mark.parametrize(
    ("text", "side", "expected"),
    [
        ("Go!\n\nStay. These words form a substantially longer third sentence.",
         "following", "Go!\n\nStay."),
        ("These words form a substantially longer first sentence. Go!  Stay?",
         "preceding", "Go!  Stay?"),
        ("हाँ। ठीक॥ यह एक बहुत लंबा वाक्य है।",
         "following", "हाँ। ठीक॥"),
        ("हाँ।ठीक॥यह एक बहुत लंबा वाक्य है।",
         "following", "हाँ।ठीक॥"),
        ("यह एक बहुत लंबा पहला वाक्य है। हाँ। ठीक॥",
         "preceding", "हाँ। ठीक॥"),
        ("The nearest sentence has too many tokens to fit. Go!", "following", ""),
        ("Go! The nearest sentence has too many tokens to fit.", "preceding", ""),
        ("The first sentence is long enough to fit the trailing words. Broken edge",
         "preceding", ""),
        ("   ", "following", ""),
    ],
)
def test_excerpt_takes_contiguous_edge_sentences(text, side, expected):
    start, end = _excerpt_bounds(tokenizer, text, side)
    assert text[start:end] == expected


def test_sentence_excerpt_clips_source_offsets_and_pages():
    text = "The first sentence has many more words. Go!"
    start, end = _excerpt_bounds(tokenizer, text, "preceding")
    second_page_start = text.index("Go")
    spans = [
        {"chunk_start": 0, "chunk_end": second_page_start, "item_start": 0,
         "item_end": second_page_start, "page": 1},
        {"chunk_start": second_page_start, "chunk_end": len(text), "item_start": 8,
         "item_end": 11, "page": 2, "item_ref": "#/texts/2"},
    ]
    assert _clip_source_spans(spans, start, end) == (
        {"chunk_start": 0, "chunk_end": 3, "item_start": 8,
         "item_end": 11, "page": 2, "item_ref": "#/texts/2"},
    )


def test_retrieval_expands_sibling_and_attached_formula(monkeypatch):
    version_id, parent_id = uuid4(), uuid4()
    hit = Chunk(
        chunk_id=uuid4(), document_version_id=version_id,
        parent_chunk_id=parent_id, ordinal=1, chunk_text="Direct evidence.",
    )
    sibling_text = "Go! The following sentence is too long for the excerpt."
    sibling = Chunk(
        chunk_id=uuid4(), document_version_id=version_id,
        parent_chunk_id=parent_id, ordinal=2, chunk_text=sibling_text,
        source_spans=[{
            "page": 2, "item_ref": "#/texts/2", "source_ordinal": 2,
            "chunk_start": 0, "chunk_end": len(sibling_text),
            "item_start": 0, "item_end": len(sibling_text),
        }],
    )
    formula = Formula(
        formula_id=uuid4(), document_version_id=version_id,
        chunk_id=sibling.chunk_id, source_item_ref="#/texts/3",
        source_ordinal=3, raw_latex="x = 1",
        source_spans=[{"page": 2, "item_start": 0, "item_end": 5}],
    )
    source = retrieval._SourceVersion("source.pdf", "hash", version_id, None)
    monkeypatch.setattr(retrieval, "_active_ready_versions", lambda database: [source])
    embedder = Mock(tokenizer=tokenizer)
    dimensions = retrieval.EMBEDDING_MODEL_SETTINGS["dimensions"]
    embedder.embed_passage.return_value = [1.0] * dimensions
    monkeypatch.setattr(retrieval, "_embedder", lambda revision: embedder)

    # Use SQLAlchemy results so a one-entity execute() still yields Row objects.
    session = MagicMock()
    session.execute.side_effect = [
        IteratorResult(
            SimpleResultMetaData(["Chunk", "cosine_distance"]), iter([(hit, 0.1)])
        ),
        IteratorResult(SimpleResultMetaData(["Chunk"]), iter([(hit,), (sibling,)])),
        IteratorResult(SimpleResultMetaData(["Formula"]), iter([(formula,)])),
    ]
    session.scalars.side_effect = lambda statement: session.execute(statement).scalars()
    database = MagicMock()
    database.session.return_value.__enter__.return_value = session

    evidence = retrieval.retrieve_context(database, "What is the evidence?", hybrid=False)

    assert [item.context_type for item in evidence] == ["semantic", "sibling", "formula"]
    assert (evidence[1].chunk_id, evidence[1].text, evidence[1].page_numbers) == (
        sibling.chunk_id, "Go!", (2,),
    )
    assert (evidence[2].formula_id, evidence[2].page_numbers) == (formula.formula_id, (2,))


def test_evaluation_of_rag_restores_trailing_faithfulness_bullet(monkeypatch):
    from oqm_verifier.rag.llm_response import prepare_evidence

    version_id, parent_id = uuid4(), uuid4()
    definition = (
        "- Faithfulness (Response → Relevant Documents) evaluates if the generated "
        "response accurately reflects the information contained within the relevant "
        "documents and measures the consistency between generated content and the "
        "source documents."
    )
    start = definition.index(" reflects")
    tail = definition[start:]
    correctness = "- Correctness (Response → Sample Response) measures answer accuracy."

    def span(ref, ordinal, item_start, text, chunk_start):
        return {
            "page": 5, "item_ref": ref, "source_ordinal": ordinal,
            "item_start": item_start, "item_end": item_start + len(text),
            "chunk_start": chunk_start, "chunk_end": chunk_start + len(text),
        }

    previous = Chunk(
        chunk_id=uuid4(), document_version_id=version_id, parent_chunk_id=parent_id,
        ordinal=12, chunk_text=definition, source_spans=[span("#/texts/40", 36, 0, definition, 0)],
    )
    hit = Chunk(
        chunk_id=uuid4(), document_version_id=version_id, parent_chunk_id=parent_id,
        ordinal=13, chunk_text=f"{tail}\n\n{correctness}", source_spans=[
            span("#/texts/40", 36, start, tail, 0),
            span("#/texts/41", 37, 0, correctness, len(tail) + 2),
        ],
    )
    source = retrieval._SourceVersion("Evaluation_of_RAG.pdf", "hash", version_id, None)
    monkeypatch.setattr(retrieval, "_active_ready_versions", lambda database: [source])
    embedder = Mock(tokenizer=tokenizer)
    embedder.embed_passage.return_value = [1.0] * retrieval.EMBEDDING_MODEL_SETTINGS["dimensions"]
    monkeypatch.setattr(retrieval, "_embedder", lambda revision: embedder)
    session = MagicMock()
    session.execute.side_effect = [
        Mock(**{"all.return_value": [(hit, 0.2408)]}),
        Mock(**{"all.return_value": []}),
    ]
    session.scalars.return_value.all.return_value = [previous, hit]
    database = MagicMock()
    database.session.return_value.__enter__.return_value = session
    question = "What does faithfulness measure in the RAG evaluation survey?"

    raw = retrieval.retrieve_context(database, question, hybrid=False)
    assert raw[0].text.startswith(tail)
    prepared = prepare_evidence(question, "Consistency with the source documents.", raw)

    assert prepared[0].chunk_ordinal == 13
    assert prepared[0].evidence_id == raw[0].evidence_id
    assert prepared[0].text == f"{definition}\n\n{correctness}"
    assert sum(item.text.count(tail) for item in prepared) == 1
    assert prepared[0].page_numbers == (5,)
    prefix, suffix, following = prepared[0].source_spans
    assert (prefix["item_ref"], prefix["item_start"], prefix["item_end"]) == ("#/texts/40", 0, start)
    assert (suffix["chunk_start"], suffix["chunk_end"]) == (start, len(definition))
    assert following["chunk_start"] == len(definition) + 2
