import json
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
from uuid import uuid4

import pytest
from sqlalchemy.dialects import postgresql

from oqm_verifier.rag import RAG_retrieval, answer_finder


def test_database_scope_does_not_read_source_folder(monkeypatch):
    folder_scan = Mock(side_effect=AssertionError("Unexpected source folder scan"))
    monkeypatch.setattr(RAG_retrieval, "_source_truth_hashes", folder_scan)
    database = MagicMock()
    session = database.session.return_value.__enter__.return_value
    session.execute.return_value.all.return_value = [("db.pdf", b"hash", uuid4(), None)]

    versions = RAG_retrieval._active_ready_versions(database, database_only=True)

    assert versions[0].document_name == "db.pdf"
    statement = session.execute.call_args.args[0]
    sql = str(statement.compile(dialect=postgresql.dialect(), compile_kwargs={"literal_binds": True}))
    assert "status = 'READY'" in sql
    assert "is_active IS true" in sql
    folder_scan.assert_not_called()


def test_answer_finder_skips_model_without_evidence(monkeypatch):
    retrieve = Mock(return_value=[])
    monkeypatch.setattr(answer_finder, "retrieve_context", retrieve)
    database, client = Mock(), Mock()

    result = answer_finder.find_answer(database, "What is faithfulness?", client=client)

    assert result.answer is None
    retrieve.assert_called_once_with(database, "What is faithfulness?", database_only=True)
    client.responses.create.assert_not_called()


@pytest.mark.parametrize("citation", ["E1", "missing"])
def test_answer_finder_validates_citations(monkeypatch, citation):
    passage = RAG_retrieval.EvidenceContext(
        evidence_id="E1", chunk_id=None, chunk_ordinal=1, formula_id=None,
        document_version_id=uuid4(), source_sha256="hash", document_name="survey.pdf",
        document_title=None, section_heading="Generation", page_numbers=(5,),
        item_refs=(), source_ordinals=(), text="Faithfulness measures consistency with sources.",
        source_spans=(), context_type="semantic", cosine_distance=0.2,
    )
    monkeypatch.setattr(answer_finder, "retrieve_context", Mock(return_value=[passage]))
    client = Mock()
    client.responses.create.return_value = SimpleNamespace(
        output_text=json.dumps({"answer": "Consistency with sources.", "evidence_ids": [citation]}),
        usage=None,
    )
    if citation == "missing":
        with pytest.raises(RuntimeError, match="invalid citations"):
            answer_finder.find_answer(Mock(), "What is faithfulness?", client=client)
    else:
        result = answer_finder.find_answer(Mock(), "What is faithfulness?", client=client)
        assert result.citations == (passage,)
        assert "Faithfulness measures consistency with sources." in client.responses.create.call_args.kwargs["input"]
