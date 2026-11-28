"""Focused tests for PDF preparation, insertion, and persistence verification."""

import hashlib
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest

from oqm_verifier.ingest import pipeline
from oqm_verifier.storage import publication


def make_build(*, chunks: int = 2, formulas: int = 1, warnings: tuple[str, ...] = ()):
    """Return the small subset of a prepared build used by the pipeline."""
    return SimpleNamespace(
        chunks=[object() for _ in range(chunks)],
        formulas=[object() for _ in range(formulas)],
        provenance_warnings=list(warnings),
    )


def test_process_pdf_prepares_inserts_verifies_and_returns_summary(monkeypatch, tmp_path):
    source_pdf = tmp_path / "sample.pdf"
    build = make_build(warnings=("page 2 offsets unavailable",))
    database = object()
    version_id = uuid4()
    prepare = MagicMock(return_value=build)
    insert = MagicMock(return_value=version_id)
    verify = MagicMock()
    monkeypatch.setattr(pipeline, "prepare_pdf_build", prepare)
    monkeypatch.setattr(pipeline, "insert_build", insert)
    monkeypatch.setattr(pipeline, "_verify_persisted_build", verify)

    review_path = tmp_path / "review.md"
    stage_review = MagicMock(return_value=(review_path, ["review warning"]))
    monkeypatch.setattr(pipeline, "_stage_review", stage_review)

    result = pipeline.process_pdf(
        source_pdf, database, embedding_revision="revision-123"
    )

    prepare.assert_called_once_with(source_pdf, embedding_revision="revision-123")
    insert.assert_called_once_with(database, build)
    verify.assert_called_once_with(database, version_id, build)
    assert result.document_version_id == version_id
    assert result.chunk_count == 2
    assert result.formula_count == 1
    stage_review.assert_called_once_with(database, source_pdf, version_id)
    assert result.review_path == review_path
    assert result.provenance_warnings == ("page 2 offsets unavailable", "review warning")


def test_process_pdf_stops_if_insert_fails(monkeypatch, tmp_path):
    build = make_build()
    prepare = MagicMock(return_value=build)
    insert = MagicMock(side_effect=RuntimeError("database unavailable"))
    verify = MagicMock()
    monkeypatch.setattr(pipeline, "prepare_pdf_build", prepare)
    monkeypatch.setattr(pipeline, "insert_build", insert)
    monkeypatch.setattr(pipeline, "_verify_persisted_build", verify)

    with pytest.raises(RuntimeError, match="database unavailable"):
        pipeline.process_pdf(tmp_path / "sample.pdf", object(), embedding_revision="rev")

    verify.assert_not_called()


def make_database_with_scalar_results(results: list[object]) -> MagicMock:
    """Fake the SQLAlchemy session context and its ordered scalar results."""
    database = MagicMock()
    session_context = database.session.return_value
    session = session_context.__enter__.return_value
    session.scalar.side_effect = results
    return database


def test_verify_persisted_build_accepts_matching_record_counts():
    version_id = uuid4()
    build = make_build(chunks=3, formulas=2)
    database = make_database_with_scalar_results([version_id, 3, 2])

    pipeline._verify_persisted_build(database, version_id, build)


def test_embedding_comparison_allows_small_cosine_difference():
    pipeline_verification = pytest.importorskip("oqm_verifier.ingest.pipeline_verification")
    assert pipeline_verification._embedding_matches([1.0, 0.0], [0.999999, 0.001], 0.0001)


def test_embedding_comparison_rejects_difference_above_tolerance():
    pipeline_verification = pytest.importorskip("oqm_verifier.ingest.pipeline_verification")
    assert not pipeline_verification._embedding_matches([1.0, 0.0], [0.99, 0.1], 0.0001)


def test_embedding_comparison_accepts_missing_parent_vectors():
    pipeline_verification = pytest.importorskip("oqm_verifier.ingest.pipeline_verification")
    assert pipeline_verification._embedding_matches(None, None, 0.0001)


@pytest.mark.parametrize(
    "scalar_results, message",
    [
        ([None, 3, 2], "version could not be read back"),
        (["version", 2, 2], "Expected 3 persisted chunks, found 2"),
        (["version", 3, 1], "Expected 2 persisted formulas, found 1"),
    ],
    ids=["missing_version", "chunk_count_mismatch", "formula_count_mismatch"],
)
def test_verify_persisted_build_rejects_missing_or_incomplete_rows(
    scalar_results: list[object], message: str
):
    build = make_build(chunks=3, formulas=2)
    database = make_database_with_scalar_results(scalar_results)

    with pytest.raises(RuntimeError, match=message):
        pipeline._verify_persisted_build(database, uuid4(), build)


@pytest.mark.parametrize("pointer_matches", [True, False])
def test_publication_compares_active_pointer_before_switching(
    monkeypatch, tmp_path, pointer_matches
):
    database = MagicMock()
    session = database.session.begin.return_value.__enter__.return_value
    version_id = uuid4()
    active = SimpleNamespace(document_version_id=uuid4(), status="READY", is_active=True)
    relative_path = "reconstructed/paper_reconstructed_1234.md"
    artifact = tmp_path / "outputs" / relative_path
    artifact.parent.mkdir(parents=True)
    artifact.write_bytes(b"# reviewed")
    staged = SimpleNamespace(
        status="PROCESSING",
        is_active=False,
        ready_at=None,
        reconstructed_markdown_path=relative_path,
        processing_config={"manual_review": {
            "expected_active_id": str(active.document_version_id) if pointer_matches else None,
            "markdown_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        }},
    )
    session.scalar.return_value = b"source hash"
    session.get.side_effect = [object(), staged]
    session.scalars.return_value.one_or_none.return_value = active
    monkeypatch.setattr(publication, "PROJECT_DIR", tmp_path)
    verify = MagicMock()
    monkeypatch.setattr(publication, "verify_index", verify)

    if pointer_matches:
        publication.publish_version(database, version_id)
        verify.assert_called_once()
        session.flush.assert_called_once()
        assert (active.status, active.is_active) == ("READY", False)
        assert (staged.status, staged.is_active) == ("READY", True)
        assert staged.ready_at is not None
    else:
        with pytest.raises(RuntimeError, match="active version changed"):
            publication.publish_version(database, version_id)
        verify.assert_not_called()
        session.flush.assert_not_called()
        assert (active.status, active.is_active) == ("READY", True)
        assert (staged.status, staged.is_active) == ("PROCESSING", False)


@pytest.mark.parametrize("staged", [True, False])
def test_full_reconstruction_uses_pid_and_preserves_collisions(
    monkeypatch, tmp_path, staged
):
    from oqm_verifier.ingest import reconstruct_page

    version_id = uuid4()
    database = MagicMock()
    session = database.session.begin.return_value.__enter__.return_value
    version = SimpleNamespace(
        status="PROCESSING" if staged else "READY",
        is_active=not staged,
        processing_config={"manual_review": {}},
        reconstructed_markdown_path=None,
    )
    session.get.return_value = version
    monkeypatch.setattr(reconstruct_page, "PROJECT_DIR", tmp_path)
    monkeypatch.setattr(reconstruct_page.os, "getpid", lambda: 1234)
    monkeypatch.setattr(
        reconstruct_page, "_load_stored_build",
        MagicMock(return_value=SimpleNamespace(version_id=version_id)),
    )
    monkeypatch.setattr(
        reconstruct_page, "_reconstruct_stored_pdf",
        MagicMock(return_value=("# Paper\n", [])),
    )
    options = {"staged_version_id": version_id} if staged else {}
    source = tmp_path / "paper.pdf"
    expected_path = tmp_path / "outputs/reconstructed/paper_reconstructed_1234.md"

    path, _ = reconstruct_page._write_canonical_reconstruction(database, source, **options)
    assert path == expected_path
    assert version.reconstructed_markdown_path == "reconstructed/paper_reconstructed_1234.md"
    assert reconstruct_page._write_canonical_reconstruction(database, source, **options)[0] == path

    version.reconstructed_markdown_path = None
    with pytest.raises(FileExistsError, match="Retry in a new process"):
        reconstruct_page._write_canonical_reconstruction(database, source, **options)
    assert path.read_text(encoding="utf-8") == "# Paper\n"
    assert version.reconstructed_markdown_path is None
