"""Coordinate preparation and persistence for one PDF build."""

from dataclasses import dataclass
import logging
from pathlib import Path
from uuid import UUID

from sqlalchemy import func, select

from oqm_verifier.storage.database import Database
from oqm_verifier.storage.db_insertion import insert_build
from oqm_verifier.storage.db_models import Chunk, DocumentElement, DocumentVersion, Formula
from oqm_verifier.ingest.docling_pdf_parser import create_pdf_converter
from oqm_verifier.ingest.ingestion import BgeEmbedder, PreparedBuild, prepare_build
from oqm_verifier.ingest.pdf_text_mapping_check import PdfScanResult, scan_pdf
from oqm_verifier.storage.publication import verify_index
from oqm_verifier.ingest.reconstruct_page import _write_canonical_reconstruction

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """Identifiers and persisted row counts for a successfully inserted PDF."""

    document_version_id: UUID
    chunk_count: int
    formula_count: int
    element_count: int
    provenance_warnings: tuple[str, ...]
    review_path: Path | None = None


def process_pdf(
    source_path: Path,
    database: Database,
    *,
    embedding_revision: str,
    pdf_scan: PdfScanResult | None = None,
) -> PipelineResult:
    """Prepare, verify, and reconstruct a complete PDF build for manual review.

    The caller owns database initialization and lifecycle. This function raises
    if preparation, insertion, or the post-insert consistency check fails.
    """
    logger.info("Pipeline started: file=%s", source_path.name)
    if pdf_scan is None:
        build = prepare_pdf_build(source_path, embedding_revision=embedding_revision)
    else:
        build = prepare_pdf_build(
            source_path, embedding_revision=embedding_revision, pdf_scan=pdf_scan
        )
    logger.info("Inserting prepared build: file=%s", source_path.name)
    version_id = insert_build(database, build)
    _verify_persisted_build(database, version_id, build)
    review_path, warnings = _stage_review(database, source_path, version_id)
    logger.info(
        "Pipeline completed: file=%s version_id=%s chunks=%d formulas=%d elements=%d",
        source_path.name, version_id, len(build.chunks), len(build.formulas),
        len(getattr(build, "elements", [])),
    )
    return PipelineResult(
        document_version_id=version_id,
        chunk_count=len(build.chunks),
        formula_count=len(build.formulas),
        element_count=len(getattr(build, "elements", [])),
        provenance_warnings=tuple(dict.fromkeys([*build.provenance_warnings, *warnings])),
        review_path=review_path,
    )


def _stage_review(
    database: Database, source_path: Path, version_id: UUID
) -> tuple[Path | None, list[str]]:
    with database.session() as session:
        version = session.get(DocumentVersion, version_id)
        if version.status == "READY":
            return None, []
        index_warnings = verify_index(
            session, version, version.processing_config["manual_review"],
            require_citations=False,
        )
    path, reconstruction_warnings = _write_canonical_reconstruction(
        database, source_path, staged_version_id=version_id
    )
    return path, [*index_warnings, *reconstruction_warnings]


def prepare_pdf_build(
    source_path: Path,
    *,
    embedding_revision: str,
    pdf_scan: PdfScanResult | None = None,
) -> PreparedBuild:
    """Build all extraction, chunking, provenance, and embedding data for a PDF."""
    if pdf_scan is None:
        pdf_scan = scan_pdf(source_path)
    return prepare_build(
        source_path,
        create_pdf_converter(pdf_scan),
        BgeEmbedder(embedding_revision),
        pdf_scan=pdf_scan,
    )


def _verify_persisted_build(
    database: Database,
    version_id: UUID,
    build: PreparedBuild,
) -> None:
    """Confirm the inserted version and its expected child rows are present."""
    with database.session() as session:
        version_exists = session.scalar(
            select(DocumentVersion.document_version_id).where(
                DocumentVersion.document_version_id == version_id
            )
        )
        chunk_count = session.scalar(
            select(func.count()).select_from(Chunk).where(
                Chunk.document_version_id == version_id
            )
        )
        formula_count = session.scalar(
            select(func.count()).select_from(Formula).where(
                Formula.document_version_id == version_id
            )
        )
        element_count = 0
        if getattr(build, "elements", []):
            element_count = session.scalar(
                select(func.count()).select_from(DocumentElement).where(
                    DocumentElement.document_version_id == version_id
                )
            )

    if version_exists is None:
        raise RuntimeError("The inserted document version could not be read back.")
    if chunk_count != len(build.chunks):
        raise RuntimeError(
            f"Expected {len(build.chunks)} persisted chunks, found {chunk_count}."
        )
    if formula_count != len(build.formulas):
        raise RuntimeError(
            f"Expected {len(build.formulas)} persisted formulas, found {formula_count}."
        )
    expected_elements = len(getattr(build, "elements", []))
    if element_count != expected_elements:
        raise RuntimeError(
            f"Expected {expected_elements} persisted document elements, found {element_count}."
        )
