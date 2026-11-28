"""Verify and publish an explicitly approved staged PDF version."""

import hashlib
import math
from pathlib import Path
import re
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from oqm_verifier.paths import PROJECT_DIR
from oqm_verifier.storage.database import Database
from oqm_verifier.storage.db_models import Chunk, Document, DocumentElement, DocumentVersion, Formula
from oqm_verifier.ingest.ingestion_settings import EMBEDDING_MODEL_SETTINGS


def verify_index(
    session: Session,
    version: DocumentVersion,
    review: dict,
    *,
    require_citations: bool = True,
) -> list[str]:
    """Check counts, searchable data, version-local links, and citation ranges."""
    version_id = version.document_version_id
    document = session.get(Document, version.source_sha256)
    chunks = {
        row.chunk_id: row for row in session.scalars(
            select(Chunk).where(Chunk.document_version_id == version_id)
        )
    }
    formulas = session.scalars(
        select(Formula).where(Formula.document_version_id == version_id)
    ).all()
    elements = session.scalars(
        select(DocumentElement).where(DocumentElement.document_version_id == version_id)
    ).all()
    if (len(chunks), len(formulas), len(elements)) != (
        review["chunks"], review["formulas"], review["elements"]
    ):
        raise RuntimeError("Stored index counts differ from the staged build.")

    for element in elements:
        if not element.source_spans or any(
            not 1 <= span["page"] <= document.pdf_page_count
            for span in element.source_spans
        ):
            raise RuntimeError(f"Invalid citation for element {element.source_item_ref}.")

    dimensions = EMBEDDING_MODEL_SETTINGS["dimensions"]
    searchable = {key for key, row in chunks.items() if row.chunk_kind == "searchable"}
    if not searchable:
        raise RuntimeError("The staged build has no searchable chunks.")
    warnings = []
    for chunk in chunks.values():
        if chunk.parent_chunk_id is not None:
            parent = chunks.get(chunk.parent_chunk_id)
            if parent is None or parent.chunk_kind != "parent":
                raise RuntimeError(f"Invalid parent for chunk {chunk.ordinal}.")
        if chunk.chunk_id in searchable:
            if (
                chunk.embedding is None or len(chunk.embedding) != dimensions
                or not all(math.isfinite(value) for value in chunk.embedding)
                or not any(chunk.embedding)
                or chunk.search_tsv is None
            ):
                raise RuntimeError(f"Missing searchable data for chunk {chunk.ordinal}.")
            if not chunk.source_spans:
                message = f"Searchable chunk {chunk.ordinal} has no PDF page spans."
                if require_citations:
                    raise RuntimeError(message)
                warnings.append(message)
        for span in chunk.source_spans:
            if (
                not 1 <= span["page"] <= document.pdf_page_count
                or not span["item_ref"]
                or not 0 <= span["chunk_start"] < span["chunk_end"] <= len(chunk.chunk_text)
                or not 0 <= span["item_start"] < span["item_end"]
                or span["chunk_end"] - span["chunk_start"] != span["item_end"] - span["item_start"]
            ):
                raise RuntimeError(f"Invalid citation for chunk {chunk.ordinal}.")

    for formula in formulas:
        if formula.chunk_id is not None and formula.chunk_id not in searchable:
            raise RuntimeError(f"Invalid chunk link for formula {formula.source_item_ref}.")
        if not formula.source_spans or any(
            not 1 <= span["page"] <= document.pdf_page_count
            or not 0 <= span["item_start"] < span["item_end"] <= len(formula.raw_latex)
            for span in formula.source_spans
        ):
            raise RuntimeError(f"Invalid citation for formula {formula.source_item_ref}.")

    return warnings


def publish_version(database: Database, version_id: UUID) -> None:
    """Activate the approved version if the staged index and previous pointer still match."""
    with database.session.begin() as session:
        source_hash = session.scalar(
            select(DocumentVersion.source_sha256).where(
                DocumentVersion.document_version_id == version_id
            )
        )
        if source_hash is None:
            raise LookupError(f"Unknown document version: {version_id}")
        session.get(Document, source_hash, with_for_update=True)
        version = session.get(DocumentVersion, version_id, with_for_update=True)
        if version.status != "PROCESSING" or version.is_active:
            raise RuntimeError(f"Version is not staged for review: {version_id}")
        review = version.processing_config.get("manual_review", {})
        path = Path(version.reconstructed_markdown_path or "")
        if (
            path.parent != Path("reconstructed")
            or not (
                re.fullmatch(r".+_reconstructed_[1-9][0-9]*\.md", path.name)
                or path.name.endswith(f"_reconstructed_{version_id}.md")
            )
            or not review.get("markdown_sha256")
        ):
            raise RuntimeError(f"Version has no completed review artifact: {version_id}")
        outputs = PROJECT_DIR / "outputs"
        artifact = outputs / path
        if artifact.is_symlink() or hashlib.sha256(
            artifact.read_bytes()
        ).hexdigest() != review["markdown_sha256"]:
            raise RuntimeError(f"Staged review artifact has changed: {path}")

        active = session.scalars(
            select(DocumentVersion).where(
                DocumentVersion.source_sha256 == source_hash,
                DocumentVersion.is_active.is_(True),
            ).with_for_update()
        ).one_or_none()
        active_id = str(active.document_version_id) if active else None
        if active_id != review["expected_active_id"]:
            raise RuntimeError("The active version changed after this build was staged.")

        verify_index(session, version, review)
        if active is not None:
            active.is_active = False
            session.flush()
        version.status = "READY"
        version.ready_at = func.now()
        version.is_active = True
