"""Persist prepared verifier builds in PostgreSQL."""

from dataclasses import asdict
import logging
from typing import TYPE_CHECKING
from uuid import UUID, uuid4

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from oqm_verifier.storage.database import Database
from oqm_verifier.storage.db_models import Chunk, Document, DocumentElement, DocumentVersion, Formula

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from oqm_verifier.ingest.ingestion import PreparedBuild


def insert_build(database: Database, build: "PreparedBuild") -> UUID:
    """Save a staged build atomically, or return the ID of a matching build."""
    document = build.document
    draft = build.document_version
    logger.info(
        "Starting database insertion: file=%s source_sha256=%s chunk_fingerprint=%s "
        "search_config_fingerprint=%s",
        document.document_name, document.source_sha256.hex(), draft.chunk_fingerprint.hex(),
        draft.search_config_fingerprint.hex(),
    )
    if document.source_sha256 != draft.source_sha256:
        raise ValueError("The build and document PDF hashes differ.")
    if draft.status != "PROCESSING" or draft.is_active:
        raise ValueError("New builds must be staged as PROCESSING and inactive.")

    with database.session.begin() as session:
        session.execute(
            insert(Document)
            .values(**asdict(document))
            .on_conflict_do_nothing(index_elements=[Document.source_sha256])
        )
        # Serialize version creation for this PDF, including duplicate checks.
        stored_document = session.scalars(
            select(Document)
            .where(Document.source_sha256 == document.source_sha256)
            .with_for_update()
        ).one()
        if (
            stored_document.source_byte_length != document.source_byte_length
            or stored_document.pdf_page_count != document.pdf_page_count
        ):
            raise ValueError("The stored PDF metadata does not match the prepared document.")

        existing_active_version = session.scalars(
            select(DocumentVersion)
            .where(
                DocumentVersion.source_sha256 == draft.source_sha256,
                DocumentVersion.chunk_fingerprint == draft.chunk_fingerprint,
                DocumentVersion.search_config_fingerprint == draft.search_config_fingerprint,
                DocumentVersion.status == "READY",
                DocumentVersion.is_active.is_(True),
            )
            .with_for_update()
        ).one_or_none()
        if existing_active_version is not None:
            logger.info(
                "Matching READY active build already exists: version_id=%s",
                existing_active_version.document_version_id,
            )
            return existing_active_version.document_version_id

        version_id = uuid4()
        active_id = session.scalar(
            select(DocumentVersion.document_version_id).where(
                DocumentVersion.source_sha256 == draft.source_sha256,
                DocumentVersion.is_active.is_(True),
            )
        )
        values = asdict(draft)
        values["processing_config"]["manual_review"] = {
            "expected_active_id": str(active_id) if active_id else None,
            "chunks": len(build.chunks),
            "formulas": len(build.formulas),
            "elements": len(getattr(build, "elements", [])),
        }
        session.add(DocumentVersion(document_version_id=version_id, **values))
        session.flush()

        chunk_ids = {item.draft.ordinal: uuid4() for item in build.chunks}
        if len(chunk_ids) != len(build.chunks):
            raise ValueError("Chunk ordinals must be unique within the build.")
        parents: list[Chunk] = []
        searchable: list[Chunk] = []
        parent_ordinals = {
            item.draft.ordinal for item in build.chunks if item.draft.chunk_kind == "parent"
        }
        searchable_ordinals = {
            item.draft.ordinal for item in build.chunks if item.draft.chunk_kind == "searchable"
        }
        for item in build.chunks:
            chunk = item.draft
            if chunk.parent_ordinal is not None and chunk.parent_ordinal not in parent_ordinals:
                raise ValueError(f"Chunk {chunk.ordinal} has an invalid parent ordinal.")
            values = asdict(chunk)
            del values["parent_ordinal"]
            row = Chunk(
                chunk_id=chunk_ids[chunk.ordinal],
                document_version_id=version_id,
                parent_chunk_id=chunk_ids.get(chunk.parent_ordinal),
                embedding=item.embedding,
                **values,
            )
            (parents if chunk.chunk_kind == "parent" else searchable).append(row)

        # Write referenced rows first so optional links can be checked immediately.
        session.add_all(parents)
        session.flush()
        session.add_all(searchable)
        session.flush()

        for formula in build.formulas:
            if formula.chunk_ordinal is not None and formula.chunk_ordinal not in searchable_ordinals:
                raise ValueError(f"Formula {formula.source_item_ref} has an invalid chunk ordinal.")
            values = asdict(formula)
            del values["chunk_ordinal"]
            session.add(
                Formula(
                    formula_id=uuid4(),
                    document_version_id=version_id,
                    chunk_id=chunk_ids.get(formula.chunk_ordinal),
                    **values,
                )
            )
        for element in getattr(build, "elements", []):
            session.add(
                DocumentElement(
                    element_id=uuid4(),
                    document_version_id=version_id,
                    context_chunk_id=None,
                    **asdict(element),
                )
            )
        logger.info(
            "Database insertion complete: version_id=%s chunks=%d formulas=%d elements=%d",
            version_id, len(build.chunks), len(build.formulas),
            len(getattr(build, "elements", [])),
        )
        return version_id
