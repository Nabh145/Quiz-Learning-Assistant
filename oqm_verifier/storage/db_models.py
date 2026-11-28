"""PostgreSQL table mappings for the Phase 1 verifier."""

from datetime import datetime
from typing import Any, Literal, NotRequired, TypedDict
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Computed,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import BYTEA, JSONB, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class SourceBoundingBox(TypedDict):
    """Docling box coordinates and their origin on the PDF page."""

    l: float
    t: float
    r: float
    b: float
    coord_origin: Literal["TOPLEFT", "BOTTOMLEFT"]


class FormulaSourceSpan(TypedDict):
    """Physical page and half-open character range in one extracted item."""

    page: int  # Physical PDF pages start at 1.
    item_start: int
    item_end: int
    bbox: NotRequired[SourceBoundingBox]


class ChunkSourceSpan(FormulaSourceSpan):
    """Maps a half-open range in chunk text to its extracted item."""

    item_ref: str
    source_ordinal: NotRequired[int]
    chunk_start: int
    chunk_end: int


class DocumentElementSpan(TypedDict):
    """PDF page and bounding box for an omitted or extracted visual element."""

    page: int
    bbox: SourceBoundingBox


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint("octet_length(source_sha256) = 32", name="ck_documents_hash_length"),
        CheckConstraint("source_byte_length > 0", name="ck_documents_positive_size"),
        CheckConstraint("pdf_page_count > 0", name="ck_documents_positive_page_count"),
    )

    source_sha256: Mapped[bytes] = mapped_column(BYTEA, primary_key=True)
    document_name: Mapped[str] = mapped_column(Text)
    source_path: Mapped[str] = mapped_column(Text)
    source_byte_length: Mapped[int] = mapped_column(BigInteger)
    pdf_page_count: Mapped[int]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DocumentVersion(Base):
    __tablename__ = "document_versions"
    __table_args__ = (
        CheckConstraint(
            "octet_length(chunk_fingerprint) = 32 AND "
            "octet_length(search_config_fingerprint) = 32",
            name="ck_document_versions_fingerprint_lengths",
        ),
        CheckConstraint(
            "status IN ('PROCESSING', 'READY', 'FAILED')",
            name="ck_document_versions_status",
        ),
        CheckConstraint("NOT is_active OR status = 'READY'", name="ck_document_versions_active_ready"),
        Index(
            "uq_document_versions_active_pdf",
            "source_sha256",
            unique=True,
            postgresql_where=text("is_active"),
        ),
    )

    document_version_id: Mapped[UUID] = mapped_column(primary_key=True)
    title: Mapped[str | None] = mapped_column(Text)
    reconstructed_markdown_path: Mapped[str | None] = mapped_column(Text)
    source_sha256: Mapped[bytes] = mapped_column(BYTEA, ForeignKey("documents.source_sha256"))
    # Hash of ordered chunk content, hierarchy, provenance, formula context
    # links, and visual elements. Excludes embeddings.
    chunk_fingerprint: Mapped[bytes] = mapped_column(BYTEA)
    # Hash of the search settings used for build deduplication, including the
    # embedding model and revision and the PostgreSQL full-text settings.
    search_config_fingerprint: Mapped[bytes] = mapped_column(BYTEA)
    # Full recipe used to build this version, including parser, chunker, and
    # search settings. Keep it for reproducibility when this version is reused.
    processing_config: Mapped[dict[str, Any]] = mapped_column(JSONB(none_as_null=True))
    status: Mapped[str] = mapped_column(Text)
    # Marks the READY version published for search. At most one per PDF is active.
    is_active: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    ready_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_version_id", "ordinal", name="uq_chunks_version_ordinal"),
        # PostgreSQL requires a unique target for the composite foreign keys.
        UniqueConstraint("document_version_id", "chunk_id", name="uq_chunks_version_id"),
        ForeignKeyConstraint(
            ["document_version_id", "parent_chunk_id"],
            ["chunks.document_version_id", "chunks.chunk_id"],
            name="fk_chunks_parent_same_version",
        ),
        CheckConstraint("chunk_kind IN ('parent', 'searchable')", name="ck_chunks_kind"),
        CheckConstraint("ordinal >= 0", name="ck_chunks_ordinal"),
        CheckConstraint("chunk_text ~ '[^[:space:]]'", name="ck_chunks_nonblank_text"),
        CheckConstraint(
            "chunk_kind <> 'parent' OR parent_chunk_id IS NULL",
            name="ck_chunks_parent_has_no_parent",
        ),
        CheckConstraint(
            "chunk_kind <> 'searchable' OR "
            "(token_count IS NOT NULL AND token_count > 0 AND embedding IS NOT NULL)",
            name="ck_chunks_searchable_data",
        ),
        Index(
            "ix_chunks_keyword_gin",
            "search_tsv",
            postgresql_using="gin",
            postgresql_where=text("chunk_kind = 'searchable'"),
        ),
    )

    chunk_id: Mapped[UUID] = mapped_column(primary_key=True)
    document_version_id: Mapped[UUID] = mapped_column(ForeignKey("document_versions.document_version_id"))
    parent_chunk_id: Mapped[UUID | None]
    chunk_kind: Mapped[str] = mapped_column(Text)
    ordinal: Mapped[int]
    chunk_text: Mapped[str] = mapped_column(Text)
    section_heading: Mapped[str | None] = mapped_column(Text)
    source_spans: Mapped[list[ChunkSourceSpan]] = mapped_column(JSONB(none_as_null=True))
    token_count: Mapped[int | None]
    embedding: Mapped[Any | None] = mapped_column(Vector(384))
    search_tsv: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed(
            "CASE WHEN chunk_kind = 'searchable' THEN "
            "to_tsvector('english', coalesce(section_heading, '') || ' ' || chunk_text) END",
            persisted=True,
        ),
    )


class Formula(Base):
    __tablename__ = "formulas"
    __table_args__ = (
        UniqueConstraint("document_version_id", "source_item_ref", name="uq_formulas_version_item"),
        # The optional link uses MATCH SIMPLE. The separate version FK still
        # applies when chunk_id is null.
        ForeignKeyConstraint(
            ["document_version_id", "chunk_id"],
            ["chunks.document_version_id", "chunks.chunk_id"],
            name="fk_formulas_chunk_same_version",
        ),
        CheckConstraint("source_ordinal >= 0", name="ck_formulas_source_ordinal"),
    )

    formula_id: Mapped[UUID] = mapped_column(primary_key=True)
    document_version_id: Mapped[UUID] = mapped_column(ForeignKey("document_versions.document_version_id"))
    chunk_id: Mapped[UUID | None]
    source_item_ref: Mapped[str] = mapped_column(Text)
    source_ordinal: Mapped[int]
    section_heading: Mapped[str | None] = mapped_column(Text)
    source_spans: Mapped[list[FormulaSourceSpan]] = mapped_column(JSONB(none_as_null=True))
    raw_latex: Mapped[str] = mapped_column(Text)
    reviewed_latex: Mapped[str | None] = mapped_column(Text)


class DocumentElement(Base):
    """Versioned table or image block kept separate from searchable prose."""

    __tablename__ = "document_elements"
    __table_args__ = (
        UniqueConstraint(
            "document_version_id", "source_item_ref",
            name="uq_document_elements_version_item",
        ),
        ForeignKeyConstraint(
            ["document_version_id", "context_chunk_id"],
            ["chunks.document_version_id", "chunks.chunk_id"],
            name="fk_document_elements_context_chunk_same_version",
        ),
        CheckConstraint("element_kind IN ('table', 'image', 'figure')", name="ck_document_elements_kind"),
        CheckConstraint("source_order >= 0", name="ck_document_elements_source_order"),
        CheckConstraint(
            "content_status IN ('omitted', 'available', 'failed')",
            name="ck_document_elements_content_status",
        ),
    )

    element_id: Mapped[UUID] = mapped_column(primary_key=True)
    document_version_id: Mapped[UUID] = mapped_column(
        ForeignKey("document_versions.document_version_id")
    )
    context_chunk_id: Mapped[UUID | None]
    element_kind: Mapped[str] = mapped_column(Text)
    source_item_ref: Mapped[str] = mapped_column(Text)
    source_order: Mapped[int]
    section_heading: Mapped[str | None] = mapped_column(Text)
    source_spans: Mapped[list[DocumentElementSpan]] = mapped_column(JSONB(none_as_null=True))
    content_status: Mapped[str] = mapped_column(Text)
    content_json: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    detector: Mapped[str] = mapped_column(Text)
