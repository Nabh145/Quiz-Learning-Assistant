"""Prepare Docling and chunker output for database insertion."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import torch
from docling.datamodel.base_models import InputFormat
from docling.document_converter import DocumentConverter
from transformers import AutoModel, AutoTokenizer

from oqm_verifier.ingest.chunker import ChunkBuilder, ChunkDraft
from oqm_verifier.ingest.docling_pdf_parser import (
    ExtractedItem,
    create_pdf_converter,
    extract_pdf,
    restore_formula_items,
)
from oqm_verifier.ingest.ingestion_settings import CHUNKING_SETTINGS, EMBEDDING_MODEL_SETTINGS
from oqm_verifier.ingest.source_text_corrections import apply_source_text_corrections
from oqm_verifier.ingest.pdf_text_mapping_check import (
    TABLE_HEADER_PADDING_PT,
    PdfScanResult,
    PdfVisualRegion,
    scan_pdf,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from oqm_verifier.storage.db_models import DocumentElementSpan, FormulaSourceSpan


BGE_MODEL = str(EMBEDDING_MODEL_SETTINGS["model"])
BGE_REVISION = str(EMBEDDING_MODEL_SETTINGS["revision"])
EMBEDDING_DIMENSIONS = int(EMBEDDING_MODEL_SETTINGS["dimensions"])
EMBEDDING_INPUT_LIMIT = int(EMBEDDING_MODEL_SETTINGS["input_limit"])


class BgeEmbedder:
    def __init__(self, revision: str) -> None:
        if len(revision) != 40 or any(char not in "0123456789abcdef" for char in revision):
            raise ValueError("Use the exact Hugging Face model commit for the BGE revision.")
        self.revision = revision
        self.tokenizer = AutoTokenizer.from_pretrained(BGE_MODEL, revision=revision)
        self.model = AutoModel.from_pretrained(BGE_MODEL, revision=revision).eval()

    def embed_passage(self, passage: str) -> list[float]:
        inputs = self.tokenizer(passage, return_tensors="pt", truncation=False)
        if inputs["input_ids"].shape[-1] > EMBEDDING_INPUT_LIMIT:
            raise ValueError("The passage exceeds the BGE input limit.")
        with torch.inference_mode():
            output = self.model(**inputs)
            # BGE represents a passage with the first token's hidden state.
            vector = torch.nn.functional.normalize(output.last_hidden_state[0, 0], dim=0)
        return vector.tolist()


@dataclass(frozen=True)
class DocumentDraft:
    source_sha256: bytes
    document_name: str
    source_path: str
    source_byte_length: int
    pdf_page_count: int


@dataclass(frozen=True)
class VersionDraft:
    source_sha256: bytes
    title: str | None
    chunk_fingerprint: bytes
    search_config_fingerprint: bytes
    processing_config: dict[str, Any]
    status: str = "PROCESSING"
    is_active: bool = False


@dataclass(frozen=True)
class PreparedChunk:
    draft: ChunkDraft
    embedding: list[float] | None


@dataclass(frozen=True)
class PreparedFormula:
    source_item_ref: str
    source_ordinal: int
    section_heading: str | None
    source_spans: list[FormulaSourceSpan]
    raw_latex: str
    chunk_ordinal: int | None
    reviewed_latex: str | None = None


@dataclass(frozen=True)
class PreparedElement:
    element_kind: str
    source_item_ref: str
    source_order: int
    section_heading: str | None
    source_spans: list[DocumentElementSpan]
    content_status: str
    content_json: dict[str, Any] | None
    detector: str


@dataclass(frozen=True)
class PreparedBuild:
    document: DocumentDraft
    document_version: VersionDraft
    chunks: list[PreparedChunk]
    formulas: list[PreparedFormula]
    elements: list[PreparedElement]
    provenance_warnings: list[str]


def _fingerprint(value: Any) -> bytes:
    canonical = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).digest()


def _formula_chunk_ordinal(
    formula: ExtractedItem,
    items: tuple[ExtractedItem, ...],
    owners: dict[str, set[int]],
    warnings: list[str],
) -> int | None:
    """Find the nearest searchable chunk in the formula's section and page."""
    formula_pages = set(formula.page_numbers)
    candidates: list[tuple[int, int, int]] = []
    for item in items:
        if item.kind.name == "FORMULA" or item.item_ref == formula.item_ref:
            continue
        if item.section_ref != formula.section_ref or item.section_heading != formula.section_heading:
            continue
        if formula_pages and not formula_pages.intersection(item.page_numbers):
            continue
        item_owners = owners.get(item.item_ref, set())
        for chunk_ordinal in item_owners:
            # Prefer the nearest preceding text item on ties; otherwise use the
            # source order distance and chunk ordinal for deterministic choice.
            side_rank = 0 if item.source_ordinal < formula.source_ordinal else 1
            candidates.append((
                abs(item.source_ordinal - formula.source_ordinal),
                side_rank,
                chunk_ordinal,
            ))

    if not candidates:
        warnings.append(
            f"{formula.item_ref}: no same-page, same-section searchable chunk was found for formula context."
        )
        return None

    candidates.sort()
    closest_distance = candidates[0][0]
    nearest_chunks = {
        chunk_ordinal
        for distance, _, chunk_ordinal in candidates
        if distance == closest_distance
    }
    if len(nearest_chunks) > 1:
        warnings.append(
            f"{formula.item_ref}: multiple equally close searchable chunks were found; "
            f"linked to chunk {candidates[0][2]} by source order."
        )
    return candidates[0][2]


def _formula_draft(
    item: ExtractedItem, chunk_ordinal: int | None, warnings: list[str]
) -> PreparedFormula:
    # prepare_build restores formula text and remaps its offsets before drafts
    # are built; persist only that final corrected/restored representation.
    spans: list[FormulaSourceSpan] = []
    for entry in item.provenance:
        start, end = entry.charspan
        if entry.page_no < 1 or not 0 <= start < end <= len(item.text):
            continue
        box = entry.bbox
        spans.append({
            "page": entry.page_no,
            "item_start": start,
            "item_end": end,
            "bbox": {
                "l": box.l, "t": box.t, "r": box.r, "b": box.b,
                "coord_origin": box.coord_origin.value,
            },
        })
    if not spans or len(spans) != len(item.provenance):
        warnings.append(f"{item.item_ref}: formula source offsets are missing or invalid.")

    return PreparedFormula(
        source_item_ref=item.item_ref,
        source_ordinal=item.source_ordinal,
        section_heading=item.section_heading,
        source_spans=spans,
        raw_latex=item.text,
        chunk_ordinal=chunk_ordinal,
    )


def _provenance_top_left_bbox(entry, page_height: float):
    """Convert one Docling provenance box to PyMuPDF's top-left coordinates."""
    box = entry.bbox
    if box.coord_origin.value == "BOTTOMLEFT":
        return (box.l, page_height - box.t, box.r, page_height - box.b)
    return (box.l, box.t, box.r, box.b)


def _overlap_fraction(item_box, region_box) -> float:
    """Measure the share of a text item's box covered by a visual region."""
    ix0, iy0, ix1, iy1 = item_box
    rx0, ry0, rx1, ry1 = region_box
    item_area = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    overlap = max(0.0, min(ix1, rx1) - max(ix0, rx0)) * max(
        0.0, min(iy1, ry1) - max(iy0, ry0)
    )
    return overlap / item_area if item_area else 0.0


def _omit_table_text(
    extracted, regions: list[PdfVisualRegion], warnings: list[str]
) -> tuple[Any, list[PreparedElement]]:
    """Omit table-backed character spans while retaining prose in merged items."""
    # Keep only retained prose pieces in the prepared build; do not persist a
    # second copy of Docling's pre-omission text.
    table_regions = [region for region in regions if region.element_kind == "table"]
    affected_refs: set[str] = set()
    partially_retained = 0
    matched_by_region: dict[str, list[ExtractedItem]] = {
        region.source_item_ref: [] for region in table_regions
    }
    retained_items: list[ExtractedItem] = []
    for item in extracted.items:
        if item.kind.name == "FORMULA":
            retained_items.append(item)
            continue
        table_entry_indexes: set[int] = set()
        removed_ranges: list[tuple[int, int]] = []
        matched_region_refs: set[str] = set()
        for entry_index, entry in enumerate(item.provenance):
            for region in table_regions:
                if region.page != entry.page_no:
                    continue
                box = _provenance_top_left_bbox(entry, region.page_height)
                if _overlap_fraction(box, region.bbox) >= 0.5:
                    start, end = entry.charspan
                    if 0 <= start < end <= len(item.text):
                        table_entry_indexes.add(entry_index)
                        removed_ranges.append((start, end))
                        matched_region_refs.add(region.source_item_ref)
                    break
        if not removed_ranges:
            retained_items.append(item)
            continue

        affected_refs.add(item.item_ref)
        for region_ref in matched_region_refs:
            matched_by_region[region_ref].append(item)

        # Join adjacent/one-character-separated table spans so unprovenanced
        # whitespace between table cells does not leak into the searchable text.
        merged_ranges: list[tuple[int, int]] = []
        for start, end in sorted(removed_ranges):
            if merged_ranges and start <= merged_ranges[-1][1] + 1:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], end))
            else:
                merged_ranges.append((start, end))

        keep_ranges: list[tuple[int, int]] = []
        cursor = 0
        for start, end in merged_ranges:
            if cursor < start:
                keep_ranges.append((cursor, start))
            cursor = max(cursor, end)
        if cursor < len(item.text):
            keep_ranges.append((cursor, len(item.text)))

        kept_pieces = [
            (start, end)
            for start, end in keep_ranges
            if item.text[start:end].strip()
        ]
        if not kept_pieces:
            continue
        partially_retained += 1

        for piece_index, (piece_start, piece_end) in enumerate(kept_pieces):
            piece_text = item.text[piece_start:piece_end]
            piece_provenance = []
            for entry_index, entry in enumerate(item.provenance):
                if entry_index in table_entry_indexes:
                    continue
                start, end = entry.charspan
                clipped_start = max(start, piece_start)
                clipped_end = min(end, piece_end)
                if clipped_start < clipped_end:
                    piece_provenance.append(entry.model_copy(update={
                        "charspan": (
                            clipped_start - piece_start,
                            clipped_end - piece_start,
                        ),
                    }))
            item_ref = (
                item.item_ref
                if len(kept_pieces) == 1
                else f"{item.item_ref}#retained-{piece_index + 1}"
            )
            retained_items.append(replace(
                item,
                item_ref=item_ref,
                text=piece_text,
                provenance=tuple(piece_provenance),
            ))

    if affected_refs:
        extracted = replace(extracted, items=tuple(retained_items))
        logger.info(
            "Omitted table spans from searchable extraction: regions=%d text_items=%d partially_retained=%d",
            len(table_regions), len(affected_refs), partially_retained,
        )

    elements: list[PreparedElement] = []
    for region in table_regions:
        matches = matched_by_region[region.source_item_ref]
        if matches:
            source_order = min(item.source_ordinal for item in matches)
            section_heading = next(
                (item.section_heading for item in matches if item.section_heading), None
            )
        else:
            nearby = [
                item for item in extracted.items
                if item.section_heading and region.page in item.page_numbers
            ]
            source_order = min((item.source_ordinal for item in nearby), default=region.page)
            section_heading = nearby[0].section_heading if nearby else None
            warnings.append(
                f"{region.source_item_ref}: table region did not overlap an extracted text item."
            )
        x0, y0, x1, y1 = region.bbox
        elements.append(PreparedElement(
            element_kind="table",
            source_item_ref=region.source_item_ref,
            source_order=source_order,
            section_heading=section_heading,
            source_spans=[{
                "page": region.page,
                "bbox": {
                    "l": x0, "t": y0, "r": x1, "b": y1,
                    "coord_origin": "TOPLEFT",
                },
            }],
            content_status="omitted",
            content_json=None,
            detector=region.detector,
        ))

    return extracted, elements


def prepare_build(
    source_path: Path,
    converter: DocumentConverter,
    embedder: BgeEmbedder,
    *,
    page_number: int | None = None,
    pdf_scan: PdfScanResult | None = None,
) -> PreparedBuild:
    """Prepare a build from a retained PDF. A selected-page build stays inactive."""
    path = source_path.resolve(strict=True)
    preparation_started = time.perf_counter()
    logger.info("Starting PDF preparation: file=%s page=%s", path.name, page_number or "all")
    with path.open("rb") as pdf_file:
        source_sha256 = hashlib.file_digest(pdf_file, "sha256").digest()
        byte_length = os.fstat(pdf_file.fileno()).st_size
    logger.info("Source PDF identified: file=%s bytes=%d sha256=%s", path.name, byte_length, source_sha256.hex())

    if pdf_scan is None:
        pdf_scan = scan_pdf(path)
    mapping_conflicts = pdf_scan.mapping_conflicts
    visual_regions = pdf_scan.visual_regions

    extraction_started = time.perf_counter()
    extracted = extract_pdf(converter, path, page_number)
    # Text-length corrections return provenance spans remapped to the new offsets.
    extracted, applied_correction = apply_source_text_corrections(
        extracted, source_sha256, mapping_conflicts, symbol_glyphs=pdf_scan.symbol_glyphs
    )
    if applied_correction is not None:
        logger.info(
            "Applied reviewed source-specific text corrections: file=%s replacements=%d mappings=%s rules=%s",
            path.name, applied_correction.replacement_count,
            applied_correction.unicode_replacements,
            applied_correction.applied_rules,
        )
    for warning in pdf_scan.formula_crop_warnings:
        logger.warning("Formula crop review: file=%s detail=%s", path.name, warning)
    visual_warnings: list[str] = []
    selected_regions = [
        region for region in visual_regions
        if page_number is None or region.page == page_number
    ]
    extracted, elements = _omit_table_text(extracted, selected_regions, visual_warnings)
    # Persist only corrected, restored formula text. Its provenance offsets are
    # remapped by the adapter to refer to this final stored representation.
    extracted = restore_formula_items(extracted, pdf_scan=pdf_scan)
    logger.info(
        "Docling extraction complete: file=%s pages=%d items=%d formulas=%d elapsed_seconds=%.2f",
        path.name, extracted.page_count, len(extracted.items),
        sum(item.kind.name == "FORMULA" for item in extracted.items),
        time.perf_counter() - extraction_started,
    )
    if extracted.page_count < 1 or (
        page_number is not None and page_number > extracted.page_count
    ):
        raise ValueError("The requested physical page does not exist in the PDF.")

    with path.open("rb") as pdf_file:
        if hashlib.file_digest(pdf_file, "sha256").digest() != source_sha256:
            raise ValueError("The retained PDF changed during extraction.")

    chunking_started = time.perf_counter()
    chunking_settings = CHUNKING_SETTINGS
    chunking = ChunkBuilder(
        embedder.tokenizer,
        settings=chunking_settings,
    ).build(extracted)
    logger.info(
        "Chunking complete: file=%s chunks=%d searchable=%d provenance_warnings=%d elapsed_seconds=%.2f",
        path.name, len(chunking.chunks),
        sum(chunk.chunk_kind == "searchable" for chunk in chunking.chunks),
        len(chunking.provenance_warnings),
        time.perf_counter() - chunking_started,
    )
    if not any(chunk.chunk_kind == "searchable" for chunk in chunking.chunks):
        raise ValueError("Extraction produced no searchable chunks.")

    # Hash the final ordered chunks before IDs or embeddings are assigned.
    ordered_hashes: list[bytes] = []
    for chunk in chunking.chunks:
        identity = asdict(chunk)
        del identity["token_count"]
        ordered_hashes.append(_fingerprint(identity))
    search_config = {
        "provider": EMBEDDING_MODEL_SETTINGS["provider"],
        "model": BGE_MODEL,
        "revision": embedder.revision,
        "dimensions": EMBEDDING_DIMENSIONS,
        "normalize": EMBEDDING_MODEL_SETTINGS["normalize"],
    }
    parser_options = converter.format_to_options[InputFormat.PDF].pipeline_options
    processing_config = {
        "parser": {
            "name": "Docling",
            "version": version("docling"),
            "options": {
                "do_ocr": parser_options.do_ocr,
                "do_formula_enrichment": parser_options.do_formula_enrichment,
            },
            "formula_crop_policy": {
                "geometry_source": "PyMuPDF text spans",
                "max_padding_fraction": 0.18,
                "minimum_text_clearance_pt": 1.0,
                "overlap_action": "no_extra_padding_and_review_warning",
            },
            "selected_page": page_number,
            "visual_scan": {
                "name": "PyMuPDF",
                "version": version("pymupdf"),
                "table_detector": "Page.find_tables",
                "table_header_top_padding_pt": TABLE_HEADER_PADDING_PT,
                "omission_overlap_fraction": 0.5,
            },
        },
        "chunker": {
            "revision": "phase-1-v3",
            "splitter_version": version("langchain-text-splitters"),
            "tokenizer": {"model": BGE_MODEL, "revision": embedder.revision},
            "token_budget": chunking_settings.token_budget,
            "overlap_tokens": chunking_settings.overlap_tokens,
            "token_tolerance_fraction": chunking_settings.token_tolerance_fraction,
        },
        "search": search_config,
    }

    chunks: list[PreparedChunk] = []
    # Example: "#/texts/XX" -> {searchable_chunk_ordinal, ...}.
    owners: dict[str, set[int]] = {}
    for chunk in chunking.chunks:
        embedding = None
        if chunk.chunk_kind == "searchable":
            embedding = embedder.embed_passage(chunk.chunk_text)
            if len(embedding) != EMBEDDING_DIMENSIONS or not all(map(math.isfinite, embedding)):
                raise ValueError(f"Invalid embedding for chunk {chunk.ordinal}.")
            for span in chunk.source_spans:
                owners.setdefault(span["item_ref"], set()).add(chunk.ordinal)
        chunks.append(PreparedChunk(chunk, embedding))

    warnings = [*chunking.provenance_warnings, *pdf_scan.formula_crop_warnings]
    formulas = [
        _formula_draft(
            item,
            _formula_chunk_ordinal(item, extracted.items, owners, warnings),
            warnings,
        )
        for item in chunking.formulas
    ]
    element_dicts = [asdict(element) for element in elements]
    # Formula-to-context links affect retrieval behavior, so include them in
    # the build fingerprint to prevent deduplication from reusing unlinked rows.
    formula_links = [
        {"source_item_ref": formula.source_item_ref, "chunk_ordinal": formula.chunk_ordinal}
        for formula in formulas
    ]
    fingerprint_parts = list(ordered_hashes)
    if formula_links:
        fingerprint_parts.append(_fingerprint({"formula_context_links": formula_links}))
    if element_dicts:
        fingerprint_parts.append(_fingerprint({"document_elements": element_dicts}))
    chunk_fingerprint = hashlib.sha256(b"".join(fingerprint_parts)).digest()
    build = PreparedBuild(
        document=DocumentDraft(
            source_sha256, path.name, str(path), byte_length, extracted.page_count
        ),
        document_version=VersionDraft(
            source_sha256, extracted.title_candidate, chunk_fingerprint,
            _fingerprint(search_config), processing_config,
        ),
        chunks=chunks,
        formulas=formulas,
        elements=elements,
        provenance_warnings=[*warnings, *visual_warnings],
    )
    logger.info(
        "PDF build prepared: file=%s source_sha256=%s chunk_fingerprint=%s "
        "search_config_fingerprint=%s chunks=%d formulas=%d elements=%d elapsed_seconds=%.2f",
        path.name,
        build.document.source_sha256.hex(),
        build.document_version.chunk_fingerprint.hex(),
        build.document_version.search_config_fingerprint.hex(),
        len(build.chunks), len(build.formulas), len(build.elements),
        time.perf_counter() - preparation_started,
    )
    return build


def prepare_page_build(
    source_path: Path,
    page_number: int,
    *,
    revision: str,
    pdf_scan: PdfScanResult | None = None,
) -> PreparedBuild:
    """Prepare one physical PDF page for inspection without writing to PostgreSQL."""
    if page_number < 1:
        raise ValueError("PDF page numbers start at 1.")
    if pdf_scan is None:
        pdf_scan = scan_pdf(source_path)
    return prepare_build(
        source_path, create_pdf_converter(pdf_scan), BgeEmbedder(revision), page_number=page_number,
        pdf_scan=pdf_scan,
    )


def _encode_json_value(value: Any) -> str:
    if isinstance(value, bytes):
        return value.hex()
    raise TypeError(f"Cannot serialize {type(value).__name__} as JSON.")


def dump_prepared_build(build: PreparedBuild, output: TextIO) -> None:
    """Write a readable JSON snapshot of a prepared build for inspection."""
    json.dump(
        asdict(build), output, default=_encode_json_value,
        indent=2, ensure_ascii=False, allow_nan=False,
    )
    output.write("\n")
