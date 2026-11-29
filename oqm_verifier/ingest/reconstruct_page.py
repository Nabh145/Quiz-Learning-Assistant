"""Reconstruct one page or an entire PDF from stored provenance."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from uuid import UUID

import pymupdf
from sqlalchemy import select

from oqm_verifier.storage.database import Database
from oqm_verifier.storage.db_models import Chunk, Document, DocumentElement, DocumentVersion, Formula
from oqm_verifier.ingest.docling_pdf_parser import create_pdf_converter, extract_pdf, restore_formula_items
from oqm_verifier.ingest.pdf_text_mapping_check import scan_pdf
from oqm_verifier.ingest.source_text_corrections import apply_source_text_corrections
from oqm_verifier.paths import PROJECT_DIR
RECONSTRUCTED_SUBDIR = "reconstructed"
logger = logging.getLogger(__name__)


def _configure_debug_parse_logging(source_path: Path) -> Path:
    """Write formula geometry diagnostics to a PDF-specific run log."""
    log_dir = PROJECT_DIR / "outputs" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    safe_pdf_name = re.sub(r"[^A-Za-z0-9._-]+", "_", source_path.stem) or "pdf"
    log_path = log_dir / f"{safe_pdf_name}_{os.getpid()}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, mode="w", encoding="utf-8"),
        ],
        force=True,
    )
    for logger_name in ("docling", "transformers", "huggingface_hub"):
        logging.getLogger(logger_name).setLevel(logging.WARNING)
    logging.getLogger("oqm_verifier.formula_crop").setLevel(logging.DEBUG)
    logger.info("Debug parse log file: %s", log_path)
    return log_path


@dataclass(frozen=True)
class _PageItem:
    item_ref: str
    section_heading: str | None
    text: str
    order: int
    source_order: int | None = None


class NoReconstructablePageError(LookupError):
    """Raised when a page has no content available to reconstruct."""


@dataclass(frozen=True)
class _StoredBuild:
    version_id: UUID
    title: str | None
    page_count: int
    chunks: list[Chunk]
    formulas: list[Formula]
    elements: list[DocumentElement]


def _load_stored_build(
    database: Database, source_path: Path, *, ready_only: bool = False, version_id: UUID | None = None
) -> _StoredBuild:
    with source_path.open("rb") as source_file:
        source_sha256 = hashlib.file_digest(source_file, "sha256").digest()
    with database.session() as session:
        document = session.get(Document, source_sha256)
        if document is None:
            raise LookupError(
                f"No database document matches PDF SHA-256 {source_sha256.hex()}: {source_path.name}"
            )

        versions = (
            select(DocumentVersion.document_version_id, DocumentVersion.title)
            .where(DocumentVersion.source_sha256 == document.source_sha256)
            .order_by(
                DocumentVersion.created_at.desc(),
                DocumentVersion.document_version_id.desc(),
            )
        )
        if version_id is not None:
            versions = versions.where(DocumentVersion.document_version_id == version_id)
        if ready_only:
            versions = versions.where(DocumentVersion.status == "READY")
        version = session.execute(versions.limit(1)).first()
        if version is None:
            build_type = "READY build" if ready_only else "stored build"
            raise LookupError(f"No {build_type} exists for: {source_path.name}")

        chunks = session.scalars(
            select(Chunk)
            .where(Chunk.document_version_id == version.document_version_id)
            .where(Chunk.chunk_kind == "searchable")
            .order_by(Chunk.ordinal)
        ).all()
        formulas = session.scalars(
            select(Formula)
            .where(Formula.document_version_id == version.document_version_id)
            .order_by(Formula.source_ordinal)
        ).all()
        elements = session.scalars(
            select(DocumentElement)
            .where(DocumentElement.document_version_id == version.document_version_id)
            .order_by(DocumentElement.source_order)
        ).all()
        return _StoredBuild(
            version_id=version.document_version_id,
            title=version.title,
            page_count=document.pdf_page_count,
            chunks=list(chunks),
            formulas=list(formulas),
            elements=list(elements),
        )


def reconstruct_page(database: Database, source_path: Path, page_number: int) -> tuple[str, list[str]]:
    """Rebuild page text and return any provenance gaps noticed during assembly."""
    return _reconstruct_stored_page(_load_stored_build(database, source_path), page_number)


def _reconstruct_stored_page(build: _StoredBuild, page_number: int) -> tuple[str, list[str]]:
    title = build.title

    spans_by_item: dict[str, list[tuple[int, int, str, str | None, int]]] = {}
    all_spans_by_item: dict[str, list[tuple[int, int, int]]] = {}
    first_seen: dict[str, int] = {}
    source_order_by_item: dict[str, int] = {}
    sequence = 0
    for chunk in build.chunks:
        for span in chunk.source_spans or []:
            item_ref = str(span.get("item_ref", ""))
            source_page = span.get("page")
            start, end = span.get("item_start"), span.get("item_end")
            chunk_start, chunk_end = span.get("chunk_start"), span.get("chunk_end")
            if not item_ref or not all(
                isinstance(value, int)
                for value in (source_page, start, end, chunk_start, chunk_end)
            ):
                continue
            if not 0 <= chunk_start < chunk_end <= len(chunk.chunk_text) or end - start != chunk_end - chunk_start:
                continue
            all_spans_by_item.setdefault(item_ref, []).append((start, end, source_page))
            if source_page != page_number:
                continue
            first_seen.setdefault(item_ref, sequence)
            source_order = span.get("source_ordinal")
            if isinstance(source_order, int):
                source_order_by_item.setdefault(item_ref, source_order)
            spans_by_item.setdefault(item_ref, []).append(
                (start, end, chunk.chunk_text[chunk_start:chunk_end], chunk.section_heading, chunk.ordinal)
            )
            sequence += 1

    formula_items: dict[str, _PageItem] = {}
    for formula in build.formulas:
        matching_spans = [span for span in formula.source_spans or [] if span.get("page") == page_number]
        if not matching_spans:
            continue
        item_ref = formula.source_item_ref
        first_seen.setdefault(item_ref, sequence)
        formula_items[item_ref] = _PageItem(
            item_ref=item_ref,
            section_heading=formula.section_heading,
            text=f"$$\n{formula.raw_latex}\n$$",
            order=first_seen[item_ref],
            source_order=formula.source_ordinal,
        )
        sequence += 1

    for element in build.elements:
        if not any(span.get("page") == page_number for span in element.source_spans or []):
            continue
        label = {
            "table": "TABLE REGION OMITTED",
            "image": "IMAGE OMITTED",
            "figure": "FIGURE OMITTED",
        }.get(element.element_kind, "VISUAL ELEMENT OMITTED")
        formula_items[element.source_item_ref] = _PageItem(
            item_ref=element.source_item_ref,
            section_heading=element.section_heading,
            text=f"[{label}]",
            order=sequence,
            source_order=element.source_order,
        )
        sequence += 1

    warnings: list[str] = []
    page_adjacent_gaps: dict[str, list[tuple[int, int]]] = {}
    for item_ref, item_spans in all_spans_by_item.items():
        ordered_spans = sorted(item_spans, key=lambda span: (span[0], span[1]))
        covered_until = ordered_spans[0][1] if ordered_spans else 0
        previous_page = ordered_spans[0][2] if ordered_spans else None
        for start, end, source_page in ordered_spans[1:]:
            if start > covered_until:
                warnings.append(
                    f"{item_ref}: source offsets have a gap {covered_until}:{start}."
                )
                if page_number in (previous_page, source_page):
                    page_adjacent_gaps.setdefault(item_ref, []).append((covered_until, start))
            if end > covered_until:
                covered_until = end
                previous_page = source_page

    page_items: list[_PageItem] = []
    for item_ref, fragments in spans_by_item.items():
        fragments.sort(key=lambda item: (item[0], item[1], item[4]))
        assembled = ""
        covered_until: int | None = None
        heading = next((item[3] for item in fragments if item[3]), None)
        for start, end, fragment_text, _, _ in fragments:
            if covered_until is None:
                assembled = fragment_text
                covered_until = end
            elif end <= covered_until:
                continue
            elif start > covered_until:
                warning = (
                    f"{item_ref}: missing source characters {covered_until}:{start} "
                    f"on page {page_number}."
                )
                warnings.append(warning)
                assembled += (
                    f"\n\n[PROVENANCE WARNING: {item_ref}, "
                    f"missing source characters {covered_until}:{start}]\n\n"
                )
                assembled += fragment_text
                covered_until = end
            else:
                assembled += fragment_text[covered_until - start:]
                covered_until = end
        for gap_start, gap_end in page_adjacent_gaps.get(item_ref, []):
            marker = f"[PROVENANCE WARNING: {item_ref}, source offsets gap {gap_start}:{gap_end}]"
            assembled = f"{marker}\n\n{assembled}"
        if assembled.strip():
            page_items.append(_PageItem(
                item_ref, heading, assembled, first_seen[item_ref],
                source_order_by_item.get(item_ref),
            ))

    page_items.extend(formula_items.values())
    if page_items and all(item.source_order is not None for item in page_items):
        page_items.sort(key=lambda item: (item.source_order, item.order))
    else:
        page_items.sort(key=lambda item: (_item_ref_number(item.item_ref), item.order))
    if not page_items:
        raise NoReconstructablePageError(
            f"No source spans for page {page_number} were found in the stored build."
        )

    output: list[str] = []
    if title:
        output.append(f"# {title.strip()}")
    current_heading = None
    for item in page_items:
        heading = item.section_heading.strip() if item.section_heading else None
        if heading and heading != current_heading:
            output.append(f"\n## {heading}")
            current_heading = heading
        output.append(f"\n{item.text.strip()}")
    return "\n\n".join(output).strip() + "\n", list(dict.fromkeys(warnings))


def reconstruct_page_from_pdf(source_path: Path, page_number: int) -> tuple[str, list[str]]:
    """Reconstruct a page directly from Docling output without using PostgreSQL."""
    with source_path.open("rb") as source_file:
        source_sha256 = hashlib.file_digest(source_file, "sha256").digest()
    pdf_scan = scan_pdf(source_path)
    extracted = extract_pdf(
        create_pdf_converter(pdf_scan), source_path, page_number
    )
    extracted, _ = apply_source_text_corrections(
        extracted, source_sha256, pdf_scan.mapping_conflicts, symbol_glyphs=pdf_scan.symbol_glyphs
    )
    # Match ingestion's canonical formula text and provenance mapping without
    # retaining a second, uncorrected copy of the extracted formula.
    extracted = restore_formula_items(extracted, pdf_scan=pdf_scan)
    if page_number > extracted.page_count:
        raise ValueError("The requested physical page does not exist in the PDF.")

    output: list[str] = []
    if extracted.title_candidate:
        output.append(f"# {extracted.title_candidate.strip()}")
    current_heading = None
    for item in extracted.items:
        heading = item.section_heading.strip() if item.section_heading else None
        if heading and heading != current_heading:
            output.append(f"\n## {heading}")
            current_heading = heading
        text = f"$$\n{item.text}\n$$" if item.kind.name == "FORMULA" else item.text
        if text.strip():
            output.append(f"\n{text.strip()}")
    if not output:
        raise NoReconstructablePageError(
            f"Docling found no reconstructable content on page {page_number}."
        )
    return "\n\n".join(output).strip() + "\n", pdf_scan.formula_crop_warnings


def _reconstruct_all_pages(
    page_count: int,
    reconstruct_one: Callable[[int], tuple[str, list[str]]],
    *,
    source_name: str,
) -> tuple[str, list[str]]:
    """Join page reconstructions with page labels and explicit missing-page markers."""
    title: str | None = None
    sections: list[str] = []
    warnings: list[str] = []
    for page_number in range(1, page_count + 1):
        try:
            page_text, page_warnings = reconstruct_one(page_number)
        except NoReconstructablePageError:
            page_text = f"[NO RECONSTRUCTABLE CONTENT FOR PAGE {page_number}]\n"
            page_warnings = [f"No reconstructable content for page {page_number}."]
        lines = page_text.splitlines()
        if lines and lines[0].startswith("# "):
            if title is None:
                title = lines[0]
            lines = lines[1:]
        page_body = "\n".join(lines).strip()
        sections.append(f"## PDF page {page_number}\n\n{page_body}".rstrip())
        warnings.extend(page_warnings)

    output = [title] if title else [f"# {Path(source_name).stem}"]
    output.extend(sections)
    return "\n\n".join(output).strip() + "\n", list(dict.fromkeys(warnings))


def reconstruct_pdf(database: Database, source_path: Path) -> tuple[str, list[str]]:
    """Reconstruct every physical PDF page from stored PostgreSQL provenance."""
    return _reconstruct_stored_pdf(source_path, _load_stored_build(database, source_path))


def _reconstruct_stored_pdf(source_path: Path, build: _StoredBuild) -> tuple[str, list[str]]:
    content, warnings = _reconstruct_all_pages(
        build.page_count,
        lambda page_number: _reconstruct_stored_page(build, page_number),
        source_name=source_path.name,
    )
    if any(not chunk.source_spans for chunk in build.chunks):
        appendix = ["## Text without PDF page alignment"]
        for chunk in build.chunks:
            ends = sorted(
                (span["chunk_start"], span["chunk_end"]) for span in chunk.source_spans
            )
            covered_until = 0
            unaligned = []
            for start, end in [*ends, (len(chunk.chunk_text), len(chunk.chunk_text))]:
                gap = chunk.chunk_text[covered_until:start].strip()
                if gap:
                    unaligned.append(gap)
                covered_until = max(covered_until, end)
            if unaligned:
                appendix.extend([f"### Chunk {chunk.ordinal}", *unaligned])
        content += "\n" + "\n\n".join(appendix) + "\n"
    return content, warnings


def reconstruct_pdf_from_pdf(source_path: Path) -> tuple[str, list[str]]:
    """Reconstruct every physical page directly from Docling output."""
    document = pymupdf.open(source_path)
    try:
        page_count = document.page_count
    finally:
        document.close()
    return _reconstruct_all_pages(
        page_count,
        lambda page_number: reconstruct_page_from_pdf(source_path, page_number),
        source_name=source_path.name,
    )


def _item_ref_number(item_ref: str) -> int:
    match = re.search(r"(\d+)$", item_ref)
    return int(match.group(1)) if match else 2**63 - 1


def _write_reconstruction_without_overwriting(output_path: Path, content: str) -> Path:
    """Keep the latest result at the requested path and one previous result."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    previous_output = output_path.with_name(
        f"{output_path.stem}_prev{output_path.suffix}"
    )
    temporary_output = output_path.with_name(f".{output_path.name}.tmp")
    try:
        temporary_output.write_text(content, encoding="utf-8")
        if output_path.exists():
            os.replace(output_path, previous_output)
        os.replace(temporary_output, output_path)
    finally:
        temporary_output.unlink(missing_ok=True)
    return output_path


def _write_canonical_reconstruction(
    database: Database, source_path: Path, *, staged_version_id: UUID | None = None
) -> tuple[Path, list[str]]:
    build = _load_stored_build(
        database, source_path, ready_only=staged_version_id is None,
        version_id=staged_version_id,
    )
    content, warnings = _reconstruct_stored_pdf(source_path, build)
    outputs_dir = PROJECT_DIR / "outputs"
    output = outputs_dir / RECONSTRUCTED_SUBDIR / (
        f"{source_path.stem}_reconstructed_{os.getpid()}.md"
    )
    relative_path = output.relative_to(outputs_dir).as_posix()
    payload = content.encode("utf-8")
    with database.session.begin() as session:
        version = session.get(DocumentVersion, build.version_id, with_for_update=True)
        if version is None:
            raise LookupError(f"Reconstruction target disappeared: {build.version_id}")
        if staged_version_id is not None:
            if version.status != "PROCESSING" or version.is_active:
                raise RuntimeError(f"Reconstruction target is no longer staged: {build.version_id}")
            review = version.processing_config["manual_review"]
            version.processing_config = {
                **version.processing_config,
                "manual_review": {
                    **review,
                    "markdown_sha256": hashlib.sha256(payload).hexdigest(),
                },
            }
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = None
        try:
            with NamedTemporaryFile(dir=output.parent, delete=False) as temporary_file:
                temporary_output = Path(temporary_file.name)
                temporary_file.write(payload)
            try:
                output.hardlink_to(temporary_output)
            except FileExistsError:
                if (
                    version.reconstructed_markdown_path != relative_path
                    or output.is_symlink()
                    or not output.is_file()
                    or output.read_bytes() != payload
                ):
                    raise FileExistsError(
                        f"Reconstruction path already exists: {output}. "
                        "Retry in a new process to use a different PID."
                    ) from None
        finally:
            if temporary_output is not None:
                temporary_output.unlink(missing_ok=True)
        version.reconstructed_markdown_path = relative_path
    return output, warnings


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reconstruct a whole PDF or one page from stored provenance."
    )
    parser.add_argument("pdf", type=Path, help="PDF path or filename in source_truth.")
    parser.add_argument(
        "page_number", nargs="?", type=int,
        help="Optional physical page number. Omit to reconstruct the entire PDF.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Destination Markdown file.",
    )
    parser.add_argument(
        "--check-font-mappings", action="store_true",
        help="Check PDF font glyph names against ToUnicode before reconstruction.",
    )
    parser.add_argument(
        "--docling-only", action="store_true",
        help="Reconstruct directly from Docling without reading or writing PostgreSQL.",
    )
    parser.add_argument(
        "--debug_parse", action="store_true",
        help="Log formula and neighboring-span geometry to outputs/logs/.",
    )
    args = parser.parse_args()
    if args.page_number is not None and args.page_number < 1:
        parser.error("page_number must be at least 1")

    source_path = args.pdf.expanduser()
    if source_path == Path(source_path.name) and not source_path.is_file():
        source_path = PROJECT_DIR / "source_truth" / source_path
    if source_path.suffix.lower() != ".pdf" or not source_path.is_file():
        parser.error(f"PDF not found: {source_path}")
    if args.debug_parse:
        _configure_debug_parse_logging(source_path)
    if args.check_font_mappings:
        from oqm_verifier.ingest.pdf_text_mapping_check import find_mapping_conflicts

        conflicts = find_mapping_conflicts(source_path)
        if not conflicts:
            print(f"No font mapping conflicts found: file={source_path.name}")
        for conflict in conflicts:
            print(
                f"WARNING: PDF font mapping conflict: page={conflict.page} font={conflict.font} "
                f"code=0x{conflict.code:02X} glyph=/{conflict.glyph_name} "
                f"expected={conflict.expected!r} ToUnicode={conflict.mapped!r}"
            )

    if args.docling_only and args.page_number is None:
        default_output = (
            PROJECT_DIR / "outputs"
            / f"{source_path.stem}_docling_reconstructed.md"
        )
    elif args.docling_only:
        default_output = (
            PROJECT_DIR / "outputs"
            / f"{source_path.stem}_page_{args.page_number}_docling_reconstructed.md"
        )
    elif args.page_number is not None:
        default_output = (
            PROJECT_DIR / "outputs"
            / f"{source_path.stem}_page_{args.page_number}_db_reconstructed.md"
        )
    else:
        default_output = None
    output = args.output or default_output
    if output is not None and output.suffix.lower() != ".md":
        parser.error("output file must use the .md extension")
    if args.output is not None:
        canonical_dir = PROJECT_DIR / "outputs" / RECONSTRUCTED_SUBDIR
        if args.output.resolve().is_relative_to(canonical_dir.resolve()):
            parser.error("outputs/reconstructed is reserved for default whole-PDF database exports")

    if args.docling_only:
        if args.page_number is None:
            reconstructed, warnings = reconstruct_pdf_from_pdf(source_path)
        else:
            reconstructed, warnings = reconstruct_page_from_pdf(source_path, args.page_number)
    else:
        database = Database()
        try:
            if output is None:
                written_output, warnings = _write_canonical_reconstruction(database, source_path)
            elif args.page_number is None:
                reconstructed, warnings = reconstruct_pdf(database, source_path)
            else:
                reconstructed, warnings = reconstruct_page(
                    database, source_path, args.page_number
                )
        finally:
            database.close()

    if output is not None:
        written_output = _write_reconstruction_without_overwriting(output, reconstructed)
    if args.page_number is None:
        print(f"Reconstructed full PDF to {written_output.resolve()}")
    else:
        print(f"Reconstructed page {args.page_number} to {written_output.resolve()}")
    for warning in warnings:
        print(f"WARNING: {warning}")


if __name__ == "__main__":
    main()
