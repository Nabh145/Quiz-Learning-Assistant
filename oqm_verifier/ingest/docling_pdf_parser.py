"""Extract PDF items and preserve their physical-page provenance."""

import argparse
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.pipeline.standard_pdf_pipeline import StandardPdfPipeline
from docling_core.types.doc import ProvenanceItem
from docling_core.types.doc.items.text import ListItem, TextItem
from docling_core.types.doc.labels import DocItemLabel
from oqm_verifier.ingest.ingestion_settings import PARSER_SETTINGS
from oqm_verifier.ingest.formula_crop import GeometryAwareFormulaEnrichment
from oqm_verifier.ingest.pdf_text_mapping_check import PdfBoxedWord, PdfScanResult, scan_pdf


def latex_restore(latex: str) -> str:
    """Clean LaTeX spacing while preserving text groups and recognized symbols."""
    restored, _ = latex_restore_with_spans(latex, ())
    return restored


def _remap_index(index: int, edits: list[tuple[int, int, int]]) -> int:
    shift = 0
    for start, end, replacement_length in edits:
        if index < start:
            break
        if index >= end:
            shift += replacement_length - (end - start)
        elif index > start:
            return start + shift
    return index + shift


def latex_restore_with_spans(
    latex: str, spans: tuple[tuple[int, int], ...] | list[tuple[int, int]]
) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Restore formula text and remap character spans into the restored string."""
    # Keep matching text commands as separate pieces so their spacing is preserved.
    text_groups = re.compile(r"\\(?:text|textrm|textsf|texttt)\s*\{[^{}]*\}")
    rules = (
        (re.compile(r"(\\[A-Za-z]+)\s+(?=\{)"), r"\1"),
        (re.compile(r"(?<!\\)\s+([_^])"), r"\1"),
        (re.compile(r"(?<!\\)([_^])\s+"), r"\1"),
    )

    leading_trim = len(latex) - len(latex.lstrip())
    restored = latex.strip()
    mapped_spans = tuple(
        (
            min(len(restored), max(0, start - leading_trim)),
            min(len(restored), max(0, end - leading_trim)),
        )
        for start, end in spans
    )
    for pattern, replacement in rules:
        protected = [match.span() for match in text_groups.finditer(restored)]
        matches = [
            match for match in pattern.finditer(restored)
            if not any(start <= match.start() < end for start, end in protected)
        ]
        if not matches:
            continue
        edits = [
            (match.start(), match.end(), len(match.expand(replacement)))
            for match in matches
        ]
        pieces: list[str] = []
        cursor = 0
        for match in matches:
            pieces.extend((restored[cursor:match.start()], match.expand(replacement)))
            cursor = match.end()
        pieces.append(restored[cursor:])
        restored = "".join(pieces)
        mapped_spans = tuple(
            (_remap_index(start, edits), _remap_index(end, edits)) for start, end in mapped_spans
        )
    return restored, mapped_spans


@dataclass(frozen=True)
class ExtractedItem:
    item_ref: str
    source_ordinal: int
    kind: DocItemLabel
    text: str
    section_heading: str | None
    provenance: tuple[ProvenanceItem, ...]
    section_ref: str | None = None

    @property
    def page_numbers(self) -> list[int]:
        return sorted({entry.page_no for entry in self.provenance})


@dataclass(frozen=True)
class ExtractedPDF:
    source_path: Path
    page_count: int
    document_name: str
    origin: dict[str, Any] | None
    titles: tuple[ExtractedItem, ...]
    items: tuple[ExtractedItem, ...]

    @property
    def title_candidate(self) -> str | None:
        return next((title.text for title in self.titles if title.text.strip()), None)


def _ordered_box_label_slots(
    latex: str, words: list[PdfBoxedWord]
) -> list[tuple[int, int]]:
    """Match an isolated argument followed by a set of boxed labels."""
    argument, first, *rest = words
    if not (
        argument.before.endswith("(") and argument.after.startswith(")")
        and first.before.endswith("{") and rest[-1].after.startswith("}")
    ):
        return []
    members = [first, *rest]
    if not all(
        left.after.startswith(",") and right.before.endswith(",")
        for left, right in zip(members, members[1:])
    ):
        return []

    # Accept recognition errors within label slots, but require the outer
    # parentheses, set braces, and commas to anchor those slots.
    text = r"\\text\s*\{\s*[A-Za-z]+\s*\}"
    arguments = list(re.finditer(
        rf"\(\s*({text}(?:\s*\\[A-Za-z]+)?)\s*\)", latex
    ))
    sets = list(re.finditer(r"\\\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\\\}", latex))
    if len(arguments) != 1 or len(sets) != 1 or arguments[0].end() >= sets[0].start():
        return []
    group = sets[0]
    fragments = list(re.finditer(r"(?:\\,|[^,])+", group[1]))
    if (
        len(fragments) != len(members)
        or fragments[0].start() != 0
        or fragments[-1].end() != len(group[1])
        or any(
            group[1][left.end():right.start()] != ","
            for left, right in zip(fragments, fragments[1:])
        )
    ):
        return []
    slots = [arguments[0].span(1)]
    for fragment in fragments:
        label = re.fullmatch(
            rf"\s*(\[\s*{text}(?:\s+(?:\\[A-Za-z]+|[A-Za-z]+))*\s*(?:\\,\s*)?\]?)\s*",
            fragment[0],
        )
        if label is None:
            return []
        start = group.start(1) + fragment.start()
        slots.append((start + label.start(1), start + label.end(1)))
    return slots


def _restore_boxed_words(
    latex: str,
    span: tuple[int, int],
    provenance: ProvenanceItem,
    pdf_scan: PdfScanResult,
) -> tuple[str, tuple[int, int]]:
    """Use native PDF text when source geometry identifies every label slot."""
    words = []
    for word in pdf_scan.boxed_words:
        if word.page != provenance.page_no:
            continue
        formula = provenance.bbox.to_top_left_origin(word.page_height)
        left, top, right, bottom = word.bbox
        if formula.l <= left < right <= formula.r and formula.t <= top < bottom <= formula.b:
            words.append(word)
    if len(words) < 2:
        return latex, span

    labels = list(re.finditer(r"\[\s*\\text\s*\{\s*([A-Za-z]+)\s*\}\s*\]", latex))
    distinct = {word.text for word in words}
    if len(distinct) == 1 and len(labels) == len(words) and len({m[1] for m in labels}) == 1:
        slots = [label.span() for label in labels]
    elif len(words) >= 3:
        words.sort(key=lambda word: word.bbox[0])
        if (
            max(word.bbox[1] for word in words) >= min(word.bbox[3] for word in words)
            or any(left.bbox[2] > right.bbox[0] for left, right in zip(words, words[1:]))
        ):
            return latex, span
        explicit = list(re.finditer(
            r"\\boxed\s*\{\s*\\text\s*\{\s*([A-Za-z]+)\s*\}\s*\}", latex
        ))
        if explicit:
            recognized = [match[1].casefold() for match in explicit]
            native = [word.text for word in words]
            if (
                len(recognized) != len(native)
                or latex.count(r"\boxed") != len(explicit)
                or len(set(zip(recognized, native))) != len(set(recognized))
                or len(set(recognized)) != len(distinct)
            ):
                return latex, span
            slots = [match.span() for match in explicit]
        elif len(distinct) == len(words):
            slots = _ordered_box_label_slots(latex, words)
        else:
            slots = []
        if not slots:
            return latex, span
    else:
        return latex, span

    replacements = [r"\boxed{\text{" + word.text + "}}" for word in words]
    edits = [(start, end, len(value)) for (start, end), value in zip(slots, replacements)]
    for (start, end), value in reversed(list(zip(slots, replacements))):
        latex = latex[:start] + value + latex[end:]
    start, end = span
    return latex, (_remap_index(start, edits), _remap_index(end, edits))


def restore_formula_items(
    extracted: ExtractedPDF, *, pdf_scan: PdfScanResult | None = None
) -> ExtractedPDF:
    """Return formula items in their final stored form with aligned provenance."""
    restored_items: list[ExtractedItem] = []
    for item in extracted.items:
        if item.kind != DocItemLabel.FORMULA:
            restored_items.append(item)
            continue

        # Keep only the corrected, restored form in the prepared build; remap its
        # source character ranges to that same final formula string.
        restored_text, spans = latex_restore_with_spans(
            item.text, [entry.charspan for entry in item.provenance]
        )
        if pdf_scan is not None and len(spans) == 1:
            restored_text, span = _restore_boxed_words(
                restored_text, spans[0], item.provenance[0], pdf_scan
            )
            spans = (span,)
        provenance = tuple(
            entry.model_copy(update={"charspan": span})
            for entry, span in zip(item.provenance, spans, strict=True)
        )
        restored_items.append(replace(item, text=restored_text, provenance=provenance))
    return replace(extracted, items=tuple(restored_items))


def _text_with_source_offsets(item: TextItem) -> str:
    """Keep a list marker when Docling's spans still index the original text."""
    if not isinstance(item, ListItem) or not item.marker:
        return item.text

    # Docling can strip the marker from text while leaving orig and prov intact.
    suffix = item.orig.removeprefix(item.marker)
    if suffix == item.orig or suffix == suffix.lstrip() or suffix.lstrip() != item.text:
        return item.text
    spans = [entry.charspan for entry in item.prov]
    prefix_end = len(item.orig) - len(item.text)
    if (
        all(0 <= start < end <= len(item.orig) for start, end in spans)
        and any(start == 0 and end >= prefix_end for start, end in spans)
        and any(end == len(item.orig) for _, end in spans)
    ):
        return item.orig
    return item.text


def extract_pdf(
    converter: DocumentConverter, path: Path, page_number: int | None = None
) -> ExtractedPDF:
    """Extract ordered records, optionally selecting items that touch one page."""
    if page_number is not None and page_number < 1:
        raise ValueError("PDF page numbers start at 1")

    result = converter.convert(path)
    document = result.document
    titles: list[ExtractedItem] = []
    items: list[ExtractedItem] = []
    current_heading = None
    current_section_ref = None
    for ordinal, (item, _) in enumerate(document.iterate_items()):
        if not isinstance(item, TextItem):
            continue
        if item.label == DocItemLabel.SECTION_HEADER:
            current_heading = item.text
            current_section_ref = item.self_ref
            continue
        if item.label not in (
            DocItemLabel.TITLE,
            DocItemLabel.TEXT,
            DocItemLabel.PARAGRAPH,
            DocItemLabel.LIST_ITEM,
            DocItemLabel.FORMULA,
        ):
            continue
        record = ExtractedItem(
            # Docling text is an in-memory input; downstream correction and
            # omission produce the only text representation persisted.
            item_ref=item.self_ref,
            source_ordinal=ordinal,
            kind=item.label,
            text=_text_with_source_offsets(item),
            section_heading=current_heading,
            provenance=tuple(item.prov),
            section_ref=current_section_ref,
        )
        if item.label == DocItemLabel.TITLE:
            titles.append(record)
        elif page_number is None or page_number in record.page_numbers:
            # Keep the full item and all provenance when it crosses pages.
            items.append(record)

    return ExtractedPDF(
        source_path=path,
        page_count=result.input.page_count,
        document_name=document.name,
        origin=document.origin.model_dump(mode="json") if document.origin else None,
        titles=tuple(titles),
        items=tuple(items),
    )


def format_report_entry(item: ExtractedItem, path: Path) -> list[str]:
    """Format one parsed item with its source, heading, and page metadata first."""
    is_formula = item.kind == DocItemLabel.FORMULA
    metadata = {
        "source": str(path),
        "section_heading": item.section_heading,
        "page_numbers": item.page_numbers,
        "content_type": "latex" if is_formula else "text",
    }
    lines = [f"Metadata: {metadata}"]
    if is_formula:
        lines.append(f"Formula (LaTeX candidate): {latex_restore(item.text)}")
        lines.append(f"Raw formula: {item.text}")
    else:
        lines.append(f"Paragraph: {item.text}")
    lines.append("")
    return lines


def format_report(extracted: ExtractedPDF) -> str:
    report = [extracted.source_path.name]
    for title in extracted.titles:
        report.append(f"Title: {title.text!r}")
        report.append(f"Title provenance: {[entry.model_dump() for entry in title.provenance]}")
    for item in extracted.items:
        report.extend(format_report_entry(item, extracted.source_path))
    report.append(f"Title items: {len(extracted.titles)}")
    if extracted.origin:
        report.append(f"Origin: {extracted.origin}")
    report.append(f"Document name: {extracted.document_name}")
    return "\n".join(report) + "\n"


def pdf_parsing(converter: DocumentConverter, path: Path, page_number: int) -> str:
    """Convert the full PDF and return a report for the selected page."""
    return format_report(extract_pdf(converter, path, page_number))


def write_text_report(output_path: Path, report: str) -> None:
    """Write the report to a UTF-8 text file."""
    output_path.write_text(report, encoding="utf-8")


def create_pdf_converter(pdf_scan: PdfScanResult | None = None) -> DocumentConverter:
    """Create the PDF converter, optionally using scanned formula geometry."""
    options = PdfPipelineOptions(
        do_ocr=bool(PARSER_SETTINGS["do_ocr"]),
        do_table_structure=bool(PARSER_SETTINGS["do_table_structure"]),
        do_formula_enrichment=bool(PARSER_SETTINGS["do_formula_enrichment"]),
    )
    pipeline_cls = StandardPdfPipeline
    if pdf_scan is not None:
        class GeometryAwarePdfPipeline(StandardPdfPipeline):
            def __init__(self, pipeline_options: PdfPipelineOptions) -> None:
                self.pdf_scan = pdf_scan
                super().__init__(pipeline_options)

            def _init_models(self) -> None:
                super()._init_models()
                if self.pipeline_options.do_formula_enrichment:
                    self.enrichment_pipe[0] = GeometryAwareFormulaEnrichment(
                        self.enrichment_pipe[0], self.pdf_scan
                    )

        pipeline_cls = GeometryAwarePdfPipeline
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(
                pipeline_options=options,
                pipeline_cls=pipeline_cls,
            )
        }
    )


def main() -> None:
    """Parse arguments, configure Docling, and write a report for each PDF."""
    parser = argparse.ArgumentParser(description="Read each PDF and inspect paragraphs and formulas on one page.")
    parser.add_argument("pdf_paths", nargs="+", type=Path)
    parser.add_argument("--page", type=int, default=1, help="PDF page to display, counting from 1 (default: 1)")
    args = parser.parse_args()
    if args.page < 1:
        parser.error("--page must be at least 1")
    output_paths = [Path(f"{path.stem}.txt") for path in args.pdf_paths]
    resolved_outputs = {path.resolve() for path in output_paths}
    if len(resolved_outputs) != len(output_paths):
        parser.error("PDFs must have distinct output paths")
    if resolved_outputs & {path.resolve() for path in args.pdf_paths}:
        parser.error("an output path would overwrite an input PDF")

    for path, output_path in zip(args.pdf_paths, output_paths, strict=True):
        pdf_scan = scan_pdf(path)
        converter = create_pdf_converter(pdf_scan)
        report = pdf_parsing(converter, path, args.page)
        write_text_report(output_path, report)
        print(report, end="")


if __name__ == "__main__":
    main()
