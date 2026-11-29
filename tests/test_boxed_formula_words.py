"""Verify that repeated formula labels require agreeing native PDF words."""

from pathlib import Path

import pymupdf
from docling_core.types.doc import BoundingBox, CoordOrigin, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel

from oqm_verifier.ingest.docling_pdf_parser import (
    ExtractedItem,
    ExtractedPDF,
    restore_formula_items,
    _restore_boxed_words,
)
from oqm_verifier.ingest.pdf_text_mapping_check import PdfBoxedWord, PdfScanResult, scan_pdf


def test_restore_requires_matching_vector_boxes_for_repeated_formula_labels(tmp_path):
    source = tmp_path / "boxes.pdf"
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        for left, word in ((30, "Native"), (110, "Native"), (200, "Other")):
            page.draw_rect((left, 30, left + 55, 48))
            page.insert_text((left + 3, 43), word, fontsize=10)
        pdf.save(source)

    original = r"f([\text{Guess}]) + [\text{Guess}]"

    def formula(right):
        return ExtractedItem(
            item_ref=f"#/texts/{right}",
            source_ordinal=right,
            kind=DocItemLabel.FORMULA,
            text=original,
            section_heading=None,
            provenance=(ProvenanceItem(
                page_no=1, charspan=(0, len(original)),
                bbox=BoundingBox(l=20, t=25, r=right, b=55, coord_origin=CoordOrigin.TOPLEFT),
            ),),
        )

    matching, ambiguous = formula(175), formula(270)
    extracted = ExtractedPDF(Path(source), 1, source.name, None, (), (matching, ambiguous))
    corrected, untouched = restore_formula_items(extracted, pdf_scan=scan_pdf(source)).items
    assert corrected.text == r"f(\boxed{\text{Native}}) + \boxed{\text{Native}}"
    assert corrected.provenance[0].charspan == (0, len(corrected.text))
    assert untouched == ambiguous


def test_distinct_boxed_labels_require_order_and_matching_delimiters():
    words = [
        PdfBoxedWord(1, 100, (80, 30, 90, 40), "Beta", ",", "}"),
        PdfBoxedWord(1, 100, (20, 30, 30, 40), "Parameter", "(", ")"),
        PdfBoxedWord(1, 100, (65, 30, 75, 40), "Alpha", "{", ","),
    ]
    original = r"F(\text{wrong} \gamma) = \sum_{i} w_i, A = \{ [\text{a} \Re l, [\text{b} \Usub B ] \}"
    expected = (
        r"F(\boxed{\text{Parameter}}) = \sum_{i} w_i, A = "
        r"\{ \boxed{\text{Alpha}}, \boxed{\text{Beta}} \}"
    )
    span = (0, len(original))
    entry = ProvenanceItem(
        page_no=1, charspan=span,
        bbox=BoundingBox(l=0, t=25, r=100, b=45, coord_origin=CoordOrigin.TOPLEFT),
    )
    scan = PdfScanResult([], [], [], boxed_words=words)
    assert _restore_boxed_words(original, span, entry, scan) == (expected, (0, len(expected)))
    ambiguous = original.replace("l, [", "l,, [")
    assert _restore_boxed_words(ambiguous, span, entry, scan) == (ambiguous, span)
    scan.boxed_words[0] = PdfBoxedWord(1, 100, (80, 30, 90, 40), "Beta", "", "}")
    assert _restore_boxed_words(original, span, entry, scan) == (original, span)


def test_explicit_boxes_keep_math_and_allow_distinct_and_repeated_labels():
    words = [
        PdfBoxedWord(1, 100, (20, 30, 30, 40), "LABELA"),
        PdfBoxedWord(1, 100, (65, 30, 75, 40), "LABELB"),
        PdfBoxedWord(1, 100, (80, 30, 90, 40), "LABELB"),
    ]
    original = r"s(\boxed{\text{Laba}}) = \frac{\boxed{\text{Labb}}}{D} + \frac{\boxed{\text{Labb}}}{D}"
    expected = r"s(\boxed{\text{LABELA}}) = \frac{\boxed{\text{LABELB}}}{D} + \frac{\boxed{\text{LABELB}}}{D}"
    span = (0, len(original))
    entry = ProvenanceItem(
        page_no=1, charspan=span,
        bbox=BoundingBox(l=0, t=25, r=100, b=45, coord_origin=CoordOrigin.TOPLEFT),
    )
    scan = PdfScanResult([], [], [], boxed_words=words)
    assert _restore_boxed_words(original, span, entry, scan) == (expected, (0, len(expected)))
    ambiguous = original.replace("Laba", "Labb")
    assert _restore_boxed_words(ambiguous, span, entry, scan) == (ambiguous, span)
