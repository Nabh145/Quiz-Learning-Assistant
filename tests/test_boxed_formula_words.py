"""Verify that repeated formula labels require agreeing native PDF words."""

from pathlib import Path

import pymupdf
from docling_core.types.doc import BoundingBox, CoordOrigin, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel

from oqm_verifier.ingest.docling_pdf_parser import (
    ExtractedItem,
    ExtractedPDF,
    restore_formula_items,
)
from oqm_verifier.ingest.pdf_text_mapping_check import scan_pdf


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
