"""Test that source-backed symbol correction preserves genuine arrows."""

from pathlib import Path

from docling_core.types.doc import BoundingBox, CoordOrigin, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel

from oqm_verifier.ingest.docling_pdf_parser import ExtractedItem, ExtractedPDF
from oqm_verifier.ingest.pdf_text_mapping_check import PdfGlyph
from oqm_verifier.ingest.source_text_corrections import apply_source_text_corrections


def test_corrects_only_spans_with_complete_agreeing_glyph_evidence():
    texts = ["t↓S, ↔1", "x↓y", "u↓v↓w"]
    glyphs = [
        PdfGlyph(1, 100, (10, 10), "↓", "∈"),
        PdfGlyph(1, 100, (20, 10), "↔", "−"),
        PdfGlyph(1, 100, (10, 30), "↓", "↓"),
        PdfGlyph(1, 100, (10, 50), "↓", "∈"),
        PdfGlyph(1, 100, (20, 50), "↓", "↓"),
    ]
    items = tuple(
        ExtractedItem(
            f"#/texts/{i}", i, DocItemLabel.TEXT, text, None,
            (ProvenanceItem(
                page_no=1, charspan=(0, len(text)),
                bbox=BoundingBox(l=0, t=y - 5, r=50, b=y + 5, coord_origin=CoordOrigin.TOPLEFT),
            ),),
        )
        for i, (text, y) in enumerate(zip(texts, (10, 30, 50), strict=True))
    )
    extracted = ExtractedPDF(Path("sample.pdf"), 1, "sample", None, (), items)
    corrected, info = apply_source_text_corrections(extracted, bytes(32), symbol_glyphs=glyphs)
    assert [item.text for item in corrected.items] == ["t∈S, −1", *texts[1:]]
    assert [item.provenance for item in corrected.items] == [item.provenance for item in items]
    assert info.replacement_count == 2
