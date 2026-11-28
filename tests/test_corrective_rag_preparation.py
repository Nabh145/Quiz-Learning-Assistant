"""Regression checks for reviewed omissions in the Corrective RAG source."""

from docling_core.types.doc import BoundingBox, CoordOrigin, ProvenanceItem
from docling_core.types.doc.labels import DocItemLabel

from oqm_verifier.ingest.docling_pdf_parser import ExtractedItem, ExtractedPDF
from oqm_verifier.ingest.ingestion import _omit_table_text
from oqm_verifier.ingest.pdf_text_mapping_check import scan_pdf
from oqm_verifier.paths import PROJECT_DIR


SOURCE = PROJECT_DIR / "source_truth" / "Corrective_RAG.pdf"


def _item(ordinal, page, parts, kind=DocItemLabel.TEXT):
    """Assemble representative Docling-style text and per-fragment bounds."""
    text = " ".join(part for part, _ in parts)
    provenance = []
    start = 0
    for part, box in parts:
        end = start + len(part)
        provenance.append(ProvenanceItem(page_no=page, bbox=box, charspan=(start, end)))
        start = end + 1
    return ExtractedItem(f"#/texts/{ordinal}", ordinal, kind, text, None, tuple(provenance))


def test_page9_omission_leaves_surrounding_prose_and_caption_regions_intact():
    scan = scan_pdf(SOURCE)
    regions = [
        region for region in scan.visual_regions
        if region.page == 9 and region.element_kind == "table"
    ]
    assert len(regions) == 2
    assert sum("layout-clipped text fallback" in region.detector for region in regions) == 1

    values = {
        span.text: BoundingBox.from_tuple(span.bbox, origin=CoordOrigin.TOPLEFT)
        for span in scan.text_spans if span.page == 9 and span.text in {"84.3", "59.8"}
    }
    prose = "A part of accurate retrieval results were deliberately removed."
    figure_caption = "Figure 3: The generation performance of Self-RAG and Self-CRAG."
    table_caption = "Table 5: Comparison results between CRAG and Self-CRAG."

    def page_box(l, t, r, b):
        return BoundingBox(l=l, t=t, r=r, b=b, coord_origin=CoordOrigin.TOPLEFT)

    extracted = ExtractedPDF(SOURCE, 16, SOURCE.name, None, (), (
        _item(1, 9, [("84.3", values["84.3"])]),
        _item(2, 9, [(figure_caption, page_box(305, 220, 508, 275))], DocItemLabel.CAPTION),
        _item(3, 9, [
            ("59.8", values["59.8"]),
            (prose, page_box(305, 447, 510, 459)),
        ]),
        _item(4, 9, [(table_caption, page_box(305, 398, 510, 431))], DocItemLabel.CAPTION),
    ))

    prepared, elements = _omit_table_text(extracted, regions, [])

    assert len(elements) == 2
    assert all(element.content_status == "omitted" for element in elements)
    assert [item.text.strip() for item in prepared.items] == [figure_caption, prose, table_caption]
    retained_prose = prepared.items[1]
    start, end = retained_prose.provenance[0].charspan
    assert retained_prose.text[start:end] == prose
