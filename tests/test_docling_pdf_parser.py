"""Check how Docling list-item text is aligned to PDF provenance."""

from pathlib import Path
from types import SimpleNamespace

from docling_core.types.doc import BoundingBox, ProvenanceItem
from docling_core.types.doc.items.text import ListItem

from oqm_verifier.ingest.docling_pdf_parser import extract_pdf


def test_extract_pdf_keeps_list_markers_only_with_original_text_offsets():
    def make_item(i, marker, body, original, spans):
        return ListItem(
            self_ref=f"#/texts/{i}", marker=marker, enumerated=True,
            text=body, orig=original,
            prov=[
                ProvenanceItem(
                    page_no=page, charspan=span,
                    bbox=BoundingBox(l=10, t=40, r=90, b=20),
                )
                for page, span in spans
            ],
        )

    full_text = "7. Multi-page item"
    marker_spans = [(1, (0, 8)), (2, (8, len(full_text)))]
    fixtures = [
        make_item(0, "7.", "Multi-page item", full_text, marker_spans),
        make_item(1, "8.", "Body offsets", "8. Body offsets", [(1, (0, 12))]),
        make_item(2, "9.", "Edited body", "9. Original body", [(1, (0, 16))]),
    ]
    document = SimpleNamespace(
        iterate_items=lambda: iter((item, 0) for item in fixtures),
        name="sample",
        origin=None,
    )
    converter = SimpleNamespace(convert=lambda _: SimpleNamespace(
        document=document, input=SimpleNamespace(page_count=2),
    ))

    extracted = extract_pdf(converter, Path("sample.pdf"))
    assert [item.text for item in extracted.items] == [full_text, "Body offsets", "Edited body"]
    assert [(entry.page_no, entry.charspan) for entry in extracted.items[0].provenance] == marker_spans
    assert "".join(full_text[start:end] for _, (start, end) in marker_spans) == full_text
    assert extract_pdf(converter, Path("sample.pdf"), page_number=2).items == extracted.items[:1]
