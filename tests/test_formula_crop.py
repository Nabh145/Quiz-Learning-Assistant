"""Check that top-edge trimming is limited to isolated preceding ink."""

from PIL import Image, ImageDraw
from docling_core.types.doc import BoundingBox, CoordOrigin

from oqm_verifier.ingest.formula_crop import GeometryAwareFormulaEnrichment


def test_visible_ink_trim_requires_geometry_and_clear_boundary():
    def box(top, bottom):
        return BoundingBox(l=10, t=top, r=110, b=bottom, coord_origin=CoordOrigin.TOPLEFT)

    formula, crop = box(20, 60), box(10, 60)
    earlier = [(16, 5, 104, 22)]
    image = Image.new("RGB", (100, 50), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((10, 0, 90, 5), fill="black")
    draw.rectangle((20, 17, 80, 36), fill="black")
    draw.rectangle((43, 38, 50, 43), fill="black")
    trim = GeometryAwareFormulaEnrichment._trim_top_ink

    result, rows, ambiguous = trim(image, formula, crop, earlier)
    assert (rows, ambiguous) == (10, False)
    assert result.tobytes() == image.crop((0, 10, 100, 50)).tobytes()

    assert trim(image, formula, crop, []) == (image, 0, False)
    assert trim(image, formula, crop, [(40, 5, 60, 22)]) == (image, 0, True)
    draw.line((50, 5, 50, 18), fill="black")
    assert trim(image, formula, crop, earlier) == (image, 0, True)


def test_parallel_fraction_denominators_require_centered_tokens_and_numerators():
    from oqm_verifier.ingest.pdf_text_mapping_check import PdfHorizontalRule, PdfScanResult, PdfTextSpan

    formula = BoundingBox(l=10, t=15, r=100, b=39, coord_origin=CoordOrigin.TOPLEFT)
    spans = [
        PdfTextSpan("numerator-a", 1, (26, 18, 35, 24), "alpha"),
        PdfTextSpan("numerator-b", 1, (65, 18, 74, 24), "beta"),
        PdfTextSpan("denominator-a", 1, (28, 27, 32, 34), "A"),
        PdfTextSpan("denominator-b", 1, (68, 27, 72, 34), "B"),
        PdfTextSpan("prose", 1, (23, 35, 96, 43), "following prose"),
    ]
    scan = PdfScanResult([], [], spans, horizontal_rules=[
        PdfHorizontalRule(1, 20, 40, 25),
        PdfHorizontalRule(1, 60, 80, 25),
    ])
    cropper = GeometryAwareFormulaEnrichment(None, scan)
    assert cropper._parallel_fraction_denominators(formula, 1) == {
        "denominator-a", "denominator-b",
    }
    scan.text_spans.pop(1)
    assert cropper._parallel_fraction_denominators(formula, 1) == set()
