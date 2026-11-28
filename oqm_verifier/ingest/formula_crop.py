"""Apply per-formula Docling crops constrained by PyMuPDF text geometry."""

from __future__ import annotations

import logging
from typing import Any

from docling.datamodel.base_models import ItemAndImageEnrichmentElement
from docling_core.types.doc import BoundingBox, CoordOrigin
from docling_core.types.doc.items.text import TextItem
from docling_core.types.doc.labels import DocItemLabel

from oqm_verifier.ingest.pdf_text_mapping_check import PdfScanResult, PdfTextSpan

logger = logging.getLogger(__name__)

MAX_FORMULA_PADDING_FRACTION = 0.18
FORMULA_TEXT_CLEARANCE_PT = 1.0


class GeometryAwareFormulaEnrichment:
    """Wrap Docling formula enrichment with geometry-aware image crops."""

    def __init__(self, delegate: Any, scan: PdfScanResult) -> None:
        self._delegate = delegate
        self._scan = scan

    def __getattr__(self, name: str) -> Any:
        return getattr(self._delegate, name)

    def is_processable(self, doc: Any, element: Any) -> bool:
        return self._delegate.is_processable(doc, element)

    def prepare_element(self, conv_res: Any, element: Any) -> Any:
        if (
            not isinstance(element, TextItem)
            or element.label != DocItemLabel.FORMULA
            or not self._delegate.is_processable(conv_res.document, element)
        ):
            return self._delegate.prepare_element(conv_res, element)

        if not element.prov:
            warning = f"{element.self_ref}: formula has no source box for adaptive cropping."
            self._record_warning(warning)
            return None

        provenance = element.prov[0]
        page_number = provenance.page_no
        page = next(
            (candidate for candidate in conv_res.pages if candidate.page_no == page_number),
            None,
        )
        if page is None or page.size is None:
            warning = f"{element.self_ref}: formula page geometry is unavailable."
            self._record_warning(warning)
            return None

        formula_box = provenance.bbox.to_top_left_origin(page.size.height)
        neighboring_spans = self._neighboring_text_spans(
            conv_res.document, page_number, page.size.height
        )
        crop_box, overlaps_text = self._formula_crop_box(
            formula_box, neighboring_spans, page.size.width, page.size.height
        )
        self._log_crop_geometry(
            element, page_number, formula_box, crop_box, neighboring_spans
        )
        if overlaps_text:
            warning = (
                f"{element.self_ref} page {page_number}: formula bounds overlap nearby "
                "text; crop edges were constrained by prose where possible; review the result."
            )
            self._record_warning(warning)

        image = page.get_image(
            scale=self._delegate.images_scale,
            cropbox=crop_box,
        )
        if image is None:
            warning = f"{element.self_ref}: Docling could not render the formula crop."
            self._record_warning(warning)
            return None
        return ItemAndImageEnrichmentElement(item=element, image=image)

    def __call__(self, doc: Any, element_batch: Any) -> Any:
        return self._delegate(doc, element_batch)

    def _record_warning(self, warning: str) -> None:
        if warning not in self._scan.formula_crop_warnings:
            self._scan.formula_crop_warnings.append(warning)
            logger.warning("Formula crop review: %s", warning)

    @staticmethod
    def _log_crop_geometry(
        element: TextItem,
        page_number: int,
        formula_box: BoundingBox,
        crop_box: BoundingBox,
        text_spans: list[PdfTextSpan],
    ) -> None:
        """Log formula and nearby span bounds without retaining their text."""
        if not logger.isEnabledFor(logging.DEBUG):
            return

        formula_bounds = (formula_box.l, formula_box.t, formula_box.r, formula_box.b)
        crop_bounds = (crop_box.l, crop_box.t, crop_box.r, crop_box.b)
        padding = (
            formula_box.l - crop_box.l,
            formula_box.t - crop_box.t,
            crop_box.r - formula_box.r,
            crop_box.b - formula_box.b,
        )
        logger.debug(
            "Formula crop geometry: item=%s page=%d formula_bbox_pt=%s "
            "crop_bbox_pt=%s padding_ltrb_pt=(%.2f, %.2f, %.2f, %.2f)",
            element.self_ref,
            page_number,
            tuple(round(value, 2) for value in formula_bounds),
            tuple(round(value, 2) for value in crop_bounds),
            *padding,
        )

        nearby: list[tuple[str, float, PdfTextSpan]] = []
        overlapping: list[tuple[PdfTextSpan, float, float]] = []
        for span in text_spans:
            span_left, span_top, span_right, span_bottom = span.bbox
            if span_right <= formula_box.l or span_left >= formula_box.r:
                continue
            if span_top < formula_box.t:
                nearby.append(("above", formula_box.t - span_bottom, span))
            if span_bottom > formula_box.b:
                nearby.append(("below", span_top - formula_box.b, span))

            overlap_width = max(
                0.0, min(formula_box.r, span_right) - max(formula_box.l, span_left)
            )
            overlap_height = max(
                0.0, min(formula_box.b, span_bottom) - max(formula_box.t, span_top)
            )
            if overlap_width and overlap_height:
                overlapping.append((span, overlap_width, overlap_height))

        for side in ("above", "below"):
            side_spans = sorted(
                (entry for entry in nearby if entry[0] == side),
                key=lambda entry: abs(entry[1]),
            )[:3]
            if not side_spans:
                logger.debug(
                    "Formula neighboring spans: item=%s page=%d side=%s none",
                    element.self_ref, page_number, side,
                )
            for _, signed_gap, span in side_spans:
                logger.debug(
                    "Formula neighboring span: item=%s page=%d side=%s "
                    "span=%s bbox_pt=%s signed_gap_pt=%.2f text_chars=%d",
                    element.self_ref,
                    page_number,
                    side,
                    span.source_ref,
                    tuple(round(value, 2) for value in span.bbox),
                    signed_gap,
                    len(span.text),
                )

        logger.debug(
            "Formula overlapping spans: item=%s page=%d count=%d",
            element.self_ref, page_number, len(overlapping),
        )
        for span, overlap_width, overlap_height in overlapping:
            logger.debug(
                "Formula overlapping span: item=%s page=%d span=%s bbox_pt=%s "
                "intersection_pt=(%.2f, %.2f) text_chars=%d",
                element.self_ref,
                page_number,
                span.source_ref,
                tuple(round(value, 2) for value in span.bbox),
                overlap_width,
                overlap_height,
                len(span.text),
            )

    def _neighboring_text_spans(
        self, doc: Any, page_number: int, page_height: float
    ) -> list[PdfTextSpan]:
        prose_boxes: list[tuple[float, float, float, float]] = []
        for item, _ in doc.iterate_items():
            if not isinstance(item, TextItem) or item.label == DocItemLabel.FORMULA:
                continue
            for provenance in item.prov:
                if provenance.page_no != page_number:
                    continue
                box = provenance.bbox.to_top_left_origin(page_height)
                prose_boxes.append((box.l, box.t, box.r, box.b))

        selected: list[PdfTextSpan] = []
        for span in self._scan.text_spans:
            if span.page != page_number:
                continue
            left, top, right, bottom = span.bbox
            center_x = (left + right) / 2
            center_y = (top + bottom) / 2
            if any(
                box_left <= center_x <= box_right
                and box_top <= center_y <= box_bottom
                for box_left, box_top, box_right, box_bottom in prose_boxes
            ):
                selected.append(span)
        return selected

    @staticmethod
    def _formula_crop_box(
        formula_box: BoundingBox,
        text_spans: list[PdfTextSpan],
        page_width: float,
        page_height: float,
    ) -> tuple[BoundingBox, bool]:
        left, top, right, bottom = (
            formula_box.l, formula_box.t, formula_box.r, formula_box.b
        )
        side_gaps: dict[str, float] = {
            "left": float("inf"),
            "top": float("inf"),
            "right": float("inf"),
            "bottom": float("inf"),
        }
        overlaps_text = False

        for span in text_spans:
            span_left, span_top, span_right, span_bottom = span.bbox
            horizontal_overlap = span_right > left and span_left < right
            vertical_overlap = span_bottom > top and span_top < bottom
            if horizontal_overlap and vertical_overlap:
                overlaps_text = True
                continue
            if horizontal_overlap and span_bottom <= top:
                side_gaps["top"] = min(side_gaps["top"], top - span_bottom)
            if horizontal_overlap and span_top >= bottom:
                side_gaps["bottom"] = min(side_gaps["bottom"], span_top - bottom)
            if vertical_overlap and span_right <= left:
                side_gaps["left"] = min(side_gaps["left"], left - span_right)
            if vertical_overlap and span_left >= right:
                side_gaps["right"] = min(side_gaps["right"], span_left - right)

        if overlaps_text:
            padding = {side: 0.0 for side in side_gaps}
            crop_bottom = bottom
            formula_center_y = (top + bottom) / 2
            for span in text_spans:
                span_left, span_top, span_right, span_bottom = span.bbox
                horizontal_overlap = span_right > left and span_left < right
                vertical_overlap = span_bottom > top and span_top < bottom
                if not horizontal_overlap or not vertical_overlap:
                    continue
                span_center_y = (span_top + span_bottom) / 2
                if span_center_y > formula_center_y:
                    crop_bottom = min(
                        crop_bottom, span_top - FORMULA_TEXT_CLEARANCE_PT
                    )
            if top >= crop_bottom:
                crop_bottom = bottom
            crop_top = top
        else:
            width = right - left
            height = bottom - top
            padding = {}
            for side, gap in side_gaps.items():
                dimension = width if side in ("left", "right") else height
                maximum = MAX_FORMULA_PADDING_FRACTION * dimension
                available = (
                    maximum
                    if gap == float("inf")
                    else max(0.0, gap - FORMULA_TEXT_CLEARANCE_PT)
                )
                padding[side] = min(maximum, available)
            crop_top = top - padding["top"]
            crop_bottom = bottom + padding["bottom"]

        return BoundingBox(
            l=max(0.0, left - padding["left"]),
            t=max(0.0, crop_top),
            r=min(page_width, right + padding["right"]),
            b=min(page_height, crop_bottom),
            coord_origin=CoordOrigin.TOPLEFT,
        ), overlaps_text
