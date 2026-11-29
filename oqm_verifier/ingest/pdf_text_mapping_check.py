"""Find conflicts between PDF font glyph names and their ToUnicode mappings."""

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Literal, TypeAlias
import unicodedata
from importlib.metadata import version

import pymupdf


ConflictKey: TypeAlias = tuple[int, int, str, str]
TABLE_HEADER_PADDING_PT = 22.0


@dataclass(frozen=True)
class MappingConflict:
    page: int
    font: str
    code: int
    glyph_name: str
    expected: str
    mapped: str


@dataclass(frozen=True)
class PdfVisualRegion:
    """A non-text PDF element found by the no-model PyMuPDF scan."""

    source_item_ref: str
    element_kind: Literal["table", "image"]
    page: int
    bbox: tuple[float, float, float, float]
    page_height: float
    detector: str


@dataclass(frozen=True)
class PdfTextSpan:
    """One PyMuPDF text span and its top-left-origin page geometry."""

    source_ref: str
    page: int
    bbox: tuple[float, float, float, float]
    text: str


@dataclass(frozen=True)
class PdfBoxedWord:
    """A single native PDF word enclosed by a stroked rectangle."""

    page: int
    page_height: float
    bbox: tuple[float, float, float, float]
    text: str
    before: str = ""
    after: str = ""


@dataclass(frozen=True)
class PdfGlyph:
    """A rendered character and its verified native equivalent, if available."""

    page: int
    page_height: float
    origin: tuple[float, float]
    mapped: str
    expected: str


@dataclass(frozen=True)
class PdfHorizontalRule:
    page: int
    left: float
    right: float
    y: float


@dataclass
class PdfScanResult:
    """Geometry and font findings gathered in one PyMuPDF page pass."""

    mapping_conflicts: list[MappingConflict]
    visual_regions: list[PdfVisualRegion]
    text_spans: list[PdfTextSpan]
    formula_crop_warnings: list[str] = field(default_factory=list)
    boxed_words: list[PdfBoxedWord] = field(default_factory=list)
    symbol_glyphs: list[PdfGlyph] = field(default_factory=list)
    horizontal_rules: list[PdfHorizontalRule] = field(default_factory=list)


def _encoding_differences(font_object_text: str) -> dict[int, str]:
    # Capture the PDF font's Differences array, which assigns character codes to glyph names.
    match = re.search(r"/Differences\s*\[([^]]*)\]", font_object_text, flags=re.DOTALL)
    if not match:
        return {}

    result: dict[int, str] = {}
    current_code: int | None = None
    tokens = re.findall(r"/[^\s\[\]]+|-?\d+", match.group(1))
    for token in tokens:
        if token.startswith("/"):
            if current_code is not None:
                result[current_code] = token[1:]
                current_code += 1
        else:
            current_code = int(token)
    return result


def _to_unicode_map(cmap: bytes | None) -> dict[int, str]:
    if not cmap:
        return {}
    source = cmap.decode("latin-1", errors="replace")
    result: dict[int, str] = {}

    for block in re.findall(r"\d+\s+beginbfchar(.*?)endbfchar", source, re.DOTALL):
        for code_hex, unicode_hex in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            result[int(code_hex, 16)] = bytes.fromhex(unicode_hex).decode("utf-16-be", errors="replace")

    for block in re.findall(r"\d+\s+beginbfrange(.*?)endbfrange", source, re.DOTALL):
        for start_hex, end_hex, destination_hex in re.findall(
            r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block
        ):
            start, end, destination = (
                int(start_hex, 16), int(end_hex, 16), int(destination_hex, 16)
            )
            width = len(destination_hex)
            for offset, code in enumerate(range(start, end + 1)):
                unicode_hex = f"{destination + offset:0{width}X}"
                result[code] = bytes.fromhex(unicode_hex).decode("utf-16-be", errors="replace")
    return result


def _glyph_name_unicode(name: str) -> str | None:
    """Resolve known Greek and mathematical glyph names without guessing."""
    name = name.split(".", 1)[0]
    named_symbols = {
        "approxequal": "≈",
        "element": "∈",
        "latticetop": "⊤",
        "minus": "−",
        "parenleftbig": "(",
        "parenrightbig": ")",
        "prime": "′",
        "productdisplay": "∏",
        "proportional": "∝",
        "similar": "∼",
        "star": "*",
        "summationdisplay": "∑",
        "summationtext": "∑",
    }
    if name in named_symbols:
        return named_symbols[name]

    greek_names = {
        "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta",
        "iota", "kappa", "lambda", "mu", "nu", "xi", "omicron", "pi", "rho",
        "sigma", "tau", "upsilon", "phi", "chi", "psi", "omega",
    }
    lower_name = name.lower()
    if lower_name in greek_names:
        prefix = "GREEK CAPITAL LETTER" if name[0].isupper() else "GREEK SMALL LETTER"
        try:
            return unicodedata.lookup(f"{prefix} {lower_name.upper()}")
        except KeyError:
            return None
    if len(name) == 1 and name.isascii():
        return name
    return None


def _table_regions(page: pymupdf.Page) -> list[tuple[pymupdf.Rect, str]]:
    """Keep primary detections and confirm missed layout boxes using aligned text."""
    primary = [pymupdf.Rect(table.bbox) for table in page.find_tables().tables]
    regions = [
        (
            pymupdf.Rect(box.x0, max(page.rect.y0, box.y0 - TABLE_HEADER_PADDING_PT),
                         box.x1, box.y1),
            f"Page.find_tables (top padding {TABLE_HEADER_PADDING_PT:g} pt)",
        )
        for box in primary
    ]
    layout_tables = [
        pymupdf.Rect(entry[:4])
        for entry in (getattr(page, "layout_information", None) or [])
        if entry[-1] == "table"
    ]
    for box in layout_tables:
        area = box.get_area()
        if not area or any((box & found).get_area() / area >= 0.6 for found in primary):
            continue
        finder = page.find_tables(clip=box, strategy="text", use_layout=False)
        for table in finder.tables:
            if table.row_count < 2 or table.col_count < 2:
                continue
            populated_rows = sum(
                sum(bool(cell and cell.strip()) for cell in row) >= 2
                for row in table.extract()
            )
            if populated_rows >= 2:
                # The layout box includes merged headers the text grid can miss.
                # Keep it unpadded so nearby captions and prose stay outside.
                regions.append((box, "Page.find_tables (layout-clipped text fallback)"))
                primary.append(box)
                break
    return regions


def _boxed_words(
    page: pymupdf.Page, page_number: int, drawings: list[dict] | None = None
) -> list[PdfBoxedWord]:
    """Read native words and nearby delimiters around explicit vector rectangles."""
    words = []
    seen = set()
    for drawing in page.get_drawings() if drawings is None else drawings:
        if drawing["type"] != "s" or len(drawing["items"]) != 1:
            continue
        # The first drawing command identifies a rectangle primitive.
        command, *_ = drawing["items"][0]
        if command != "re":
            continue
        box = drawing["rect"]
        bounds = tuple(box)
        if bounds in seen:
            continue
        seen.add(bounds)
        text = page.get_textbox(box).strip()
        if not re.fullmatch(r"[A-Za-z]+", text):
            continue
        width = box.height
        top, bottom = box.y0 - width / 3, box.y1 + width / 3
        before = page.get_textbox(pymupdf.Rect(box.x0 - width, top, box.x0, bottom)).strip()
        after = page.get_textbox(pymupdf.Rect(box.x1, top, box.x1 + width, bottom)).strip()
        words.append(PdfBoxedWord(page_number, page.rect.height, bounds, text, before, after))
    return words


def _verified_symbol_glyphs(
    page: pymupdf.Page, page_number: int, conflicts: list[MappingConflict]
) -> list[PdfGlyph]:
    """Confirm a suspect mapping against every embedded font with the trace name."""
    candidates = {}
    for conflict in conflicts:
        if conflict.expected in {"∈", "−"} and conflict.mapped in {"↓", "↔"}:
            key = (conflict.font.split("+")[-1], conflict.mapped)
            candidates.setdefault(key, set()).add(conflict.expected)
    if not candidates or page.rotation:
        return []

    fonts = {}
    for xref, _, _, name, *_ in page.get_fonts(full=True):
        family = name.split("+")[-1]
        if not any(key[0] == family for key in candidates):
            continue
        try:
            buffer = page.parent.extract_font(xref)[3]
            font = pymupdf.Font(fontbuffer=buffer) if buffer else None
        except (RuntimeError, ValueError):
            font = None
        fonts.setdefault(family, []).append(font)

    result = []
    watched = {ord(mapped) for _, mapped in candidates}
    for trace in page.get_texttrace():
        family = trace["font"].split("+")[-1]
        for code, glyph_id, origin, _ in trace["chars"]:
            if code not in watched:
                continue
            mapped = chr(code)
            expected = mapped
            choices = candidates.get((family, mapped), ())
            embedded = fonts.get(family, ())
            if len(choices) == 1 and embedded and glyph_id > 0:
                symbol = next(iter(choices))
                if all(
                    font is not None
                    and font.has_glyph(ord(symbol), fallback=False) == glyph_id
                    and font.has_glyph(code, fallback=False) != glyph_id
                    for font in embedded
                ):
                    expected = symbol
            result.append(PdfGlyph(page_number, page.rect.height, origin, mapped, expected))
    return result


def scan_pdf(pdf_path: Path) -> PdfScanResult:
    """Scan font mappings, visual regions, and text spans in one PDF pass."""
    document = pymupdf.open(pdf_path)
    conflicts: list[MappingConflict] = []
    regions: list[PdfVisualRegion] = []
    text_spans: list[PdfTextSpan] = []
    boxed_words: list[PdfBoxedWord] = []
    seen: set[ConflictKey] = set()
    symbol_glyphs: list[PdfGlyph] = []
    horizontal_rules: list[PdfHorizontalRule] = []
    try:
        for page_index in range(document.page_count):
            page = document[page_index]
            # Preserve line/span boxes so formula crops can avoid nearby prose.
            text_dict = page.get_text("dict")
            for block_index, block in enumerate(text_dict.get("blocks", [])):
                for line_index, line in enumerate(block.get("lines", [])):
                    for span_index, span in enumerate(line.get("spans", [])):
                        span_text = str(span.get("text", "")).strip()
                        bbox_values = span.get("bbox")
                        if not span_text or bbox_values is None:
                            continue
                        # PyMuPDF span bbox coordinates are x0, y0, x1, y1 (top-left origin).
                        x0, y0, x1, y1 = (float(value) for value in bbox_values)
                        text_spans.append(PdfTextSpan(
                            source_ref=(
                                f"pymupdf:page:{page_index + 1}:"
                                f"block:{block_index}:line:{line_index}:span:{span_index}"
                            ),
                            page=page_index + 1,
                            bbox=(x0, y0, x1, y1),
                            text=span_text,
                        ))
            drawings = page.get_drawings()
            boxed_words.extend(_boxed_words(page, page_index + 1, drawings))
            for drawing in drawings:
                commands = drawing["items"]
                if drawing["type"] == "s" and len(commands) == 1 and commands[0][0] == "l":
                    # A line command supplies its two PDF points.
                    _, first, last = commands[0]
                    if first.y == last.y and first.x != last.x:
                        horizontal_rules.append(PdfHorizontalRule(
                            page_index + 1, min(first.x, last.x), max(first.x, last.x), first.y
                        ))
            page_conflicts: list[MappingConflict] = []
            for font_info in page.get_fonts(full=True):
                # font_xref locates the PDF font object; basefont is its reportable font name.
                font_xref, _, _, basefont, _, _, _ = font_info
                font_object_text = document.xref_object(font_xref)
                differences = _encoding_differences(font_object_text)
                if not differences:
                    continue

                _, to_unicode_ref = document.xref_get_key(font_xref, "ToUnicode")
                match = re.match(r"(\d+)\s+\d+\s+R", to_unicode_ref or "")
                cmap = document.xref_stream(int(match.group(1))) if match else None
                unicode_map = _to_unicode_map(cmap)
                for code, glyph_name in differences.items():
                    expected = _glyph_name_unicode(glyph_name)
                    mapped = unicode_map.get(code)
                    if expected is None or mapped is None or expected == mapped:
                        continue
                    key = (page_index + 1, code, glyph_name, mapped)
                    if key in seen:
                        continue
                    seen.add(key)
                    page_conflicts.append(
                        MappingConflict(page_index + 1, basefont, code, glyph_name, expected, mapped)
                    )
            conflicts.extend(page_conflicts)
            symbol_glyphs.extend(_verified_symbol_glyphs(page, page_index + 1, page_conflicts))
            for region_index, (box, detector) in enumerate(_table_regions(page), start=1):
                regions.append(PdfVisualRegion(
                    source_item_ref=f"pymupdf:page:{page_index + 1}:table:{region_index}",
                    element_kind="table",
                    page=page_index + 1,
                    bbox=tuple(box),
                    page_height=float(page.rect.height),
                    detector=detector,
                ))
            for image_index, image in enumerate(page.get_image_info(xrefs=True), start=1):
                x0, y0, x1, y1 = image["bbox"]
                regions.append(PdfVisualRegion(
                    source_item_ref=f"pymupdf:page:{page_index + 1}:image:{image_index}",
                    element_kind="image",
                    page=page_index + 1,
                    bbox=(float(x0), float(y0), float(x1), float(y1)),
                    page_height=float(page.rect.height),
                    detector="Page.get_image_info",
                ))
    finally:
        document.close()
    logger_info = version("pymupdf")
    # Preserve the detector version in the detector name for later provenance.
    regions = [
        PdfVisualRegion(
            region.source_item_ref, region.element_kind, region.page, region.bbox,
            region.page_height, f"{region.detector} (PyMuPDF {logger_info})",
        )
        for region in regions
    ]
    return PdfScanResult(
        conflicts, regions, text_spans, boxed_words=boxed_words, symbol_glyphs=symbol_glyphs,
        horizontal_rules=horizontal_rules,
    )


def find_mapping_conflicts(pdf_path: Path) -> list[MappingConflict]:
    """Compatibility wrapper for callers needing only font conflicts."""
    return scan_pdf(pdf_path).mapping_conflicts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Check PDF custom font encodings against their ToUnicode maps."
    )
    parser.add_argument("pdf", type=Path, help="PDF file to inspect.")
    args = parser.parse_args()
    if not args.pdf.is_file() or args.pdf.suffix.lower() != ".pdf":
        parser.error(f"PDF not found: {args.pdf}")

    conflicts = find_mapping_conflicts(args.pdf)
    if not conflicts:
        print("No conflicting glyph-name and ToUnicode mappings found.")
        return

    print(f"Found {len(conflicts)} conflicting font mappings in {args.pdf.name}:")
    for conflict in conflicts:
        print(
            f"page={conflict.page} font={conflict.font} code=0x{conflict.code:02X} "
            f"glyph=/{conflict.glyph_name} expected={conflict.expected!r} "
            f"ToUnicode={conflict.mapped!r}"
        )


if __name__ == "__main__":
    main()
