"""Human-reviewed, source-specific text corrections for known PDF mappings."""

import re
from dataclasses import dataclass, replace
import unicodedata

from oqm_verifier.ingest.docling_pdf_parser import ExtractedItem, ExtractedPDF
from oqm_verifier.ingest.pdf_text_mapping_check import MappingConflict, PdfGlyph


@dataclass(frozen=True, slots=True)
class AppliedCorrection:
    source_sha256: str
    unicode_replacements: dict[str, str]
    applied_rules: dict[str, int]
    replacement_count: int


# Contextual corrections for this PDF's inline equations. These patterns are
# deliberately narrow because several incorrect ToUnicode values (for example
# "2" and "P") are also ordinary text characters elsewhere in the document.
# TODO: After more PDFs have been ingested, compare correction patterns across
# sources and decide which rules are genuinely reusable versus PDF-specific.
# Until that review, keep these reviewed rules scoped by the source PDF hash.
KNOWN_SOURCE_CONTEXT_RULES: dict[str, tuple[tuple[str, str, str], ...]] = {
    "8dee1d521036ccbc9e36617a9bee73c423ada6ef6617ce0a4141397428cc5a38": (
        ("approximation symbol", r"⇡", "≈"),
        ("similarity symbol", r"⇠", "∼"),
        ("author star marker", r"Ethan Perez\?", "Ethan Perez*"),
        ("affiliation star marker", r"\?New York University", "*New York University"),
        ("training summation", r"\bPj(?=\s*-\s*log\s+p)", "∑_j"),
        ("training minus", r"(?<=j)\s*-\s*(?=log\s+p)", " − "),
        ("top-k summation", r"P(?=z\s*2\s*top-k)", "∑"),
        ("top-k membership symbol", r"\bz\s*2\s*top-k", "z∈top-k"),
        ("prime symbol", r"p0(?=θ)", "p′"),
        (
            "proportionality in retriever equation",
            r"(p\s*_\s*\{\s*\\eta\s*\}\s*\(\s*z\s*\|\s*x\s*\)\s*(?:\\,\s*)?)\\in(?=\s*&?\s*\\exp)",
            r"\1\\propto",
        ),
        (
            "dot-product transpose symbol",
            r"d\s*\(\s*z\s*\)\s*>\s*q\s*\(\s*x\s*\)",
            "d(z)⊤q(x)",
        ),
        ("math index minus", r"(?<=i)\s*-\s*(?=1\b)", " − "),
        ("math token index minus", r"(?<=i)-(?=1\b)", "−"),
    ),
}

def apply_source_text_corrections(
    extracted: ExtractedPDF,
    source_sha256: bytes,
    mapping_conflicts: tuple[MappingConflict, ...] | list[MappingConflict] = (),
    *,
    symbol_glyphs: tuple[PdfGlyph, ...] | list[PdfGlyph] = (),
) -> tuple[ExtractedPDF, AppliedCorrection | None]:
    """Apply reviewed corrections as the canonical text, remapping its spans.

    The original uncorrected item strings are transient inputs; only corrected
    text and the corresponding provenance are passed on for persistence.
    """
    hash_hex = source_sha256.hex()
    replacements: dict[str, str] = {}
    for conflict in mapping_conflicts:
        expected = conflict.expected
        mapped = conflict.mapped
        # Apply unambiguous symbol-to-Greek-letter conflicts reported by the
        # font scan; leave ordinary letters, digits, and punctuation alone.
        if (
            len(expected) == 1
            and len(mapped) == 1
            and 0x0370 <= ord(expected) <= 0x03FF
            and unicodedata.category(mapped).startswith("S")
        ):
            replacements[mapped] = expected
    context_rules = KNOWN_SOURCE_CONTEXT_RULES.get(hash_hex)
    if not replacements and context_rules is None and not symbol_glyphs:
        return extracted, None

    replacement_count = 0
    applied_rules: dict[str, int] = {}

    def remap_charspan(
        span: tuple[int, int], edits: list[tuple[int, int, int]]
    ) -> tuple[int, int]:
        """Keep Docling item ranges aligned when a reviewed correction changes length."""
        def remap(index: int) -> int:
            shift = 0
            for start, end, replacement_length in edits:
                if index < start:
                    break
                if index >= end:
                    shift += replacement_length - (end - start)
                elif index > start:
                    return start + shift
            return index + shift

        return remap(span[0]), remap(span[1])

    def correct(item: ExtractedItem) -> ExtractedItem:
        nonlocal replacement_count
        corrected_text = item.text
        provenance = item.provenance
        if item.kind.name != "FORMULA":
            # Change a span only when all instances of the decoded symbol
            # have matching PDF origins and agree on a single native symbol.
            edits: dict[int, set[str]] = {}
            for entry in provenance:
                start, end = entry.charspan
                if not 0 <= start < end <= len(corrected_text):
                    continue
                for mapped in set(corrected_text[start:end]) & {"↓", "↔"}:
                    matching = []
                    for glyph in symbol_glyphs:
                        if glyph.page != entry.page_no or glyph.mapped != mapped:
                            continue
                        box = entry.bbox.to_top_left_origin(glyph.page_height)
                        x, y = glyph.origin
                        if box.l <= x <= box.r and box.t <= y <= box.b:
                            matching.append(glyph.expected)
                    indexes = [i for i in range(start, end) if corrected_text[i] == mapped]
                    symbols = set(matching)
                    if len(matching) != len(indexes) or len(symbols) != 1:
                        symbols = {mapped}
                    for index in indexes:
                        edits.setdefault(index, set()).update(symbols)
            characters = list(corrected_text)
            for index, symbols in edits.items():
                if len(symbols) != 1:
                    continue
                symbol = next(iter(symbols))
                if symbol != characters[index]:
                    rule = f"verified glyph {characters[index]}→{symbol}"
                    applied_rules[rule] = applied_rules.get(rule, 0) + 1
                    replacement_count += 1
                    characters[index] = symbol
            corrected_text = "".join(characters)
        for wrong, right in replacements.items():
            count = corrected_text.count(wrong)
            if count:
                replacement_count += count
                applied_rules[f"unicode {wrong}→{right}"] = (
                    applied_rules.get(f"unicode {wrong}→{right}", 0) + count
                )
                corrected_text = corrected_text.replace(wrong, right)
        for name, pattern, right in context_rules or ():
            matcher = re.compile(pattern)
            matches = list(matcher.finditer(corrected_text))
            if not matches:
                continue
            edits = [
                (match.start(), match.end(), len(match.expand(right)))
                for match in matches
            ]
            corrected_text = matcher.sub(right, corrected_text)
            provenance = tuple(
                entry.model_copy(update={"charspan": remap_charspan(entry.charspan, edits)})
                for entry in provenance
            )
            replacement_count += len(matches)
            applied_rules[name] = applied_rules.get(name, 0) + len(matches)
        return replace(item, text=corrected_text, provenance=provenance)

    corrected = replace(
        extracted,
        titles=tuple(correct(item) for item in extracted.titles),
        items=tuple(correct(item) for item in extracted.items),
    )
    return corrected, AppliedCorrection(
        hash_hex, replacements, applied_rules, replacement_count
    )
