"""Build searchable passages and context parents from ordered Docling items."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Literal, Protocol

from docling_core.types.doc.labels import DocItemLabel
from langchain_text_splitters import RecursiveCharacterTextSplitter

from oqm_verifier.ingest.docling_pdf_parser import ExtractedItem, ExtractedPDF
from oqm_verifier.ingest.ingestion_settings import CHUNKING_SETTINGS, ChunkingSettings

if TYPE_CHECKING:
    from oqm_verifier.storage.db_models import ChunkSourceSpan


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


@dataclass(frozen=True)
class ChunkDraft:
    ordinal: int
    parent_ordinal: int | None
    chunk_kind: Literal["parent", "searchable"]
    chunk_text: str
    section_heading: str | None
    source_spans: list[ChunkSourceSpan]
    token_count: int | None


@dataclass(frozen=True)
class ChunkingResult:
    chunks: list[ChunkDraft]
    formulas: list[ExtractedItem]
    provenance_warnings: list[str]


@dataclass(frozen=True)
class _Fragment:
    item: ExtractedItem
    start: int
    end: int

    @property
    def text(self) -> str:
        return self.item.text[self.start:self.end]


def _source_spans(fragment: _Fragment, chunk_offset: int) -> list[ChunkSourceSpan]:
    # Item offsets refer to the corrected/retained item text; chunk offsets refer
    # to the final searchable passage assembled from that same canonical text.
    spans: list[ChunkSourceSpan] = []
    for entry in fragment.item.provenance:
        item_start, item_end = entry.charspan
        if not 0 <= item_start < item_end <= len(fragment.item.text) or entry.page_no < 1:
            continue
        start = max(fragment.start, item_start)
        end = min(fragment.end, item_end)
        if start >= end:
            continue
        box = entry.bbox
        spans.append({
            "item_ref": fragment.item.item_ref,
            "source_ordinal": fragment.item.source_ordinal,
            "page": entry.page_no,
            "item_start": start,
            "item_end": end,
            "chunk_start": chunk_offset + start - fragment.start,
            "chunk_end": chunk_offset + end - fragment.start,
            "bbox": {
                "l": box.l, "t": box.t, "r": box.r, "b": box.b,
                "coord_origin": box.coord_origin.value,
            },
        })
    return spans


def _provenance_warnings(
    fragment: _Fragment, spans: list[ChunkSourceSpan]
) -> list[str]:
    covered_until = fragment.start
    active_pages: dict[int, int] = {}
    gap_ranges: list[tuple[int, int]] = []
    has_page_overlap = False
    for span in sorted(spans, key=lambda item: item["item_start"]):
        start, end = span["item_start"], span["item_end"]
        page = span["page"]
        if start > covered_until:
            gap_ranges.append((covered_until, start))
        if any(other != page and limit > start for other, limit in active_pages.items()):
            has_page_overlap = True
        covered_until = max(covered_until, end)
        active_pages[page] = max(active_pages.get(page, start), end)
    if covered_until < fragment.end:
        gap_ranges.append((covered_until, fragment.end))

    warnings = []
    if gap_ranges:
        warnings.append(
            f"{fragment.item.item_ref}: source offsets have gaps; gap_ranges={gap_ranges}."
        )
    if has_page_overlap:
        warnings.append(
            f"{fragment.item.item_ref}: page ranges overlap. Keep the broader citation."
        )
    return warnings


@dataclass
class _BuildState:
    chunks: list[ChunkDraft] = field(default_factory=list)
    formulas: list[ExtractedItem] = field(default_factory=list)
    provenance_warnings: dict[str, None] = field(default_factory=dict)


class ChunkBuilder:
    """Build chunks using a composed tokenizer and immutable chunk settings."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        settings: ChunkingSettings | None = None,
    ) -> None:
        self._tokenizer = tokenizer
        self._settings = settings if settings is not None else CHUNKING_SETTINGS
        self._special_tokens = len(tokenizer.encode("", add_special_tokens=True))
        if not self._special_tokens < self._settings.token_budget <= 512:
            raise ValueError(
                "Token budget must leave space for text and fit the 512-token model limit."
            )
        if not 0 <= self._settings.overlap_tokens < (
            self._settings.token_budget - self._special_tokens
        ):
            raise ValueError("Overlap must leave space for new text.")
        if (
            not math.isfinite(self._settings.token_tolerance_fraction)
            or self._settings.token_tolerance_fraction < 0
        ):
            raise ValueError("Token tolerance fraction must be a finite nonnegative value.")

        self._core_budget = self._settings.token_budget - self._settings.overlap_tokens
        self._allowed_token_count = min(
            self._settings.token_budget
            + math.ceil(
                self._settings.token_budget * self._settings.token_tolerance_fraction
            ),
            512,
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self._core_budget - self._special_tokens,
            chunk_overlap=0,
            length_function=lambda value: len(
                self._tokenizer.encode(value, add_special_tokens=False)
            ),
            strip_whitespace=False,
        )

    def _count_tokens(self, value: str) -> int:
        return len(self._tokenizer.encode(value, add_special_tokens=True))

    def _separator(self, left: _Fragment, right: _Fragment) -> str:
        return "" if left.item is right.item and left.end == right.start else "\n\n"

    def _join_fragments(self, fragments: list[_Fragment]) -> str:
        return fragments[0].text + "".join(
            self._separator(left, right) + right.text
            for left, right in zip(fragments, fragments[1:])
        )

    def _edge_excerpt(
        self,
        fragment: _Fragment,
        limit: int,
        *,
        trailing: bool,
    ) -> _Fragment | None:
        """Take a whitespace-bounded excerpt from one edge of a fragment."""
        text = fragment.text
        boundaries = [index for index, char in enumerate(text) if char.isspace()]
        ends = boundaries if trailing else reversed(boundaries)
        for index in [None, *ends]:
            start = index if trailing and index is not None else 0
            end = index + 1 if not trailing and index is not None else len(text)
            sample = text[start:end]
            if sample.strip() and len(
                self._tokenizer.encode(sample, add_special_tokens=False)
            ) <= limit:
                return _Fragment(fragment.item, fragment.start + start, fragment.start + end)
        return None

    def _emit_chunk(
        self,
        fragments: list[_Fragment],
        state: _BuildState,
        kind: Literal["parent", "searchable"],
        parent_ordinal: int | None = None,
    ) -> None:
        content = self._join_fragments(fragments)
        token_count = self._count_tokens(content) if kind == "searchable" else None
        if token_count is not None and token_count > self._allowed_token_count:
            raise ValueError(
                "A searchable chunk exceeds the configured token budget and tolerance."
            )

        spans: list[ChunkSourceSpan] = []
        offset = 0
        previous = None
        for fragment in fragments:
            if previous is not None:
                offset += len(self._separator(previous, fragment))
            fragment_spans = _source_spans(fragment, offset)
            for warning in _provenance_warnings(fragment, fragment_spans):
                state.provenance_warnings[warning] = None
            spans.extend(fragment_spans)
            offset += len(fragment.text)
            previous = fragment
        state.chunks.append(ChunkDraft(
            ordinal=len(state.chunks),
            parent_ordinal=parent_ordinal,
            chunk_kind=kind,
            chunk_text=content,
            section_heading=fragments[0].item.section_heading,
            source_spans=spans,
            token_count=token_count,
        ))

    def _build_section(self, section: list[_Fragment], state: _BuildState) -> None:
        if not section:
            return
        section_text = "\n\n".join(fragment.text for fragment in section)
        if self._count_tokens(section_text) <= self._settings.token_budget:
            self._emit_chunk(section, state, "searchable")
            return

        parent_ordinal = len(state.chunks)
        self._emit_chunk(section, state, "parent")
        groups: list[list[_Fragment]] = []
        packed: list[_Fragment] = []
        for fragment in section:
            if self._count_tokens(fragment.text) > self._core_budget:
                if packed:
                    groups.append(packed)
                    packed = []
                pieces = self._splitter.split_text(fragment.text)
                #TODO: remove join later after stable release
                if "".join(pieces) != fragment.text:
                    raise ValueError("Splitter changed the source text. Cannot preserve offsets.")
                start = fragment.start
                for piece in pieces:
                    end = start + len(piece)
                    if piece.strip():
                        groups.append([_Fragment(fragment.item, start, end)])
                    start = end
                continue

            combined = "\n\n".join(item.text for item in [*packed, fragment])
            if packed and self._count_tokens(combined) > self._core_budget:
                groups.append(packed)
                packed = []
            packed.append(fragment)
        if packed:
            groups.append(packed)

        for index, core in enumerate(groups):
            has_heading = core[0].item.section_heading is not None
            previous = groups[index - 1][-1] if has_heading and index > 0 else None
            following = (
                groups[index + 1][0] if has_heading and index + 1 < len(groups) else None
            )
            left_limit = (
                self._settings.overlap_tokens // 2
                if following is not None
                else self._settings.overlap_tokens
            )
            prefix = (
                self._edge_excerpt(previous, left_limit, trailing=True)
                if previous and left_limit else None
            )
            used = (
                len(self._tokenizer.encode(prefix.text, add_special_tokens=False))
                if prefix else 0
            )
            right_limit = self._settings.overlap_tokens - used
            suffix = (
                self._edge_excerpt(following, right_limit, trailing=False)
                if following and right_limit else None
            )
            candidate = ([prefix] if prefix else []) + core + ([suffix] if suffix else [])
            if self._count_tokens(self._join_fragments(candidate)) > self._settings.token_budget:
                candidate = ([prefix] if prefix else []) + core
            if self._count_tokens(self._join_fragments(candidate)) > self._settings.token_budget:
                candidate = core
            self._emit_chunk(candidate, state, "searchable", parent_ordinal)

    def build(self, extracted: ExtractedPDF) -> ChunkingResult:
        """Chunk an extraction; embeddings use each searchable chunk body."""
        state = _BuildState()
        section: list[_Fragment] = []
        for item in extracted.items:
            if section and (
                section[-1].item.section_ref != item.section_ref
                or section[-1].item.section_heading != item.section_heading
            ):
                self._build_section(section, state)
                section = []
            if item.kind == DocItemLabel.FORMULA:
                state.formulas.append(item)
            elif item.text.strip():
                section.append(_Fragment(item, 0, len(item.text)))
        self._build_section(section, state)
        return ChunkingResult(
            state.chunks,
            state.formulas,
            list(state.provenance_warnings),
        )
