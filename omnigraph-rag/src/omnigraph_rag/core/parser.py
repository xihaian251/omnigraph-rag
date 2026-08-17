"""Section-aware, metadata-preserving document chunker for research reports.

The parser walks a document page by page (via ``pdfplumber`` for PDFs),
detects section headings with a configurable pattern set, and emits
``DocumentChunk`` objects that always know which section and page they came
from — metadata that later powers precise provenance in RAG answers.

``pdfplumber`` is imported defensively so that unit tests (which mock it)
and non-PDF code paths never require the dependency to be installed.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from re import Pattern

from omnigraph_rag.core.schemas import DocumentChunk, ParseResult

try:  # pragma: no cover - exercised via mocks in tests
    import pdfplumber  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    pdfplumber = None  # type: ignore[assignment]


DEFAULT_HEADING_PATTERNS: tuple[str, ...] = (
    r"^\d{1,3}(\.\d{1,2})*[.、\s]\s*\S+",  # "1 引言" / "1.2 方法" / "3.1.2、实验"
    r"^第[一二三四五六七八九十百]+[章节部分篇]",  # "第一章" / "第二节"
    r"^(?:Chapter|Section)\s+\d+",  # "Chapter 2"
    r"^[一二三四五六七八九十]+[、.]",  # "二、行业格局"
    r"^\([一二三四五六七八九十\d]+\)\s*\S+",  # "(1) 关键假设"
    r"^(?:摘要|引言|前言|背景|方法|结论|总结|风险提示|参考文献|abstract|introduction|"
    r"conclusion|summary|references)\s*$",
)
_HEADING_MAX_LEN = 60


def _compile(patterns: Sequence[str]) -> list[Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def is_heading(line: str, patterns: Sequence[str | Pattern[str]] | None = None) -> bool:
    """Return True when ``line`` looks like a section heading.

    ``patterns`` may be raw regex sources or pre-compiled patterns.
    """
    candidate = line.strip()
    if not candidate or len(candidate) > _HEADING_MAX_LEN:
        return False
    if candidate.endswith(("。", "；", ";", ",", "，")):
        return False
    if patterns is None:
        compiled: list[Pattern[str]] = _compile(DEFAULT_HEADING_PATTERNS)
    else:
        compiled = [p if isinstance(p, Pattern) else re.compile(p, re.IGNORECASE) for p in patterns]
    return any(p.match(candidate) is not None for p in compiled)


def normalize_heading(line: str) -> str:
    """Canonicalize a heading line into a short, readable section label."""
    label = " ".join(line.split())
    return label.rstrip(".。、：:")[:80] or "root"


class _ChunkState:
    """Mutable accumulator shared across pages while chunking one document."""

    __slots__ = ("buffer", "section", "start_page", "chars")

    def __init__(self) -> None:
        self.buffer: list[str] = []
        self.section = "root"
        self.start_page = 1
        self.chars = 0

    def add(self, line: str) -> None:
        self.buffer.append(line)
        self.chars += len(line)

    def take(self) -> str:
        text = "\n".join(self.buffer).strip()
        self.buffer, self.chars = [], 0
        return text


class ReportParser:
    """Heading-aware chunker with a hard upper bound per chunk.

    Args:
        max_chunk_chars: flush a chunk once its buffer reaches this size.
        min_chunk_chars: fragments below this size are merged backward into
            the previous chunk instead of being emitted as tiny, low-signal
            chunks (merge wins over the hard cap to preserve content).
        heading_patterns: regex sources used to detect section headings.
    """

    def __init__(
        self,
        max_chunk_chars: int = 1200,
        min_chunk_chars: int = 120,
        heading_patterns: Sequence[str] = DEFAULT_HEADING_PATTERNS,
    ) -> None:
        if max_chunk_chars < min_chunk_chars:
            raise ValueError("max_chunk_chars must be >= min_chunk_chars")
        self.max_chunk_chars = max(1, max_chunk_chars)
        self.min_chunk_chars = max(1, min_chunk_chars)
        self._patterns = _compile(heading_patterns)

    # ── public API ────────────────────────────────────────────────────

    def parse_pdf(self, path: str | Path, document_id: str | None = None) -> ParseResult:
        """Parse a PDF file into section-aware chunks (requires pdfplumber)."""
        if pdfplumber is None:
            raise ImportError(
                "pdfplumber is required for PDF parsing — install it with `pip install pdfplumber`"
            )
        pdf_path = Path(path)
        pages: list[str] = []
        with pdfplumber.open(str(pdf_path)) as pdf:  # type: ignore[union-attr]
            for page in pdf.pages:  # type: ignore[union-attr]
                pages.append(page.extract_text() or "")  # type: ignore[union-attr]
        return self.parse_pages(pages, document_id or pdf_path.stem, source=str(pdf_path))

    def parse_text(
        self, text: str, document_id: str = "inline-doc", source: str = ""
    ) -> ParseResult:
        """Parse a raw text string (treated as a single page)."""
        return self.parse_pages([text], document_id=document_id, source=source)

    def parse_pages(
        self,
        pages: Iterable[str],
        document_id: str,
        source: str = "",
    ) -> ParseResult:
        """Parse an ordered sequence of page texts into section-aware chunks."""
        state = _ChunkState()
        raw_chunks: list[tuple[str, str, int]] = []  # (text, section, start_page)
        sections: list[str] = []

        page_number = 0
        for page_number, page_text in enumerate(pages, start=1):
            for line in (page_text or "").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if is_heading(stripped, self._patterns):
                    pending = state.take()
                    if pending:
                        self._emit(raw_chunks, pending, state)
                    state.section = normalize_heading(stripped)
                    if state.section not in sections:
                        sections.append(state.section)
                    continue
                if not state.buffer:
                    state.start_page = page_number
                for segment in self._split_line(stripped):
                    state.add(segment)
                    if state.chars >= self.max_chunk_chars:
                        self._emit(raw_chunks, state.take(), state)

        tail = state.take()
        if tail:
            self._emit(raw_chunks, tail, state)

        chunks = [
            DocumentChunk(
                document_id=document_id,
                chunk_index=idx,
                text=text,
                section=section,
                page=page,
                metadata={"source": source} if source else {},
            )
            for idx, (text, section, page) in enumerate(raw_chunks)
        ]
        return ParseResult(
            document_id=document_id,
            source=source,
            chunks=chunks,
            page_count=page_number,
            sections=sections or ["root"],
        )

    # ── internals ─────────────────────────────────────────────────────

    def _split_line(self, line: str) -> list[str]:
        """Hard-split an oversized single line so the chunk cap always holds."""
        if len(line) <= self.max_chunk_chars:
            return [line]
        step = self.max_chunk_chars
        return [line[i : i + step] for i in range(0, len(line), step)]

    def _emit(self, sink: list[tuple[str, str, int]], text: str, state: _ChunkState) -> None:
        """Append a chunk, merging tiny fragments backward within the same section.

        Cross-section fragments are always emitted standalone so that every
        chunk's ``section`` label stays truthful.
        """
        if not text:
            return
        if len(text) < self.min_chunk_chars and sink and sink[-1][1] == state.section:
            previous_text, previous_section, previous_page = sink[-1]
            sink[-1] = (f"{previous_text}\n{text}", previous_section, previous_page)
            return
        sink.append((text, state.section, state.start_page))
