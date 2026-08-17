"""Unit tests for the heading-aware document chunker (core.parser)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from omnigraph_rag.core.parser import (
    DEFAULT_HEADING_PATTERNS,
    ReportParser,
    is_heading,
    normalize_heading,
)


class TestHeadingDetection:
    @pytest.mark.parametrize(
        "line",
        [
            "1 业务概览",
            "1.2 产品矩阵",
            "3.1.2、消融实验",
            "第一章 公司概况",
            "第二节 财务分析",
            "Chapter 2 Competitive Landscape",
            "二、行业格局",
            "(1) 关键假设",
            "摘要",
            "风险提示",
            "Abstract",
        ],
    )
    def test_heading_lines_recognized(self, line: str):
        assert is_heading(line) is True

    @pytest.mark.parametrize(
        "line",
        [
            "2023 年公司实现营业收入 41.2 亿元，同比增长 67%",  # year-prefixed sentence
            "这一段内容虽然以数字开头 12 只是一个普通句子，并且长度超过限制" * 5,  # too long
            "综上所示，公司的投资价值值得关注。",  # ends with sentence punctuation
            "",
            "   ",
            "毛利率21.4%",  # mid-sentence numeric token
        ],
    )
    def test_non_heading_lines_rejected(self, line: str):
        assert is_heading(line) is False

    def test_custom_pattern_list_supported(self):
        assert is_heading("=== SECTION X ===", [r"^===\s*SECTION"]) is True
        assert is_heading("1 业务概览", [r"^===\s*SECTION"]) is False

    def test_normalize_heading_strips_trailing_punctuation_and_cap(self):
        assert normalize_heading("  1.2   产品矩阵。") == "1.2 产品矩阵"
        assert len(normalize_heading("长" * 200)) == 80


class TestReportParserConfig:
    def test_invalid_size_bounds_rejected(self):
        with pytest.raises(ValueError, match="max_chunk_chars"):
            ReportParser(max_chunk_chars=50, min_chunk_chars=100)


class TestParsePages:
    def test_sections_and_metadata_propagate(self, report_pages):
        parser = ReportParser(max_chunk_chars=600, min_chunk_chars=80)
        result = parser.parse_pages(
            report_pages, document_id="fable-2026", source="demo://fable.pdf"
        )

        assert result.document_id == "fable-2026"
        assert result.page_count == 2
        assert result.chunk_count >= 5
        sections = [c.section for c in result.chunks]
        # Every expected section appears, in document order.
        for expected in [
            "摘要",
            "1 业务概览",
            "1.1 产品矩阵",
            "1.2 客户结构",
            "2 财务分析",
            "3 竞争格局",
            "4 风险提示",
        ]:
            assert expected in sections
        assert result.sections[0] == "摘要"
        # Chunks never exceed the hard cap (merge exception only shrinks fragments).
        assert all(c.char_count <= 600 for c in result.chunks)
        # Page metadata is valid and monotonic.
        assert [c.page for c in result.chunks] == sorted(c.page for c in result.chunks)
        assert all(c.metadata == {"source": "demo://fable.pdf"} for c in result.chunks)
        assert [c.chunk_index for c in result.chunks] == list(range(result.chunk_count))

    def test_preamble_before_first_heading_lands_in_root_section(self):
        parser = ReportParser(min_chunk_chars=5)
        result = parser.parse_pages(
            ["封面信息：本报告仅供内部研究使用", "1 引言", "正文第一段。", "正文第二段。"],
            document_id="d",
        )
        assert result.chunks[0].section == "root"
        assert "封面信息" in result.chunks[0].text
        assert result.chunks[-1].section == "1 引言"

    def test_tiny_trailing_fragment_merges_backward(self):
        # max=60: the 78-char sentence flushes on its own; the 7-char tail then
        # falls below min=30 and must merge backward into that chunk.
        parser = ReportParser(max_chunk_chars=60, min_chunk_chars=30)
        result = parser.parse_pages(
            [
                "1 正文",
                "这是一段足够长的正文内容，" * 6,
                "最后一句碎片。",
            ],
            document_id="d",
        )
        assert result.chunk_count == 1
        assert result.chunks[0].text.endswith("最后一句碎片。")
        assert result.chunks[0].section == "1 正文"

    def test_oversized_single_line_is_hard_split(self):
        parser = ReportParser(max_chunk_chars=100, min_chunk_chars=10)
        result = parser.parse_pages(["1 数据", "字" * 450], document_id="d")
        assert result.chunk_count == 5  # 4 × 100-char segments + 50-char remainder
        assert [c.char_count for c in result.chunks] == [100, 100, 100, 100, 50]
        assert {c.section for c in result.chunks} == {"1 数据"}

    def test_empty_input_yields_empty_result(self):
        result = ReportParser().parse_pages([], document_id="empty")
        assert result.chunk_count == 0
        assert result.page_count == 0
        assert result.sections == ["root"]

    def test_parse_text_treats_input_as_single_page(self):
        result = ReportParser().parse_text("1 标题\n正文内容。", document_id="inline")
        assert result.page_count == 1
        assert result.chunks[0].section == "1 标题"


class TestParsePdf:
    def test_parse_pdf_with_mocked_pdfplumber(self, report_pages, tmp_path):
        fake_pdf = MagicMock()
        fake_pdf.pages = [
            MagicMock(extract_text=MagicMock(return_value=text)) for text in report_pages
        ]

        fake_context = MagicMock()
        fake_context.__enter__.return_value = fake_pdf
        fake_context.__exit__.return_value = False

        with patch("omnigraph_rag.core.parser.pdfplumber") as mock_pdfplumber:
            mock_pdfplumber.open.return_value = fake_context
            parser = ReportParser(max_chunk_chars=600, min_chunk_chars=80)
            result = parser.parse_pdf(tmp_path / "fable.pdf", document_id="fable-2026")

        mock_pdfplumber.open.assert_called_once_with(str(tmp_path / "fable.pdf"))
        assert result.document_id == "fable-2026"
        assert result.page_count == 2
        assert result.chunk_count >= 5

    def test_parse_pdf_raises_clear_error_when_dependency_missing(self, tmp_path):
        with (
            patch("omnigraph_rag.core.parser.pdfplumber", None),
            pytest.raises(ImportError, match="pdfplumber"),
        ):
            ReportParser().parse_pdf(tmp_path / "whatever.pdf")


class TestDefaultPatterns:
    def test_default_pattern_set_is_non_empty_and_compilable(self):
        import re

        assert len(DEFAULT_HEADING_PATTERNS) >= 5
        for pattern in DEFAULT_HEADING_PATTERNS:
            re.compile(pattern)  # must not raise
