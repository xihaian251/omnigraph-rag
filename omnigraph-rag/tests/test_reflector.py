"""Unit tests for the Self-RAG reflection state machine (LLM mocked/heuristic)."""

from __future__ import annotations

from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

from omnigraph_rag.core.schemas import DocumentChunk, ScoredChunk
from omnigraph_rag.retrieval.hybrid_router import RetrievalResult
from omnigraph_rag.retrieval.self_reflector import (
    DEFAULT_RELEVANCE_THRESHOLD,
    ReflectorState,
    SelfReflector,
    heuristic_missing_aspects,
    heuristic_relevance,
)


def _response(content: str) -> MagicMock:
    response = MagicMock()
    response.choices = [NS(message=NS(content=content))]
    return response


def llm_returning(sequence: list[str]) -> MagicMock:
    llm = MagicMock()
    llm.completion.side_effect = [_response(text) for text in sequence]
    return llm


def make_result(texts: list[str]) -> RetrievalResult:
    chunks = [
        ScoredChunk(
            chunk=DocumentChunk(
                document_id="fable-2026",
                chunk_index=i,
                text=text,
                section="2 财务分析",
                page=2,
                metadata={},
            ),
            score=0.05,
            source="fused",
        )
        for i, text in enumerate(texts)
    ]
    return RetrievalResult(chunks=chunks)


class FakeRouter:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = list(results)
        self.calls: list[dict] = []

    def retrieve(self, query, top_k=None, expand_entity_names=()):
        self.calls.append({"query": query, "top_k": top_k, "expand": list(expand_entity_names)})
        return self.results.pop(0)


WEAK_TEXT = "行业整体竞争格局激烈，集中度持续提升。"
STRONG_TEXT = "2025年华辰智驾毛利率21.4%，较上年提升3.1个百分点，首次实现全年盈利。"

LOW_EVAL = (
    '{"relevant": false, "relevance_score": 0.42, '
    '"missing_aspects": ["毛利率"], "critique": "缺少财务指标证据"}'
)
HIGH_EVAL = (
    '{"relevant": true, "relevance_score": 0.93, '
    '"missing_aspects": [], "critique": "证据充分覆盖问题"}'
)


class TestHeuristics:
    def test_relevance_coverage_ratio(self):
        scored = make_result(["aa and cc are mentioned"]).chunks
        assert heuristic_relevance("aa bb cc", scored) == pytest.approx(2 / 3, abs=1e-4)

    def test_relevance_edge_cases(self):
        assert heuristic_relevance("毛利率", []) == 0.0
        assert heuristic_relevance("", make_result([WEAK_TEXT]).chunks) == 1.0

    def test_missing_aspects_lists_uncovered_terms(self):
        scored = make_result(["aa and cc are mentioned"]).chunks
        assert heuristic_missing_aspects("aa bb cc", scored) == ["bb"]

    def test_state_enum_states(self):
        assert {state.value for state in ReflectorState} == {
            "retrieve",
            "evaluate",
            "rewrite",
            "synthesize",
            "done",
        }


class TestSelfReflectorWithLLM:
    def test_low_then_high_triggers_rewrite_and_expanded_retry(self):
        router = FakeRouter([make_result([WEAK_TEXT]), make_result([STRONG_TEXT])])
        rewritten = "华辰智驾 毛利率 同比变化趋势"
        llm = llm_returning(
            [LOW_EVAL, rewritten, HIGH_EVAL, "毛利率21.4%，同比提升3.1个百分点 [1]。"]
        )
        reflector = SelfReflector(router=router, llm=llm)

        response = reflector.run("华辰智驾的毛利率趋势如何？", top_k=4)

        assert len(router.calls) == 2
        assert router.calls[0]["query"] == "华辰智驾的毛利率趋势如何？"
        assert router.calls[0]["expand"] == []
        assert router.calls[1]["query"] == rewritten
        assert "毛利率" in router.calls[1]["expand"]
        assert router.calls[1]["top_k"] == 4

        assert response.iterations == 2
        assert response.rewritten_query == rewritten
        assert response.answer == "毛利率21.4%，同比提升3.1个百分点 [1]。"
        assert response.reflection is not None
        assert response.reflection.relevance_score == 0.93
        assert response.reflection.relevant is True
        assert response.reflection.need_retry is False
        # Best (second) retrieval is what gets cited.
        assert response.retrieved_chunks[0].chunk.text == STRONG_TEXT
        assert response.provenance[0].section == "2 财务分析"
        assert response.latency_ms >= 0.0

    def test_high_first_pass_answers_immediately(self):
        router = FakeRouter([make_result([STRONG_TEXT])])
        llm = llm_returning([HIGH_EVAL, "毛利率21.4%。"])
        reflector = SelfReflector(router=router, llm=llm)

        response = reflector.run("华辰智驾的毛利率趋势如何？")

        assert len(router.calls) == 1
        assert response.iterations == 1
        assert response.rewritten_query is None
        assert response.answer == "毛利率21.4%。"
        assert response.reflection.relevance_score == 0.93

    def test_max_iterations_guards_against_infinite_retry(self):
        router = FakeRouter([make_result([WEAK_TEXT]), make_result([WEAK_TEXT])])
        mid_eval = '{"relevant": false, "relevance_score": 0.45, "missing_aspects": ["盈利"], "critique": "仍不足"}'
        llm = llm_returning([LOW_EVAL, "改写后的查询 盈利", mid_eval, "基于现有证据的保守回答。"])
        reflector = SelfReflector(router=router, llm=llm, max_iterations=2)

        response = reflector.run("华辰智驾的毛利率趋势如何？")

        assert len(router.calls) == 2  # hard budget respected
        assert response.iterations == 2
        assert response.reflection.relevance_score == 0.45  # best of two weak passes
        assert response.reflection.need_retry is False  # no budget left → no retry flag
        assert response.answer == "基于现有证据的保守回答。"

    def test_unparsable_judge_falls_back_to_heuristic(self):
        router = FakeRouter([make_result([STRONG_TEXT])])
        llm = llm_returning(["this is not json", "回答文本。"])
        reflector = SelfReflector(router=router, llm=llm)

        response = reflector.run("华辰智驾 毛利率")

        assert response.iterations <= 2
        assert response.answer == "回答文本。"
        assert 0.0 <= response.reflection.relevance_score <= 1.0
        assert "heuristic" in response.reflection.critique


class TestSelfReflectorHeuristicMode:
    def test_retry_repairs_coverage_without_llm(self):
        weak = make_result(["行业竞争格局与集中度分析。"])
        strong = make_result([STRONG_TEXT])
        router = FakeRouter([weak, strong])
        reflector = SelfReflector(router=router)  # no LLM → deterministic mode

        response = reflector.run("华辰智驾 毛利率")

        assert len(router.calls) == 2
        assert response.iterations == 2
        assert response.reflection.relevance_score == 1.0  # second pass fully covers terms
        assert "毛利率" in response.answer  # extractive fallback cites the strong chunk
        assert "基于 1 个检索证据片段" in response.answer
        assert response.provenance[0].snippet  # structured provenance always present

    def test_single_pass_when_evidence_already_covers_query(self):
        router = FakeRouter([make_result([STRONG_TEXT])])
        reflector = SelfReflector(router=router)
        response = reflector.run("华辰智驾 毛利率")
        assert len(router.calls) == 1
        assert response.iterations == 1
        assert response.reflection.relevant is True


class TestSelfReflectorConfig:
    def test_invalid_threshold_rejected(self):
        with pytest.raises(ValueError, match="threshold"):
            SelfReflector(router=FakeRouter([]), relevance_threshold=0.0)

    def test_invalid_max_iterations_rejected(self):
        with pytest.raises(ValueError, match="max_iterations"):
            SelfReflector(router=FakeRouter([]), max_iterations=0)

    def test_default_threshold_is_spec_compliant(self):
        assert DEFAULT_RELEVANCE_THRESHOLD == 0.75
