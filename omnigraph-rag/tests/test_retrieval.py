"""Unit tests for RRF fusion and the hybrid retrieval router (fully mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from omnigraph_rag.core.schemas import DocumentChunk, Entity, EntityType, Relation, ScoredChunk
from omnigraph_rag.graph.neo4j_driver import SubgraphResult
from omnigraph_rag.retrieval.hybrid_router import HybridRouter, RetrievalResult, rrf_fuse


def chunk(idx: int, doc: str = "d1", section: str = "2 财务分析", names: list[str] | None = None):
    return DocumentChunk(
        document_id=doc,
        chunk_index=idx,
        text=f"证据片段 {idx}：华辰智驾营收与毛利率表现。",
        section=section,
        page=idx + 1,
        metadata={"entity_names": names or []},
    )


class TestRRFFusion:
    def test_standard_formula_exact(self):
        fused = rrf_fuse([["a", "b", "c"], ["b", "d"]], k=60)
        assert fused["a"] == pytest.approx(1 / 61)
        assert fused["b"] == pytest.approx(1 / 61 + 1 / 62)
        assert fused["c"] == pytest.approx(1 / 63)
        assert fused["d"] == pytest.approx(1 / 62)

    def test_ranking_orders_by_fused_score(self):
        fused = rrf_fuse([["a", "b", "c"], ["b", "d"]])
        assert sorted(fused, key=fused.get, reverse=True) == ["b", "a", "d", "c"]

    def test_empty_rankings_yield_empty_map(self):
        assert rrf_fuse([]) == {}
        assert rrf_fuse([[], []]) == {}

    def test_k_is_parameterized(self):
        fused = rrf_fuse([["a"], ["a"]], k=1)
        assert fused["a"] == pytest.approx(1 / 2 + 1 / 2)

    def test_invalid_k_rejected(self):
        with pytest.raises(ValueError, match="k"):
            rrf_fuse([["a"]], k=0)


class TestHybridRouter:
    @pytest.fixture
    def corpus(self):
        c1 = chunk(0, names=["华辰智驾"])
        c2 = chunk(1, names=["英伟达 Orin"])
        c3 = chunk(2, section="3 竞争格局")  # only reachable via the graph
        e1 = Entity(
            name="华辰智驾",
            type=EntityType.COMPANY,
            confidence=0.95,
            source_chunk_ids=[c1.id, c3.id],
        )
        e2 = Entity(
            name="英伟达 Orin", type=EntityType.PRODUCT, confidence=0.90, source_chunk_ids=[c2.id]
        )
        rel = Relation(
            source_entity_id=e1.id,
            target_entity_id=e2.id,
            type="adopts_platform",
            confidence=0.88,
            source_chunk_ids=[c3.id],
        )
        return c1, c2, c3, e1, e2, rel

    @pytest.fixture
    def stores(self, corpus):
        c1, c2, c3, e1, e2, rel = corpus
        vector_store = MagicMock()
        vector_store.search.return_value = [
            ScoredChunk(chunk=c1, score=0.91, source="vector"),
            ScoredChunk(chunk=c2, score=0.85, source="vector"),
        ]
        vector_store.fetch_by_chunk_ids.return_value = [c3]
        graph_driver = MagicMock()
        graph_driver.query_subgraph.return_value = SubgraphResult(nodes=[e1, e2], relations=[rel])
        return vector_store, graph_driver

    def test_fusion_combines_channels_and_tags_sources(self, corpus, stores):
        c1, c2, c3, _, _, _ = corpus
        vector_store, graph_driver = stores
        router = HybridRouter(
            vector_store=vector_store,
            graph_driver=graph_driver,
            embedding_fn=lambda text: [0.1, 0.2],
        )
        result = router.retrieve("华辰智驾 毛利率")

        assert isinstance(result, RetrievalResult)
        assert result.vector_ranking == [c1.id, c2.id]
        # e1 (conf .95 → c1, c3), e2 (.90 → c2), relation → c3 (dedup).
        assert result.graph_ranking == [c1.id, c3.id, c2.id]

        assert [sc.chunk.id for sc in result.chunks] == [c1.id, c2.id, c3.id]
        assert result.chunks[0].source == "fused"  # present in both channels
        assert result.chunks[2].source == "graph"  # hydrated via fetch_by_chunk_ids
        assert result.chunks[0].score == pytest.approx(1 / 61 + 1 / 61, abs=1e-6)
        assert result.chunks[2].score == pytest.approx(1 / 62, abs=1e-6)
        assert result.chunks[2].chunk.text == c3.text
        vector_store.fetch_by_chunk_ids.assert_called_once_with([c3.id])
        assert {e.name for e in result.entities} == {"华辰智驾", "英伟达 Orin"}

    def test_seeds_merge_expansion_and_metadata_names(self, corpus, stores):
        _, _, _, _, _, _ = corpus
        vector_store, graph_driver = stores
        router = HybridRouter(
            vector_store=vector_store, graph_driver=graph_driver, embedding_fn=lambda t: [0.0]
        )
        router.retrieve("q", expand_entity_names=["毛利率"])
        seeds = (
            graph_driver.query_subgraph.call_args.kwargs.get("seeds")
            or graph_driver.query_subgraph.call_args[0][0]
        )
        assert seeds == ["毛利率", "华辰智驾", "英伟达 Orin"]
        assert graph_driver.query_subgraph.call_args.kwargs.get("depth", 2) in (2,)

    def test_without_graph_driver_is_vector_only(self, corpus, stores):
        c1, c2, *_ = corpus
        vector_store, _ = stores
        router = HybridRouter(vector_store=vector_store, embedding_fn=lambda t: [0.0])
        result = router.retrieve("q")
        assert result.graph_ranking == []
        assert [sc.source for sc in result.chunks] == ["vector", "vector"]
        assert result.entities == [] and result.relations == []

    def test_no_seeds_skips_graph_expansion(self, stores):
        vector_store, graph_driver = stores
        plain = chunk(9, names=[])
        vector_store.search.return_value = [ScoredChunk(chunk=plain, score=0.5, source="vector")]
        router = HybridRouter(
            vector_store=vector_store, graph_driver=graph_driver, embedding_fn=lambda t: [0.0]
        )
        result = router.retrieve("q")
        graph_driver.query_subgraph.assert_not_called()
        vector_store.fetch_by_chunk_ids.assert_not_called()
        assert result.chunks[0].source == "vector"

    def test_top_k_truncates(self, corpus, stores):
        vector_store, graph_driver = stores
        router = HybridRouter(
            vector_store=vector_store,
            graph_driver=graph_driver,
            embedding_fn=lambda t: [0.0],
            top_k=8,
        )
        result = router.retrieve("q", top_k=1)
        assert len(result.chunks) == 1

    def test_query_vector_is_embedded_once(self, stores):
        vector_store, _ = stores
        embedder = MagicMock(return_value=[0.5, 0.5])
        HybridRouter(vector_store=vector_store, embedding_fn=embedder).retrieve("查询文本")
        embedder.assert_called_once_with("查询文本")
        vector_store.search.assert_called_once_with([0.5, 0.5], top_k=32)

    def test_missing_embedding_fn_raises(self, stores):
        vector_store, _ = stores
        with pytest.raises(RuntimeError, match="embedding_fn"):
            HybridRouter(vector_store=vector_store).retrieve("q")
