"""Unit tests for graph extraction, Neo4j persistence, vector store and builder.

All external systems (LiteLLM, Neo4j, Qdrant) are replaced by mocks — the
suite runs fully offline in well under five seconds.
"""

from __future__ import annotations

import json
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest

from omnigraph_rag.core.schemas import DocumentChunk, Entity, EntityType, ExtractionResult, Relation
from omnigraph_rag.graph.builder import GraphBuilder
from omnigraph_rag.graph.extractor import (
    GraphExtractor,
    normalize_entity_type,
    normalize_relation_type,
)
from omnigraph_rag.graph.neo4j_driver import (
    MERGE_ENTITIES_CYPHER,
    MERGE_RELATIONS_CYPHER,
    Neo4jDriver,
    SubgraphResult,
)
from omnigraph_rag.retrieval.vector_store import DeterministicEmbedder, QdrantVectorStore

# ─────────────────────────── helpers ──────────────────────────────────


def make_llm(payload: dict | str | None = None, raw: str | None = None) -> MagicMock:
    """Build an LLM double whose completion() returns the given content."""
    if raw is None:
        raw = json.dumps(payload, ensure_ascii=False)
    response = MagicMock()
    response.choices = [NS(message=NS(content=raw))]
    llm = MagicMock()
    llm.completion.return_value = response
    return llm


def neo4j_session(records: list[dict] | None = None) -> tuple[MagicMock, MagicMock]:
    """Build (driver, session) mocks usable both directly and as context manager."""
    session = MagicMock()
    session.__enter__.return_value = session
    session.__exit__.return_value = False
    if records is not None:
        record_mocks = []
        for record in records:
            record_mock = MagicMock()
            record_mock.data.return_value = record
            record_mocks.append(record_mock)
        session.run.return_value = iter(record_mocks)
    return MagicMock(session=MagicMock(return_value=session)), session


PAYLOAD = {
    "entities": [
        {
            "name": "华辰智驾",
            "type": "company",
            "description": "Tier-1 supplier",
            "confidence": 0.95,
        },
        {
            "name": "NVIDIA Orin",
            "type": "product",
            "description": "SoC platform",
            "confidence": 0.9,
        },
        {
            "name": "nvidia orin",
            "type": "technology",
            "description": "dup surface",
            "confidence": 0.7,
        },
        {"name": "干线物流", "type": "industry", "description": "L4 scenario", "confidence": 0.8},
    ],
    "relations": [
        {
            "source": "华辰智驾",
            "target": "NVIDIA Orin",
            "type": "Adopts Platform",
            "description": "域控支持Orin",
            "confidence": 0.9,
        },
        {
            "source": "华辰智驾",
            "target": "干线物流",
            "type": "operates_in",
            "description": "L4落地干线物流",
            "confidence": 0.85,
        },
        {"source": "华辰智驾", "target": "华辰智驾", "type": "self_loop", "confidence": 0.9},
        {"source": "华辰智驾", "target": "未知实体", "type": "dangling", "confidence": 0.9},
        {"source": "干线物流", "target": "NVIDIA Orin", "type": "weak_link", "confidence": 0.1},
    ],
}


# ─────────────────────── extraction tests ─────────────────────────────


class TestPayloadParsing:
    def test_parse_plain_json(self):
        assert GraphExtractor.parse_llm_json('{"a": 1}') == {"a": 1}

    def test_parse_fenced_json(self):
        fenced = '```json\n{"a": [1, 2]}\n```'
        assert GraphExtractor.parse_llm_json(fenced) == {"a": [1, 2]}

    def test_parse_json_with_padding(self):
        padded = 'Here is the result you asked for:\n{"a": {"b": 2}}\nhope it helps'
        assert GraphExtractor.parse_llm_json(padded) == {"a": {"b": 2}}

    def test_garbage_raises_value_error(self):
        with pytest.raises(ValueError):
            GraphExtractor.parse_llm_json("no json here at all")


class TestNormalizeHelpers:
    @pytest.mark.parametrize(
        ("label", "expected"),
        [
            ("company", EntityType.COMPANY),
            ("Organization", EntityType.COMPANY),
            ("financial-metric", EntityType.METRIC),
            ("KPI", EntityType.METRIC),
            ("galactic_widget", EntityType.OTHER),
            ("", EntityType.OTHER),
            (None, EntityType.OTHER),
        ],
    )
    def test_entity_type_aliases(self, label, expected):
        assert normalize_entity_type(label) is expected

    def test_relation_type_snake_casing(self):
        assert normalize_relation_type("Adopts Platform") == "adopts_platform"
        assert normalize_relation_type("  属于!!供应链  ") == "属于_供应链"
        assert normalize_relation_type("") == "related_to"


class TestGraphExtractor:
    def test_extracts_dedups_and_filters(self):
        extractor = GraphExtractor(llm=make_llm(PAYLOAD))
        result = extractor.extract("华辰智驾的域控制器支持NVIDIA Orin并落地干线物流。")

        assert result.raw_llm_output
        assert [e.name for e in result.entities] == ["华辰智驾", "NVIDIA Orin", "干线物流"]
        orin = result.entities[1]
        assert orin.type is EntityType.PRODUCT  # first, best-typed surface wins
        assert "nvidia orin" in orin.aliases  # duplicate merged as alias

        assert len(result.relations) == 2  # self-loop, dangling endpoint, low-conf dropped
        by_type = {r.type: r for r in result.relations}
        assert set(by_type) == {"adopts_platform", "operates_in"}

    def test_extract_binds_chunk_id(self, make_chunks):
        extractor = GraphExtractor(llm=make_llm(PAYLOAD))
        chunk = make_chunks(1)[0]
        result = extractor.extract(chunk.text, chunk=chunk)
        assert all(r.source_chunk_ids == [chunk.id] for r in result.relations)
        assert all(e.source_chunk_ids == [chunk.id] for e in result.entities)

    def test_completion_kwargs_include_json_mode(self):
        llm = make_llm(PAYLOAD)
        GraphExtractor(model="qwen/qwen-max", temperature=0.2, llm=llm).extract("text")
        kwargs = llm.completion.call_args.kwargs
        assert kwargs["model"] == "qwen/qwen-max"
        assert kwargs["temperature"] == 0.2
        assert kwargs["response_format"] == {"type": "json_object"}
        assert kwargs["messages"][0]["role"] == "system"

    def test_json_mode_disabled_omits_response_format(self):
        llm = make_llm(PAYLOAD)
        GraphExtractor(json_mode=False, llm=llm).extract("text")
        assert "response_format" not in llm.completion.call_args.kwargs

    def test_caps_enforced(self):
        extractor = GraphExtractor(llm=make_llm(PAYLOAD), max_entities=2, max_relations=1)
        result = extractor.extract("text")
        assert len(result.entities) == 2
        assert len(result.relations) == 1

    def test_malformed_json_wrapped_error(self):
        extractor = GraphExtractor(llm=make_llm(raw="totally not json"))
        with pytest.raises(ValueError, match="unparsable JSON"):
            extractor.extract("text")

    def test_missing_litellm_raises_import_error(self):
        with (
            patch("omnigraph_rag.graph.extractor.litellm", None),
            pytest.raises(ImportError, match="litellm"),
        ):
            GraphExtractor()


# ─────────────────────── neo4j driver tests ───────────────────────────


@pytest.fixture
def driver_mock():
    with patch("omnigraph_rag.graph.neo4j_driver.GraphDatabase") as graph_database:
        driver, session = neo4j_session(records=[])
        graph_database.driver.return_value = driver
        yield graph_database, driver, session


class TestNeo4jDriver:
    def test_constructor_uses_pooling(self, driver_mock):
        graph_database, _, _ = driver_mock
        Neo4jDriver(uri="bolt://x:7687", user="u", password="p", max_pool_size=17)
        graph_database.driver.assert_called_once_with(
            "bolt://x:7687", auth=("u", "p"), max_connection_pool_size=17
        )

    def test_missing_driver_raises_import_error(self):
        with (
            patch("omnigraph_rag.graph.neo4j_driver.GraphDatabase", None),
            pytest.raises(ImportError, match="neo4j"),
        ):
            Neo4jDriver()

    def test_batch_merge_entities_rows(self, driver_mock, sample_entities):
        _, _, session = driver_mock
        driver = Neo4jDriver()
        count = driver.batch_merge_entities(sample_entities)
        assert count == len(sample_entities)
        query, kwargs = session.run.call_args
        assert query[0] == MERGE_ENTITIES_CYPHER
        rows = kwargs["rows"]
        assert rows[0]["normalized_name"] == "华辰智驾"
        assert rows[0]["type"] == "company"
        assert len(rows) == len(sample_entities)

    def test_batch_merge_noop_on_empty(self, driver_mock):
        _, _, session = driver_mock
        assert Neo4jDriver().batch_merge_entities([]) == 0
        session.run.assert_not_called()

    def test_batch_merge_relations_query(self, driver_mock, sample_entities, sample_relations):
        _, _, session = driver_mock
        Neo4jDriver().batch_merge_entities(sample_entities)
        Neo4jDriver().batch_merge_relations(sample_relations)
        query, kwargs = session.run.call_args
        assert query[0] == MERGE_RELATIONS_CYPHER
        assert kwargs["rows"][0]["source_entity_id"] == sample_relations[0].source_entity_id

    def test_query_subgraph_parses_and_dedups(self, driver_mock, sample_entities, sample_relations):
        _, driver, session = driver_mock
        node_props = [
            {
                "id": e.id,
                "name": e.name,
                "normalized_name": e.normalized_name,
                "type": e.type.value,
                "description": e.description,
                "aliases": e.aliases,
                "confidence": e.confidence,
                "source_chunk_ids": e.source_chunk_ids,
            }
            for e in sample_entities
        ]
        rel_props = [
            {
                "id": r.id,
                "source_entity_id": r.source_entity_id,
                "target_entity_id": r.target_entity_id,
                "type": r.type,
                "description": r.description,
                "weight": r.weight,
                "confidence": r.confidence,
                "source_chunk_ids": r.source_chunk_ids,
            }
            for r in sample_relations
        ]
        # Duplicate record simulates overlapping paths in Neo4j.
        session.run.return_value = iter(
            [
                NS(data=lambda r={"node_props": node_props, "rel_props": rel_props}: r),
                NS(data=lambda r={"node_props": node_props, "rel_props": rel_props}: r),
            ]
        )
        result = Neo4jDriver().query_subgraph(["华辰智驾"], depth=2, limit=50)
        assert isinstance(result, SubgraphResult)
        assert len(result.nodes) == len(sample_entities)  # deduped
        assert len(result.relations) == len(sample_relations)
        assert result.entity_ids == [n.id for n in sample_entities]
        query, kwargs = session.run.call_args
        assert "RELATED*1..2" in query[0]
        assert kwargs == {"ids": ["华辰智驾"], "limit": 50}

    def test_query_subgraph_empty_seeds_short_circuits(self, driver_mock):
        _, _, session = driver_mock
        result = Neo4jDriver().query_subgraph([])
        assert result.nodes == [] and result.relations == []
        session.run.assert_not_called()

    def test_query_subgraph_depth_is_bounded(self, driver_mock):
        _, _, session = driver_mock
        Neo4jDriver(max_query_depth=3).query_subgraph(["e"], depth=99)
        assert "RELATED*1..3" in session.run.call_args[0][0]

    def test_health_check_true_and_false(self, driver_mock):
        _, driver, session = driver_mock
        session.run.return_value = MagicMock(single=MagicMock(return_value={"ok": 1}))
        assert Neo4jDriver().health_check() is True
        session.run.side_effect = RuntimeError("connection refused")
        assert Neo4jDriver().health_check() is False

    def test_clear_graph(self, driver_mock):
        _, _, session = driver_mock
        Neo4jDriver().clear_graph()
        assert "DETACH DELETE" in session.run.call_args[0][0]


# ─────────────────────── vector store tests ───────────────────────────


class TestDeterministicEmbedder:
    def test_deterministic_and_normalized(self):
        embedder = DeterministicEmbedder(dim=32)
        first = embedder("华辰智驾 域控制器")
        second = embedder("华辰智驾 域控制器")
        assert first == second
        assert len(first) == 32
        assert sum(v * v for v in first) == pytest.approx(1.0, abs=1e-6)

    def test_different_texts_differ(self):
        embedder = DeterministicEmbedder(dim=8)
        assert embedder("a") != embedder("b")


class TestQdrantVectorStore:
    def _fake_models(self):
        return NS(
            VectorParams=MagicMock(),
            Distance=NS(COSINE="Cosine"),
            PointStruct=lambda **kwargs: NS(**kwargs),
        )

    def test_import_error_without_client(self):
        with (
            patch("omnigraph_rag.retrieval.vector_store.QdrantClient", None),
            pytest.raises(ImportError, match="qdrant-client"),
        ):
            QdrantVectorStore()

    def test_ensure_collection_reuses_matching_dim(self):
        client = MagicMock()
        client.get_collection.return_value = NS(config=NS(params=NS(vectors=NS(size=64))))
        store = QdrantVectorStore(collection="c", vector_dim=64, client=client)
        assert store.ensure_collection() == "reused"
        client.create_collection.assert_not_called()

    def test_ensure_collection_recreates_on_mismatch(self):
        client = MagicMock()
        client.get_collection.return_value = NS(config=NS(params=NS(vectors=NS(size=128))))
        store = QdrantVectorStore(collection="c", vector_dim=64, client=client)
        with patch("omnigraph_rag.retrieval.vector_store.models", self._fake_models()):
            assert store.ensure_collection() == "created"
        client.delete_collection.assert_called_once_with("c")
        client.create_collection.assert_called_once()

    def test_upsert_skips_chunks_without_embedding(self, make_chunks):
        store = QdrantVectorStore(client=MagicMock())
        chunks = make_chunks(2)
        assert store.upsert_chunks(chunks) == 0
        store.client.upsert.assert_not_called()

    def test_upsert_builds_points_with_payload(self, make_chunks):
        store = QdrantVectorStore(client=MagicMock())
        chunks = make_chunks(2)
        for chunk in chunks:
            chunk.embedding = [0.1, 0.2]
        with patch("omnigraph_rag.retrieval.vector_store.models", self._fake_models()):
            assert store.upsert_chunks(chunks) == 2
        points = store.client.upsert.call_args.kwargs["points"]
        assert [p.id for p in points] == [c.id for c in chunks]
        assert points[0].payload["document_id"] == chunks[0].document_id
        assert points[0].payload["text"] == chunks[0].text

    def test_search_returns_scored_vector_chunks(self, make_chunks):
        chunk = make_chunks(1)[0]
        client = MagicMock()
        hit = NS(id=chunk.id, score=0.9123, payload=QdrantVectorStore._payload(chunk))
        client.query_points.return_value = NS(points=[hit])
        store = QdrantVectorStore(client=client)

        scored = store.search([0.5, 0.5], top_k=5)
        client.query_points.assert_called_once()
        kwargs = client.query_points.call_args.kwargs
        assert kwargs["collection_name"] == store.collection
        assert kwargs["limit"] == 5
        assert len(scored) == 1
        assert scored[0].source == "vector"
        assert scored[0].score == pytest.approx(0.9123)
        assert scored[0].chunk.text == chunk.text
        assert scored[0].chunk.id == chunk.id

    def test_fetch_by_chunk_ids(self, make_chunks):
        chunks = make_chunks(2)
        client = MagicMock()
        client.retrieve.return_value = [
            NS(id=c.id, payload=QdrantVectorStore._payload(c)) for c in chunks
        ]
        store = QdrantVectorStore(client=client)
        recovered = store.fetch_by_chunk_ids([c.id for c in chunks] + [chunks[0].id])
        client.retrieve.assert_called_once()
        assert [c.id for c in recovered] == [c.id for c in chunks]  # unique ids forwarded
        assert recovered[0].section == chunks[0].section


# ─────────────────────── builder tests ────────────────────────────────


class StubExtractor:
    """Test double returning canned per-chunk extraction results."""

    def __init__(self, results_by_text: dict[str, ExtractionResult]) -> None:
        self.results_by_text = results_by_text
        self.calls: list[str] = []

    def extract(self, text: str, chunk: DocumentChunk | None = None) -> ExtractionResult:
        self.calls.append(text)
        return self.results_by_text[text]


class TestGraphBuilder:
    def _two_chunk_fixture(self):
        """Two chunks mentioning the same entities under different surfaces."""
        e1_chunk1 = Entity(name="NVIDIA Orin", type=EntityType.PRODUCT, confidence=0.9)
        e2_chunk1 = Entity(name="华辰智驾", type=EntityType.COMPANY, confidence=0.95)
        r1 = Relation(
            source_entity_id=e2_chunk1.id,
            target_entity_id=e1_chunk1.id,
            type="adopts_platform",
            confidence=0.9,
        )
        # Chunk 2 re-discovers "nvidia orin" (same normalized key, worse type).
        e1_chunk2 = Entity(name="nvidia orin", type=EntityType.TECHNOLOGY, confidence=0.7)
        e3_chunk2 = Entity(name="干线物流", type=EntityType.INDUSTRY, confidence=0.8)
        r2 = Relation(
            source_entity_id=e1_chunk2.id,
            target_entity_id=e3_chunk2.id,
            type="operates_in",
            confidence=0.85,
        )
        chunk1 = DocumentChunk(document_id="d1", chunk_index=0, text="chunk one text")
        chunk2 = DocumentChunk(document_id="d1", chunk_index=1, text="chunk two text")
        for entity, chunk in (
            (e1_chunk1, chunk1),
            (e2_chunk1, chunk1),
            (e1_chunk2, chunk2),
            (e3_chunk2, chunk2),
        ):
            entity.source_chunk_ids = [chunk.id]
        for relation, chunk in ((r1, chunk1), (r2, chunk2)):
            relation.source_chunk_ids = [chunk.id]
        stub = StubExtractor(
            {
                chunk1.text: ExtractionResult(entities=[e1_chunk1, e2_chunk1], relations=[r1]),
                chunk2.text: ExtractionResult(entities=[e1_chunk2, e3_chunk2], relations=[r2]),
            }
        )
        return stub, chunk1, chunk2, e1_chunk1, e3_chunk2

    def test_cross_chunk_disambiguation_and_remapping(self):
        stub, chunk1, chunk2, orin_entity, logistics_entity = self._two_chunk_fixture()
        graph_driver = MagicMock()
        vector_store = MagicMock()
        vector_store.upsert_chunks.return_value = 2

        builder = GraphBuilder(
            extractor=stub,
            graph_driver=graph_driver,
            vector_store=vector_store,
            embedding_fn=DeterministicEmbedder(dim=16),
        )
        report = builder.build([chunk1, chunk2])

        # 4 raw entities → 3 unique (orin surfaces merged), 1 duplicate merge.
        assert report.entity_count == 3
        assert report.merged_entity_duplicates == 1
        assert report.relation_count == 2
        assert report.document_ids == ["d1"]
        assert report.chunk_count == 2

        # Graph written with merged entity set; relations remapped onto canonical id.
        written_entities = graph_driver.batch_merge_entities.call_args[0][0]
        assert len(written_entities) == 3
        orin = next(e for e in written_entities if e.normalized_name == "nvidia orin")
        assert orin.id == orin_entity.id
        assert orin.type is EntityType.PRODUCT
        assert "nvidia orin" in orin.aliases
        assert orin.source_chunk_ids == [chunk1.id, chunk2.id]

        written_relations = graph_driver.batch_merge_relations.call_args[0][0]
        remapped = next(r for r in written_relations if r.type == "operates_in")
        assert remapped.source_entity_id == orin_entity.id
        assert remapped.target_entity_id == logistics_entity.id
        assert report.graph_written is True and report.vectors_written is True

        # Embedding backfill + entity_names metadata enrichment happened.
        assert chunk1.embedding is not None and len(chunk1.embedding) == 16
        assert "NVIDIA Orin" in chunk1.metadata["entity_names"]
        # Canonical (merged) entity names are recorded, not raw surfaces.
        assert chunk2.metadata["entity_names"] == ["NVIDIA Orin", "干线物流"]

    def test_builder_works_without_optional_backends(self):
        stub, chunk1, _, _, _ = self._two_chunk_fixture()
        report = GraphBuilder(extractor=stub).build([chunk1])
        assert report.entity_count == 2
        assert report.graph_written is False
        assert report.vector_count == 0
        assert report.duration_ms >= 0.0
