"""Unit tests for the FastMCP tool server, REST API and RAGAS evaluator.

The whole suite is offline: the service facade is a fake, RAGAS is mocked or
replaced by the deterministic heuristic backend.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import yaml
from fastapi.testclient import TestClient

from omnigraph_rag.core.schemas import (
    DocumentChunk,
    Entity,
    EntityType,
    ExtractionResult,
    ProvenanceEvidence,
    RAGResponse,
    ReflectionEvaluation,
    Relation,
    ScoredChunk,
)
from omnigraph_rag.eval.ragas_evaluator import (
    EvalSample,
    RagasEvaluator,
    heuristic_answer_relevance,
    heuristic_faithfulness,
)
from omnigraph_rag.graph.builder import BuildReport
from omnigraph_rag.server import api as api_module
from omnigraph_rag.server.mcp_server import (
    RAW_TOOLS,
    GraphRAGService,
    build_default_service,
    create_mcp_server,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ─────────────────────── shared fakes ─────────────────────────────────


def canned_response() -> RAGResponse:
    company = Entity(name="华辰智驾", type=EntityType.COMPANY, confidence=0.95)
    metric = Entity(name="毛利率", type=EntityType.METRIC, confidence=0.9)
    relation = Relation(
        source_entity_id=company.id,
        target_entity_id=metric.id,
        type="reports_metric",
        description="2025年毛利率21.4%",
    )
    chunk = DocumentChunk(
        document_id="fable-2026",
        chunk_index=0,
        text="2025年华辰智驾毛利率21.4%，较上年提升3.1个百分点。",
        section="2 财务分析",
        page=2,
    )
    scored = ScoredChunk(chunk=chunk, score=0.032787, source="fused")
    return RAGResponse(
        query="华辰智驾的毛利率趋势如何？",
        answer="毛利率21.4%，同比提升3.1个百分点 [1]。",
        retrieved_chunks=[scored],
        entities=[company, metric],
        relations=[relation],
        reflection=ReflectionEvaluation(
            iteration=2, relevant=True, relevance_score=0.93, need_retry=False
        ),
        rewritten_query="华辰智驾 毛利率 同比趋势",
        iterations=2,
        provenance=[
            ProvenanceEvidence(
                chunk_id=chunk.id,
                document_id=chunk.document_id,
                page=2,
                section="2 财务分析",
                score=0.032787,
                snippet=chunk.snippet(),
            )
        ],
        latency_ms=42.0,
    )


class FakeService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple, dict]] = []

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

    def query(self, query: str, top_k: int = 8) -> RAGResponse:
        self._record("query", query, top_k=top_k)
        return canned_response()

    def index_text(self, text: str, document_id: str | None = None) -> BuildReport:
        self._record("index_text", text, document_id=document_id)
        return BuildReport(
            document_ids=[document_id or "inline-doc"],
            chunk_count=3,
            entity_count=7,
            relation_count=9,
            vector_count=3,
            merged_entity_duplicates=2,
            graph_written=True,
            vectors_written=True,
            duration_ms=12.5,
        )

    def extract_topology(self, text: str) -> ExtractionResult:
        self._record("extract_topology", text)
        entities = [
            Entity(name="华辰智驾", type=EntityType.COMPANY, description="Tier-1 supplier"),
            Entity(name="干线物流", type=EntityType.INDUSTRY, description="L4 scenario"),
        ]
        ids = {e.name: e.id for e in entities}
        relations = [
            Relation(
                source_entity_id=ids["华辰智驾"],
                target_entity_id=ids["干线物流"],
                type="operates_in",
                description="L4方案落地干线物流",
            )
        ]
        return ExtractionResult(entities=entities, relations=relations)

    def health(self) -> dict:
        return {"status": "ok", "version": "0.1.0", "graph_ready": True, "vector_ready": True}


@pytest.fixture
def fake_service() -> FakeService:
    return FakeService()


# ─────────────────────── MCP server tests ─────────────────────────────


class TestMcpServer:
    def test_tools_registered_on_fastmcp(self, fake_service):
        mcp = create_mcp_server(service=fake_service)
        tools = asyncio.run(mcp.list_tools())
        assert {tool.name for tool in tools} == {
            "query_graph_rag",
            "extract_document_topology",
            "index_document",
        }

    def test_raw_tool_registry_matches(self, fake_service):
        create_mcp_server(service=fake_service)
        assert set(RAW_TOOLS) == {"query_graph_rag", "extract_document_topology", "index_document"}
        assert all(callable(fn) for fn in RAW_TOOLS.values())

    def test_query_graph_rag_tool_payload(self, fake_service):
        create_mcp_server(service=fake_service)
        payload = RAW_TOOLS["query_graph_rag"]("华辰智驾的毛利率趋势如何？", top_k=5)
        assert fake_service.calls[0] == ("query", ("华辰智驾的毛利率趋势如何？",), {"top_k": 5})
        assert payload["answer"].startswith("毛利率21.4%")
        assert payload["relevance_score"] == 0.93
        assert payload["iterations"] == 2
        assert payload["rewritten_query"] == "华辰智驾 毛利率 同比趋势"
        assert payload["provenance"][0]["section"] == "2 财务分析"
        assert payload["entities"][0] == {"name": "华辰智驾", "type": "company", "description": ""}
        assert payload["relations"] == [
            {"source": "华辰智驾", "target": "毛利率", "type": "reports_metric"}
        ]

    def test_extract_document_topology_names_relations(self, fake_service):
        create_mcp_server(service=fake_service)
        payload = RAW_TOOLS["extract_document_topology"]("华辰智驾布局干线物流。")
        assert {e["name"] for e in payload["entities"]} == {"华辰智驾", "干线物流"}
        relation = payload["relations"][0]
        assert relation["source"] == "华辰智驾"
        assert relation["target"] == "干线物流"
        assert relation["type"] == "operates_in"

    def test_index_document_tool_returns_report(self, fake_service):
        create_mcp_server(service=fake_service)
        payload = RAW_TOOLS["index_document"]("正文文本", document_id="doc-42")
        assert payload["document_ids"] == ["doc-42"]
        assert payload["entity_count"] == 7 and payload["relation_count"] == 9
        assert payload["graph_written"] is True

    def test_build_default_service_requires_litellm(self, config_data):
        with (
            patch("omnigraph_rag.server.mcp_server.extractor_module.litellm", None),
            pytest.raises(RuntimeError, match="litellm"),
        ):
            build_default_service(config_data)

    def test_build_default_service_requires_qdrant(self, config_data):
        with (
            patch("omnigraph_rag.server.mcp_server.extractor_module.litellm", MagicMock()),
            patch("omnigraph_rag.retrieval.vector_store.QdrantClient", None),
            pytest.raises(RuntimeError, match="qdrant-client"),
        ):
            build_default_service(config_data)

    def test_build_default_service_wires_everything_when_available(self, config_data):
        with (
            patch("omnigraph_rag.server.mcp_server.extractor_module.litellm", MagicMock()),
            patch("omnigraph_rag.retrieval.vector_store.QdrantClient", MagicMock()),
            patch("omnigraph_rag.graph.neo4j_driver.GraphDatabase", MagicMock()),
        ):
            service = build_default_service(config_data)
        assert isinstance(service, GraphRAGService)
        assert service.health()["status"] == "ok"


# ─────────────────────── REST API tests ───────────────────────────────


@pytest.fixture
def client(fake_service) -> TestClient:
    return TestClient(api_module.create_app(service=fake_service))


class TestRestApi:
    def test_query_endpoint(self, client, fake_service):
        response = client.post("/api/v1/query", json={"query": "毛利率趋势？", "top_k": 5})
        assert response.status_code == 200
        payload = response.json()
        assert payload["answer"].startswith("毛利率21.4%")
        assert payload["reflection"]["relevance_score"] == 0.93
        assert payload["provenance"][0]["page"] == 2
        assert payload["created_at"]  # serialized timestamp
        assert fake_service.calls[0][0] == "query"

    def test_query_validation_errors(self, client):
        assert client.post("/api/v1/query", json={"query": ""}).status_code == 422
        assert client.post("/api/v1/query", json={"query": "q", "top_k": 0}).status_code == 422
        assert client.post("/api/v1/query", json={"query": "q", "top_k": 999}).status_code == 422

    def test_index_endpoint(self, client, fake_service):
        response = client.post(
            "/api/v1/index", json={"text": "1 摘要\n正文内容……", "document_id": "doc-1"}
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["entity_count"] == 7
        assert payload["duration_ms"] == 12.5
        assert fake_service.calls[-1][0] == "index_text"

    def test_health_endpoint(self, client):
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_root_metadata(self, client):
        payload = client.get("/").json()
        assert payload["service"] == "omnigraph-rag"

    def test_service_injection_via_dependency_override(self, fake_service):
        app = api_module.create_app()
        app.dependency_overrides[api_module.get_service] = lambda: fake_service
        try:
            with TestClient(app) as client:
                response = client.post("/api/v1/query", json={"query": "研发投入？"})
                assert response.status_code == 200
                assert response.json()["iterations"] == 2
        finally:
            app.dependency_overrides.clear()


# ─────────────────────── evaluator tests ──────────────────────────────


class TestHeuristicMetrics:
    def test_faithfulness_full_support(self):
        contexts = ["华辰智驾 2025年毛利率 21.4% 同比提升 3.1个百分点"]
        answer = "华辰智驾毛利率21.4%，同比提升3.1个百分点。"
        assert heuristic_faithfulness(answer, contexts) == 1.0

    def test_faithfulness_hallucination_scores_zero(self):
        assert heuristic_faithfulness("火星基地2025年盈利。", ["完全无关的上下文内容"]) == 0.0

    def test_faithfulness_empty_inputs(self):
        assert heuristic_faithfulness("", ["ctx"]) == 0.0
        assert heuristic_faithfulness("答案。", []) == 0.0

    def test_answer_relevance_exact_overlap(self):
        assert heuristic_answer_relevance("毛利率 研发投入", "毛利率与研发投入分析") == 1.0

    def test_answer_relevance_blends_ground_truth(self):
        score = heuristic_answer_relevance("aa bb", "aa xx", ground_truth="bb cc")
        # 0.5 * (1/2 question overlap) + 0.5 * (0/2 ground-truth overlap)
        assert score == pytest.approx(0.25)


class TestRagasEvaluator:
    def _query_fn(self, question: str) -> RAGResponse:
        evidence = (
            "2025年华辰智驾实现营业收入41.2亿元，同比增长67%；"
            "毛利率21.4%，较上年提升3.1个百分点，首次实现全年盈利。"
        )
        return RAGResponse(
            query=question,
            answer=evidence,
            retrieved_chunks=[
                ScoredChunk(
                    chunk=DocumentChunk(
                        document_id="fable-2026",
                        chunk_index=0,
                        text=evidence,
                        section="2 财务分析",
                        page=2,
                    ),
                    score=0.03,
                    source="fused",
                )
            ],
        )

    def test_heuristic_backend_end_to_end(self):
        evaluator = RagasEvaluator(backend="heuristic")
        report = evaluator.evaluate_dataset(
            [
                EvalSample(question="华辰智驾 毛利率", ground_truth="毛利率21.4%"),
                EvalSample(question="华辰智驾 营业收入", ground_truth="营收41.2亿元"),
            ],
            query_fn=self._query_fn,
        )
        assert report.backend == "heuristic"
        assert report.sample_count == 2
        assert 0.0 <= report.mean_faithfulness <= 1.0
        assert 0.0 <= report.mean_answer_relevance <= 1.0
        assert report.mean_faithfulness == round(sum(r.faithfulness for r in report.results) / 2, 4)
        assert report.summary()["backend"] == "heuristic"

    def test_dict_samples_accepted(self):
        report = RagasEvaluator(backend="heuristic").evaluate_dataset(
            [{"question": "华辰智驾 毛利率", "ground_truth": "毛利率21.4%"}],
            query_fn=self._query_fn,
        )
        assert report.sample_count == 1

    def test_ragas_backend_uses_adapter_and_propagates_scores(self):
        rows = [{"faithfulness": 0.91, "answer_relevancy": 0.82}]
        with patch(
            "omnigraph_rag.eval.ragas_evaluator._ragas_evaluate", return_value=rows
        ) as adapter:
            report = RagasEvaluator(backend="ragas").evaluate_dataset(
                [{"question": "q", "ground_truth": "gt"}], query_fn=self._query_fn
            )
        adapter.assert_called_once()
        assert report.backend == "ragas"
        assert report.results[0].faithfulness == 0.91
        assert report.results[0].answer_relevance == 0.82

    def test_ragas_failure_degrades_to_heuristic(self):
        with patch(
            "omnigraph_rag.eval.ragas_evaluator._ragas_evaluate",
            side_effect=RuntimeError("ragas exploded"),
        ):
            report = RagasEvaluator(backend="ragas").evaluate_dataset(
                [{"question": "华辰智驾 毛利率", "ground_truth": "毛利率21.4%"}],
                query_fn=self._query_fn,
            )
        assert report.backend == "heuristic"
        assert report.sample_count == 1

    def test_invalid_backend_rejected(self):
        with pytest.raises(ValueError, match="backend"):
            RagasEvaluator(backend="cloud-telepathy")

    def test_evaluate_response_single(self):
        result = RagasEvaluator().evaluate_response(
            "华辰智驾 毛利率", self._query_fn("毛利率?"), ground_truth="毛利率21.4%"
        )
        assert result.faithfulness == 1.0  # answer quotes contexts verbatim


class TestBenchmarkConfig:
    def test_benchmark_yaml_is_valid_and_loaded(self):
        with open(PROJECT_ROOT / "configs" / "eval_benchmark.yaml", encoding="utf-8") as handle:
            cfg = yaml.safe_load(handle)
        benchmark = cfg["benchmark"]
        assert len(benchmark["samples"]) >= 5
        assert {"faithfulness", "answer_relevancy"} <= set(benchmark["metrics"])
        assert all(
            sample.get("question") and sample.get("ground_truth") for sample in benchmark["samples"]
        )
        assert cfg["evaluation"]["backend"] in ("auto", "ragas", "heuristic")
