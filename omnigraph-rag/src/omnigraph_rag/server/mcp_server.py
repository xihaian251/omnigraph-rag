"""FastMCP standard tool server exposing the OmniGraph-RAG engine.

Tools exposed (MCP-protocol compliant, directly usable from Claude Desktop,
Cursor, or any MCP client):

* ``query_graph_rag``           — Self-RAG question answering with provenance.
* ``extract_document_topology`` — entity/relation extraction without storage.
* ``index_document``            — parse → extract → persist a raw document.

The service facade is injectable; tests pass fakes, production builds the
real Neo4j + Qdrant + LiteLLM wiring from ``configs/config.yaml``.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from omnigraph_rag import __version__
from omnigraph_rag.core.parser import ReportParser
from omnigraph_rag.core.schemas import ExtractionResult, RAGResponse
from omnigraph_rag.graph import extractor as extractor_module
from omnigraph_rag.graph.builder import BuildReport, GraphBuilder
from omnigraph_rag.graph.extractor import GraphExtractor
from omnigraph_rag.graph.neo4j_driver import Neo4jDriver
from omnigraph_rag.retrieval.hybrid_router import HybridRouter
from omnigraph_rag.retrieval.self_reflector import SelfReflector
from omnigraph_rag.retrieval.vector_store import DeterministicEmbedder, QdrantVectorStore

logger = logging.getLogger(__name__)

MCP_SERVER_NAME = "omnigraph-rag"
DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML system config (path override or ``OMNIGRAPH_CONFIG``)."""
    config_path = Path(path or os.environ.get("OMNIGRAPH_CONFIG") or DEFAULT_CONFIG_PATH)
    with open(config_path, encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


class GraphRAGService:
    """Facade wiring parser, extractor, graph, vectors and reflection together."""

    def __init__(
        self,
        parser: ReportParser,
        extractor: GraphExtractor,
        graph_driver: Any | None = None,
        vector_store: QdrantVectorStore | None = None,
        embedding_fn: Callable[[str], list[float]] | None = None,
        *,
        rrf_k: int = 60,
        top_k: int = 8,
        candidate_multiplier: int = 4,
        graph_hops: int = 2,
        relevance_threshold: float = 0.75,
        max_iterations: int = 2,
    ) -> None:
        self.parser = parser
        self.extractor = extractor
        self.graph_driver = graph_driver
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn
        self._builder = GraphBuilder(
            extractor=extractor,
            graph_driver=graph_driver,
            vector_store=vector_store,
            embedding_fn=embedding_fn,
        )
        self._router = HybridRouter(
            vector_store=vector_store,
            graph_driver=graph_driver,
            embedding_fn=embedding_fn,
            rrf_k=rrf_k,
            top_k=top_k,
            candidate_multiplier=candidate_multiplier,
            graph_hops=graph_hops,
        )
        self._reflector = SelfReflector(
            router=self._router,
            llm=getattr(extractor, "llm", None),
            model=getattr(extractor, "model", "gpt-4o-mini"),
            relevance_threshold=relevance_threshold,
            max_iterations=max_iterations,
        )

    # ── operations ────────────────────────────────────────────────────

    def query(self, query: str, top_k: int = 8) -> RAGResponse:
        """Run the full Self-RAG loop and return the auditable answer."""
        return self._reflector.run(query, top_k=top_k)

    def index_text(self, text: str, document_id: str | None = None) -> BuildReport:
        """Chunk → extract → disambiguate → persist a raw text document."""
        parsed = self.parser.parse_text(text, document_id=document_id or "inline-doc")
        return self._builder.build(parsed.chunks)

    def index_pdf(self, path: str | Path, document_id: str | None = None) -> BuildReport:
        """Index a PDF research report."""
        parsed = self.parser.parse_pdf(path, document_id=document_id)
        return self._builder.build(parsed.chunks)

    def extract_topology(self, text: str) -> ExtractionResult:
        """Pure extraction pass (no storage writes)."""
        return self.extractor.extract(text)

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "graph_ready": self.graph_driver is not None,
            "vector_ready": self.vector_store is not None,
        }


def _litellm_embedding_fn(model: str, api_key_env: str) -> Callable[[str], list[float]]:
    def embed(text: str) -> list[float]:
        response = extractor_module.litellm.embedding(
            model=model, input=[text], api_key=os.environ.get(api_key_env)
        )
        return list(response.data[0]["embedding"])

    return embed


def build_default_service(config: dict[str, Any] | None = None) -> GraphRAGService:
    """Assemble the production service from config (mock-friendly failure modes)."""
    cfg = config or load_config()
    llm_cfg = cfg.get("llm") or {}
    emb_cfg = cfg.get("embedding") or {}
    graph_cfg = cfg.get("graph") or {}
    neo4j_cfg = graph_cfg.get("neo4j") or {}
    extract_cfg = graph_cfg.get("extraction") or {}
    retrieval_cfg = cfg.get("retrieval") or {}
    reflection_cfg = cfg.get("reflection") or {}
    parser_cfg = cfg.get("parser") or {}

    llm = extractor_module.litellm
    if llm is None:
        raise RuntimeError(
            "LiteLLM is not installed — run `pip install litellm` to power extraction & answers"
        )

    extractor = GraphExtractor(
        model=llm_cfg.get("model", "gpt-4o-mini"),
        temperature=float(llm_cfg.get("temperature", 0.0)),
        max_tokens=int(llm_cfg.get("max_tokens", 2000)),
        timeout_seconds=float(llm_cfg.get("timeout_seconds", 30)),
        json_mode=bool(llm_cfg.get("json_mode", True)),
        min_entity_confidence=float(extract_cfg.get("min_entity_confidence", 0.35)),
        min_relation_confidence=float(extract_cfg.get("min_relation_confidence", 0.35)),
        max_entities=int(extract_cfg.get("max_entities_per_chunk", 30)),
        max_relations=int(extract_cfg.get("max_relations_per_chunk", 60)),
        llm=llm,
    )

    vector_cfg = retrieval_cfg.get("vector") or {}
    try:
        vector_store = QdrantVectorStore(
            url=vector_cfg.get("url", "http://localhost:6333"),
            collection=vector_cfg.get("collection", "omnigraph_chunks"),
            vector_dim=int(emb_cfg.get("dim", 1536)),
            prefer_grpc=bool(vector_cfg.get("prefer_grpc", False)),
        )
    except ImportError as error:
        raise RuntimeError(
            "qdrant-client is not installed — run `pip install qdrant-client`"
        ) from error

    graph_driver: Neo4jDriver | None = None
    try:
        graph_driver = Neo4jDriver(
            uri=neo4j_cfg.get("uri", "bolt://localhost:7687"),
            user=neo4j_cfg.get("user", "neo4j"),
            password=neo4j_cfg.get("password", "omnigraph-dev"),
            database=neo4j_cfg.get("database", "neo4j"),
            max_pool_size=int(neo4j_cfg.get("max_pool_size", 50)),
            max_query_depth=int(neo4j_cfg.get("max_query_depth", 3)),
        )
    except ImportError:
        logger.warning("neo4j driver missing — running in vector-only mode")

    embedding_dim = int(emb_cfg.get("dim", 1536))
    api_key_env = emb_cfg.get("api_key_env", "OPENAI_API_KEY")
    if os.environ.get(api_key_env):
        embedding_fn = _litellm_embedding_fn(
            emb_cfg.get("model", "text-embedding-3-small"), api_key_env
        )
    else:
        logger.warning(
            "%s not set — falling back to DeterministicEmbedder (demo-quality vectors)",
            api_key_env,
        )
        embedding_fn = DeterministicEmbedder(dim=embedding_dim)

    return GraphRAGService(
        parser=ReportParser(
            max_chunk_chars=int(parser_cfg.get("max_chunk_chars", 1200)),
            min_chunk_chars=int(parser_cfg.get("min_chunk_chars", 120)),
        ),
        extractor=extractor,
        graph_driver=graph_driver,
        vector_store=vector_store,
        embedding_fn=embedding_fn,
        rrf_k=int(retrieval_cfg.get("rrf_k", 60)),
        top_k=int(retrieval_cfg.get("top_k", 8)),
        candidate_multiplier=int(retrieval_cfg.get("candidate_multiplier", 4)),
        graph_hops=int(retrieval_cfg.get("graph_hops", 2)),
        relevance_threshold=float(reflection_cfg.get("relevance_threshold", 0.75)),
        max_iterations=int(reflection_cfg.get("max_iterations", 2)),
    )


# Registry of the raw (undecorated) tool callables — kept for direct testing.
RAW_TOOLS: dict[str, Callable[..., dict]] = {}


def _summarize_response(response: RAGResponse) -> dict[str, Any]:
    names = {entity.id: entity.name for entity in response.entities}
    reflection = response.reflection
    return {
        "query": response.query,
        "answer": response.answer,
        "rewritten_query": response.rewritten_query,
        "iterations": response.iterations,
        "relevance_score": None if reflection is None else reflection.relevance_score,
        "missing_aspects": [] if reflection is None else reflection.missing_aspects,
        "provenance": [evidence.model_dump(mode="json") for evidence in response.provenance],
        "entities": [
            {"name": entity.name, "type": entity.type.value, "description": entity.description}
            for entity in response.entities
        ],
        "relations": [
            {
                "source": names.get(relation.source_entity_id, relation.source_entity_id),
                "target": names.get(relation.target_entity_id, relation.target_entity_id),
                "type": relation.type,
            }
            for relation in response.relations
        ],
        "latency_ms": response.latency_ms,
    }


def create_mcp_server(service: GraphRAGService | None = None) -> Any:
    """Build the FastMCP application with OmniGraph-RAG tools registered."""
    try:
        from fastmcp import FastMCP
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("fastmcp is required — `pip install fastmcp`") from error

    svc = service if service is not None else build_default_service()
    mcp = FastMCP(MCP_SERVER_NAME)

    @mcp.tool()
    def query_graph_rag(query: str, top_k: int = 8) -> dict:
        """Answer a question over the indexed knowledge graph.

        Runs the Self-RAG loop (hybrid retrieval → reflection → optional query
        rewrite → re-retrieval) and returns the answer with structured
        provenance evidence, entities and relations.
        """
        return _summarize_response(svc.query(query, top_k=top_k))

    @mcp.tool()
    def extract_document_topology(text: str) -> dict:
        """Extract the entity/relation topology of raw text (no storage writes).

        Returns normalized, deduplicated entities and named relations — ideal
        for understanding document structure before indexing.
        """
        result = svc.extract_topology(text)
        names = {entity.id: entity.name for entity in result.entities}
        return {
            "entities": [
                {
                    "name": entity.name,
                    "type": entity.type.value,
                    "description": entity.description,
                    "confidence": entity.confidence,
                }
                for entity in result.entities
            ],
            "relations": [
                {
                    "source": names.get(relation.source_entity_id, relation.source_entity_id),
                    "target": names.get(relation.target_entity_id, relation.target_entity_id),
                    "type": relation.type,
                    "description": relation.description,
                }
                for relation in result.relations
            ],
        }

    @mcp.tool()
    def index_document(text: str, document_id: str = "inline-doc") -> dict:
        """Index a document: parse → extract → disambiguate → Neo4j + Qdrant.

        Returns a BuildReport describing entity/relation/vector counts.
        """
        return svc.index_text(text, document_id=document_id).model_dump(mode="json")

    RAW_TOOLS.clear()
    for tool_fn in (query_graph_rag, extract_document_topology, index_document):
        RAW_TOOLS[tool_fn.__name__] = tool_fn

    return mcp


def run_mcp_server(service: GraphRAGService | None = None, transport: str = "stdio") -> None:
    """Entry point for `python -m omnigraph_rag.server.mcp_server`."""
    mcp = create_mcp_server(service)
    mcp.run(transport=transport)


if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    run_mcp_server()
