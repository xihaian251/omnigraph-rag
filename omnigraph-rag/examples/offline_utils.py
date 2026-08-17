"""Offline backends for the bundled examples — zero network, fully deterministic.

Provides:
* ``LexicalEmbedder``       — stable hashed-bigram bag-of-words vectors.
* ``InMemoryVectorStore``   — exact-cosine stand-in for Qdrant.
* ``InMemoryGraphDriver``   — BFS subgraph stand-in for Neo4j.
* ``SeededExtractor``       — dictionary-based stand-in for the LLM extractor.
* ``build_offline_service`` — a fully-wired GraphRAGService over the demo corpus.
"""

from __future__ import annotations

import sys
import zlib
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from omnigraph_rag.core.parser import ReportParser  # noqa: E402
from omnigraph_rag.core.sample_data import (  # noqa: E402
    FABLE_DOCUMENT_ID,
    FABLE_REPORT_PAGES,
    SEEDED_ENTITIES,
    SEEDED_RELATIONS,
)
from omnigraph_rag.core.schemas import (  # noqa: E402
    DocumentChunk,
    Entity,
    ExtractionResult,
    Relation,
    ScoredChunk,
)
from omnigraph_rag.core.tokenize import token_set  # noqa: E402
from omnigraph_rag.graph.neo4j_driver import SubgraphResult  # noqa: E402
from omnigraph_rag.server.mcp_server import GraphRAGService  # noqa: E402


class LexicalEmbedder:
    """Deterministic hashed-bigram embedder (cosine-compatible).

    Unlike ``DeterministicEmbedder`` (random per-text), these vectors carry
    lexical semantics, so the offline demo behaves like a real (weak) RAG.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def __call__(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float64)
        for token in token_set(text):
            index = zlib.crc32(token.encode("utf-8")) % self.dim
            vector[index] += 1.0
        norm = float(np.linalg.norm(vector))
        return (vector / norm if norm > 0 else vector).tolist()


class InMemoryVectorStore:
    """Minimal Qdrant-compatible store: upsert / cosine search / fetch by id."""

    def __init__(self) -> None:
        self._chunks: dict[str, DocumentChunk] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def upsert_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        count = 0
        for chunk in chunks:
            if chunk.embedding is None:
                continue
            self._chunks[chunk.id] = chunk
            self._vectors[chunk.id] = np.asarray(chunk.embedding, dtype=np.float64)
            count += 1
        return count

    def search(self, query_vector: Sequence[float], top_k: int = 8) -> list[ScoredChunk]:
        query = np.asarray(query_vector, dtype=np.float64)
        query_norm = float(np.linalg.norm(query))
        if query_norm == 0 or not self._vectors:
            return []
        scored: list[tuple[float, str]] = []
        for chunk_id, vector in self._vectors.items():
            denominator = query_norm * float(np.linalg.norm(vector))
            score = float(np.dot(query, vector) / denominator) if denominator else 0.0
            scored.append((score, chunk_id))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            ScoredChunk(chunk=self._chunks[chunk_id], score=round(score, 6), source="vector")
            for score, chunk_id in scored[: int(top_k)]
        ]

    def fetch_by_chunk_ids(self, chunk_ids: Sequence[str]) -> list[DocumentChunk]:
        return [self._chunks[cid] for cid in dict.fromkeys(chunk_ids) if cid in self._chunks]


class InMemoryGraphDriver:
    """Minimal Neo4j-compatible driver: batch MERGE + BFS ``query_subgraph``.

    Seeds match by entity id, normalized name, or substring containment — a
    small in-memory enhancement over the exact-match Cypher used in Neo4j.
    """

    def __init__(self) -> None:
        self._by_key: dict[str, Entity] = {}
        self._by_id: dict[str, Entity] = {}
        self._relations: list[Relation] = []

    def batch_merge_entities(self, entities: Iterable[Entity]) -> int:
        count = 0
        for entity in entities:
            existing = self._by_key.get(entity.normalized_name)
            if existing is None:
                self._by_key[entity.normalized_name] = entity
                self._by_id[entity.id] = entity
            else:
                merged = existing.merge(entity)
                self._by_key[merged.normalized_name] = merged
                self._by_id[merged.id] = merged
            count += 1
        return count

    def batch_merge_relations(self, relations: Iterable[Relation]) -> int:
        known = set(self._by_id)
        kept = [r for r in relations if r.source_entity_id in known and r.target_entity_id in known]
        self._relations.extend(kept)
        return len(kept)

    def query_subgraph(
        self, entity_ids: Iterable[str], depth: int = 2, limit: int = 200
    ) -> SubgraphResult:
        seeds = self._resolve_seeds(entity_ids)
        if not seeds:
            return SubgraphResult()
        nodes: dict[str, Entity] = {e.id: e for e in seeds}
        edges: dict[str, Relation] = {}
        visited = set(nodes)
        frontier = set(nodes)
        for _ in range(max(1, depth)):
            next_frontier: set[str] = set()
            for relation in self._relations:
                if relation.id in edges:
                    continue
                if relation.source_entity_id in frontier or relation.target_entity_id in frontier:
                    edges[relation.id] = relation
                    next_frontier.update({relation.source_entity_id, relation.target_entity_id})
            for entity_id in next_frontier - visited:
                entity = self._by_id.get(entity_id)
                if entity is not None:
                    nodes[entity_id] = entity
                    visited.add(entity_id)
            frontier = next_frontier - visited
            if not frontier or len(nodes) >= limit:
                break
        return SubgraphResult(
            nodes=list(nodes.values())[:limit], relations=list(edges.values())[:limit]
        )

    def clear_graph(self) -> None:
        self._by_key.clear()
        self._by_id.clear()
        self._relations.clear()

    def _resolve_seeds(self, entity_ids: Iterable[str]) -> list[Entity]:
        seeds: dict[str, Entity] = {}
        for raw in entity_ids:
            probe = str(raw).strip().casefold()
            if not probe:
                continue
            for entity in self._by_key.values():
                if (
                    entity.id == raw
                    or entity.normalized_name == probe
                    or probe in entity.normalized_name
                    or entity.normalized_name in probe
                ):
                    seeds[entity.id] = entity
        return list(seeds.values())


class SeededExtractor:
    """Dictionary-based extractor: matches seeded entities by substring."""

    def __init__(
        self,
        entities: dict[str, tuple[Any, str]] | None = None,
        relations: list[tuple[str, str, str, str]] | None = None,
    ) -> None:
        self.entities = entities if entities is not None else SEEDED_ENTITIES
        self.relations = relations if relations is not None else SEEDED_RELATIONS

    def extract(self, text: str, chunk: DocumentChunk | None = None) -> ExtractionResult:
        chunk_ids = [chunk.id] if chunk else []
        matched: list[Entity] = []
        for name, (entity_type, description) in self.entities.items():
            if name in text:
                matched.append(
                    Entity(
                        name=name,
                        type=entity_type,
                        description=description,
                        source_chunk_ids=list(chunk_ids),
                        confidence=0.9,
                    )
                )
        ids = {entity.name: entity.id for entity in matched}
        relations = [
            Relation(
                source_entity_id=ids[source],
                target_entity_id=ids[target],
                type=relation_type,
                description=description,
                source_chunk_ids=list(chunk_ids),
                confidence=0.85,
            )
            for source, target, relation_type, description in self.relations
            if source in ids and target in ids
        ]
        return ExtractionResult(entities=matched, relations=relations)


def build_offline_service(
    top_k: int = 6,
    graph_hops: int = 2,
    max_iterations: int = 2,
    graph_enabled: bool = True,
) -> GraphRAGService:
    """Assemble a fully offline GraphRAGService with the demo corpus indexed."""
    embedder = LexicalEmbedder()
    vector_store = InMemoryVectorStore()
    graph_driver = InMemoryGraphDriver() if graph_enabled else None
    service = GraphRAGService(
        parser=ReportParser(max_chunk_chars=600, min_chunk_chars=60),
        extractor=SeededExtractor(),
        graph_driver=graph_driver,
        vector_store=vector_store,
        embedding_fn=embedder,
        top_k=top_k,
        graph_hops=graph_hops,
        relevance_threshold=0.75,
        max_iterations=max_iterations,
    )
    parsed = service.parser.parse_pages(
        FABLE_REPORT_PAGES, document_id=FABLE_DOCUMENT_ID, source="demo://fable-report.pdf"
    )
    service._builder.build(parsed.chunks)  # noqa: SLF001 — example wiring, same package family
    return service


def build_naive_service(top_k: int = 6) -> GraphRAGService:
    """Vector-only baseline: no graph expansion, no reflective retry."""
    return build_offline_service(top_k=top_k, graph_enabled=False, max_iterations=1)
