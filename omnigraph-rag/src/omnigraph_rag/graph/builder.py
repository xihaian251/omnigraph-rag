"""Graph build orchestrator: extraction → entity disambiguation → persistence.

Runs the LLM extractor chunk-by-chunk, fuses duplicate entities across chunks
(canonical ``normalized_name`` keying with alias union), remaps relation
endpoints onto the surviving entity ids, then batch-writes the graph to Neo4j
and the embedded chunks to Qdrant.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel, Field

from omnigraph_rag.core.schemas import DocumentChunk, Entity, Relation
from omnigraph_rag.graph.extractor import GraphExtractor
from omnigraph_rag.retrieval.vector_store import QdrantVectorStore


class BuildReport(BaseModel):
    """Summary of one graph-building run."""

    document_ids: list[str] = Field(default_factory=list)
    chunk_count: int = 0
    entity_count: int = 0
    relation_count: int = 0
    vector_count: int = 0
    merged_entity_duplicates: int = 0
    graph_written: bool = False
    vectors_written: bool = False
    duration_ms: float = 0.0


class GraphBuilder:
    """Composes extractor + Neo4j driver + vector store into one pipeline."""

    def __init__(
        self,
        extractor: GraphExtractor,
        graph_driver: Any | None = None,
        vector_store: QdrantVectorStore | None = None,
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self.extractor = extractor
        self.graph_driver = graph_driver
        self.vector_store = vector_store
        self.embedding_fn = embedding_fn

    def build(self, chunks: Iterable[DocumentChunk]) -> BuildReport:
        started = time.perf_counter()
        chunks = list(chunks)

        merged_entities: dict[str, Entity] = {}
        id_remap: dict[str, str] = {}
        relations_by_key: dict[tuple[str, str, str], Relation] = {}
        merged_duplicates = 0

        for chunk in chunks:
            result = self.extractor.extract(chunk.text, chunk=chunk)
            chunk_entity_keys: list[str] = []

            for entity in result.entities:
                key = entity.normalized_name
                chunk_entity_keys.append(key)
                if key in merged_entities:
                    merged_entities[key] = merged_entities[key].merge(entity)
                    id_remap[entity.id] = merged_entities[key].id
                    merged_duplicates += 1
                else:
                    merged_entities[key] = entity
                    id_remap[entity.id] = entity.id

            if chunk_entity_keys:
                names = {merged_entities[key].name for key in chunk_entity_keys}
                chunk.metadata = {**chunk.metadata, "entity_names": sorted(names)}

            for relation in result.relations:
                source_id = id_remap.get(relation.source_entity_id)
                target_id = id_remap.get(relation.target_entity_id)
                if not source_id or not target_id or source_id == target_id:
                    continue
                relation_key = (source_id, target_id, relation.type)
                remapped = relation.model_copy(
                    update={"source_entity_id": source_id, "target_entity_id": target_id}
                )
                existing = relations_by_key.get(relation_key)
                if existing is None:
                    relations_by_key[relation_key] = remapped
                else:
                    relations_by_key[relation_key] = existing.model_copy(
                        update={
                            "confidence": max(existing.confidence, remapped.confidence),
                            "weight": max(existing.weight, remapped.weight),
                            "source_chunk_ids": list(
                                dict.fromkeys(
                                    [*existing.source_chunk_ids, *remapped.source_chunk_ids]
                                )
                            ),
                            "description": remapped.description or existing.description,
                        }
                    )

        entities = list(merged_entities.values())
        relations = list(relations_by_key.values())

        graph_written = False
        if self.graph_driver is not None and entities:
            self.graph_driver.batch_merge_entities(entities)
            if relations:
                self.graph_driver.batch_merge_relations(relations)
            graph_written = True

        vector_count = 0
        if self.vector_store is not None:
            for chunk in chunks:
                if chunk.embedding is None and self.embedding_fn is not None:
                    chunk.embedding = [float(v) for v in self.embedding_fn(chunk.text)]
            vector_count = self.vector_store.upsert_chunks(chunks)

        return BuildReport(
            document_ids=sorted({chunk.document_id for chunk in chunks}),
            chunk_count=len(chunks),
            entity_count=len(entities),
            relation_count=len(relations),
            vector_count=vector_count,
            merged_entity_duplicates=merged_duplicates,
            graph_written=graph_written,
            vectors_written=vector_count > 0,
            duration_ms=round((time.perf_counter() - started) * 1000, 2),
        )
