"""Neo4j persistence: pooled driver, batch MERGE ingestion, multi-hop subgraph reads.

The driver is fully mockable — unit tests replace ``neo4j.GraphDatabase`` so no
container is ever required.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, Field

from omnigraph_rag.core.schemas import Entity, Relation

try:  # optional dependency — mocked in unit tests
    from neo4j import GraphDatabase  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    GraphDatabase = None  # type: ignore[assignment]


MERGE_ENTITIES_CYPHER = """
UNWIND $rows AS row
MERGE (e:Entity {id: row.id})
SET e.name = row.name,
    e.normalized_name = row.normalized_name,
    e.type = row.type,
    e.description = row.description,
    e.aliases = row.aliases,
    e.confidence = row.confidence,
    e.source_chunk_ids = row.source_chunk_ids
""".strip()

MERGE_RELATIONS_CYPHER = """
UNWIND $rows AS row
MATCH (s:Entity {id: row.source_entity_id})
MATCH (t:Entity {id: row.target_entity_id})
MERGE (s)-[r:RELATED {id: row.id}]->(t)
SET r.type = row.type,
    r.description = row.description,
    r.weight = row.weight,
    r.confidence = row.confidence,
    r.source_chunk_ids = row.source_chunk_ids,
    r.source_entity_id = row.source_entity_id,
    r.target_entity_id = row.target_entity_id
""".strip()

SUBGRAPH_CYPHER_TEMPLATE = """
MATCH p = (root:Entity)-[:RELATED*1..{depth}]-(other:Entity)
WHERE root.id IN $ids OR root.normalized_name IN $ids
RETURN
  [n IN nodes(p) | properties(n)] AS node_props,
  [r IN relationships(p) | properties(r)] AS rel_props
LIMIT $limit
""".strip()


class SubgraphResult(BaseModel):
    """Multi-hop expansion result returned by :meth:`Neo4jDriver.query_subgraph`."""

    nodes: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)

    @property
    def entity_ids(self) -> list[str]:
        return [node.id for node in self.nodes]


class Neo4jDriver:
    """Thin, production-shaped wrapper around the official Neo4j Bolt driver.

    Features: connection pooling (``max_connection_pool_size``), idempotent
    batch MERGE ingestion, bounded-depth subgraph expansion by entity id or
    normalized name, and a destructive :meth:`clear_graph` for dev/test runs.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "omnigraph-dev",
        database: str = "neo4j",
        max_pool_size: int = 50,
        max_query_depth: int = 3,
    ) -> None:
        if GraphDatabase is None:
            raise ImportError("neo4j driver is required — `pip install neo4j`")
        if max_query_depth < 1:
            raise ValueError("max_query_depth must be >= 1")
        self.uri = uri
        self.database = database
        self.max_query_depth = max_query_depth
        self._driver = GraphDatabase.driver(
            uri,
            auth=(user, password),
            max_connection_pool_size=max_pool_size,
        )

    # ── lifecycle ─────────────────────────────────────────────────────

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> Neo4jDriver:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()

    def health_check(self) -> bool:
        """Return True iff a trivial round-trip query succeeds."""
        try:
            with self._driver.session(database=self.database) as session:
                session.run("RETURN 1 AS ok").single()
            return True
        except Exception:
            return False

    # ── ingestion ─────────────────────────────────────────────────────

    def batch_merge_entities(self, entities: Iterable[Entity]) -> int:
        rows = [
            {
                "id": entity.id,
                "name": entity.name,
                "normalized_name": entity.normalized_name,
                "type": entity.type.value,
                "description": entity.description,
                "aliases": entity.aliases,
                "confidence": entity.confidence,
                "source_chunk_ids": entity.source_chunk_ids,
            }
            for entity in entities
        ]
        if not rows:
            return 0
        self._execute(MERGE_ENTITIES_CYPHER, rows=rows)
        return len(rows)

    def batch_merge_relations(self, relations: Iterable[Relation]) -> int:
        rows = [
            {
                "id": relation.id,
                "source_entity_id": relation.source_entity_id,
                "target_entity_id": relation.target_entity_id,
                "type": relation.type,
                "description": relation.description,
                "weight": relation.weight,
                "confidence": relation.confidence,
                "source_chunk_ids": relation.source_chunk_ids,
            }
            for relation in relations
        ]
        if not rows:
            return 0
        self._execute(MERGE_RELATIONS_CYPHER, rows=rows)
        return len(rows)

    # ── retrieval ─────────────────────────────────────────────────────

    def query_subgraph(
        self,
        entity_ids: Iterable[str],
        depth: int = 2,
        limit: int = 200,
    ) -> SubgraphResult:
        """Expand the graph around seed entities up to ``depth`` hops.

        Seeds may be entity ids or normalized names. Depth is clamped to the
        driver's ``max_query_depth`` to bound query cost.
        """
        seeds = list(dict.fromkeys(entity_ids))
        if not seeds:
            return SubgraphResult()
        bounded_depth = int(depth)
        if bounded_depth < 1:
            raise ValueError("depth must be >= 1")
        bounded_depth = min(bounded_depth, self.max_query_depth)
        records = self._execute(
            SUBGRAPH_CYPHER_TEMPLATE.format(depth=bounded_depth),
            ids=seeds,
            limit=int(limit),
        )
        return self._parse_subgraph_records(records)

    def clear_graph(self) -> None:
        """Delete all Entity nodes and adjacent edges (dev/test helper)."""
        self._execute("MATCH (n:Entity) DETACH DELETE n")

    # ── internals ─────────────────────────────────────────────────────

    def _execute(self, query: str, **params: Any) -> list[dict[str, Any]]:
        with self._driver.session(database=self.database) as session:
            result = session.run(query, **params)
            return [record.data() for record in result]

    @staticmethod
    def _parse_subgraph_records(records: list[dict[str, Any]]) -> SubgraphResult:
        nodes_by_id: dict[str, Entity] = {}
        relations_by_id: dict[str, Relation] = {}
        for record in records:
            for props in record.get("node_props") or []:
                node_id = (props or {}).get("id")
                if node_id and node_id not in nodes_by_id:
                    try:
                        nodes_by_id[node_id] = Entity.model_validate(props)
                    except Exception:  # tolerate partially-written nodes
                        continue
            for props in record.get("rel_props") or []:
                relation_id = (props or {}).get("id")
                if relation_id and relation_id not in relations_by_id:
                    try:
                        relations_by_id[relation_id] = Relation.model_validate(props)
                    except Exception:
                        continue
        return SubgraphResult(
            nodes=list(nodes_by_id.values()), relations=list(relations_by_id.values())
        )
