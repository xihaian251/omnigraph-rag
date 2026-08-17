"""Hybrid retrieval: dense vector recall + graph multi-hop recall fused via RRF.

Implements the standard Reciprocal Rank Fusion formula::

    RRF(d) = Σ_{m ∈ M}  1 / (k + r_m(d))      (k = 60 by default)

where ``r_m(d)`` is the rank of document ``d`` in ranking ``m``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from omnigraph_rag.core.schemas import Entity, Relation, ScoredChunk

DEFAULT_RRF_K = 60


def rrf_fuse(rankings: list[Sequence[str]], k: int = DEFAULT_RRF_K) -> dict[str, float]:
    """Fuse several ordered id rankings into one RRF score map."""
    if k < 1:
        raise ValueError("rrf k must be >= 1")
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return dict(scores)


class RetrievalResult(BaseModel):
    """Outcome of one hybrid retrieval pass."""

    chunks: list[ScoredChunk] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    vector_ranking: list[str] = Field(default_factory=list)
    graph_ranking: list[str] = Field(default_factory=list)
    fused_scores: dict[str, float] = Field(default_factory=dict)


class HybridRouter:
    """Two-channel recall: Qdrant ANN + Neo4j subgraph expansion, fused by RRF.

    Graph seeds come from (a) explicit ``expand_entity_names`` (used by the
    self-reflector on its second pass) and (b) the ``entity_names`` metadata
    that the graph builder stamped onto the top vector hits.
    """

    def __init__(
        self,
        vector_store: Any,
        graph_driver: Any | None = None,
        embedding_fn: Callable[[str], list[float]] | None = None,
        rrf_k: int = DEFAULT_RRF_K,
        top_k: int = 8,
        candidate_multiplier: int = 4,
        graph_hops: int = 2,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.vector_store = vector_store
        self.graph_driver = graph_driver
        self.embedding_fn = embedding_fn
        self.rrf_k = rrf_k
        self.top_k = top_k
        self.candidate_multiplier = max(1, candidate_multiplier)
        self.graph_hops = graph_hops

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        expand_entity_names: Sequence[str] = (),
    ) -> RetrievalResult:
        """Run one hybrid retrieval pass and return the fused ranking."""
        effective_top_k = top_k or self.top_k
        candidates = effective_top_k * self.candidate_multiplier

        vector_hits = self.vector_store.search(self._embed(query), top_k=candidates)
        vector_ranking = [hit.chunk.id for hit in vector_hits]
        chunks_by_id: dict[str, ScoredChunk] = {hit.chunk.id: hit for hit in vector_hits}

        seeds = list(dict.fromkeys(expand_entity_names))
        for hit in vector_hits[:effective_top_k]:
            for name in hit.chunk.metadata.get("entity_names") or []:
                if name not in seeds:
                    seeds.append(name)

        graph_ranking: list[str] = []
        entities: list[Entity] = []
        relations: list[Relation] = []
        if self.graph_driver is not None and seeds:
            subgraph = self.graph_driver.query_subgraph(
                seeds, depth=self.graph_hops, limit=candidates * 4
            )
            entities = subgraph.nodes
            relations = subgraph.relations
            # Higher-confidence entities (then relations) steer graph ranking.
            for entity in sorted(entities, key=lambda e: e.confidence, reverse=True):
                graph_ranking = _extend_unique(graph_ranking, entity.source_chunk_ids)
            for relation in sorted(relations, key=lambda r: r.confidence, reverse=True):
                graph_ranking = _extend_unique(graph_ranking, relation.source_chunk_ids)

        fused = rrf_fuse([vector_ranking, graph_ranking], k=self.rrf_k)

        missing = [chunk_id for chunk_id in fused if chunk_id not in chunks_by_id]
        if missing:
            for chunk in self.vector_store.fetch_by_chunk_ids(missing):
                chunks_by_id[chunk.id] = ScoredChunk(chunk=chunk, score=0.0, source="graph")

        selected_ids = sorted(fused, key=lambda cid: fused[cid], reverse=True)[:effective_top_k]
        vector_set, graph_set = set(vector_ranking), set(graph_ranking)
        fused_chunks: list[ScoredChunk] = []
        for chunk_id in selected_ids:
            base = chunks_by_id.get(chunk_id)
            if base is None:
                continue  # id referenced by the graph but unpersisted in the store
            source = (
                "fused"
                if chunk_id in vector_set and chunk_id in graph_set
                else ("vector" if chunk_id in vector_set else "graph")
            )
            fused_chunks.append(
                base.model_copy(update={"score": round(fused[chunk_id], 6), "source": source})
            )

        return RetrievalResult(
            chunks=fused_chunks,
            entities=entities,
            relations=relations,
            vector_ranking=vector_ranking,
            graph_ranking=graph_ranking,
            fused_scores={cid: round(score, 6) for cid, score in fused.items()},
        )

    def _embed(self, text: str) -> list[float]:
        if self.embedding_fn is None:
            raise RuntimeError("HybridRouter requires an embedding_fn to embed queries")
        return [float(value) for value in self.embedding_fn(text)]


def _extend_unique(ranking: list[str], chunk_ids: Sequence[str]) -> list[str]:
    seen = set(ranking)
    for chunk_id in chunk_ids:
        if chunk_id not in seen:
            seen.add(chunk_id)
            ranking.append(chunk_id)
    return ranking
