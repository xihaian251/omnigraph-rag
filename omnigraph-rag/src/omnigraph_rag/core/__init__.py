"""Core layer: strongly-typed data contracts and the document parsing engine."""

from omnigraph_rag.core.schemas import (
    DocumentChunk,
    Entity,
    EntityType,
    ExtractionResult,
    ParseResult,
    ProvenanceEvidence,
    RAGResponse,
    ReflectionEvaluation,
    Relation,
    ScoredChunk,
    build_provenance,
    new_id,
    normalize_entity_name,
)

__all__ = [
    "DocumentChunk",
    "Entity",
    "EntityType",
    "ExtractionResult",
    "ParseResult",
    "ProvenanceEvidence",
    "RAGResponse",
    "ReflectionEvaluation",
    "Relation",
    "ScoredChunk",
    "build_provenance",
    "new_id",
    "normalize_entity_name",
]
