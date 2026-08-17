"""Global strongly-typed data contracts for OmniGraph-RAG.

Every module in the system (parser, extractor, graph builder, retrieval
router, reflector, servers, evaluator) exchanges data exclusively through
the Pydantic models defined here, so the whole pipeline is schema-validated
end to end.
"""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_PUNCT_RE = re.compile(r"[^\w\s\u4e00-\u9fff]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

RetrieverSource = Literal["vector", "graph", "fused"]


def new_id(prefix: str = "") -> str:
    """Return a random unique id, optionally prefixed (e.g. ``ent_ab12...``)."""
    raw = uuid.uuid4().hex
    return f"{prefix}_{raw}" if prefix else raw


def normalize_entity_name(name: str) -> str:
    """Canonicalize an entity name for alignment/dedup purposes.

    Strips punctuation (keeping CJK characters), collapses whitespace and
    casefolds, so ``"Alphabet Inc."`` and ``"alphabet inc"`` collide.
    """
    cleaned = _PUNCT_RE.sub(" ", (name or "").strip())
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned.casefold()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class EntityType(str, Enum):
    """Coarse-grained entity taxonomy used across extraction and the graph."""

    COMPANY = "company"
    PERSON = "person"
    PRODUCT = "product"
    TECHNOLOGY = "technology"
    INDUSTRY = "industry"
    METRIC = "metric"
    EVENT = "event"
    LOCATION = "location"
    CONCEPT = "concept"
    OTHER = "other"

    @classmethod
    def _missing_(cls, value: object) -> EntityType | None:
        # Tolerate arbitrary LLM-produced labels by degrading to OTHER.
        if isinstance(value, str):
            return cls.OTHER
        return None


class Entity(BaseModel):
    """A knowledge-graph node candidate extracted from source text."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    id: str = Field(default_factory=lambda: new_id("ent"))
    name: str = Field(..., min_length=1, description="Display name as found in the text.")
    normalized_name: str = Field(
        default="", description="Casefolded punctuation-free canonical key for dedup."
    )
    type: EntityType = EntityType.OTHER
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def _fill_normalized_name(cls, data: Any) -> Any:
        if isinstance(data, dict):
            name = data.get("name") or ""
            if not data.get("normalized_name"):
                data = {**data, "normalized_name": normalize_entity_name(str(name))}
            elif isinstance(data["normalized_name"], str):
                # Re-canonicalize caller-provided keys to keep one invariant form.
                data = {**data, "normalized_name": normalize_entity_name(data["normalized_name"])}
        return data

    @field_validator("aliases", "source_chunk_ids", mode="before")
    @classmethod
    def _coerce_str_list(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)

    def merge(self, other: Entity) -> Entity:
        """Fuse a duplicate entity (same ``normalized_name``) into this one."""
        if self.normalized_name != other.normalized_name:
            raise ValueError(
                f"cannot merge entities with different keys: "
                f"{self.normalized_name!r} != {other.normalized_name!r}"
            )
        aliases = [a for a in other.aliases if a != self.name and a not in self.aliases]
        return Entity(
            id=self.id,
            name=self.name,
            normalized_name=self.normalized_name,
            type=self.type if self.type is not EntityType.OTHER else other.type,
            description=(other.description or self.description),
            aliases=[*self.aliases, other.name, *aliases],
            source_chunk_ids=list(dict.fromkeys([*self.source_chunk_ids, *other.source_chunk_ids])),
            confidence=round(max(self.confidence, other.confidence), 4),
        )


class Relation(BaseModel):
    """A typed edge between two entity nodes."""

    model_config = ConfigDict(validate_assignment=True, extra="forbid")

    id: str = Field(default_factory=lambda: new_id("rel"))
    source_entity_id: str = Field(..., min_length=1)
    target_entity_id: str = Field(..., min_length=1)
    type: str = Field(default="related_to", min_length=1, max_length=64)
    description: str = ""
    weight: float = Field(default=1.0, ge=0.0, le=1.0)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    source_chunk_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _reject_self_loop(self) -> Relation:
        if self.source_entity_id == self.target_entity_id:
            raise ValueError(
                f"self-referential relation is not allowed (entity {self.source_entity_id!r})"
            )
        return self

    @field_validator("source_chunk_ids", mode="before")
    @classmethod
    def _coerce_chunk_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return list(value)


class DocumentChunk(BaseModel):
    """A section-aware text slice of a source document."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: new_id("chk"))
    document_id: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)
    text: str = Field(..., min_length=1)
    section: str = Field(default="root", description="Nearest preceding section heading.")
    page: int = Field(default=1, ge=1)
    char_count: int = Field(default=0, description="Filled automatically from ``text``.")
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] | None = None

    @model_validator(mode="before")
    @classmethod
    def _fill_char_count(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("text"), str):
            data = {**data, "char_count": len(data["text"])}
        return data

    def snippet(self, limit: int = 160) -> str:
        text = " ".join(self.text.split())
        return text if len(text) <= limit else text[: limit - 1] + "…"


class ParseResult(BaseModel):
    """Output bundle of the document parser."""

    document_id: str
    source: str = ""
    chunks: list[DocumentChunk] = Field(default_factory=list)
    page_count: int = 0
    sections: list[str] = Field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)

    @property
    def char_count(self) -> int:
        return sum(c.char_count for c in self.chunks)


class ExtractionResult(BaseModel):
    """Output bundle of the graph extractor for a single extraction pass."""

    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    raw_llm_output: str = ""


class ScoredChunk(BaseModel):
    """A retrieval candidate carrying its fusion score and provenance."""

    chunk: DocumentChunk
    score: float = Field(default=0.0, ge=0.0)
    source: RetrieverSource = "fused"

    @property
    def chunk_id(self) -> str:
        return self.chunk.id


class ReflectionEvaluation(BaseModel):
    """Self-RAG judge verdict for one retrieval→answer iteration."""

    model_config = ConfigDict(validate_assignment=True)

    iteration: int = Field(default=1, ge=1)
    relevant: bool = True
    relevance_score: float = Field(..., ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)
    critique: str = ""
    need_retry: bool = False

    @field_validator("missing_aspects", mode="before")
    @classmethod
    def _coerce_aspects(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return [str(v) for v in value]


class ProvenanceEvidence(BaseModel):
    """Structured citation attached to a final answer."""

    chunk_id: str
    document_id: str
    page: int
    section: str
    score: float = 0.0
    retriever_source: RetrieverSource = "fused"
    snippet: str = ""


def build_provenance(scored: list[ScoredChunk]) -> list[ProvenanceEvidence]:
    """Convert fused retrieval results into structured citation evidence."""
    return [
        ProvenanceEvidence(
            chunk_id=sc.chunk.id,
            document_id=sc.chunk.document_id,
            page=sc.chunk.page,
            section=sc.chunk.section,
            score=round(sc.score, 6),
            retriever_source=sc.source,
            snippet=sc.chunk.snippet(),
        )
        for sc in scored
    ]


class RAGResponse(BaseModel):
    """The final, fully-auditable answer object returned by the engine."""

    query: str
    answer: str = ""
    rewritten_query: str | None = None
    retrieved_chunks: list[ScoredChunk] = Field(default_factory=list)
    entities: list[Entity] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    reflection: ReflectionEvaluation | None = None
    iterations: int = Field(default=1, ge=1)
    provenance: list[ProvenanceEvidence] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)
    created_at: datetime = Field(default_factory=utc_now)
