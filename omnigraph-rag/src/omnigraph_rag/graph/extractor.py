"""LLM-powered entity/relation extraction with name normalization and dedup.

The extractor is provider-agnostic: all model calls are routed through
``litellm.completion`` (JSON mode), and the LLM client is injectable so unit
tests run fully offline with mocked responses.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from omnigraph_rag.core.schemas import (
    DocumentChunk,
    Entity,
    EntityType,
    ExtractionResult,
    Relation,
    normalize_entity_name,
)

try:  # heavy optional dependency — always mocked in unit tests
    import litellm  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover
    litellm = None  # type: ignore[assignment]


MAX_PROMPT_CHARS = 12_000

EXTRACTION_SYSTEM_PROMPT = (
    "You are a meticulous information-extraction engine for equity research "
    "reports and other financial documents. You extract a knowledge graph of "
    "entities and their relations with verbatim names and high precision."
)

EXTRACTION_USER_TEMPLATE = """Extract entities and relations from the text below.

Return STRICT JSON only (no markdown fences, no commentary) matching exactly:
{{
  "entities": [
    {{"name": "<verbatim from text>", "type": "company|person|product|technology|industry|metric|event|location|concept|other", "description": "<one short sentence>", "confidence": 0.0}}
  ],
  "relations": [
    {{"source": "<entity name>", "target": "<entity name>", "type": "<short_snake_case_verb>", "description": "<one short sentence>", "confidence": 0.0}}
  ]
}}

Rules:
- Entity names MUST appear verbatim in the text; do not invent or translate them.
- Every relation endpoint MUST be one of the extracted entity names (exact match).
- Never emit relations whose source equals its target.
- Prefer high recall on companies, products, technologies, metrics and industries.

Text:
{text}
"""

TYPE_ALIASES: dict[str, EntityType] = {
    "org": EntityType.COMPANY,
    "organization": EntityType.COMPANY,
    "organisation": EntityType.COMPANY,
    "corporation": EntityType.COMPANY,
    "firm": EntityType.COMPANY,
    "supplier": EntityType.COMPANY,
    "issuer": EntityType.COMPANY,
    "people": EntityType.PERSON,
    "founder": EntityType.PERSON,
    "executive": EntityType.PERSON,
    "offering": EntityType.PRODUCT,
    "platform": EntityType.TECHNOLOGY,
    "tech": EntityType.TECHNOLOGY,
    "sector": EntityType.INDUSTRY,
    "market": EntityType.INDUSTRY,
    "kpi": EntityType.METRIC,
    "financial_metric": EntityType.METRIC,
    "indicator": EntityType.METRIC,
    "milestone": EntityType.EVENT,
    "place": EntityType.LOCATION,
    "region": EntityType.LOCATION,
    "city": EntityType.LOCATION,
    "topic": EntityType.CONCEPT,
    "theme": EntityType.CONCEPT,
}

_NAME_TRIM_CHARS = "\"'“”‘’ \t"

_REL_TYPE_RE = re.compile(r"[^\w]+")


def normalize_entity_type(label: Any) -> EntityType:
    """Map an arbitrary LLM-produced type label onto the EntityType taxonomy."""
    if isinstance(label, EntityType):
        return label
    token = str(label or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not token:
        return EntityType.OTHER
    if token in EntityType._value2member_map_:  # exact taxonomy hit
        return EntityType(token)
    return TYPE_ALIASES.get(token, EntityType.OTHER)


def normalize_relation_type(label: Any) -> str:
    """Normalize a relation label to a short snake_case verb phrase."""
    token = _REL_TYPE_RE.sub("_", str(label or "").strip().lower()).strip("_")
    return token[:64] or "related_to"


def _clamp01(value: Any, default: float = 0.8) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(1.0, max(0.0, number))


class LLMClient(Protocol):
    """Minimal protocol satisfied by ``litellm`` and by test doubles."""

    def completion(self, **kwargs: Any) -> Any: ...


class GraphExtractor:
    """Extracts a deduplicated entity/relation graph from raw text via an LLM.

    Args:
        model: LiteLLM model string (e.g. ``"gpt-4o-mini"``, ``"qwen/qwen-max"``).
        llm: Injectable LLM client exposing ``completion(**kwargs)``. Defaults
            to the ``litellm`` module; tests inject mocks.
        json_mode: Ask the provider for guaranteed JSON output.
        min_entity_confidence / min_relation_confidence: floor thresholds.
        max_entities / max_relations: hard caps per extraction call.
    """

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 2000,
        timeout_seconds: float = 30.0,
        json_mode: bool = True,
        min_entity_confidence: float = 0.35,
        min_relation_confidence: float = 0.35,
        max_entities: int = 30,
        max_relations: int = 60,
        llm: LLMClient | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.json_mode = json_mode
        self.min_entity_confidence = min_entity_confidence
        self.min_relation_confidence = min_relation_confidence
        self.max_entities = max_entities
        self.max_relations = max_relations
        self.llm = llm if llm is not None else self._default_llm()

    @staticmethod
    def _default_llm() -> Any:
        if litellm is None:
            raise ImportError("litellm is required for extraction — `pip install litellm`")
        return litellm

    # ── public API ────────────────────────────────────────────────────

    def extract(self, text: str, chunk: DocumentChunk | None = None) -> ExtractionResult:
        """Run one extraction pass over ``text`` (optionally bound to a chunk)."""
        raw = self._complete(text)
        try:
            payload = self.parse_llm_json(raw)
        except ValueError as error:
            raise ValueError(f"LLM returned unparsable JSON: {error}") from error
        return self.materialize(payload, chunk_id=chunk.id if chunk else None, raw_output=raw)

    # ── internals ─────────────────────────────────────────────────────

    def _complete(self, text: str) -> str:
        prompt = EXTRACTION_USER_TEMPLATE.format(text=text[:MAX_PROMPT_CHARS])
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_seconds,
        }
        if self.json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        response = self.llm.completion(**kwargs)
        return response.choices[0].message.content

    @staticmethod
    def parse_llm_json(raw: str) -> dict[str, Any]:
        """Parse possibly-fenced / padded LLM output into a JSON object."""
        cleaned = (raw or "").strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("no JSON object found in LLM output")
        payload = json.loads(cleaned[start : end + 1])
        if not isinstance(payload, dict):
            raise ValueError("LLM JSON payload is not an object")
        return payload

    def materialize(
        self,
        payload: dict[str, Any],
        chunk_id: str | None = None,
        raw_output: str = "",
    ) -> ExtractionResult:
        """Turn a decoded LLM payload into validated, deduplicated schemas."""
        chunk_ids = [chunk_id] if chunk_id else []

        entities_by_key: dict[str, Entity] = {}
        order: list[str] = []
        for item in payload.get("entities") or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "").strip().strip(_NAME_TRIM_CHARS).strip()
            if not name or len(name) > 120:
                continue
            confidence = _clamp01(item.get("confidence"))
            if confidence < self.min_entity_confidence:
                continue
            aliases = [a for a in (item.get("aliases") or []) if isinstance(a, str) and a.strip()]
            entity = Entity(
                name=name,
                type=normalize_entity_type(item.get("type")),
                description=str(item.get("description") or "")[:500],
                aliases=aliases,
                source_chunk_ids=list(chunk_ids),
                confidence=confidence,
            )
            key = entity.normalized_name
            if key in entities_by_key:
                entities_by_key[key] = entities_by_key[key].merge(entity)
            else:
                entities_by_key[key] = entity
                order.append(key)

        order = order[: self.max_entities]
        id_by_key = {key: entities_by_key[key].id for key in order}
        entities = [entities_by_key[key] for key in order]

        relations: list[Relation] = []
        seen: set[tuple[str, str, str]] = set()
        for item in payload.get("relations") or []:
            if not isinstance(item, dict) or len(relations) >= self.max_relations:
                break
            source_key = normalize_entity_name(str(item.get("source") or ""))
            target_key = normalize_entity_name(str(item.get("target") or ""))
            if not source_key or not target_key or source_key == target_key:
                continue
            if source_key not in id_by_key or target_key not in id_by_key:
                continue
            confidence = _clamp01(item.get("confidence"))
            if confidence < self.min_relation_confidence:
                continue
            relation_type = normalize_relation_type(item.get("type") or "related_to")
            dedup_key = (source_key, target_key, relation_type)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            relations.append(
                Relation(
                    source_entity_id=id_by_key[source_key],
                    target_entity_id=id_by_key[target_key],
                    type=relation_type,
                    description=str(item.get("description") or "")[:500],
                    confidence=confidence,
                    source_chunk_ids=list(chunk_ids),
                )
            )

        return ExtractionResult(
            entities=entities,
            relations=relations,
            raw_llm_output=raw_output,
        )
