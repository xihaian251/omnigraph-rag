"""Unit tests for the global Pydantic data contracts (core.schemas)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from omnigraph_rag.core.schemas import (
    DocumentChunk,
    Entity,
    EntityType,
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


class TestHelpers:
    def test_new_id_has_optional_prefix_and_is_unique(self):
        first = new_id("ent")
        second = new_id("ent")
        assert first.startswith("ent_") and second.startswith("ent_")
        assert first != second
        assert len(new_id()) == 32  # bare uuid hex

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("Alphabet Inc.", "alphabet inc"),
            ("  OPENAI,  Inc. ", "openai inc"),
            ("华为技术有限公司", "华为技术有限公司"),
            ("T-1000 (终版)!", "t 1000 终版"),
            ("", ""),
        ],
    )
    def test_normalize_entity_name(self, raw: str, expected: str):
        assert normalize_entity_name(raw) == expected


class TestEntity:
    def test_normalized_name_autofilled_from_display_name(self):
        entity = Entity(name="Alphabet Inc.")
        assert entity.normalized_name == "alphabet inc"

    def test_arbitrary_llm_type_label_degrades_to_other(self):
        assert Entity(name="X", type="galactic_corporation").type is EntityType.OTHER

    def test_known_type_is_preserved(self):
        assert Entity(name="X", type="company").type is EntityType.COMPANY

    def test_confidence_bounds_enforced(self):
        with pytest.raises(ValidationError):
            Entity(name="X", confidence=1.5)
        with pytest.raises(ValidationError):
            Entity(name="X", confidence=-0.1)

    def test_empty_name_rejected(self):
        with pytest.raises(ValidationError):
            Entity(name="")

    def test_merge_fuses_aliases_chunks_and_best_type(self):
        base = Entity(
            name="华辰智驾",
            type=EntityType.OTHER,
            source_chunk_ids=["chk_1"],
            confidence=0.6,
        )
        duplicate = Entity(
            name="华辰智驾（武汉）",
            normalized_name="华辰智驾",
            type=EntityType.COMPANY,
            source_chunk_ids=["chk_2"],
            confidence=0.9,
        )
        merged = base.merge(duplicate)
        assert merged.id == base.id
        assert merged.type is EntityType.COMPANY
        assert merged.confidence == 0.9
        assert merged.source_chunk_ids == ["chk_1", "chk_2"]
        assert "华辰智驾（武汉）" in merged.aliases

    def test_merge_rejects_mismatched_keys(self):
        with pytest.raises(ValueError, match="cannot merge"):
            Entity(name="Alpha").merge(Entity(name="Beta"))


class TestRelation:
    def test_self_loop_rejected(self):
        with pytest.raises(ValidationError, match="self-referential"):
            Relation(source_entity_id="e1", target_entity_id="e1", type="owns")

    def test_string_chunk_ids_are_coerced_to_list(self):
        relation = Relation(source_entity_id="e1", target_entity_id="e2", source_chunk_ids="chk_9")
        assert relation.source_chunk_ids == ["chk_9"]

    def test_confidence_and_weight_bounds(self):
        with pytest.raises(ValidationError):
            Relation(source_entity_id="e1", target_entity_id="e2", confidence=2.0)
        with pytest.raises(ValidationError):
            Relation(source_entity_id="e1", target_entity_id="e2", weight=-0.5)


class TestDocumentChunk:
    def test_char_count_autofilled(self):
        chunk = DocumentChunk(document_id="d1", chunk_index=0, text="12345")
        assert chunk.char_count == 5

    def test_blank_text_rejected(self):
        with pytest.raises(ValidationError):
            DocumentChunk(document_id="d1", chunk_index=0, text="")

    def test_snippet_truncates_with_ellipsis(self):
        chunk = DocumentChunk(document_id="d1", chunk_index=0, text="长" * 300)
        snippet = chunk.snippet(limit=50)
        assert len(snippet) == 50 and snippet.endswith("…")


class TestParseResult:
    def test_derived_stats(self, make_chunks):
        result = ParseResult(document_id="d1", chunks=make_chunks(3))
        assert result.chunk_count == 3
        assert result.char_count == sum(c.char_count for c in result.chunks)


class TestReflectionAndResponse:
    def test_missing_aspects_string_is_coerced(self):
        evaluation = ReflectionEvaluation(relevance_score=0.4, missing_aspects="毛利率对比")
        assert evaluation.missing_aspects == ["毛利率对比"]

    def test_relevance_score_bounds(self):
        with pytest.raises(ValidationError):
            ReflectionEvaluation(relevance_score=1.2)

    def test_build_provenance_maps_scored_chunks(self, make_chunks):
        scored = [
            ScoredChunk(chunk=make_chunks(1)[0], score=0.0416, source="vector"),
        ]
        provenance = build_provenance(scored)
        assert len(provenance) == 1
        evidence: ProvenanceEvidence = provenance[0]
        assert evidence.chunk_id == scored[0].chunk.id
        assert evidence.retriever_source == "vector"
        assert evidence.section == "1 业务概览"

    def test_rag_response_serialization_roundtrip(
        self, make_chunks, sample_entities, sample_relations
    ):
        response = RAGResponse(
            query="华辰智驾的毛利率如何？",
            answer="2025年毛利率21.4%，同比提升3.1个百分点。",
            retrieved_chunks=[ScoredChunk(chunk=make_chunks(2)[0], score=0.032)],
            entities=sample_entities,
            relations=sample_relations,
            reflection=ReflectionEvaluation(
                iteration=1, relevance_score=0.91, relevant=True, missing_aspects=[]
            ),
            iterations=1,
            provenance=[],
            latency_ms=12.5,
        )
        payload = response.model_dump(mode="json")
        revived = RAGResponse.model_validate(payload)
        assert revived == response
        assert revived.reflection is not None and revived.reflection.relevant is True
