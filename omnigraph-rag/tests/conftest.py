"""Global pytest fixtures & shared offline test doubles.

Every test in this suite runs fully offline: Neo4j, Qdrant, LLM APIs and
pdfplumber are always replaced by ``unittest.mock`` doubles defined here or
in the per-module test files.
"""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:  # belt-and-braces alongside `pythonpath` ini option
    sys.path.insert(0, str(SRC_ROOT))

from omnigraph_rag.core.sample_data import FABLE_REPORT_PAGES
from omnigraph_rag.core.schemas import DocumentChunk, Entity, EntityType, Relation  # noqa: E402

PROJECT_ROOT = SRC_ROOT.parent


@pytest.fixture
def report_pages() -> list[str]:
    return copy.deepcopy(FABLE_REPORT_PAGES)


@pytest.fixture
def make_chunks() -> Callable[..., list[DocumentChunk]]:
    """Factory producing deterministic, distinct DocumentChunks."""

    def _factory(
        n: int,
        document_id: str = "doc-demo",
        prefix: str = "华辰智驾业务分析片段",
        section: str = "1 业务概览",
    ) -> list[DocumentChunk]:
        return [
            DocumentChunk(
                document_id=document_id,
                chunk_index=i,
                text=f"{prefix} #{i}：域控制器定点车型持续增加，营收保持高速增长。",
                section=section,
                page=i + 1,
                metadata={"source": "demo://report.pdf"},
            )
            for i in range(n)
        ]

    return _factory


@pytest.fixture
def sample_entities() -> list[Entity]:
    return [
        Entity(name="华辰智驾", type=EntityType.COMPANY, description="智能驾驶Tier-1供应商"),
        Entity(name="英伟达 Orin", type=EntityType.PRODUCT, description="车规级SoC平台"),
        Entity(name="干线物流", type=EntityType.INDUSTRY, description="L4自动驾驶应用场景"),
        Entity(name="武汉光谷", type=EntityType.LOCATION, description="公司总部所在地"),
    ]


@pytest.fixture
def sample_relations(sample_entities: list[Entity]) -> list[Relation]:
    ids = {e.name: e.id for e in sample_entities}
    return [
        Relation(
            source_entity_id=ids["华辰智驾"],
            target_entity_id=ids["英伟达 Orin"],
            type="adopts_platform",
            description="域控制器支持英伟达Orin平台",
        ),
        Relation(
            source_entity_id=ids["华辰智驾"],
            target_entity_id=ids["干线物流"],
            type="operates_in",
            description="L4方案落地干线物流场景",
        ),
    ]


@pytest.fixture
def config_data() -> dict:
    """Load the shipped default config (pure YAML parsing, no side effects)."""
    import yaml

    with open(PROJECT_ROOT / "configs" / "config.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)
