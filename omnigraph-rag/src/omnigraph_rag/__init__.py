"""OmniGraph-RAG: high-performance Graph-RAG and self-reflective agent engine
for multimodal research reports.

Subpackages:
    core       — Pydantic data contracts and multimodal document parsing.
    graph      — LLM-based entity/relation extraction, Neo4j persistence.
    retrieval  — Qdrant vector store, hybrid RRF routing, Self-RAG reflection.
    server     — FastMCP tool server and FastAPI REST endpoints.
    eval       — RAGAS-based automated evaluation pipeline.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
