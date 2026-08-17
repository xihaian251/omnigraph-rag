"""FastAPI REST endpoints for OmniGraph-RAG.

* ``POST /api/v1/query`` — Self-RAG question answering.
* ``POST /api/v1/index`` — index a raw text document.
* ``GET  /api/v1/health``— liveness + component readiness.

The service is resolved through the ``get_service`` dependency, so tests (and
production deployments) can swap implementations via ``dependency_overrides``.
"""

from __future__ import annotations

from typing import Any

from fastapi import Depends, FastAPI
from pydantic import BaseModel, Field

from omnigraph_rag import __version__
from omnigraph_rag.server.mcp_server import GraphRAGService, build_default_service


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000, examples=["华辰智驾的毛利率趋势如何？"])
    top_k: int = Field(default=8, ge=1, le=50)


class IndexRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Raw document text to index.")
    document_id: str | None = Field(default=None, max_length=200)


_default_service: GraphRAGService | None = None


def get_service() -> GraphRAGService:
    """FastAPI dependency returning the process-wide service singleton."""
    global _default_service
    if _default_service is None:
        _default_service = build_default_service()
    return _default_service


def set_service(service: GraphRAGService | None) -> None:
    """Override (or reset with ``None``) the process-wide service singleton."""
    global _default_service
    _default_service = service


def create_app(service: GraphRAGService | None = None) -> FastAPI:
    """Application factory; ``service`` optionally pre-seeds the singleton."""
    if service is not None:
        set_service(service)

    app = FastAPI(
        title="OmniGraph-RAG API",
        version=__version__,
        description=(
            "High-performance Graph-RAG & self-reflective agent engine for "
            "multimodal research reports."
        ),
    )

    @app.post("/api/v1/query", tags=["rag"])
    def query(request: QueryRequest, svc: GraphRAGService = Depends(get_service)) -> dict[str, Any]:
        response = svc.query(request.query, top_k=request.top_k)
        return response.model_dump(mode="json")

    @app.post("/api/v1/index", tags=["rag"], status_code=200)
    def index(request: IndexRequest, svc: GraphRAGService = Depends(get_service)) -> dict[str, Any]:
        report = svc.index_text(request.text, document_id=request.document_id)
        return report.model_dump(mode="json")

    @app.get("/api/v1/health", tags=["ops"])
    def health(svc: GraphRAGService = Depends(get_service)) -> dict[str, Any]:
        return svc.health()

    @app.get("/", tags=["ops"])
    def root() -> dict[str, Any]:
        return {"service": "omnigraph-rag", "version": __version__, "docs": "/docs"}

    return app


app = create_app()


def main() -> None:  # pragma: no cover — manual launcher
    """Run the REST API with uvicorn using config defaults."""
    import uvicorn

    from omnigraph_rag.server.mcp_server import load_config

    cfg = load_config().get("server") or {}
    uvicorn.run(
        "omnigraph_rag.server.api:app",
        host=cfg.get("host", "0.0.0.0"),
        port=int(cfg.get("port", 8000)),
        log_level=cfg.get("log_level", "info"),
    )


if __name__ == "__main__":  # pragma: no cover
    main()
