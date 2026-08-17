"""Serving layer: FastMCP standard tools and FastAPI REST endpoints."""

from omnigraph_rag.server.api import app, create_app, get_service, set_service
from omnigraph_rag.server.mcp_server import (
    MCP_SERVER_NAME,
    GraphRAGService,
    build_default_service,
    create_mcp_server,
    load_config,
    run_mcp_server,
)

__all__ = [
    "MCP_SERVER_NAME",
    "GraphRAGService",
    "app",
    "build_default_service",
    "create_app",
    "create_mcp_server",
    "get_service",
    "load_config",
    "run_mcp_server",
    "set_service",
]
