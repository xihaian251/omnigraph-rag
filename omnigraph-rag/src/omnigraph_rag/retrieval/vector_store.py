"""Qdrant-backed vector store: collection lifecycle, chunk upsert, ANN search.

The client is injectable and ``qdrant_client`` is imported defensively, so all
unit tests run against mocks with zero network access.
"""

from __future__ import annotations

import contextlib
import hashlib
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np

from omnigraph_rag.core.schemas import DocumentChunk, ScoredChunk

try:  # optional dependency — mocked in unit tests
    from qdrant_client import QdrantClient, models
except ImportError:  # pragma: no cover
    QdrantClient = None  # type: ignore[assignment]
    models = None  # type: ignore[assignment]


class DeterministicEmbedder:
    """Offline, deterministic text→vector embedder.

    SHA-256-seeded standard-normal vectors, L2-normalized. Reproducible across
    processes and platforms — intended for demos, examples and tests; swap in
    a real embedding model for production quality.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = int(dim)

    def __call__(self, text: str) -> list[float]:
        seed = int.from_bytes(hashlib.sha256((text or "").encode("utf-8")).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        vector = rng.standard_normal(self.dim)
        norm = float(np.linalg.norm(vector)) or 1.0
        return (vector / norm).tolist()


class QdrantVectorStore:
    """Thin wrapper adding chunk-centric upsert/search semantics to Qdrant."""

    def __init__(
        self,
        url: str = "http://localhost:6333",
        collection: str = "omnigraph_chunks",
        vector_dim: int = 1536,
        prefer_grpc: bool = False,
        client: Any | None = None,
    ) -> None:
        self.collection = collection
        self.vector_dim = int(vector_dim)
        self._client = client if client is not None else self._create_client(url, prefer_grpc)

    @staticmethod
    def _create_client(url: str, prefer_grpc: bool) -> Any:
        if QdrantClient is None:
            raise ImportError("qdrant-client is required — `pip install qdrant-client`")
        return QdrantClient(url=url, prefer_grpc=prefer_grpc)

    @property
    def client(self) -> Any:
        return self._client

    # ── collection lifecycle ──────────────────────────────────────────

    def ensure_collection(self, recreate: bool = False) -> str:
        """Create the collection if missing or dimension-mismatched.

        Returns ``"reused"`` or ``"created"``.
        """
        existing_dim: int | None = None
        try:
            existing_dim = int(
                self._client.get_collection(self.collection).config.params.vectors.size
            )
        except Exception:
            existing_dim = None

        if existing_dim == self.vector_dim and not recreate:
            return "reused"

        if existing_dim is not None or recreate:
            with contextlib.suppress(Exception):
                self._client.delete_collection(self.collection)
        self._client.create_collection(
            collection_name=self.collection,
            vectors_config=models.VectorParams(
                size=self.vector_dim,
                distance=models.Distance.COSINE,
            ),
        )
        return "created"

    # ── ingestion ─────────────────────────────────────────────────────

    def upsert_chunks(self, chunks: Iterable[DocumentChunk]) -> int:
        """Upsert embedded chunks; chunks without embeddings are skipped."""
        ready = [chunk for chunk in chunks if chunk.embedding is not None]
        if not ready:
            return 0
        points = [
            models.PointStruct(
                id=chunk.id,
                vector=[float(value) for value in chunk.embedding or []],
                payload=self._payload(chunk),
            )
            for chunk in ready
        ]
        self._client.upsert(collection_name=self.collection, points=points)
        return len(points)

    @staticmethod
    def _payload(chunk: DocumentChunk) -> dict[str, Any]:
        return {
            "document_id": chunk.document_id,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "section": chunk.section,
            "page": chunk.page,
            "metadata": chunk.metadata,
        }

    # ── retrieval ─────────────────────────────────────────────────────

    def search(self, query_vector: Sequence[float], top_k: int = 8) -> list[ScoredChunk]:
        """Dense ANN search returning scored chunks tagged with ``source="vector"``."""
        response = self._client.query_points(
            collection_name=self.collection,
            query=[float(value) for value in query_vector],
            limit=int(top_k),
            with_payload=True,
        )
        hits = getattr(response, "points", response)
        scored: list[ScoredChunk] = []
        for hit in hits:
            chunk = self._chunk_from_payload(str(hit.id), dict(hit.payload or {}))
            scored.append(ScoredChunk(chunk=chunk, score=float(hit.score), source="vector"))
        return scored

    def fetch_by_chunk_ids(self, chunk_ids: Sequence[str]) -> list[DocumentChunk]:
        """Recover full chunks (with payloads) by point id."""
        ids = list(dict.fromkeys(chunk_ids))
        if not ids:
            return []
        points = self._client.retrieve(collection_name=self.collection, ids=ids, with_payload=True)
        return [
            self._chunk_from_payload(str(point.id), dict(point.payload or {})) for point in points
        ]

    @staticmethod
    def _chunk_from_payload(point_id: str, payload: dict[str, Any]) -> DocumentChunk:
        return DocumentChunk(
            id=point_id,
            document_id=payload.get("document_id") or "unknown",
            chunk_index=int(payload.get("chunk_index") or 0),
            text=payload.get("text") or "(empty payload)",
            section=payload.get("section") or "root",
            page=int(payload.get("page") or 1),
            metadata=payload.get("metadata") or {},
        )
