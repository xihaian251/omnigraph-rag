"""Index a research report into the knowledge graph + vector store.

Modes:
* ``python examples/index_report.py --demo``
    Fully offline: indexes the bundled demo report into in-memory backends
    (no Neo4j/Qdrant/LLM required) and prints the build report.
* ``python examples/index_report.py --pdf path/to/report.pdf [--config configs/config.yaml]``
    Production mode: real pdfplumber parsing, LiteLLM extraction, Neo4j +
    Qdrant persistence, driven by the YAML config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from offline_utils import build_offline_service  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Index a research report into OmniGraph-RAG")
    parser.add_argument("--pdf", type=str, help="Path to a PDF research report (production mode)")
    parser.add_argument("--demo", action="store_true", help="Run the offline demo index")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--document-id", type=str, default=None, help="Override document id")
    args = parser.parse_args()

    if args.demo or not args.pdf:
        print("▶ Offline demo mode (in-memory backends, deterministic embedder)")
        service = build_offline_service()
        # Demo corpus is already indexed during service assembly; re-run on the
        # parsed pages for a fresh, counted report.
        from omnigraph_rag.core.sample_data import FABLE_DOCUMENT_ID, FABLE_REPORT_PAGES

        parsed = service.parser.parse_pages(
            FABLE_REPORT_PAGES, document_id=args.document_id or FABLE_DOCUMENT_ID
        )
        report = service._builder.build(parsed.chunks)  # noqa: SLF001
    else:
        print(f"▶ Production mode: indexing {args.pdf}")
        from omnigraph_rag.server.mcp_server import build_default_service

        service = build_default_service()
        if args.config:
            print(f"  (config: {args.config})")
        report = service.index_pdf(args.pdf, document_id=args.document_id)

    print("\n════════ BuildReport ════════")
    print(f"  documents   : {', '.join(report.document_ids)}")
    print(f"  chunks      : {report.chunk_count}")
    print(
        f"  entities    : {report.entity_count}  (merged duplicates: {report.merged_entity_duplicates})"
    )
    print(f"  relations   : {report.relation_count}")
    print(f"  vectors     : {report.vector_count}")
    print(f"  graph ⇄     : {'✓ written' if report.graph_written else '— skipped'}")
    print(f"  duration    : {report.duration_ms:.1f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
