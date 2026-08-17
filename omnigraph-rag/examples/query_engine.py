"""Interactive command-line QA over OmniGraph-RAG.

Modes:
* ``python examples/query_engine.py``            — offline demo (default)
* ``python examples/query_engine.py --config configs/config.yaml --real``
  — production mode against live Neo4j/Qdrant/LLM.

Commands inside the REPL: ``/help``, ``/quit`` (or Ctrl-C / Ctrl-D).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from offline_utils import build_offline_service  # noqa: E402

BANNER = """
┌──────────────────────────────────────────────────────────────┐
│  OmniGraph-RAG · 交互式检索问答引擎 (输入 /quit 退出)          │
│  Hybrid Retrieval + RRF Fusion + Self-RAG Reflection         │
└──────────────────────────────────────────────────────────────┘
"""


def answer_line(query: str, service, top_k: int) -> None:
    response = service.query(query, top_k=top_k)
    print(f"\n❓ {query}")
    if response.rewritten_query:
        print(f"   ↺ 反思重写: {response.rewritten_query}")
    print(f"\n💬 {response.answer}\n")
    if response.reflection:
        print(
            f"   评估: score={response.reflection.relevance_score:.2f} "
            f"iterations={response.iterations} need_retry={response.reflection.need_retry}"
        )
    if response.provenance:
        print("   📎 溯源证据:")
        for position, evidence in enumerate(response.provenance, start=1):
            print(
                f"      [{position}] {evidence.document_id} · {evidence.section} · "
                f"p.{evidence.page} · score={evidence.score:.5f} ({evidence.retriever_source})"
            )
    if response.entities:
        print(f"   🔗 实体: {', '.join(e.name for e in response.entities)}")
    print(f"   ⏱  {response.latency_ms:.1f} ms")


def main() -> int:
    argument_parser = argparse.ArgumentParser(description="OmniGraph-RAG interactive QA")
    argument_parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    argument_parser.add_argument("--real", action="store_true", help="Use live backends")
    argument_parser.add_argument("--top-k", type=int, default=6)
    args = argument_parser.parse_args()

    print(BANNER)
    if args.real:
        from omnigraph_rag.server.mcp_server import build_default_service

        print("▶ Production mode (live Neo4j + Qdrant + LLM)\n")
        service = build_default_service()
    else:
        print("▶ Offline demo mode — in-memory backends, deterministic retrieval\n")
        service = build_offline_service()

    while True:
        try:
            query = input("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            return 0
        if not query:
            continue
        if query in {"/quit", "/exit", "/q"}:
            print("再见!")
            return 0
        if query == "/help":
            print("  输入问题进行检索问答；/quit 退出。")
            continue
        try:
            answer_line(query, service, top_k=args.top_k)
        except Exception as error:  # noqa: BLE001 — REPL must survive any failure
            print(f"  ✗ 查询失败: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
