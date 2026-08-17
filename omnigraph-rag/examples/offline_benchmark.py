"""Reproducible offline benchmark: OmniGraph-RAG vs Naive RAG.

Runs the bundled QA benchmark (``configs/eval_benchmark.yaml``) through two
engines over the demo corpus:

* **OmniGraph-RAG** — hybrid vector+graph retrieval, RRF fusion, Self-RAG
  reflection with query rewrite (2 iterations).
* **Naive RAG**     — vector-only retrieval, single pass, no reflection.

Both engines use the same deterministic lexical embedder and extractive
synthesizer, isolating the contribution of the graph channel + reflection.
Metrics use the offline heuristic backend (CJK-bigram lexical proxies for
RAGAS Faithfulness / Answer Relevance) plus a recall proxy.

Usage: ``python examples/offline_benchmark.py``
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import yaml  # noqa: E402

from offline_utils import build_naive_service, build_offline_service  # noqa: E402
from omnigraph_rag.core.tokenize import token_set  # noqa: E402
from omnigraph_rag.eval.ragas_evaluator import RagasEvaluator  # noqa: E402

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "configs" / "eval_benchmark.yaml"


def recall_proxy(response, ground_truth: str, threshold: float = 0.6) -> float:
    """1.0 when retrieved contexts cover ≥60% of ground-truth tokens."""
    wanted = token_set(ground_truth)
    if not wanted or not response.retrieved_chunks:
        return 0.0
    contexts = token_set(" ".join(sc.chunk.text for sc in response.retrieved_chunks))
    return 1.0 if len(wanted & contexts) / len(wanted) >= threshold else 0.0


def main() -> int:
    with open(BENCHMARK_PATH, encoding="utf-8") as handle:
        samples = yaml.safe_load(handle)["benchmark"]["samples"]

    # top_k=3 keeps the retrieval budget tight so the graph channel's ability to
    # surface lexically-missed chunks (and the reflection retry) is visible.
    top_k = 3
    engines = {
        "OmniGraph-RAG": build_offline_service(top_k=top_k),
        "Naive RAG": build_naive_service(top_k=top_k),
    }

    results: dict[str, dict[str, float]] = {}
    per_question: dict[tuple[str, str], float] = {}
    for name, service in engines.items():
        evaluator = RagasEvaluator(backend="heuristic")
        report = evaluator.evaluate_dataset(
            samples,
            query_fn=lambda question, svc=service: svc.query(question, top_k=top_k),
        )
        results[name] = {
            "faithfulness": report.mean_faithfulness,
            "answer_relevance": report.mean_answer_relevance,
        }

    # Recall proxy (kept explicit for readability).
    for name, service in engines.items():
        hits = 0
        for sample in samples:
            response = service.query(sample["question"], top_k=top_k)
            hits += recall_proxy(response, sample["ground_truth"])
            per_question[(name, sample["question"])] = recall_proxy(
                response, sample["ground_truth"]
            )
        results[name][f"recall@{top_k}"] = round(hits / len(samples), 4)

    print(f"Benchmark: {BENCHMARK_PATH.name} · {len(samples)} questions · heuristic backend\n")
    header = (
        f"| {'Engine':<16} | {'Faithfulness':>12} | {'Answer Relevance':>16} | "
        f"{'Recall@' + str(top_k):>9} |"
    )
    print(header)
    print(f"|{'-' * 18}|{'-' * 14}|{'-' * 18}|{'-' * 11}|")
    for name, metrics in results.items():
        print(
            f"| {name:<16} | {metrics['faithfulness']:>12.4f} | "
            f"{metrics['answer_relevance']:>16.4f} | {metrics[f'recall@{top_k}']:>9.4f} |"
        )

    print("\nPer-question recall (1.0 = ground truth covered by retrieved contexts):")
    for sample in samples:
        omni = per_question[("OmniGraph-RAG", sample["question"])]
        naive = per_question[("Naive RAG", sample["question"])]
        marker = "▲" if omni > naive else ("=" if omni == naive else "▼")
        print(f"  {marker} {sample['question']}  (graph={omni:.0f}, naive={naive:.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
