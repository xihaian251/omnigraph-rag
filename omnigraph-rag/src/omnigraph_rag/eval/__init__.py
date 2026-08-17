"""Evaluation layer: RAGAS-backed automated evaluation with offline fallback."""

from omnigraph_rag.eval.ragas_evaluator import (
    EvalReport,
    EvalSample,
    EvalSampleResult,
    RagasEvaluator,
    heuristic_answer_relevance,
    heuristic_faithfulness,
)

__all__ = [
    "EvalReport",
    "EvalSample",
    "EvalSampleResult",
    "RagasEvaluator",
    "heuristic_answer_relevance",
    "heuristic_faithfulness",
]
