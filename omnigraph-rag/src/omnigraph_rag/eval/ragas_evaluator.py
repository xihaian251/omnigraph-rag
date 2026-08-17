"""Automated RAG evaluation: RAGAS Faithfulness & Answer Relevance.

Two interchangeable backends:

* ``ragas``      — the real RAGAS library (LLM-as-a-judge), used when the
                   ``ragas``/``datasets`` extras are installed and explicitly
                   requested (slow, requires LLM credentials).
* ``heuristic``  — deterministic lexical proxies (claim support & term
                   overlap) used by default and in all offline tests.

``backend="auto"`` picks RAGAS only when the library is already imported into
the process, keeping the default path fast and offline.
"""

from __future__ import annotations

import logging
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, Field

from omnigraph_rag.core.schemas import RAGResponse
from omnigraph_rag.core.tokenize import token_set

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?;\n]+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text or "") if s.strip()]


def _tokens(text: str) -> set[str]:
    return token_set(text)


def heuristic_faithfulness(answer: str, contexts: Sequence[str]) -> float:
    """Share of answer sentences whose tokens are ≥50% covered by the contexts."""
    sentences = split_sentences(answer)
    context_tokens = _tokens(" ".join(contexts))
    if not sentences or not context_tokens:
        return 0.0
    supported = sum(
        1
        for sentence in sentences
        if (st := _tokens(sentence)) and len(st & context_tokens) / len(st) >= 0.5
    )
    return round(supported / len(sentences), 4)


def heuristic_answer_relevance(question: str, answer: str, ground_truth: str = "") -> float:
    """Term overlap between question↔answer, optionally blended with ground truth."""
    question_tokens = _tokens(question)
    answer_tokens = _tokens(answer)
    if not question_tokens:
        return 1.0 if answer_tokens else 0.0
    question_overlap = len(question_tokens & answer_tokens) / len(question_tokens)
    if ground_truth:
        ground_truth_tokens = _tokens(ground_truth)
        gt_overlap = (
            len(ground_truth_tokens & answer_tokens) / len(ground_truth_tokens)
            if ground_truth_tokens
            else 0.0
        )
        return round(0.5 * question_overlap + 0.5 * gt_overlap, 4)
    return round(question_overlap, 4)


class EvalSample(BaseModel):
    question: str
    ground_truth: str = ""
    answer: str = ""
    contexts: list[str] = Field(default_factory=list)


class EvalSampleResult(BaseModel):
    question: str
    faithfulness: float = Field(..., ge=0.0, le=1.0)
    answer_relevance: float = Field(..., ge=0.0, le=1.0)


class EvalReport(BaseModel):
    backend: str
    sample_count: int
    mean_faithfulness: float
    mean_answer_relevance: float
    results: list[EvalSampleResult] = Field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "sample_count": self.sample_count,
            "mean_faithfulness": self.mean_faithfulness,
            "mean_answer_relevance": self.mean_answer_relevance,
        }


def _ragas_evaluate(
    records: list[dict[str, Any]], llm: Any = None, embeddings: Any = None
) -> list[dict[str, Any]]:
    """Thin adapter over the real RAGAS library (isolated for mockability)."""
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    dataset = Dataset.from_list(
        [
            {
                "user_input": record["question"],
                "response": record["answer"],
                "retrieved_contexts": list(record["contexts"]),
            }
            for record in records
        ]
    )
    scores = evaluate(
        dataset=dataset, metrics=[faithfulness, answer_relevancy], llm=llm, embeddings=embeddings
    )
    return scores.to_pandas().to_dict(orient="records")


def _clamp01(value: Any) -> float:
    try:
        return min(1.0, max(0.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


class RagasEvaluator:
    """Evaluates a query function over a QA benchmark and aggregates metrics."""

    VALID_BACKENDS = ("auto", "ragas", "heuristic")

    def __init__(self, backend: str = "auto", llm: Any = None, embeddings: Any = None) -> None:
        if backend not in self.VALID_BACKENDS:
            raise ValueError(f"backend must be one of {self.VALID_BACKENDS}")
        self.backend = backend
        self.llm = llm
        self.embeddings = embeddings

    def evaluate_dataset(
        self,
        dataset: Sequence[dict[str, Any] | EvalSample],
        query_fn: Callable[[str], RAGResponse],
    ) -> EvalReport:
        """Run ``query_fn`` over every sample and score the collected answers."""
        records: list[dict[str, Any]] = []
        for item in dataset:
            sample = item if isinstance(item, EvalSample) else EvalSample.model_validate(item)
            response = query_fn(sample.question)
            records.append(
                {
                    "question": sample.question,
                    "ground_truth": sample.ground_truth,
                    "answer": response.answer,
                    "contexts": [sc.chunk.text for sc in response.retrieved_chunks],
                }
            )

        use_ragas = self.backend == "ragas" or (self.backend == "auto" and "ragas" in sys.modules)
        if use_ragas:
            try:
                rows = _ragas_evaluate(records, llm=self.llm, embeddings=self.embeddings)
                results = [
                    EvalSampleResult(
                        question=record["question"],
                        faithfulness=_clamp01(row.get("faithfulness")),
                        answer_relevance=_clamp01(row.get("answer_relevancy")),
                    )
                    for record, row in zip(records, rows, strict=True)
                ]
                return self._aggregate("ragas", results)
            except Exception as error:  # noqa: BLE001 — degrade, never crash eval
                logger.warning("RAGAS evaluation failed (%s); falling back to heuristics", error)

        results = [
            EvalSampleResult(
                question=record["question"],
                faithfulness=heuristic_faithfulness(record["answer"], record["contexts"]),
                answer_relevance=heuristic_answer_relevance(
                    record["question"], record["answer"], record["ground_truth"]
                ),
            )
            for record in records
        ]
        return self._aggregate("heuristic", results)

    def evaluate_response(
        self, question: str, response: RAGResponse, ground_truth: str = ""
    ) -> EvalSampleResult:
        """Score a single RAGResponse with the deterministic backend."""
        contexts = [sc.chunk.text for sc in response.retrieved_chunks]
        return EvalSampleResult(
            question=question,
            faithfulness=heuristic_faithfulness(response.answer, contexts),
            answer_relevance=heuristic_answer_relevance(question, response.answer, ground_truth),
        )

    @staticmethod
    def _aggregate(backend: str, results: list[EvalSampleResult]) -> EvalReport:
        count = len(results)
        mean_faith = round(sum(r.faithfulness for r in results) / count, 4) if count else 0.0
        mean_rel = round(sum(r.answer_relevance for r in results) / count, 4) if count else 0.0
        return EvalReport(
            backend=backend,
            sample_count=count,
            mean_faithfulness=mean_faith,
            mean_answer_relevance=mean_rel,
            results=results,
        )
