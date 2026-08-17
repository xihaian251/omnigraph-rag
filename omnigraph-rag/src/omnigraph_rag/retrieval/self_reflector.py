"""Self-RAG reflection loop: a retrieve → evaluate → rewrite → re-retrieve →
synthesize state machine that repairs weak retrievals before answering.

When ``relevance_score`` falls below the threshold (default 0.75), the
reflector extracts ``missing_aspects``, rewrites the query, and triggers a
second, graph-expanded retrieval pass. All LLM calls are injectable; without
an LLM the module degrades to deterministic heuristics so demos and tests
run fully offline.
"""

from __future__ import annotations

import enum
import time
from typing import Any

from omnigraph_rag.core.schemas import (
    RAGResponse,
    ReflectionEvaluation,
    ScoredChunk,
    build_provenance,
)
from omnigraph_rag.core.tokenize import token_set
from omnigraph_rag.graph.extractor import GraphExtractor
from omnigraph_rag.retrieval.hybrid_router import HybridRouter, RetrievalResult

DEFAULT_RELEVANCE_THRESHOLD = 0.75
DEFAULT_MAX_ITERATIONS = 2

EVALUATE_SYSTEM_PROMPT = (
    "You are a strict retrieval-quality judge. Assess how well the retrieved "
    "evidence answers the user's question and what is still missing."
)

EVALUATE_TEMPLATE = """Question: {query}

Retrieved evidence (ranked):
{evidence}

Return STRICT JSON only:
{{
  "relevant": true|false,
  "relevance_score": 0.0,
  "missing_aspects": ["<short aspect phrase>"],
  "critique": "<one sentence>"
}}
"""

REWRITE_SYSTEM_PROMPT = (
    "You rewrite search queries to close evidence gaps. Output ONLY the rewritten query."
)

REWRITE_TEMPLATE = """Original question: {query}

Evidence critique: {critique}
Missing aspects: {missing}

Rewrite the question into a single self-contained search query that explicitly
covers the missing aspects. Output the query text only."""

SYNTHESIZE_SYSTEM_PROMPT = (
    "You answer questions strictly from the provided evidence and cite [n] markers."
)

SYNTHESIZE_TEMPLATE = """Question: {query}

Evidence:
{evidence}

Write a concise answer (≤180 words) grounded ONLY in the evidence above.
Cite claims with [n] markers referencing the evidence numbers."""

_SNIPPET_LIMIT = 200


def _terms(text: str) -> list[str]:
    """Deterministic (sorted) lexical terms of ``text``."""
    return sorted(token_set(text))


def heuristic_relevance(query: str, chunks: list[ScoredChunk]) -> float:
    """Offline relevance proxy: fraction of salient query terms found in evidence."""
    query_terms = _terms(query)
    if not query_terms:
        return 1.0
    if not chunks:
        return 0.0
    corpus = " \n ".join(sc.chunk.text for sc in chunks).casefold()
    covered = sum(1 for term in query_terms if term in corpus)
    return round(min(1.0, covered / len(query_terms)), 4)


def heuristic_missing_aspects(query: str, chunks: list[ScoredChunk]) -> list[str]:
    """Report the salient query terms that the evidence does not contain."""
    query_terms = _terms(query)
    if not query_terms or not chunks:
        return []
    corpus = " \n ".join(sc.chunk.text for sc in chunks).casefold()
    return [term for term in query_terms if term not in corpus][:5]


def _format_evidence(chunks: list[ScoredChunk]) -> str:
    lines = []
    for position, scored in enumerate(chunks, start=1):
        snippet = " ".join(scored.chunk.text.split())[:_SNIPPET_LIMIT]
        lines.append(
            f"[{position}] ({scored.chunk.document_id} · {scored.chunk.section} · "
            f"p.{scored.chunk.page}) {snippet}"
        )
    return "\n".join(lines) or "(no evidence retrieved)"


class ReflectorState(str, enum.Enum):
    """States of the self-correcting retrieval loop."""

    RETRIEVE = "retrieve"
    EVALUATE = "evaluate"
    REWRITE = "rewrite"
    SYNTHESIZE = "synthesize"
    DONE = "done"


class SelfReflector:
    """Drives the Self-RAG loop over a :class:`HybridRouter`.

    Args:
        router: Hybrid retrieval backend.
        llm: Optional LLM client (``.completion(**kwargs)``) powering judge,
            rewrite and synthesis calls; heuristics are used when omitted.
        relevance_threshold: minimum acceptable ``relevance_score`` (0.75).
        max_iterations: retrieval passes budget (2 = one corrective retry).
    """

    def __init__(
        self,
        router: HybridRouter,
        llm: Any | None = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 1500,
        timeout_seconds: float = 30.0,
        relevance_threshold: float = DEFAULT_RELEVANCE_THRESHOLD,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ) -> None:
        if not 0.0 < relevance_threshold <= 1.0:
            raise ValueError("relevance_threshold must be in (0, 1]")
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")
        self.router = router
        self.llm = llm
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.relevance_threshold = relevance_threshold
        self.max_iterations = max_iterations

    def run(self, query: str, top_k: int | None = None) -> RAGResponse:
        """Execute the reflection loop and return a provenance-rich answer."""
        started = time.perf_counter()

        state = ReflectorState.RETRIEVE
        current_query = query
        expand_names: list[str] = []
        rewritten_query: str | None = None
        iterations = 0

        best_score = -1.0
        best_result: RetrievalResult | None = None
        best_evaluation: ReflectionEvaluation | None = None
        result: RetrievalResult | None = None
        evaluation: ReflectionEvaluation | None = None

        while state is not ReflectorState.DONE:
            if state is ReflectorState.RETRIEVE:
                iterations += 1
                result = self.router.retrieve(
                    current_query, top_k=top_k, expand_entity_names=expand_names
                )
                state = ReflectorState.EVALUATE

            elif state is ReflectorState.EVALUATE:
                assert result is not None
                evaluation = self._evaluate(query, current_query, result, iteration=iterations)
                if evaluation.relevance_score > best_score:
                    best_score = evaluation.relevance_score
                    best_result = result
                    best_evaluation = evaluation
                if (
                    evaluation.relevance_score >= self.relevance_threshold
                    or iterations >= self.max_iterations
                ):
                    state = ReflectorState.SYNTHESIZE
                else:
                    state = ReflectorState.REWRITE

            elif state is ReflectorState.REWRITE:
                assert result is not None and evaluation is not None
                current_query = self._rewrite(query, result, evaluation) or current_query
                rewritten_query = current_query
                expand_names = list(dict.fromkeys([*expand_names, *evaluation.missing_aspects]))
                state = ReflectorState.RETRIEVE

            else:  # SYNTHESIZE
                assert best_result is not None and best_evaluation is not None
                answer = self._synthesize(query, best_result)
                response: RAGResponse | None = RAGResponse(
                    query=query,
                    answer=answer,
                    rewritten_query=rewritten_query,
                    retrieved_chunks=best_result.chunks,
                    entities=best_result.entities,
                    relations=best_result.relations,
                    reflection=best_evaluation,
                    iterations=iterations,
                    provenance=build_provenance(best_result.chunks),
                    latency_ms=round((time.perf_counter() - started) * 1000, 2),
                )
                state = ReflectorState.DONE

        return response  # type: ignore[return-value]

    # ── LLM / heuristic sub-steps ─────────────────────────────────────

    def _evaluate(
        self,
        query: str,
        current_query: str,
        result: RetrievalResult,
        iteration: int,
    ) -> ReflectionEvaluation:
        if self.llm is not None:
            raw = self._complete(
                EVALUATE_SYSTEM_PROMPT,
                EVALUATE_TEMPLATE.format(query=query, evidence=_format_evidence(result.chunks)),
                json_mode=True,
            )
            try:
                payload = GraphExtractor.parse_llm_json(raw)
                score = min(1.0, max(0.0, float(payload.get("relevance_score", 0.0))))
                missing = [
                    str(aspect)
                    for aspect in (payload.get("missing_aspects") or [])
                    if str(aspect).strip()
                ]
                critique = str(payload.get("critique") or "")[:500]
            except (ValueError, TypeError):
                score = heuristic_relevance(current_query, result.chunks)
                missing = heuristic_missing_aspects(current_query, result.chunks)
                critique = "judge output unparsable; heuristic score applied"
        else:
            score = heuristic_relevance(query, result.chunks)
            missing = heuristic_missing_aspects(query, result.chunks)
            critique = f"heuristic term-coverage score: {score}"
        return ReflectionEvaluation(
            iteration=iteration,
            relevant=score >= self.relevance_threshold,
            relevance_score=score,
            missing_aspects=missing,
            critique=critique,
            need_retry=score < self.relevance_threshold and iteration < self.max_iterations,
        )

    def _rewrite(
        self, query: str, result: RetrievalResult, evaluation: ReflectionEvaluation
    ) -> str:
        if self.llm is not None:
            rewritten = self._complete(
                REWRITE_SYSTEM_PROMPT,
                REWRITE_TEMPLATE.format(
                    query=query,
                    critique=evaluation.critique,
                    missing=", ".join(evaluation.missing_aspects) or "(none)",
                ),
            ).strip()
            if rewritten:
                return rewritten[:500]
        return " ".join([query, *evaluation.missing_aspects]).strip()

    def _synthesize(self, query: str, result: RetrievalResult) -> str:
        evidence = _format_evidence(result.chunks)
        if self.llm is not None:
            answer = self._complete(
                SYNTHESIZE_SYSTEM_PROMPT,
                SYNTHESIZE_TEMPLATE.format(query=query, evidence=evidence),
            ).strip()
            if answer:
                return answer
        # Extractive fallback: return ranked evidence with structured citations.
        return f"基于 {len(result.chunks)} 个检索证据片段的回答线索：\n{evidence}"

    def _complete(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "timeout": self.timeout_seconds,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        assert self.llm is not None  # guarded by every call site
        response = self.llm.completion(**kwargs)
        return response.choices[0].message.content
