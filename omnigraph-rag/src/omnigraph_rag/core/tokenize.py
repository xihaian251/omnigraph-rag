"""Shared lexical tokenization used by heuristics, evaluation and offline demos.

Latin/digit runs become whole word tokens; CJK runs become character bigrams
(plus single characters for one-CJK runs), giving Chinese and English a
comparable, deterministic overlap signal without external segmenters.
"""

from __future__ import annotations

import re

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]+")
_CJK_FULLMATCH_RE = re.compile(r"[\u4e00-\u9fff]+")


def token_set(text: str) -> set[str]:
    """Return the lexical token set of ``text`` (lowercased)."""
    tokens: set[str] = set()
    for run in _WORD_RE.findall(text or ""):
        run = run.casefold()
        if _CJK_FULLMATCH_RE.fullmatch(run):
            if len(run) >= 2:
                tokens.update(run[i : i + 2] for i in range(len(run) - 1))
            else:
                tokens.add(run)
        elif len(run) > 1:
            tokens.add(run)
    return tokens
