# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""BM25 (k1=1.2, b=0.75) with an inverted index.

Scores only documents sharing a query term, which is what makes
the no-LLM fast path millisecond-scale (Phase C measured
BM25+aliases p99.99 3.09 ms over the 331-tool MCP-Atlas pool).
Adapted from ``scripts/toolret.py``; ties break by tool id so
rankings are deterministic across runs and input orderings.
"""
from __future__ import annotations

import collections
import math
from collections.abc import Sequence

from .text import tokenize

K1 = 1.2
B = 0.75


class Bm25Index:
    def __init__(self, texts: Sequence[str],
                 tie_keys: Sequence[str] = ()) -> None:
        self.n = len(texts)
        self.tie_keys = list(tie_keys) or [str(i) for i in range(self.n)]
        self.doc_len: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = (
            collections.defaultdict(list))
        df: collections.Counter = collections.Counter()
        for i, text in enumerate(texts):
            toks = tokenize(text)
            self.doc_len.append(len(toks))
            tf = collections.Counter(toks)
            df.update(tf.keys())
            for term, freq in tf.items():
                self.postings[term].append((i, freq))
        self.avg_len = (sum(self.doc_len) / self.n) if self.n else 0.0
        self.idf = {w: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
                    for w, c in df.items()}

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score per matching document index (others omitted)."""
        out: dict[int, float] = collections.defaultdict(float)
        if not self.avg_len:
            return {}
        # Sorted, not set order: float summation order must not
        # depend on hash randomisation, or scores (and near-tie
        # rankings) differ between processes for the same query.
        for term in sorted(set(tokenize(query))):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, freq in self.postings[term]:
                norm = K1 * (1 - B + B * self.doc_len[i] / self.avg_len)
                out[i] += idf * freq * (K1 + 1) / (freq + norm)
        return dict(out)

    def rank(self, query: str) -> list[tuple[int, float]]:
        """Matching documents, best first; no zero-score fill, so an
        empty result is a genuine no-match (abstention signal)."""
        scored = self.scores(query)
        return sorted(scored.items(),
                      key=lambda kv: (-kv[1], self.tie_keys[kv[0]]))
