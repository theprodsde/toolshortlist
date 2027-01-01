# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Query expansion without an LLM: PRF (Rocchio) + RM3 terms.

Both are classic pseudo-relevance feedback: assume the top of the
first ranking is relevant, expand the query toward it, re-score.
No generative model, no synonym list -- every expansion signal
comes from the catalogue's own top-ranked tools.

Measured honestly on MCP-Atlas dev (150 tasks;
docs/benchmarks/completeness-learned-expansion.md): neither
promotes. Best PRF config (feedback = top-5 non-entrypoint tools,
weight 0.2) reached 24/150 complete vs candidate_v2 23/150 and
the +3 promotion bar of 26/150; larger weights drift (deep
misses rise, R@20 falls). RM3 at the pipeline's 0.03 BM25 blend
changed completeness not at all. Feedback reinforces the head;
the deep-miss tools that break completeness are dissimilar to
the head by construction. These hooks ship opt-in and default
off because the mechanism is sound for other catalogues (and
cheap: ~4 ms/task), not because dev evidence promotes them here.
"""
from __future__ import annotations

import collections
import math
from collections.abc import Sequence

from .embedding import normalize
from .text import tokenize


def rocchio_expand(query_vector: Sequence[float],
                   feedback_vectors: Sequence[Sequence[float]],
                   weight: float) -> list[float]:
    """``normalize((1-weight)*q + weight*centroid(feedback))``.

    ``weight=0`` or no feedback returns the normalised query
    unchanged, so the disabled path is exact.
    """
    q = normalize([float(v) for v in query_vector])
    if weight == 0.0 or not feedback_vectors:
        return q
    dim = len(q)
    centroid = [0.0] * dim
    for vec in feedback_vectors:
        if len(vec) != dim:
            raise ValueError("feedback vector dimension mismatch")
        unit = normalize([float(v) for v in vec])
        for j in range(dim):
            centroid[j] += unit[j] / len(feedback_vectors)
    return normalize([(1.0 - weight) * q[j] + weight * centroid[j]
                      for j in range(dim)])


def rm3_expansion_terms(feedback_texts: Sequence[str],
                        query_terms: Sequence[str],
                        *, top_terms: int = 10,
                        expansion_weight: float = 0.6
                        ) -> dict[str, float]:
    """RM3-style expansion term weights from feedback documents.

    Terms are ranked by mean ``tf / doc_len`` across the feedback
    set (a relevance-model approximation), query terms excluded,
    and weighted ``expansion_weight * rel / max_rel`` against
    unit weight for the original query terms. Returns only the
    expansion terms; the caller adds query terms at weight 1.
    """
    if top_terms < 1:
        raise ValueError("top_terms must be >= 1")
    if expansion_weight < 0:
        raise ValueError("expansion_weight must be >= 0")
    excluded = set(query_terms)
    relevance: dict[str, float] = collections.defaultdict(float)
    docs = 0
    for text in feedback_texts:
        toks = tokenize(text)
        if not toks:
            continue
        docs += 1
        for term, freq in collections.Counter(toks).items():
            if term not in excluded:
                relevance[term] += freq / len(toks)
    if not docs or not relevance:
        return {}
    ranked = sorted(relevance.items(),
                    key=lambda kv: (-kv[1], kv[0]))[:top_terms]
    top = ranked[0][1]
    return {term: expansion_weight * rel / top
            for term, rel in ranked if rel > 0}


def weighted_bm25_term_score(idf: float, freq: int, doc_len: int,
                             avg_len: float, k1: float,
                             b: float) -> float:
    """One BM25 term contribution (shared kernel)."""
    if not avg_len or not math.isfinite(idf):
        return 0.0
    norm = k1 * (1.0 - b + b * doc_len / avg_len)
    return idf * freq * (k1 + 1.0) / (freq + norm)
