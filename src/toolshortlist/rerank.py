# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Optional cross-encoder reranking seam (E3, dev-gated).

A reranker is any callable ``(query, texts) -> scores`` scoring
each query/tool pair jointly -- unlike the bi-encoder embedding
arm, which compares precomputed vectors. That joint scoring is
more precise per pair and far more expensive: it runs once per
candidate per clause, so the router only reranks a bounded head
(``RerankConfig.depth``) and blends the result back into the
retrieval score. No generative LLM is involved; a small
cross-encoder is a classifier over the pair.

The core package stays stdlib-only: inject your own callable, or
install the optional extra and use
:class:`FastEmbedCrossEncoder`. Reranking is off unless a
reranker is passed to ``Router``; measured dev evidence and its
limits are in ``docs/benchmarks/completeness-e3-e4.md``. With a
permission policy, only permitted tools' texts ever reach the
reranker -- the pre-filter runs before any scoring.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

# Small, fast, permissively licensed default. Quality mode, not
# the fast path: latency is printed next to accuracy in the
# benchmark doc, and the router records rerank use in the trace.
DEFAULT_RERANK_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"


@runtime_checkable
class Reranker(Protocol):
    """Callable scoring ``texts`` against ``query`` jointly.

    Returns one finite score per text, higher is more relevant.
    Scores need not be probabilities; the router min-max
    normalises within the reranked head before blending.
    """

    def __call__(self, query: str,
                 texts: Sequence[str]) -> Sequence[float]:
        ...


class FastEmbedCrossEncoder:
    """fastembed (ONNX) cross-encoder, optional dependency.

    ``cache_dir`` is passed through so a pre-downloaded model can
    be reused offline; without it fastembed downloads on first
    use. Construction fails loud with the install hint instead
    of silently degrading to no rerank.
    """

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL,
                 *, cache_dir: str | None = None,
                 threads: int | None = None) -> None:
        try:
            from fastembed.rerank.cross_encoder import (
                TextCrossEncoder,
            )
        except ImportError as exc:
            raise ImportError(
                "FastEmbedCrossEncoder needs fastembed: pip "
                "install \"toolshortlist[rerank]\" (or inject any "
                "callable reranker instead)") from exc
        kwargs: dict = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = cache_dir
        if threads is not None:
            kwargs["threads"] = threads
        self._model = TextCrossEncoder(model_name, **kwargs)
        self.model_name = model_name

    def __call__(self, query: str,
                 texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.rerank(
            query, list(texts))]


def validate_rerank_scores(scores: Sequence[float],
                           expected: int) -> list[float]:
    """Fail loud on a misbehaving reranker instead of ranking
    junk (wrong length, NaN/inf would poison the blend)."""
    rows = [float(s) for s in scores]
    if len(rows) != expected:
        raise ValueError(
            f"reranker returned {len(rows)} scores for "
            f"{expected} texts")
    if any(not math.isfinite(s) for s in rows):
        raise ValueError("reranker returned non-finite scores")
    return rows


def minmax(scores: Sequence[float]) -> list[float]:
    """Min-max normalise to [0, 1]; constant input maps to 0.5
    (no information, neutral blend contribution)."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi == lo:
        return [0.5] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]
