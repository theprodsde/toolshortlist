# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Trained diagonal metric adapter on frozen embeddings (opt-in).

Idea: a general embedder weights every dimension equally for
tool matching; a catalogue's labelled tasks say otherwise.
Learn one weight per embedding dimension,
``score(q, t) = sum_d a_d * q_d * t_d`` with ``a`` initialised
at 1 and L2-pulled toward 1, trained pairwise (gold tool beats
hard negative) with optional per-gold weights so the weakest
gold tool of a multi-tool task -- the one completeness loses
on -- counts most.

Why this shape: the adapter folds into tool vectors offline
(``t'_d = a_d * t_d``), so serving cost, index size and ANN
behaviour are unchanged and no LLM enters the decision path.
It is a trained retriever head, not a fine-tuned encoder:
capacity is deliberately small (d parameters) because labelled
tool-selection data is scarce and a full fine-tune overfits /
cannot ship when training-data licence is unclear. Callers
train on their own labelled tasks; no weights are bundled.

Wiring: the adapter is served as one learned-ranker feature,
``adapter_entry`` -- pass ``diagonal_adapter=...`` alongside a
``learned_ranker`` whose ``feature_names`` include it (see
:mod:`toolshortlist.learned`). The router rejects either half
alone rather than silently ignoring it. When training that
ranker, its training rows need cross-fitted adapter scores
(each task scored by an adapter that never trained on it);
in-sample adapter scores would leak and inflate the feature.

Measured dev evidence and honest limits live in
docs/benchmarks/trained-stack.md (MCP-Atlas dev nested CV,
stack C@20 31/150 vs bar 26; not a frozen-test claim, frozen
test unspent, ``recommended()`` unchanged).

Stdlib only, deterministic.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class DiagonalAdapter:
    """Per-dimension metric weights over an embedding space."""

    weights: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.weights:
            raise ValueError("weights must be non-empty")
        if any(not math.isfinite(float(w)) for w in self.weights):
            raise ValueError("weights must be finite")

    @property
    def dim(self) -> int:
        return len(self.weights)

    def _check(self, vec: Sequence[float]) -> None:
        if len(vec) != self.dim:
            raise ValueError(f"vector dim {len(vec)} != adapter dim {self.dim}")

    def apply_tool(self, vec: Sequence[float]) -> tuple[float, ...]:
        """Fold adapter into a tool vector (offline, index-time)."""
        self._check(vec)
        return tuple(w * float(v) for w, v in zip(self.weights, vec))

    def score(self, query: Sequence[float], tool: Sequence[float]) -> float:
        self._check(query)
        self._check(tool)
        return sum(w * float(q) * float(t)
                   for w, q, t in zip(self.weights, query, tool))

    def to_dict(self) -> dict[str, list[float]]:
        return {"weights": list(self.weights)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Sequence[float]]
                  ) -> DiagonalAdapter:
        return cls(weights=tuple(float(w) for w in data["weights"]))


def train_diagonal(
    examples: Sequence[tuple[Sequence[float],
                             Sequence[Sequence[float]],
                             Sequence[Sequence[float]]]],
    *,
    gold_weights: Sequence[Sequence[float]] | None = None,
    lam: float = 0.001,
    temperature: float = 0.05,
    epochs: int = 300,
    lr: float = 0.05,
) -> DiagonalAdapter:
    """Pairwise logistic training, full-batch Adam, deterministic.

    ``examples``: (query_vec, gold_tool_vecs, negative_tool_vecs)
    per task. Loss per pair: softplus(-(s_gold - s_neg)/T),
    weighted by ``gold_weights`` (per task, per gold) when given
    -- use weakest-gold weights for completeness -- plus
    ``lam/2 * ||a - 1||^2``.
    """
    if not examples:
        raise ValueError("examples must be non-empty")
    if lam < 0 or temperature <= 0 or epochs <= 0 or lr <= 0:
        raise ValueError("lam>=0, temperature/epochs/lr > 0 required")
    if gold_weights is not None and len(gold_weights) != len(examples):
        raise ValueError("gold_weights shape mismatch")
    dim = len(examples[0][0])
    if not dim:
        raise ValueError("query vectors must be non-empty")
    # Precompute pair diff features: q*gold - q*neg (elementwise).
    diffs: list[tuple[list[float], float]] = []
    for ti, (q, golds, negs) in enumerate(examples):
        if len(q) != dim or not golds or not negs:
            raise ValueError("each example needs query, golds, negatives")
        gw = gold_weights[ti] if gold_weights is not None else [1.0] * len(golds)
        if len(gw) != len(golds) or any(
                not math.isfinite(float(w)) or float(w) < 0 for w in gw):
            raise ValueError(
                "gold_weights must match golds and be finite, >= 0")
        for g, w_g in zip(golds, gw):
            if len(g) != dim:
                raise ValueError("gold vector dim mismatch")
            for n in negs:
                if len(n) != dim:
                    raise ValueError("negative vector dim mismatch")
                diffs.append(([float(q[d]) * (float(g[d]) - float(n[d]))
                               for d in range(dim)], float(w_g)))
    wsum = sum(w for _, w in diffs) or 1.0
    a = [1.0] * dim
    m = [0.0] * dim
    v = [0.0] * dim
    for step in range(1, epochs + 1):
        grad = [lam * (a[d] - 1.0) for d in range(dim)]
        for diff, w in diffs:
            z = sum(a[d] * diff[d] for d in range(dim)) / temperature
            sig = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, z))))
            coef = -w * sig / (wsum * temperature)
            for d in range(dim):
                grad[d] += coef * diff[d]
        for d in range(dim):
            m[d] = 0.9 * m[d] + 0.1 * grad[d]
            v[d] = 0.999 * v[d] + 0.001 * grad[d] * grad[d]
            m_hat = m[d] / (1 - 0.9 ** step)
            v_hat = v[d] / (1 - 0.999 ** step)
            a[d] -= lr * m_hat / (math.sqrt(v_hat) + 1e-8)
    return DiagonalAdapter(weights=tuple(a))
