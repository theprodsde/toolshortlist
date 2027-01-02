# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Learned linear ranker over router signals (opt-in, default off).

Why this exists: the cold pipeline's entry score is one hand-set
formula (clause-max cosine + 0.03 BM25 blend + entrypoint boost).
On MCP-Atlas dev the completing tools are mostly deep misses
(148/617 gold instances rank below 100 by entry score), and every
tail-reshuffle lane (coverage, typed dependency, cross-encoder,
multi-vector, query expansion) failed to move completeness past
the +3-task promotion bar. A linear model over signals the router
already computes -- clause similarities, BM25, entrypoint kind,
namespace shape, schema shape, rank transforms -- can reweight
those signals per catalogue instead of trusting one formula.

Measured (MCP-Atlas dev, 150 tasks; docs/benchmarks/
completeness-learned-expansion.md): nested cross-validation
(config chosen by inner CV only), deployable feature set (no
cross-encoder), scored R@10 0.3824 / R@20 0.5482 / C@20 25/150
complete vs candidate_v2 0.3917 / 0.5184 / 23/150, deep misses
148 -> 71 -- one task short of the +3 promotion bar, honestly.
The core subset below without per-field (name/description/
params) similarities scored 23/150 nested -- no gain -- so
field features are load-bearing, not decoration.
That is dev evidence with a model trained on dev folds; it is
not a test claim, and no weights are bundled.
Callers train on their own labelled tasks (or usage logs) with
:func:`train_pointwise` / :func:`train_pairwise` and inject the
resulting :class:`LinearRanker`; without one the router is
byte-for-byte the previous behaviour.

Stack mode adds one feature, ``adapter_entry``: the blended
entry score of a caller-trained diagonal metric adapter
(:mod:`toolshortlist.trained`) z-blended with the original
entry score. On the same dev protocol the stack scored
R@10 0.4408 / R@20 0.6205 / C@20 31/150 complete (bar 26),
deep misses 24 -- dev only, frozen test unspent, and still
not a headline or ``recommended()`` change; see
docs/benchmarks/trained-stack.md. Training a stack ranker
honestly requires cross-fitted adapter scores for its training
rows (an adapter that never trained on that task); the router
only serves the pair the caller trained, it cannot enforce
that protocol.

No LLM, no word lists, stdlib only. Features are numeric signals
derived from the query, the catalogue and the schemas.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# Feature set the router cold path can compute from signals it
# already has (single index-field embedding; no cross-encoder, no
# per-field vectors). Order is part of the model contract: a
# LinearRanker carries its own feature_names and the router
# refuses a model whose names it cannot supply.
CORE_FEATURES: tuple[str, ...] = (
    "entry",            # cold entry score before learned blend
    "clause_max",       # best sub-clause cosine (excl. full prompt)
    "clause_mean",      # mean sub-clause cosine
    "clause_2nd",       # second-best sub-clause cosine
    "full_sim",         # full-prompt cosine
    "bm25_log",         # log1p raw BM25, full prompt
    "bm25_minmax",      # BM25 min-max normalised per query
    "bm25_clause_max",  # best per-clause BM25 (min-max per clause)
    "type_discovery",   # entrypoint_kind == "discovery"
    "type_search",      # entrypoint_kind == "search"
    "type_action",      # entrypoint_kind == "" (regular tool)
    "log_ns_size",      # log namespace size (permitted universe)
    "ns_top40_frac",    # share of entry top-40 from this namespace
    "name_toks",        # tool name token count
    "log_desc_toks",    # log1p description token count
    "n_params",         # input parameter count
    "n_required",       # required parameter count
    "inv_log_entry_rank",   # 1/log2(entry rank + 1)
    "inv_log_bm25_rank",    # 1/log2(BM25 rank + 1)
    "entry_gap_max",    # entry - max entry this query
    "clause_max_gap",   # clause_max - max clause_max this query
    "clause_cov_frac",  # fraction of clauses with tool in top-20
)

# Per-field clause-max similarities. The router embeds these
# fields additionally at construction when a model asks for
# them (the entry score itself stays single-index-field, exactly
# as measured); construction cost is 3 extra catalogue embeddings.
FIELD_FEATURES: tuple[str, ...] = (
    "field_name",    # clause-max sim to name field
    "field_desc",    # clause-max sim to description field
    "field_params",  # clause-max sim to parameter field
)

# Trained-stack feature: adapter-blended entry score (see
# toolshortlist.trained and docs/benchmarks/trained-stack.md).
# The router computes it only when the caller injects both a
# DiagonalAdapter and a ranker that asks for it; either half
# alone is rejected at construction instead of silently unused.
ADAPTER_FEATURES: tuple[str, ...] = (
    "adapter_entry",  # z-blend of adapted entry with entry
)

# The measured stack feature set: the deployable no-rerank set
# (core + field, 25) plus adapter_entry = 26.
STACK_FEATURES: tuple[str, ...] = (
    CORE_FEATURES + FIELD_FEATURES + ADAPTER_FEATURES)

SUPPORTED_FEATURES: tuple[str, ...] = STACK_FEATURES


@dataclass(frozen=True)
class LinearRanker:
    """Standardised linear model over named numeric features.

    ``score = intercept + sum(w_i * (x_i - mean_i) / scale_i)``.
    Immutable and serialisable via :meth:`to_dict` so a trained
    model can ship as JSON beside the catalogue it was trained
    for. ``blend`` is the learned weight when the router z-blends
    learned scores with entry scores (0 = entry only, 1 = learned
    only); the dev-measured operating point was around 0.5-0.75.
    """

    feature_names: tuple[str, ...]
    weights: tuple[float, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    intercept: float = 0.0
    blend: float = 0.5

    def __post_init__(self) -> None:
        names = tuple(self.feature_names)
        if not names:
            raise ValueError("feature_names must be non-empty")
        if len(set(names)) != len(names):
            raise ValueError("feature_names must be unique")
        for label, values in (("weights", self.weights),
                              ("means", self.means),
                              ("scales", self.scales)):
            if len(values) != len(names):
                raise ValueError(
                    f"{label} length {len(values)} != "
                    f"feature_names length {len(names)}")
            if any(not math.isfinite(float(v)) for v in values):
                raise ValueError(f"{label} must be finite")
        if any(float(s) == 0.0 for s in self.scales):
            raise ValueError("scales must be non-zero")
        if not math.isfinite(self.intercept):
            raise ValueError("intercept must be finite")
        if not 0.0 <= self.blend <= 1.0:
            raise ValueError("blend must be in [0, 1]")
        object.__setattr__(self, "feature_names", names)
        object.__setattr__(self, "weights",
                           tuple(float(w) for w in self.weights))
        object.__setattr__(self, "means",
                           tuple(float(m) for m in self.means))
        object.__setattr__(self, "scales",
                           tuple(float(s) for s in self.scales))

    def score(self, features: Mapping[str, float]) -> float:
        total = self.intercept
        for name, weight, mean, scale in zip(
                self.feature_names, self.weights,
                self.means, self.scales):
            if name not in features:
                raise ValueError(
                    f"missing learned-ranker feature {name!r}")
            total += weight * (float(features[name]) - mean) / scale
        return total

    def to_dict(self) -> dict:
        return {
            "feature_names": list(self.feature_names),
            "weights": list(self.weights),
            "means": list(self.means),
            "scales": list(self.scales),
            "intercept": self.intercept,
            "blend": self.blend,
        }

    @classmethod
    def from_dict(cls, payload: Mapping) -> LinearRanker:
        return cls(
            feature_names=tuple(payload["feature_names"]),
            weights=tuple(payload["weights"]),
            means=tuple(payload["means"]),
            scales=tuple(payload["scales"]),
            intercept=float(payload.get("intercept", 0.0)),
            blend=float(payload.get("blend", 0.5)),
        )


def zblend_entry(entry: Sequence[float],
                 other: Sequence[float],
                 weight: float) -> list[float]:
    """Z-blend ``other`` scores into entry scores.

    Both arms are z-scored per query over the same (permitted,
    live) pool, blended, then affine-mapped back to the entry
    mean/std so downstream constants calibrated on entry scores
    (namespace-MMR penalty, cap) keep their meaning.
    ``weight=0`` returns entry exactly; ``other == entry``
    returns entry (up to float rounding) at any weight. This is
    the one blend used for both the learned ranker output and
    the adapter's adapted entry score, exactly as measured.
    """
    if len(entry) != len(other):
        raise ValueError("entry/other length mismatch")
    if not entry or weight == 0.0:
        return [float(v) for v in entry]
    e_mean = sum(entry) / len(entry)
    e_std = math.sqrt(
        sum((v - e_mean) ** 2 for v in entry) / len(entry)) or 1.0
    o_mean = sum(other) / len(other)
    o_std = math.sqrt(
        sum((v - o_mean) ** 2 for v in other)
        / len(other)) or 1.0
    return [
        e_mean + e_std * (weight * (other_i - o_mean) / o_std
                          + (1.0 - weight) * (e - e_mean) / e_std)
        for e, other_i in zip(entry, other)
    ]


def blend_entry_learned(entry: Sequence[float],
                        learned: Sequence[float],
                        weight: float) -> list[float]:
    """Z-blend learned scores into entry scores (:func:`zblend_entry`)."""
    return zblend_entry(entry, learned, weight)


def _standardise(rows: Sequence[Sequence[float]]):
    n = len(rows)
    d = len(rows[0])
    means = [sum(r[j] for r in rows) / n for j in range(d)]
    scales = []
    for j in range(d):
        var = sum((r[j] - means[j]) ** 2 for r in rows) / n
        scales.append(math.sqrt(var) or 1.0)
    std = [[(r[j] - means[j]) / scales[j] for j in range(d)]
           for r in rows]
    return std, means, scales


def _fit_logistic(rows: list[list[float]], labels: list[float],
                  sample_weights: list[float], l2: float,
                  *, intercept: bool, iters: int = 300,
                  lr: float = 0.5) -> tuple[float, list[float]]:
    """Full-batch gradient descent on mean logistic loss.

    Deterministic (zero init, fixed order). ``rows`` are already
    standardised. The intercept is unpenalised.
    """
    d = len(rows[0]) if rows else 0
    w = [0.0] * d
    b = 0.0
    total_w = sum(sample_weights) or 1.0
    for _ in range(iters):
        grad = [l2 * wj for wj in w]
        grad_b = 0.0
        for row, y, sw in zip(rows, labels, sample_weights):
            z = b + sum(wj * xj for wj, xj in zip(w, row))
            z = max(-30.0, min(30.0, z))
            p = 1.0 / (1.0 + math.exp(-z))
            coeff = sw * (p - y) / total_w
            for j in range(d):
                grad[j] += coeff * row[j]
            grad_b += coeff
        step = lr
        for j in range(d):
            w[j] -= step * grad[j]
        if intercept:
            b -= step * grad_b
    return b, w


def train_pointwise(feature_rows: Sequence[Mapping[str, float]],
                    labels: Sequence[float],
                    feature_names: Sequence[str] = CORE_FEATURES,
                    *, l2: float = 0.01, blend: float = 0.5,
                    iters: int = 300) -> LinearRanker:
    """Class-weighted logistic regression: label 1 = tool needed.

    Positive class weight is ``negatives / positives`` so the rare
    needed tools are not swamped. Train on labelled tasks from
    your own catalogue; validate out-of-fold before trusting the
    blend (see the benchmark doc for the protocol used on dev).
    """
    if len(feature_rows) != len(labels) or not feature_rows:
        raise ValueError("feature_rows/labels length mismatch")
    names = tuple(feature_names)
    raw = [[float(row[name]) for name in names]
           for row in feature_rows]
    std, means, scales = _standardise(raw)
    y = [1.0 if v else 0.0 for v in labels]
    positives = sum(y)
    if positives == 0 or positives == len(y):
        raise ValueError("labels need both classes")
    w_pos = (len(y) - positives) / positives
    weights = [w_pos if v else 1.0 for v in y]
    intercept, w = _fit_logistic(std, y, weights, l2,
                                 intercept=True, iters=iters)
    return LinearRanker(names, tuple(w), tuple(means),
                        tuple(scales), intercept, blend)


def train_pairwise(groups: Sequence[tuple[
        Sequence[Mapping[str, float]],
        Sequence[Mapping[str, float]]]],
        feature_names: Sequence[str] = CORE_FEATURES,
        *, l2: float = 0.01, blend: float = 0.5,
        iters: int = 300) -> LinearRanker:
    """RankNet-style linear model over (needed, not-needed) pairs.

    ``groups`` is one ``(positive_rows, negative_rows)`` pair per
    labelled task. Every positive is paired with every negative
    in its task; the model learns to score needed tools above
    the rest. No intercept (pairwise differences cancel it).
    """
    names = tuple(feature_names)
    all_rows: list[list[float]] = []
    diffs: list[list[float]] = []
    for positives, negatives in groups:
        pos = [[float(r[name]) for name in names] for r in positives]
        neg = [[float(r[name]) for name in names] for r in negatives]
        all_rows.extend(pos)
        all_rows.extend(neg)
        diffs.extend([[p[j] - n[j] for j in range(len(names))]
                      for p in pos for n in neg])
    if not diffs:
        raise ValueError("no positive/negative pairs supplied")
    _, means, scales = _standardise(all_rows)
    std_diffs = [[d[j] / scales[j] for j in range(len(names))]
                 for d in diffs]
    _, w = _fit_logistic(std_diffs, [1.0] * len(std_diffs),
                         [1.0] * len(std_diffs), l2,
                         intercept=False, iters=iters)
    return LinearRanker(names, tuple(w), tuple(means),
                        tuple(scales), 0.0, blend)
