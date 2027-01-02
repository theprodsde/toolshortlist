# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Immutable value objects for the router API.

A ``Tool`` is one catalogue entry; ``RouteResult`` is what a caller
loads into context; ``RouteTrace`` records how the shortlist was
produced so a selection can be audited after the fact.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


def estimate_tokens(payload: Any) -> int:
    """Rough token estimate: ``ceil(utf8_bytes / 4)``.

    This is the estimator used throughout the benchmark phases. It is
    a budgeting approximation, not a model tokenizer count.
    """
    if payload is None:
        return 0
    text = payload if isinstance(payload, str) else json.dumps(
        payload, sort_keys=True, default=str)
    return math.ceil(len(text.encode("utf-8")) / 4)


@dataclass(frozen=True)
class Tool:
    """One tool in a catalogue.

    ``id`` is the stable unique key (``"github/create_issue"``);
    ``namespace`` is the server/namespace it belongs to (may be
    empty). ``schema_tokens`` is estimated from name + description +
    input schema unless supplied by the source catalogue.
    """

    id: str
    name: str
    description: str = ""
    namespace: str = ""
    input_schema: Mapping[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    schema_tokens: int = 0
    # Orientation/entrypoint tool for its namespace (e.g. a
    # list/browse tool an agent calls first). Explicit metadata,
    # never inferred from the name by the package.
    entrypoint: bool = False
    # "", "discovery" (list/browse orientation) or "search"
    # (query entrypoint); explicit metadata, never name-inferred.
    entrypoint_kind: str = ""

    def __post_init__(self) -> None:
        if not self.id or not self.name:
            raise ValueError("Tool requires a non-empty id and name")
        if self.entrypoint_kind not in ("", "discovery", "search"):
            raise ValueError(
                "entrypoint_kind must be '', 'discovery' or "
                f"'search', got {self.entrypoint_kind!r}")
        if self.entrypoint_kind:
            object.__setattr__(self, "entrypoint", True)
        object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(self, "aliases", tuple(self.aliases))
        object.__setattr__(self, "input_schema",
                           dict(self.input_schema or {}))
        if not self.schema_tokens:
            object.__setattr__(self, "schema_tokens", estimate_tokens({
                "name": self.name,
                "description": self.description,
                "input_schema": self.input_schema,
            }))

    def to_mcp(self) -> dict:
        """MCP-shaped dict, for handing the schema to a client."""
        out = {"name": self.name, "description": self.description,
               "inputSchema": dict(self.input_schema)}
        if self.namespace:
            out["server"] = self.namespace
        return out


@dataclass(frozen=True)
class ScoredTool:
    """A shortlisted tool with its ranking score and raw signals."""

    tool: Tool
    score: float
    rank: int  # 1-based position in the returned shortlist
    signals: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteTrace:
    """Audit record for one routing decision.

    When a permission policy is active, every count and id in the
    trace describes the *permitted* universe only:
    ``catalogue_size``/``flat_tokens`` cover permitted tools,
    ``excluded_ids``/``skipped_over_budget``/``injected_ids`` never
    name a forbidden tool, and ``allowed_count``/``policy_version``
    record the pre-filter that ran. A forbidden tool's existence
    must not be inferable from the trace. Without a policy,
    ``policy_version`` is 0 and ``allowed_count`` is ``None``
    (unrestricted), and counts cover the whole catalogue as before.
    """

    query: str
    strategy: str
    catalogue_size: int
    top_k: int
    estimated_tokens: int
    flat_tokens: int
    latency_ms: float
    subqueries: tuple[str, ...] = ()
    token_budget: int | None = None
    abstained: bool = False
    abstain_reason: str = ""
    expansion: bool = False
    excluded_ids: tuple[str, ...] = ()
    skipped_over_budget: tuple[str, ...] = ()
    score_kind: str = "bm25"
    history_uses: int = 0
    injected_ids: tuple[str, ...] = ()
    # Permission pre-filter (0 / None = no policy configured).
    policy_version: int = 0
    allowed_count: int | None = None
    # ANN candidate generation for the embedding arm. ``ann_used``
    # is False on the exact brute-force path (including small
    # permitted pools, where exact scan is deliberate);
    # ``ann_fallback`` records that an ANN backend was configured
    # but failed and brute force served the query instead.
    ann_used: bool = False
    ann_fallback: bool = False
    ann_fallback_reason: str = ""
    # Cross-encoder rerank (E3). ``rerank_used`` is True only
    # when a reranker actually rescored the head;
    # ``rerank_candidates`` is how many permitted tools it saw.
    # A reranker failure falls back to the retrieval order and
    # is recorded, never silent.
    rerank_used: bool = False
    rerank_candidates: int = 0
    rerank_fallback: bool = False
    rerank_fallback_reason: str = ""
    # Embedding fields actually indexed (E4 multi-vector);
    # ("index",) is the single-vector default.
    embedding_fields: tuple[str, ...] = ("index",)
    # Learned linear ranker / query expansion / co-occurrence
    # tail (all opt-in, default off; see learned.py, expansion.py
    # and CooccurrenceTailConfig). Counts describe permitted
    # tools only, like every other trace field under a policy.
    learned_used: bool = False
    # Trained stack: a caller-trained DiagonalAdapter supplied
    # the adapter_entry feature to the learned ranker (opt-in,
    # default off; see trained.py / trained-stack benchmark).
    adapter_used: bool = False
    expansion_used: bool = False
    expansion_feedback: int = 0
    cooccurrence_tail_used: bool = False


@dataclass(frozen=True)
class RouteResult:
    """Shortlist plus trace. ``abstained`` means: load nothing,
    the router found no plausible tool (or none that fits)."""

    tools: tuple[ScoredTool, ...]
    trace: RouteTrace

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(scored.tool.id for scored in self.tools)

    @property
    def abstained(self) -> bool:
        return self.trace.abstained

    @property
    def estimated_tokens(self) -> int:
        return self.trace.estimated_tokens

    def __len__(self) -> int:
        return len(self.tools)

    def __iter__(self):
        return iter(self.tools)


@dataclass(frozen=True)
class UsageHistory:
    """Successful tool-use history supplied by the caller.

    ``counts``: tool id -> successful uses. ``cooccurrence``:
    tool id -> {other tool id -> episodes used together}.
    The router never mutates or persists this; the caller owns
    collection. History is opt-in because it encodes workload
    repetitiveness: it helps repetitive workloads and can hurt
    rare-but-correct tools on novel tasks.
    """

    counts: Mapping[str, int] = field(default_factory=dict)
    cooccurrence: Mapping[str, Mapping[str, int]] = field(
        default_factory=dict)
    # Number of episodes the counts came from, when known
    # (from_episodes sets it). The co-occurrence tail's smoothed
    # conditional needs it for the prior; 0 = unknown, estimated
    # as the largest single-tool count (a lower bound).
    episodes: int = 0

    def __post_init__(self) -> None:
        if self.episodes < 0:
            raise ValueError("episodes must be >= 0")
        counts: dict[str, int] = {}
        for tool_id, count in dict(self.counts).items():
            if count < 0:
                raise ValueError(
                    f"usage count for {tool_id!r} is negative")
            counts[str(tool_id)] = int(count)
        cooc: dict[str, dict[str, int]] = {}
        for tool_id, neighbours in dict(self.cooccurrence).items():
            row: dict[str, int] = {}
            for other, count in dict(neighbours).items():
                if count < 0:
                    raise ValueError("co-occurrence count negative")
                if other != tool_id:
                    row[str(other)] = int(count)
            cooc[str(tool_id)] = row
        object.__setattr__(self, "counts", counts)
        object.__setattr__(self, "cooccurrence", cooc)

    @classmethod
    def from_episodes(
            cls, episodes: Iterable[Iterable[str]]) -> UsageHistory:
        """Build from past tasks: each episode is the set of tool
        ids used successfully in one task (deduped per episode)."""
        counts: dict[str, int] = {}
        cooc: dict[str, dict[str, int]] = {}
        n_episodes = 0
        for episode in episodes:
            n_episodes += 1
            tools = sorted(set(episode))
            for tool_id in tools:
                counts[tool_id] = counts.get(tool_id, 0) + 1
                cooc.setdefault(tool_id, {})
            for i, a in enumerate(tools):
                for b in tools[i + 1:]:
                    cooc[a][b] = cooc[a].get(b, 0) + 1
                    cooc[b][a] = cooc[b].get(a, 0) + 1
        return cls(counts=counts, cooccurrence=cooc,
                   episodes=n_episodes)

    @property
    def total_uses(self) -> int:
        return sum(self.counts.values())

    @property
    def episode_count(self) -> int:
        """Episodes behind the counts (estimated if unknown)."""
        if self.episodes:
            return self.episodes
        return max(self.counts.values(), default=0)


@dataclass(frozen=True)
class PriorConfig:
    """Weights for history/entrypoint boosts (all default off).

    Boosts are bounded multiplicative factors applied once,
    post-merge: ``score *= 1 + min(max_boost, weighted terms)``
    with each term in [0, 1], so they compose across score kinds
    (BM25 / cosine / RRF) without strategy-specific constants.
    """

    prior_weight: float = 0.0
    cooccurrence_weight: float = 0.0
    discovery_weight: float = 0.0
    max_boost: float = 1.0
    discovery_top_n: int = 20
    discovery_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        for name in ("prior_weight", "cooccurrence_weight",
                     "discovery_weight", "max_boost"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.discovery_top_n < 1:
            raise ValueError("discovery_top_n must be >= 1")
        object.__setattr__(self, "discovery_ids",
                           frozenset(self.discovery_ids))

    @property
    def needs_history(self) -> bool:
        return bool(self.prior_weight or self.cooccurrence_weight)

    @property
    def enabled(self) -> bool:
        return bool(self.needs_history or self.discovery_weight)


@dataclass(frozen=True)
class ColdConfig:
    """Configurable cold-start ranking stages (no history).

    Defaults are the dev-tuned candidate from the Phase D
    follow-up (MCP-Atlas dev R@10 0.3785 / C@20 0.120 vs frozen
    0.3457 / 0.0933; test confirmation reported in
    docs/mcpatlas-cold-candidate.md). Every stage can be zeroed
    independently; nothing here uses usage history.
    """

    bm25_blend_weight: float = 0.03
    discovery_boost: float = 0.10
    search_boost: float = 0.05
    entrypoint_top_n: int = 40
    namespace_mmr_penalty: float = 0.01
    namespace_mmr_free: int = 1
    mmr_top_k: int = 20
    # Two-phase head/tail fill (candidate_v2): namespace-MMR
    # orders only the first ``mmr_head_k`` picks (0 = MMR over
    # all ``mmr_top_k``, the recommended behaviour); the tail
    # then fills by final score subject to at most
    # ``namespace_cap`` tools per namespace in the whole
    # shortlist (0 = no cap). Rationale: the head optimises
    # relevance, the tail optimises set completeness -- one
    # namespace crowding the tail is what starves the other
    # namespaces a multi-tool task needs. If every remaining
    # tool is capped, the cap is ignored rather than returning
    # a short shortlist.
    mmr_head_k: int = 0
    namespace_cap: int = 0
    max_subqueries: int = 8
    min_clause_words: int = 4
    split_commas: bool = True

    def __post_init__(self) -> None:
        for name in ("bm25_blend_weight", "discovery_boost",
                     "search_boost", "namespace_mmr_penalty"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        for name in ("entrypoint_top_n", "mmr_top_k",
                     "max_subqueries", "min_clause_words"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1")
        if self.namespace_mmr_free < 0:
            raise ValueError("namespace_mmr_free must be >= 0")
        if self.mmr_head_k < 0 or self.namespace_cap < 0:
            raise ValueError(
                "mmr_head_k and namespace_cap must be >= 0")
        if self.mmr_head_k > self.mmr_top_k:
            raise ValueError("mmr_head_k must be <= mmr_top_k")
        if self.namespace_cap and not self.mmr_head_k:
            raise ValueError(
                "namespace_cap requires mmr_head_k (the cap "
                "applies to the tail fill after the MMR head)")

    @classmethod
    def recommended(cls) -> ColdConfig:
        """The dev-tuned candidate configuration."""
        return cls()

    @classmethod
    def candidate_v2(cls) -> ColdConfig:
        """Completeness-focused candidate; EXPERIMENTAL, not
        the default -- its frozen-test confirmation FAILED.

        Stronger namespace-MMR (0.05, 2 free) for the head 10,
        then a per-namespace cap of 5 (= mmr_top_k / 4) on the
        tail fill. MCP-Atlas dev (150 tasks, 2027-01-01):
        R@10 0.3917 / R@20 0.5184 / C@20 0.1533 vs recommended
        0.3785 / 0.5176 / 0.1200. The single pre-registered
        frozen-test confirmation (350 tasks, 2027-01-01;
        docs/benchmarks/candidate-v2-confirmation.md) scored
        R@10 0.3701 / R@20 0.5130 / C@20 0.1114 (39/350)
        against a pass rule of >= 53/350 complete -- FAIL.
        Do not quote the dev numbers as test performance and
        do not replace ``recommended`` with this config.
        """
        return cls(namespace_mmr_penalty=0.05,
                   namespace_mmr_free=2,
                   mmr_head_k=10,
                   namespace_cap=5)


@dataclass(frozen=True)
class RerankConfig:
    """Cross-encoder rerank of the retrieved head (E3).

    ``depth`` bounds how many top candidates are rescored
    (per clause, max-aggregated); ``weight`` is the additive
    blend on min-max-normalised rerank scores, in the same
    units as the retrieval score it stacks on. Defaults are
    the dev-measured starting point, not a promotion: rerank
    only runs when a reranker callable is injected, and the
    dev evidence (docs/benchmarks/completeness-e3-e4.md)
    decides whether it belongs in a candidate.
    """

    depth: int = 100
    weight: float = 0.1

    def __post_init__(self) -> None:
        if self.depth < 1:
            raise ValueError("rerank depth must be >= 1")
        if self.weight < 0:
            raise ValueError("rerank weight must be >= 0")


# Fields a tool can be embedded as separate vectors (E4).
MULTI_VECTOR_FIELDS = ("name", "description", "params", "index")


@dataclass(frozen=True)
class MultiVectorConfig:
    """Multi-vector tool representation (E4).

    Each field is embedded separately; a clause's cosine for a
    tool combines the per-field cosines by ``combine``:
    ``"max"`` (best field wins -- a parameter match is not
    diluted by a weak description) or ``"weighted_mean"``
    (``weights`` per field, normalised). Index size and query
    scoring cost multiply by the field count; that cost is
    measured in the benchmark doc, not assumed. Off by
    default: without this config the router embeds the single
    ``"index"`` field exactly as before.
    """

    fields: tuple[str, ...] = ("name", "description", "params")
    combine: str = "max"
    weights: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        fields = tuple(self.fields)
        if not fields:
            raise ValueError("multi-vector fields must be non-empty")
        unknown = [f for f in fields
                   if f not in MULTI_VECTOR_FIELDS]
        if unknown:
            raise ValueError(
                f"unknown multi-vector fields {unknown}; "
                f"allowed {MULTI_VECTOR_FIELDS}")
        if len(set(fields)) != len(fields):
            raise ValueError("multi-vector fields must be unique")
        if self.combine not in ("max", "weighted_mean"):
            raise ValueError(
                "combine must be 'max' or 'weighted_mean', "
                f"got {self.combine!r}")
        weights = tuple(float(w) for w in self.weights)
        if weights:
            if len(weights) != len(fields):
                raise ValueError(
                    "weights must match fields in length")
            if any(w < 0 for w in weights) or not sum(weights):
                raise ValueError(
                    "weights must be >= 0 with positive sum")
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "weights", weights)

    @property
    def normalised_weights(self) -> tuple[float, ...]:
        if not self.weights:
            return tuple(1.0 / len(self.fields)
                         for _ in self.fields)
        total = sum(self.weights)
        return tuple(w / total for w in self.weights)


@dataclass(frozen=True)
class QueryExpansionConfig:
    """Pseudo-relevance feedback expansion of the cold pipeline.

    ``prf_weight`` is the Rocchio feedback weight (0 = off);
    feedback is the top ``feedback_k`` entry-ranked tools, with
    entrypoint (discovery/search) tools excluded when
    ``exclude_entrypoints`` so boosted orientation tools do not
    dominate the centroid -- that was the only dev variant above
    baseline (24/150 complete at k=5, weight 0.2, still below the
    26/150 promotion bar; see expansion.py). ``rm3_weight`` > 0
    additionally expands the BM25 blend query with RM3 terms from
    the same feedback set (dev: no completeness change at the
    pipeline blend). Off unless passed to ``Router`` with a
    ``cold_config``; expansion needs clause vectors, so it does
    not apply to the BM25-only fast path.
    """

    feedback_k: int = 5
    prf_weight: float = 0.2
    exclude_entrypoints: bool = True
    rm3_weight: float = 0.0
    rm3_terms: int = 10

    def __post_init__(self) -> None:
        if self.feedback_k < 1:
            raise ValueError("feedback_k must be >= 1")
        if not 0.0 <= self.prf_weight <= 1.0:
            raise ValueError("prf_weight must be in [0, 1]")
        if self.rm3_weight < 0:
            raise ValueError("rm3_weight must be >= 0")
        if self.rm3_terms < 1:
            raise ValueError("rm3_terms must be >= 1")

    @property
    def enabled(self) -> bool:
        return bool(self.prf_weight or self.rm3_weight)


@dataclass(frozen=True)
class CooccurrenceTailConfig:
    """Usage-history co-occurrence boost for the shortlist tail.

    After the namespace-MMR head is chosen, each tail candidate
    gets ``beta * max_i P(candidate | head_i)`` added to its
    score, with the smoothed conditional
    ``P(j|i) = (co_ij + smoothing * prior_j) / (count_i +
    smoothing)`` and ``prior_j = count_j / episodes`` from the
    caller's :class:`UsageHistory`. Head order (and therefore
    R@10) is untouched; only tail fill changes.

    This is a *history* mode, never a cold claim: it needs real
    successful-use episodes. On MCP-Atlas dev with honest
    5-fold CV (co-occurrence built from train-fold gold only, a
    proxy for usage logs) beta=0.2 / smoothing=5 scored 31/150
    complete vs candidate_v2 23/150 and beta=0.4 scored 41/150,
    but roughly half the gain was a popularity prior (gold tools
    are a small reused subset) and dev templates repeat heavily,
    so production gain will be smaller and workload-dependent.
    With no history, or a tool absent from history, the boost
    degrades to the smoothed prior / zero -- cold start falls
    back to the unboosted tail. See
    docs/benchmarks/completeness-learned-expansion.md.
    """

    beta: float = 0.2
    smoothing: float = 5.0

    def __post_init__(self) -> None:
        if self.beta < 0:
            raise ValueError("beta must be >= 0")
        if self.smoothing < 0:
            raise ValueError("smoothing must be >= 0")
