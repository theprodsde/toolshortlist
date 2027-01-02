# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Router: query -> budgeted shortlist + trace, or abstention.

Strategies (no LLM in any decision path):

- ``bm25`` (default, no embedder): BM25 over full schema text +
  mechanical aliases. Millisecond fast path; weakest relevance.
- ``embedding`` (default when an embedder is injected): cosine
  over full schema text + aliases. Phase C's strongest arm.
- ``hybrid``: reciprocal-rank fusion of the two. Opt-in, because
  Phase C measured hybrid *below* embedding alone on MCP-Atlas
  (BM25 drag), while ToolRet hybrid beat both arms — which wins
  depends on the catalogue, so it is the caller's choice.

One-shot shortlisting cannot deliver multi-tool completeness
(Phase C: completeness@20 0.057 at the best config), so the
product shape is iterative: :meth:`Router.expand` /
:meth:`Router.request_more_tools` load the next batch per subtask,
and abstention says "nothing plausible" instead of forcing a
wrong tool into context.

Two optional serving hooks compose with every strategy:

- ``policy`` + per-call ``principal``: a deny-by-default permission
  pre-filter (:mod:`toolshortlist.policy`) evaluated fresh on every
  call, *before* any scoring. Forbidden tools are never scored,
  ranked, injected, or named/counted in the trace; an empty
  permitted set abstains exactly like a query with no match.
  Without a policy the router is unrestricted (local/benchmark
  use); with one, a missing principal fails closed.
- ``ann_index_factory``: ANN candidate generation for the embedding
  arm (e.g. :class:`toolshortlist.ann_index.Int8VectorIndex`), with
  ``allowed_ids`` masking composing with the policy pre-filter.
  Candidates are re-scored with exact float cosines, so scores keep
  their meaning and only recall is approximate. Any backend
  failure falls back to the exact brute-force scan and is recorded
  in the trace (``ann_fallback``), never silently.
- ``learned_ranker`` + ``diagonal_adapter`` (trained stack, opt-in,
  default off): a caller-trained linear ranker over cold-path
  signals, optionally with an ``adapter_entry`` feature from a
  caller-trained diagonal metric adapter. No weights are bundled
  and ``ColdConfig.recommended()`` is unchanged; the policy
  pre-filter still runs first and every feature (adapter entry
  included) is computed over the permitted live pool only.
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import logging
import math
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, Protocol

from .bm25 import K1, B, Bm25Index
from .catalogue import Catalogue
from .embedding import Embedder, normalize, validate_vectors
from .expansion import rm3_expansion_terms, rocchio_expand
from .learned import (
    FIELD_FEATURES,
    SUPPORTED_FEATURES,
    LinearRanker,
    blend_entry_learned,
    zblend_entry,
)
from .models import (
    ColdConfig,
    CooccurrenceTailConfig,
    MultiVectorConfig,
    PriorConfig,
    QueryExpansionConfig,
    RerankConfig,
    RouteResult,
    RouteTrace,
    ScoredTool,
    UsageHistory,
)
from .policy import PolicyEngine, Principal
from .rerank import Reranker, minmax, validate_rerank_scores
from .text import decompose_query, field_text, index_text, split_name, tokenize
from .trained import DiagonalAdapter

logger = logging.getLogger(__name__)

STRATEGIES = ("auto", "bm25", "embedding", "hybrid")
# Cosine floor for "plausible" with a real embedder; unrelated text
# still scores ~0.2-0.4 with bge-style models, so 0 would never
# abstain. Tune per embedder via abstain_threshold.
DEFAULT_EMBEDDING_ABSTAIN = 0.15

_Candidate = tuple[int, float, dict[str, Any]]  # (tool index, score, signals)


class AnnBackend(Protocol):
    """ANN candidate generator for the embedding arm.

    ``Int8VectorIndex`` and ``HnswlibIndex`` from
    :mod:`toolshortlist.ann_index` satisfy this structurally. The
    router builds one fresh backend per embedding field from its
    own document vectors (so the index can never disagree with the
    router about what was embedded) and passes the policy's
    permitted ids as ``allowed_ids`` on every search. Returned ids
    are re-checked against the permitted set and re-scored exactly;
    a backend therefore cannot leak a forbidden tool or distort a
    score, only miss a candidate (recall).
    """

    def build(self, ids: Sequence[str],
              vectors: Sequence[Sequence[float]]) -> Any:
        ...

    def search(self, query: Sequence[float], k: int = ...,
               allowed_ids: Iterable[str] | None = ...
               ) -> Sequence[tuple[str, float]]:
        ...


@dataclasses.dataclass
class _Scope:
    """Per-call permitted universe + ANN bookkeeping.

    ``allowed=None`` is the unrestricted default and takes the
    exact pre-policy code paths. Otherwise ``allowed`` holds the
    permitted tool indices decided fresh for this call, and every
    scoring stage restricts itself to them before ranking.
    """

    allowed: frozenset[int] | None
    allowed_ids: frozenset[str] | None
    policy_version: int = 0
    fetch_k: int = 0
    ann_used: bool = False
    ann_fallback: bool = False
    ann_fallback_reason: str = ""
    rerank_used: bool = False
    rerank_candidates: int = 0
    rerank_fallback: bool = False
    rerank_fallback_reason: str = ""
    learned_used: bool = False
    adapter_used: bool = False
    expansion_used: bool = False
    expansion_feedback: int = 0
    cooccurrence_tail_used: bool = False


class Router:
    def __init__(self, catalogue: Catalogue,
                 embedder: Embedder | None = None, *,
                 strategy: str = "auto",
                 decompose: bool | None = None,
                 namespace_alpha: float = 0.0,
                 abstain_threshold: float | None = None,
                 rrf_k: int = 60,
                 bm25_weight: float = 1.0,
                 embedding_weight: float = 1.0,
                 embedding_fields: tuple[str, ...] = ("index",),
                 history: UsageHistory | None = None,
                 prior_config: PriorConfig | None = None,
                 cold_config: ColdConfig | None = None,
                 policy: PolicyEngine | None = None,
                 ann_index_factory: Callable[[], AnnBackend]
                 | None = None,
                 ann_candidate_k: int | None = None,
                 reranker: Reranker | None = None,
                 rerank_config: RerankConfig | None = None,
                 multi_vector_config: MultiVectorConfig
                 | None = None,
                 learned_ranker: LinearRanker | None = None,
                 diagonal_adapter: DiagonalAdapter | None = None,
                 adapter_blend_weight: float = 0.5,
                 query_expansion_config: QueryExpansionConfig
                 | None = None,
                 cooccurrence_tail_config: CooccurrenceTailConfig
                 | None = None) -> None:
        if strategy not in STRATEGIES:
            raise ValueError(
                f"strategy must be one of {STRATEGIES}, got {strategy!r}")
        if strategy in ("embedding", "hybrid") and embedder is None:
            raise ValueError(
                f"strategy={strategy!r} requires an embedder callable "
                "(or install toolshortlist[embedding])")
        self.catalogue = catalogue
        self.embedder = embedder
        self.strategy = (("embedding" if embedder else "bm25")
                         if strategy == "auto" else strategy)
        # Decomposition helped the embedding arm in Phase C; for the
        # BM25 fast path a single ranking is more predictable.
        self.decompose = (embedder is not None
                          if decompose is None else decompose)
        self.namespace_alpha = namespace_alpha
        self.abstain_threshold = abstain_threshold
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.embedding_weight = embedding_weight
        self.cold_config = cold_config
        if cold_config is not None and embedder is None:
            raise ValueError(
                "cold_config requires an embedder (its stages are "
                "calibrated on embedding cosine scores)")
        self.learned_ranker = learned_ranker
        self.diagonal_adapter = diagonal_adapter
        self.adapter_blend_weight = adapter_blend_weight
        self.query_expansion_config = query_expansion_config
        self.cooccurrence_tail_config = cooccurrence_tail_config
        for label, cfg in (
                ("learned_ranker", learned_ranker),
                ("query_expansion_config", query_expansion_config),
                ("cooccurrence_tail_config",
                 cooccurrence_tail_config)):
            if cfg is not None and cold_config is None:
                raise ValueError(
                    f"{label} requires cold_config (it hooks the "
                    "cold clause pipeline's signals; the BM25 "
                    "fast path does not compute them)")
        if learned_ranker is not None:
            unknown = [n for n in learned_ranker.feature_names
                       if n not in SUPPORTED_FEATURES]
            if unknown:
                raise ValueError(
                    f"learned_ranker features {unknown} are not "
                    f"computable by the router; allowed "
                    f"{SUPPORTED_FEATURES}")
        # Trained stack: the adapter exists only as the ranker's
        # adapter_entry feature. Either half alone would silently
        # do nothing (or fail mid-route), so reject it here.
        if not 0.0 <= adapter_blend_weight <= 1.0:
            raise ValueError(
                "adapter_blend_weight must be in [0, 1], got "
                f"{adapter_blend_weight!r}")
        wants_adapter = (learned_ranker is not None
                         and "adapter_entry"
                         in learned_ranker.feature_names)
        if diagonal_adapter is not None:
            if cold_config is None:
                raise ValueError(
                    "diagonal_adapter requires cold_config (the "
                    "adapter_entry feature hooks the cold clause "
                    "pipeline's entry score)")
            if not wants_adapter:
                raise ValueError(
                    "diagonal_adapter requires a learned_ranker "
                    "whose feature_names include 'adapter_entry' "
                    "(the adapter is wired as a ranker feature, "
                    "not a standalone entry replacement; an unused "
                    "adapter would silently do nothing)")
        elif wants_adapter:
            raise ValueError(
                "learned_ranker asks for the 'adapter_entry' "
                "feature but no diagonal_adapter was supplied; "
                "pass diagonal_adapter=DiagonalAdapter(...) "
                "trained by the caller (no weights are bundled)")
        if cooccurrence_tail_config is not None:
            if history is None:
                raise ValueError(
                    "cooccurrence_tail_config requires a "
                    "UsageHistory (it is a history mode, never "
                    "a cold claim)")
            if cold_config is not None and not cold_config.mmr_head_k:
                raise ValueError(
                    "cooccurrence_tail_config requires "
                    "cold_config.mmr_head_k > 0 (the boost "
                    "conditions on the MMR head picks and "
                    "applies to the tail fill only)")
        self.policy = policy
        self.reranker = reranker
        if rerank_config is not None and reranker is None:
            raise ValueError(
                "rerank_config requires a reranker callable; "
                "config alone would silently not rerank")
        if reranker is not None and not callable(reranker):
            raise TypeError("reranker must be callable")
        self.rerank_config = rerank_config or RerankConfig()
        self.multi_vector_config = multi_vector_config
        if multi_vector_config is not None:
            if embedder is None:
                raise ValueError(
                    "multi_vector_config requires an embedder")
            if tuple(embedding_fields) != ("index",):
                raise ValueError(
                    "pass fields via multi_vector_config or "
                    "embedding_fields, not both")
            embedding_fields = multi_vector_config.fields
        self.ann_candidate_k = ann_candidate_k
        self._validate_ann_config(ann_index_factory, embedder)
        self._ann_index_factory = ann_index_factory
        self.history = history
        self.prior_config = prior_config or PriorConfig()
        if self.prior_config.needs_history and history is None:
            raise ValueError(
                "prior/cooccurrence weights require a UsageHistory")
        self._prior_norm = self._build_prior_norm()
        self._entrypoints_by_ns = self._build_entrypoints()
        self._index_of_id = {tool.id: i for i, tool in
                             enumerate(catalogue.tools)}

        texts = [index_text(t) for t in catalogue.tools]
        self._bm25 = Bm25Index(texts, tie_keys=catalogue.ids)
        self._namespace_index = self._build_namespace_index()
        self.embedding_fields = tuple(embedding_fields)
        if not self.embedding_fields:
            raise ValueError("embedding_fields must be non-empty")
        # One vector set per field; query cosine is the mean over
        # fields (Phase D multi-field scoring).
        self._doc_vectors: list[list[list[float]]] = []
        if embedder is not None:
            for field in self.embedding_fields:
                field_texts = [field_text(t, field)
                               for t in catalogue.tools]
                vectors = validate_vectors(
                    embedder(field_texts), len(field_texts),
                    "catalogue")
                self._doc_vectors.append(
                    [normalize(v) for v in vectors])
        # Per-field vectors for learned-ranker field features.
        # Embedded additionally (entry scoring is unchanged) only
        # when the injected model asks for them.
        self._learned_field_vectors: dict[str, list[list[float]]] = {}
        if learned_ranker is not None and embedder is not None:
            field_of = {"field_name": "name",
                        "field_desc": "description",
                        "field_params": "params"}
            for feature in FIELD_FEATURES:
                if feature in learned_ranker.feature_names:
                    field = field_of[feature]
                    texts = [field_text(t, field)
                             for t in catalogue.tools]
                    vectors = validate_vectors(
                        embedder(texts), len(texts), "catalogue")
                    self._learned_field_vectors[feature] = [
                        normalize(v) for v in vectors]
        if diagonal_adapter is not None:
            # The measured stack adapts the single index-field
            # embedding space; multi-field/multi-vector entry
            # scores are a different, unmeasured composition.
            if tuple(self.embedding_fields) != ("index",):
                raise ValueError(
                    "diagonal_adapter requires the single index "
                    "embedding field (embedding_fields=('index',), "
                    "no multi_vector_config); got "
                    f"{tuple(self.embedding_fields)}")
            if self._doc_vectors and self._doc_vectors[0]:
                doc_dim = len(self._doc_vectors[0][0])
                if diagonal_adapter.dim != doc_dim:
                    raise ValueError(
                        f"diagonal_adapter dim "
                        f"{diagonal_adapter.dim} != catalogue "
                        f"embedding dim {doc_dim} (train the "
                        "adapter on this embedder's vectors)")
        self._ann_indexes: list[AnnBackend] = []
        self._ann_build_error = ""
        if ann_index_factory is not None:
            self._build_ann_indexes(ann_index_factory)
        # Single-entry cache for the permitted-only namespace
        # index, keyed by (policy_version, allowed indices).
        self._ns_cache_key: tuple[int, frozenset[int]] | None = None
        self._ns_cache_value: tuple[Bm25Index | None,
                                    list[str]] = (None, [])

    def _validate_ann_config(
            self, factory: Callable[[], AnnBackend] | None,
            embedder: Embedder | None) -> None:
        """Reject ANN config that would be silently unused or that
        would change a measured ranking path. Runtime backend
        failures are different: those fall back to brute force."""
        if self.ann_candidate_k is not None and \
                self.ann_candidate_k < 1:
            raise ValueError("ann_candidate_k must be >= 1")
        if factory is None:
            if self.ann_candidate_k is not None:
                raise ValueError(
                    "ann_candidate_k requires ann_index_factory")
            return
        if not callable(factory):
            raise TypeError("ann_index_factory must be callable")
        if embedder is None or self.strategy == "bm25":
            raise ValueError(
                "ann_index_factory requires an embedder and an "
                "embedding/hybrid strategy (it accelerates the "
                "embedding arm; the BM25 arm never calls it)")
        if self.cold_config is not None:
            raise ValueError(
                "ann_index_factory cannot combine with cold_config: "
                "the cold pipeline scores the full permitted set "
                "(clause-max + blend + namespace-MMR) and ANN "
                "candidate truncation would change its measured "
                "behaviour unvalidated; use strategy='embedding' "
                "or 'hybrid' with ANN, or cold_config without it")

    def _build_ann_indexes(
            self, factory: Callable[[], AnnBackend]) -> None:
        """Build one backend per embedding field from the router's
        own vectors. A build failure (e.g. hnswlib not installed, a
        zero embedding the int8 index rejects) disables ANN and
        records the reason for the trace; routing stays exact."""
        indexes: list[AnnBackend] = []
        for field_vectors in self._doc_vectors:
            index = factory()
            if not callable(getattr(index, "build", None)) or \
                    not callable(getattr(index, "search", None)):
                raise TypeError(
                    "ann_index_factory must return an object with "
                    "build(ids, vectors) and search(query, k, "
                    "allowed_ids) methods")
            if any(index is built for built in indexes):
                raise ValueError(
                    "ann_index_factory must return a fresh index "
                    "per call (one per embedding field); reusing "
                    "one object would overwrite the previous field")
            indexes.append(index)
        try:
            for index, field_vectors in zip(indexes,
                                            self._doc_vectors):
                index.build(self.catalogue.ids, field_vectors)
        except Exception as exc:  # fallback is the contract
            self._ann_build_error = type(exc).__name__
            logger.warning(
                "ANN index build failed (%s); falling back to "
                "exact brute-force embedding scan",
                self._ann_build_error)
            return
        self._ann_indexes = indexes

    # -- public API ---------------------------------------------------
    def route(self, query: str, top_k: int = 10, *,
              token_budget: int | None = None,
              budget: int | None = None,
              exclude: Iterable[str] = (),
              context_ids: Iterable[str] = (),
              principal: Principal | None = None) -> RouteResult:
        """Shortlist tools for ``query``.

        ``top_k`` caps the count; ``token_budget`` (alias
        ``budget``) caps summed estimated schema tokens — oversized
        candidates are skipped in favour of smaller ones that fit,
        and recorded in the trace. Abstains when nothing plausible
        matches or nothing fits.

        When the router has a ``policy``, ``principal`` is required
        (from the authenticated transport session, never from model
        arguments) and the permitted set is decided fresh before
        any scoring. Passing a principal to a policy-free router
        raises instead of silently routing unrestricted.
        """
        return self._route(query, top_k, token_budget, budget,
                           tuple(exclude), expansion=False,
                           context_ids=tuple(context_ids),
                           principal=principal)

    def expand(self, query: str,
               loaded: RouteResult | Iterable[str] = (),
               top_k: int = 5, *,
               token_budget: int | None = None,
               budget: int | None = None,
               principal: Principal | None = None) -> RouteResult:
        """Next batch for a (sub)task: route again excluding the
        tools already loaded. This is the iterative shape Phase C
        supports — completeness comes from expansion per subtask,
        not from one large shortlist. Policy is re-decided fresh,
        so a tool revoked since the first route is dropped from
        the loaded/context ids without being named in the trace."""
        loaded_ids = self._loaded_ids(loaded)
        return self._route(query, top_k, token_budget, budget,
                           loaded_ids, expansion=True,
                           context_ids=loaded_ids,
                           principal=principal)

    def request_more_tools(self, query: str,
                           loaded: RouteResult | Iterable[str] = (),
                           top_k: int = 5, **kwargs: Any) -> RouteResult:
        """Escape hatch, named for the agent-facing tool an agent
        calls mid-task when the loaded set is missing something.
        Same behaviour as :meth:`expand`."""
        return self.expand(query, loaded=loaded, top_k=top_k, **kwargs)

    # -- internals ----------------------------------------------------
    @staticmethod
    def _loaded_ids(loaded: RouteResult | Iterable[str]
                    ) -> tuple[str, ...]:
        if isinstance(loaded, RouteResult):
            return loaded.ids
        return tuple(loaded)

    def _build_namespace_index(self) -> Bm25Index | None:
        index, namespaces = self._namespace_index_for(
            self.catalogue.tools)
        self._namespaces = namespaces
        return index

    @staticmethod
    def _namespace_index_for(tools: Sequence[Any]
                             ) -> tuple[Bm25Index | None, list[str]]:
        by_ns: dict[str, list[str]] = collections.defaultdict(list)
        for tool in tools:
            if tool.namespace:
                by_ns[tool.namespace].append(tool.name)
        if not by_ns:
            return None, []
        namespaces = sorted(by_ns)
        docs = [" ".join(split_name(ns)) + " " + " ".join(
            " ".join(split_name(n)) for n in by_ns[ns])
            for ns in namespaces]
        return Bm25Index(docs, tie_keys=namespaces), namespaces

    def _route(self, query: str, top_k: int,
               token_budget: int | None, budget: int | None,
               exclude: tuple[str, ...],
               expansion: bool,
               context_ids: tuple[str, ...] = (),
               principal: Principal | None = None) -> RouteResult:
        started = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        limit = self._resolve_budget(token_budget, budget)
        # Permission pre-filter first, before any scoring: the
        # scope is the only universe later stages may touch.
        scope = self._make_scope(principal, top_k, set(exclude))
        if scope.allowed_ids is None:
            excluded = set(exclude)
            context = context_ids
        else:
            # Forbidden/unknown ids the caller passes back in are
            # dropped, never echoed in the trace.
            excluded = set(exclude) & scope.allowed_ids
            context = tuple(i for i in context_ids
                            if i in scope.allowed_ids)

        candidates: list[_Candidate]
        if self.cold_config is not None:
            cfg = self.cold_config
            subqueries = decompose_query(
                query, max_queries=cfg.max_subqueries,
                min_clause_words=cfg.min_clause_words,
                split_commas=cfg.split_commas)
            if scope.allowed is not None and not scope.allowed:
                candidates, score_kind = [], "cold_clause_max_embedding"
            else:
                candidates, score_kind = self._rank_cold(
                    query, subqueries, excluded, scope)
        else:
            subqueries = (decompose_query(query) if self.decompose
                          else [query])
            if scope.allowed is not None and not scope.allowed:
                candidates, score_kind = [], self.strategy
            else:
                candidates, score_kind = self._rank(
                    subqueries, excluded, scope)
        if self.reranker is not None and candidates:
            candidates = self._apply_rerank(
                subqueries, candidates, scope)
        candidates, injected = self._apply_prior_boost(
            candidates, excluded, context, scope)
        chosen, skipped = self._apply_budget(candidates, top_k, limit)
        abstained, reason = self._abstention(
            candidates, chosen, excluded, limit, scope)
        tools = tuple(
            ScoredTool(tool=self.catalogue.tools[i], score=score,
                       rank=rank, signals=signals)
            for rank, (i, score, signals) in enumerate(chosen, 1))
        estimated = sum(s.tool.schema_tokens for s in tools)
        if scope.allowed is None:
            catalogue_size = len(self.catalogue)
            flat_tokens = self.catalogue.flat_tokens
            history_uses = (self.history.total_uses
                            if self.history else 0)
        else:
            # Trace counts describe the permitted universe only.
            catalogue_size = len(scope.allowed)
            flat_tokens = sum(
                self.catalogue.tools[i].schema_tokens
                for i in scope.allowed)
            history_uses = (
                sum(self.history.counts.get(tid, 0)
                    for tid in scope.allowed_ids or ())
                if self.history else 0)
        trace = RouteTrace(
            query=query, strategy=self.strategy,
            catalogue_size=catalogue_size, top_k=top_k,
            estimated_tokens=estimated,
            flat_tokens=flat_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
            subqueries=tuple(subqueries), token_budget=limit,
            abstained=abstained, abstain_reason=reason,
            expansion=expansion, excluded_ids=tuple(sorted(excluded)),
            skipped_over_budget=tuple(skipped), score_kind=score_kind,
            history_uses=history_uses,
            injected_ids=tuple(injected),
            policy_version=scope.policy_version,
            allowed_count=(None if scope.allowed is None
                           else len(scope.allowed)),
            ann_used=scope.ann_used,
            ann_fallback=scope.ann_fallback,
            ann_fallback_reason=scope.ann_fallback_reason,
            rerank_used=scope.rerank_used,
            rerank_candidates=scope.rerank_candidates,
            rerank_fallback=scope.rerank_fallback,
            rerank_fallback_reason=scope.rerank_fallback_reason,
            embedding_fields=tuple(self.embedding_fields),
            learned_used=scope.learned_used,
            adapter_used=scope.adapter_used,
            expansion_used=scope.expansion_used,
            expansion_feedback=scope.expansion_feedback,
            cooccurrence_tail_used=scope.cooccurrence_tail_used)
        return RouteResult(tools=tools, trace=trace)

    def _make_scope(self, principal: Principal | None, top_k: int,
                    exclude: set[str]) -> _Scope:
        """Decide the permitted universe for one call, fail closed.

        Policy is evaluated fresh here (revocation between calls
        bites immediately) and every decision must carry the same
        policy version, so a mutation mid-partition cannot produce
        a mixed-version permitted set; a few retries, then fail
        closed rather than rank under an inconsistent policy.
        """
        fetch_k = self._ann_fetch_k(top_k, exclude, None)
        if self.policy is None:
            if principal is not None:
                raise ValueError(
                    "principal supplied but this Router has no "
                    "policy; refusing to route unrestricted under "
                    "a principal (pass policy=... to Router)")
            scope = _Scope(allowed=None, allowed_ids=None,
                           fetch_k=fetch_k)
        else:
            if principal is None:
                raise ValueError(
                    "principal is required when Router policy is "
                    "set (fail closed: a missing principal must "
                    "never mean unrestricted)")
            if not isinstance(principal, Principal):
                raise TypeError(
                    "principal must be a policy.Principal built by "
                    "the authenticated transport layer")
            allowed: frozenset[int] | None = None
            version = 0
            for _ in range(3):
                decisions = [self.policy.decide(principal, tool)
                             for tool in self.catalogue.tools]
                versions = {d.policy_version for d in decisions}
                if len(versions) == 1:
                    version = versions.pop()
                    allowed = frozenset(
                        i for i, d in enumerate(decisions)
                        if d.allowed)
                    break
            if allowed is None:
                raise RuntimeError(
                    "policy changed repeatedly during routing; "
                    "retry the call")
            allowed_ids = frozenset(
                self.catalogue.tools[i].id for i in allowed)
            scope = _Scope(
                allowed=allowed, allowed_ids=allowed_ids,
                policy_version=version,
                fetch_k=self._ann_fetch_k(top_k, exclude,
                                          allowed_ids))
        if self._ann_build_error:
            scope.ann_fallback = True
            scope.ann_fallback_reason = self._ann_build_error
        return scope

    def _ann_fetch_k(self, top_k: int, exclude: set[str],
                     allowed_ids: frozenset[str] | None) -> int:
        """ANN candidates fetched per subquery/field. The default
        is a generous multiple of ``top_k``; excluded permitted
        tools are added back so expansion cannot starve the
        shortlist. An explicit ``ann_candidate_k`` is respected
        as the base (set it above ``top_k``)."""
        base = (self.ann_candidate_k if self.ann_candidate_k
                is not None else max(100, 10 * top_k))
        pool_ids = (allowed_ids if allowed_ids is not None
                    else set(self.catalogue.ids))
        return base + len(exclude & pool_ids)

    @staticmethod
    def _resolve_budget(token_budget: int | None,
                        budget: int | None) -> int | None:
        if (token_budget is not None and budget is not None
                and token_budget != budget):
            raise ValueError("pass token_budget or budget, not both")
        limit = token_budget if token_budget is not None else budget
        if limit is not None and limit < 0:
            raise ValueError(f"token budget must be >= 0, got {limit}")
        return limit

    def _apply_budget(self, candidates: list[_Candidate], top_k: int,
                      limit: int | None
                      ) -> tuple[list[_Candidate], list[str]]:
        chosen: list[_Candidate] = []
        skipped: list[str] = []
        spent = 0
        for cand in candidates:
            if len(chosen) >= top_k:
                break
            cost = self.catalogue.tools[cand[0]].schema_tokens
            if limit is not None and spent + cost > limit:
                skipped.append(self.catalogue.tools[cand[0]].id)
                continue
            chosen.append(cand)
            spent += cost
        return chosen, skipped

    def _abstention(self, candidates: list[_Candidate],
                    chosen: list[_Candidate], excluded: set,
                    limit: int | None,
                    scope: _Scope) -> tuple[bool, str]:
        if chosen:
            return False, ""
        if candidates:
            smallest = min(self.catalogue.tools[i].schema_tokens
                           for i, _, _ in candidates)
            return True, (f"no tool fits within token budget {limit} "
                          f"(smallest candidate is {smallest} tokens)")
        if scope.allowed is not None:
            # Empty permitted set is indistinguishable from a
            # query with no match: naming the policy outcome would
            # leak that forbidden tools exist.
            if scope.allowed and excluded and \
                    len(excluded) >= len(scope.allowed):
                return True, ("no tool remaining: every catalogue "
                              "tool is already loaded")
        elif excluded and len(excluded) >= len(self.catalogue):
            return True, ("no tool remaining: every catalogue tool "
                          "is already loaded")
        return True, ("no tool matched the query above the "
                      "abstention threshold")

    def _rank(self, subqueries: Sequence[str], excluded: set,
              scope: _Scope) -> tuple[list[_Candidate], str]:
        per_query = [self._rank_single(q, scope)
                     for q in subqueries]
        if len(per_query) == 1:
            ranked = [(i, s, sig) for i, s, sig in per_query[0]
                      if self.catalogue.tools[i].id not in excluded]
            return ranked, self.strategy
        # Max-score aggregation across subqueries: a tool's score
        # is its best subquery match. Measured on MCP-Atlas dev
        # above round-robin quota merge (Phase D); each intent can
        # still surface its best tool because scores are per-tool
        # maxima, not averages over intents.
        best: dict[str, _Candidate] = {}
        for qi, ranked in enumerate(per_query):
            for i, score, signals in ranked:
                tool_id = self.catalogue.tools[i].id
                if tool_id in excluded:
                    continue
                if tool_id not in best or score > best[tool_id][1]:
                    best[tool_id] = (i, score, {
                        **signals, "subquery_index": qi})
        out = sorted(best.values(), key=lambda c: (
            -c[1], self.catalogue.tools[c[0]].id))
        return out, "max_subquery_" + self.strategy

    def _embed_query(self, query: str) -> list[float]:
        assert self.embedder is not None  # caller gates on embedder
        embed_query = getattr(self.embedder, "embed_query", None)
        if callable(embed_query):
            raw = [embed_query(query)]
        else:
            raw = validate_vectors(self.embedder([query]), 1, "query")
        qvec = normalize(raw[0])
        if self._doc_vectors and \
                len(qvec) != len(self._doc_vectors[0][0]):
            raise ValueError(
                f"embedder query dimension {len(qvec)} != catalogue "
                f"dimension {len(self._doc_vectors[0][0])}")
        return qvec

    def _clause_cosines(self, qvecs: Sequence[Sequence[float]],
                        live: Sequence[int]
                        ) -> list[dict[int, float]]:
        """Per-subquery cosine rows over the live pool.

        Exact scan (ANN cannot combine with cold_config, enforced
        at construction), field cosines combined exactly as
        ``_exact_cosine_rank`` combines them.
        """
        rows: list[dict[int, float]] = []
        for qvec in qvecs:
            row: dict[int, float] = {}
            for i in live:
                cosines = [sum(q * d for q, d in zip(qvec, field[i]))
                           for field in self._doc_vectors]
                row[i] = self._combine_cosines(cosines)
            rows.append(row)
        return rows

    def _cold_entry_scores(
            self, clause_rows: Sequence[Mapping[int, float]],
            live: Sequence[int], bm25_raw: Mapping[int, float],
            cfg: ColdConfig
            ) -> tuple[dict[int, float], dict[int, float],
                       dict[int, float], dict[int, int]]:
        """Clause-max + BM25 blend + entrypoint boost.

        Returns (final, blend, boost, best_subquery) per live tool.
        This is the measured entry formula; expansion and the
        learned ranker stack on top of it, never inside it.
        """
        base: dict[int, float] = {}
        best_sub: dict[int, int] = {}
        for i in live:
            best_qi = max(range(len(clause_rows)),
                          key=lambda qi: clause_rows[qi][i])
            base[i] = clause_rows[best_qi][i]
            best_sub[i] = best_qi
        bm25 = {i: bm25_raw.get(i, 0.0) for i in live}
        lo = min(bm25.values())
        hi = max(bm25.values())
        blend = {i: (cfg.bm25_blend_weight * (v - lo) / (hi - lo)
                     if hi > lo else 0.0)
                 for i, v in bm25.items()}
        blended = {i: base[i] + blend[i] for i in live}
        order = sorted(live, key=lambda i: (
            -blended[i], self.catalogue.tools[i].id))
        top_ns = {self.catalogue.tools[i].namespace
                  for i in order[:cfg.entrypoint_top_n]}
        boost: dict[int, float] = {}
        for i in live:
            tool = self.catalogue.tools[i]
            kind = tool.entrypoint_kind or (
                "discovery" if tool.entrypoint else "")
            amount = 0.0
            if tool.namespace in top_ns:
                if kind == "discovery":
                    amount = cfg.discovery_boost
                elif kind == "search":
                    amount = cfg.search_boost
            boost[i] = amount
        final = {i: blended[i] + boost[i] for i in live}
        return final, blend, boost, best_sub

    def _adapter_entry_scores(
            self, live: Sequence[int],
            qvecs: Sequence[Sequence[float]],
            bm25_raw: Mapping[int, float],
            entry: Mapping[int, float],
            cfg: ColdConfig) -> dict[int, float]:
        """``adapter_entry`` feature per live tool, as measured.

        Adapted clause scores are ``sum_d a_d * q_d * t_d`` over
        the single index field; the adapted entry score rebuilds
        the exact cold entry formula on them (same BM25 blend,
        entrypoint boost recomputed from the adapted ranking),
        then z-blends with the original entry at
        ``adapter_blend_weight`` (0.5 in every measured fold).
        Everything is computed over ``live`` only -- the
        permitted, non-excluded pool the policy pre-filter
        already decided -- so a forbidden tool cannot move a
        permitted tool's feature through the blend statistics,
        the BM25 min-max, or the boost namespaces. An identity
        adapter (all weights 1) reproduces ``entry``.
        """
        adapter = self.diagonal_adapter
        assert adapter is not None
        doc_vectors = self._doc_vectors[0]
        adapted_rows = [
            {i: adapter.score(qvec, doc_vectors[i]) for i in live}
            for qvec in qvecs]
        adapted, _, _, _ = self._cold_entry_scores(
            adapted_rows, live, bm25_raw, cfg)
        blended = zblend_entry(
            [entry[i] for i in live],
            [adapted[i] for i in live],
            self.adapter_blend_weight)
        return dict(zip(live, blended))

    def _feedback_tools(self, final: Mapping[int, float],
                        live: Sequence[int]) -> list[int]:
        """Top entry-ranked permitted tools for PRF/RM3 feedback.

        Entrypoint tools are excluded by default: they carry the
        discovery/search boost, so feeding them back would expand
        the query toward orientation tools instead of the action
        tools completeness is missing (the only dev PRF variant
        above baseline excluded them).
        """
        cfg = self.query_expansion_config
        assert cfg is not None
        order = sorted(live, key=lambda i: (
            -final[i], self.catalogue.tools[i].id))
        if cfg.exclude_entrypoints:
            order = [i for i in order
                     if not self.catalogue.tools[i].entrypoint_kind
                     and not self.catalogue.tools[i].entrypoint]
        return order[:cfg.feedback_k]

    def _doc_feedback_vector(self, i: int) -> list[float]:
        """One tool's vector for Rocchio feedback: mean of its
        field vectors, normalised (the index vector when single
        field, exactly as measured on dev)."""
        fields = [field[i] for field in self._doc_vectors]
        dim = len(fields[0])
        mean = [sum(f[j] for f in fields) / len(fields)
                for j in range(dim)]
        return normalize(mean)

    def _bm25_weighted_scores(self, term_weights: Mapping[str, float],
                              scope: _Scope) -> dict[int, float]:
        """BM25 with per-term weights (RM3 expansion).

        Policy-scoped exactly like ``_bm25_scores``: corpus
        statistics cover the permitted set only.
        """
        terms = sorted(t for t, w in term_weights.items() if w)
        if not terms:
            return {}
        if scope.allowed is None:
            avg_len = self._bm25.avg_len
            if not avg_len:
                return {}
            out: dict[int, float] = collections.defaultdict(float)
            for term in terms:
                idf = self._bm25.idf.get(term)
                if idf is None:
                    continue
                weight = term_weights[term]
                for i, freq in self._bm25.postings[term]:
                    norm = K1 * (1 - B + B * self._bm25.doc_len[i]
                                 / avg_len)
                    out[i] += weight * idf * freq * (K1 + 1) \
                        / (freq + norm)
            return dict(out)
        allowed = scope.allowed
        if not allowed:
            return {}
        avg_len = (sum(self._bm25.doc_len[i] for i in allowed)
                   / len(allowed))
        if not avg_len:
            return {}
        out = collections.defaultdict(float)
        for term in terms:
            postings = [(i, freq)
                        for i, freq in self._bm25.postings.get(term, ())
                        if i in allowed]
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (len(allowed) - df + 0.5) / (df + 0.5))
            weight = term_weights[term]
            for i, freq in postings:
                norm = K1 * (1 - B + B * self._bm25.doc_len[i]
                             / avg_len)
                out[i] += weight * idf * freq * (K1 + 1) \
                    / (freq + norm)
        return dict(out)

    def _learned_features(
            self, live: Sequence[int],
            clause_rows: Sequence[Mapping[int, float]],
            subqueries: Sequence[str], query: str,
            bm25_raw: Mapping[int, float],
            entry: Mapping[int, float],
            scope: _Scope,
            qvecs: Sequence[Sequence[float]] = (),
            adapter_entry: Mapping[int, float] | None = None
            ) -> dict[int, dict[str, float]]:
        """Learned-ranker features per live tool, from cold signals.

        ``adapter_entry`` (trained stack) is included only when
        the caller supplied an adapter; construction already
        refused a ranker that asks for it without one.

        Namespace size counts the permitted universe only, so a
        forbidden tool cannot move a permitted tool's features.
        """
        clauses: Sequence[Mapping[int, float]] = (
            clause_rows[1:] if len(clause_rows) > 1 else clause_rows)
        clause_texts = subqueries[1:] if len(subqueries) > 1 \
            else subqueries

        def minmax(values: Mapping[int, float]) -> dict[int, float]:
            lo = min(values[i] for i in live)
            hi = max(values[i] for i in live)
            if hi <= lo:
                return {i: 0.0 for i in live}
            return {i: (values[i] - lo) / (hi - lo) for i in live}

        bm25_full = {i: bm25_raw.get(i, 0.0) for i in live}
        bm25_minmax = minmax(bm25_full)
        bm25_clause_max = {i: 0.0 for i in live}
        for text in clause_texts:
            row = minmax({i: self._bm25_scores(text, scope).get(i, 0.0)
                          for i in live})
            for i in live:
                bm25_clause_max[i] = max(bm25_clause_max[i], row[i])

        def inv_log_rank(values: Mapping[int, float]
                         ) -> dict[int, float]:
            order = sorted(live, key=lambda i: (
                -values[i], self.catalogue.tools[i].id))
            return {i: 1.0 / math.log2(rank + 1)
                    for rank, i in enumerate(order, 1)}

        entry_rank = inv_log_rank(entry)
        bm25_rank = inv_log_rank(bm25_full)
        universe = (sorted(scope.allowed) if scope.allowed is not None
                    else list(range(len(self.catalogue.tools))))
        ns_size = collections.Counter(
            self.catalogue.tools[i].namespace for i in universe)
        top40 = sorted(live, key=lambda i: (
            -entry[i], self.catalogue.tools[i].id))[:40]
        top40_counts = collections.Counter(
            self.catalogue.tools[i].namespace for i in top40)
        clause_top20 = []
        for clause_row in clauses:
            clause_top20.append(set(sorted(
                live, key=lambda i: (
                    -clause_row[i],
                    self.catalogue.tools[i].id))[:20]))
        entry_max = max(entry[i] for i in live)
        clause_max_all = {i: max(row[i] for row in clauses)
                          for i in live}
        clause_max_peak = max(clause_max_all.values())

        # Per-field clause-max (excl. full prompt), as measured.
        field_sims: dict[str, dict[int, float]] = {}
        clause_qvecs = qvecs[1:] if len(qvecs) > 1 else qvecs
        for feature, vectors in self._learned_field_vectors.items():
            field_sims[feature] = {
                i: max(sum(q * d for q, d in zip(qvec, vectors[i]))
                       for qvec in clause_qvecs)
                for i in live}
        features: dict[int, dict[str, float]] = {}
        for i in live:
            tool = self.catalogue.tools[i]
            sims = sorted((row[i] for row in clauses), reverse=True)
            props = (tool.input_schema or {}).get("properties") or {}
            kind = tool.entrypoint_kind or (
                "discovery" if tool.entrypoint else "")
            features[i] = {
                "entry": entry[i],
                "clause_max": sims[0],
                "clause_mean": sum(sims) / len(sims),
                "clause_2nd": sims[1] if len(sims) > 1 else sims[0],
                "full_sim": clause_rows[0][i],
                "bm25_log": math.log1p(max(bm25_full[i], 0.0)),
                "bm25_minmax": bm25_minmax[i],
                "bm25_clause_max": bm25_clause_max[i],
                "type_discovery": 1.0 if kind == "discovery" else 0.0,
                "type_search": 1.0 if kind == "search" else 0.0,
                "type_action": 1.0 if not kind else 0.0,
                "log_ns_size": math.log(
                    max(ns_size[tool.namespace], 1)),
                "ns_top40_frac": (
                    top40_counts.get(tool.namespace, 0) / 40.0),
                "name_toks": float(len(split_name(tool.name))),
                "log_desc_toks": math.log1p(
                    len(tokenize(tool.description))),
                "n_params": float(len(props)),
                "n_required": float(len(
                    (tool.input_schema or {}).get("required") or [])),
                "inv_log_entry_rank": entry_rank[i],
                "inv_log_bm25_rank": bm25_rank[i],
                "entry_gap_max": entry[i] - entry_max,
                "clause_max_gap": clause_max_all[i] - clause_max_peak,
                "clause_cov_frac": (
                    sum(1 for top in clause_top20 if i in top)
                    / len(clause_top20)),
                **{feature: sims[i]
                   for feature, sims in field_sims.items()},
                **({"adapter_entry": adapter_entry[i]}
                   if adapter_entry is not None else {}),
            }
        return features

    def _cooccurrence_tail_boost(self, head: Sequence[int],
                                 scope: _Scope
                                 ) -> dict[int, float]:
        """Smoothed P(candidate | head pick), max over head seeds.

        History counts for forbidden tools never enter: seeds are
        permitted head picks, candidates are scored only if
        permitted (caller restricts), and the prior denominator
        uses permitted counts under a policy.
        """
        cfg = self.cooccurrence_tail_config
        assert cfg is not None and self.history is not None
        history = self.history
        if scope.allowed_ids is None:
            counts = history.counts
            episodes = history.episode_count
        else:
            counts = {tid: c for tid, c in history.counts.items()
                      if tid in scope.allowed_ids}
            episodes = history.episodes or max(
                counts.values(), default=0)
        if not episodes:
            return {}
        seeds = [self.catalogue.tools[i].id for i in head]
        boost: dict[int, float] = {}
        universe = (sorted(scope.allowed) if scope.allowed is not None
                    else list(range(len(self.catalogue.tools))))
        for i in universe:
            tool_id = self.catalogue.tools[i].id
            prior = counts.get(tool_id, 0) / episodes
            best = 0.0
            for seed in seeds:
                if seed == tool_id:
                    continue
                co = history.cooccurrence.get(seed, {}).get(
                    tool_id, 0)
                denom = counts.get(seed, 0) + cfg.smoothing
                if denom:
                    best = max(best, (co + cfg.smoothing * prior)
                               / denom)
            if best:
                boost[i] = cfg.beta * best
        return boost

    def _rank_cold(self, query: str, subqueries: Sequence[str],
                   excluded: set,
                   scope: _Scope) -> tuple[list[_Candidate], str]:
        """Cold candidate pipeline (dev-tuned, configurable):
        clause-max embedding cosine + small min-max BM25 blend on
        the full prompt, additive discovery/search entrypoint
        boosts for namespaces in the blended top-N, then greedy
        namespace-MMR over the top-K. No usage history unless the
        co-occurrence tail is configured.

        Opt-in stages stack in a fixed order, each default off:
        query expansion (PRF/RM3, feedback from the first entry
        ranking, then entry scores rebuilt) -> learned linear
        ranker (z-blend with entry; with a diagonal adapter its
        features gain ``adapter_entry`` computed from the final
        entry scores above) -> cross-encoder rerank ->
        namespace-MMR head -> tail fill (namespace cap, plus
        history co-occurrence boost when configured). The policy
        pre-filter has already fixed ``live`` before any of this.
        """
        cfg = self.cold_config
        assert cfg is not None
        n = len(self.catalogue.tools)
        live = [i for i in range(n)
                if (scope.allowed is None or i in scope.allowed)
                and self.catalogue.tools[i].id not in excluded]
        if not live:
            return [], "cold_clause_max_embedding"
        qvecs = [self._embed_query(sub) for sub in subqueries]
        clause_rows = self._clause_cosines(qvecs, live)
        base_max = max(max(row[i] for row in clause_rows)
                       for i in live)
        if base_max <= self._embedding_floor():
            return [], "cold_clause_max_embedding"
        bm25_raw = self._bm25_scores(query, scope)
        final_map, blend_map, boost_map, best_sub = \
            self._cold_entry_scores(clause_rows, live, bm25_raw, cfg)

        expansion_cfg = self.query_expansion_config
        if expansion_cfg is not None and expansion_cfg.enabled:
            feedback = self._feedback_tools(final_map, live)
            if feedback:
                scope.expansion_used = True
                scope.expansion_feedback = len(feedback)
                if expansion_cfg.prf_weight:
                    feedback_vecs = [self._doc_feedback_vector(i)
                                     for i in feedback]
                    qvecs = [rocchio_expand(
                        qvec, feedback_vecs,
                        expansion_cfg.prf_weight)
                        for qvec in qvecs]
                    clause_rows = self._clause_cosines(qvecs, live)
                if expansion_cfg.rm3_weight:
                    terms = {term: 1.0
                             for term in tokenize(query)}
                    for term, weight in rm3_expansion_terms(
                            [index_text(self.catalogue.tools[i])
                             for i in feedback],
                            list(terms),
                            top_terms=expansion_cfg.rm3_terms,
                            expansion_weight=expansion_cfg.rm3_weight
                            ).items():
                        terms[term] = max(terms.get(term, 0.0), weight)
                    bm25_raw = self._bm25_weighted_scores(terms, scope)
                final_map, blend_map, boost_map, best_sub = \
                    self._cold_entry_scores(
                        clause_rows, live, bm25_raw, cfg)

        learned_signals: dict[int, dict[str, float]] = {}
        if self.learned_ranker is not None:
            adapter_entry: dict[int, float] | None = None
            if self.diagonal_adapter is not None:
                adapter_entry = self._adapter_entry_scores(
                    live, qvecs, bm25_raw, final_map, cfg)
                scope.adapter_used = True
            features = self._learned_features(
                live, clause_rows, subqueries, query, bm25_raw,
                final_map, scope, qvecs, adapter_entry)
            learned = [self.learned_ranker.score(features[i])
                       for i in live]
            blended = blend_entry_learned(
                [final_map[i] for i in live], learned,
                self.learned_ranker.blend)
            for i, score, raw in zip(live, blended, learned):
                learned_signals[i] = {"learned_score": raw}
                if adapter_entry is not None:
                    learned_signals[i]["adapter_entry"] = \
                        adapter_entry[i]
                final_map[i] = score
            scope.learned_used = True

        # Full-length score list for the rerank/MMR stages; tools
        # outside the live pool keep a sentinel and never surface.
        final = [-1e9] * n
        for i in live:
            final[i] = final_map[i]
        rerank_signals: dict[int, dict[str, float]] = {}
        if self.reranker is not None:
            final, rerank_signals = self._rerank_scores(
                subqueries, final, live, scope)
        # Greedy namespace-MMR for the head, plain order for rest.
        # With mmr_head_k set, MMR orders only the head; the tail
        # fills by final score subject to namespace_cap (see
        # ColdConfig). Default mmr_head_k=0 keeps MMR over the
        # whole shortlist, exactly as before.
        chosen: list[int] = []
        penalties: dict[int, float] = {}
        counts: dict[str, int] = collections.Counter()
        remaining = set(live)
        shortlist_k = min(cfg.mmr_top_k, len(live))
        head_k = (min(cfg.mmr_head_k, shortlist_k)
                  if cfg.mmr_head_k else shortlist_k)
        for _ in range(head_k):
            def adjusted(i: int) -> float:
                ns = self.catalogue.tools[i].namespace
                over = max(counts[ns] - cfg.namespace_mmr_free, 0)
                return final[i] - cfg.namespace_mmr_penalty * over
            pick = min(remaining, key=lambda i: (
                -adjusted(i), self.catalogue.tools[i].id))
            ns = self.catalogue.tools[pick].namespace
            penalties[pick] = cfg.namespace_mmr_penalty * max(
                counts[ns] - cfg.namespace_mmr_free, 0)
            counts[ns] += 1
            chosen.append(pick)
            remaining.discard(pick)
        cooc_boost: dict[int, float] = {}
        if self.cooccurrence_tail_config is not None \
                and len(chosen) < shortlist_k:
            cooc_boost = self._cooccurrence_tail_boost(chosen, scope)
            scope.cooccurrence_tail_used = bool(cooc_boost)
        while len(chosen) < shortlist_k:
            eligible = [i for i in remaining
                        if not cfg.namespace_cap
                        or counts[self.catalogue.tools[i]
                                  .namespace] < cfg.namespace_cap]
            # Never return a short shortlist because of the cap.
            pool = eligible or list(remaining)
            pick = min(pool, key=lambda i: (
                -(final[i] + cooc_boost.get(i, 0.0)),
                self.catalogue.tools[i].id))
            counts[self.catalogue.tools[pick].namespace] += 1
            chosen.append(pick)
            remaining.discard(pick)
        chosen_set = set(chosen)
        rest = sorted(remaining, key=lambda i: (
            -final[i], self.catalogue.tools[i].id))
        out = [(i, final[i] + (cooc_boost.get(i, 0.0)
                               if i in chosen_set else 0.0), {
            "embedding_cosine": max(row[i] for row in clause_rows),
            "subquery_index": best_sub[i],
            "bm25_blend": blend_map[i],
            "entrypoint_boost": boost_map[i],
            "namespace_mmr_penalty": penalties.get(i, 0.0),
            "namespace_shortlist_count": (
                counts[self.catalogue.tools[i].namespace]
                if i in chosen_set else 0),
            **({"cooccurrence_tail_boost": cooc_boost[i]}
               if i in cooc_boost and i in chosen_set else {}),
            **learned_signals.get(i, {}),
            **rerank_signals.get(i, {}),
        }) for i in chosen + rest]
        return out, "cold_clause_max_embedding"

    def _rank_single(self, query: str,
                     scope: _Scope) -> list[_Candidate]:
        if self.strategy == "bm25":
            ranked = [(i, s, {"bm25_score": s})
                      for i, s in self._bm25_rank(query, scope)
                      if s > self._bm25_floor()]
        elif self.strategy == "embedding":
            ranked = [(i, s, {"embedding_cosine": s})
                      for i, s in self._embedding_rank(query, scope)
                      if s > self._embedding_floor()]
        else:
            ranked = self._hybrid_rank(query, scope)
        if self.namespace_alpha:
            ranked = self._apply_namespace_boost(
                query, ranked, scope)
        return ranked

    def _bm25_rank(self, query: str,
                   scope: _Scope) -> list[tuple[int, float]]:
        if scope.allowed is None:
            return self._bm25.rank(query)
        scored = self._bm25_scores(query, scope)
        return sorted(scored.items(), key=lambda kv: (
            -kv[1], self.catalogue.tools[kv[0]].id))

    def _bm25_scores(self, query: str,
                     scope: _Scope) -> dict[int, float]:
        """BM25 scores. With a policy, corpus statistics (N, df,
        average length) are computed over the permitted set only,
        so forbidden documents cannot influence permitted scores
        through IDF either — the pre-filter is before scoring, not
        merely before truncation."""
        if scope.allowed is None:
            return self._bm25.scores(query)
        allowed = scope.allowed
        if not allowed:
            return {}
        avg_len = (sum(self._bm25.doc_len[i] for i in allowed)
                   / len(allowed))
        if not avg_len:
            return {}
        out: dict[int, float] = collections.defaultdict(float)
        for term in sorted(set(tokenize(query))):
            postings = [(i, freq)
                        for i, freq in self._bm25.postings.get(term, ())
                        if i in allowed]
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (len(allowed) - df + 0.5) / (df + 0.5))
            for i, freq in postings:
                norm = K1 * (1 - B + B * self._bm25.doc_len[i]
                             / avg_len)
                out[i] += idf * freq * (K1 + 1) / (freq + norm)
        return dict(out)

    def _bm25_floor(self) -> float:
        return (self.abstain_threshold
                if self.abstain_threshold is not None else 0.0)

    def _embedding_floor(self) -> float:
        return (self.abstain_threshold
                if self.abstain_threshold is not None
                else DEFAULT_EMBEDDING_ABSTAIN)

    def _embedding_rank(self, query: str,
                        scope: _Scope) -> list[tuple[int, float]]:
        """Cosine ranking over the permitted pool only.

        Exact brute force by default. With ANN backends built and
        a pool larger than the candidate fetch, ANN generates
        candidates (masked by ``allowed_ids``) and exact float
        cosines re-score them, so only recall is approximate. A
        backend failure, or a backend returning no usable
        candidate, falls back to brute force for the rest of the
        call and is recorded on the scope/trace.
        """
        qvec = self._embed_query(query)
        if scope.allowed is None:
            pool = list(range(len(self.catalogue.tools)))
        else:
            pool = sorted(scope.allowed)
        if self._ann_indexes and not scope.ann_fallback and \
                len(pool) > scope.fetch_k:
            candidates = self._ann_candidates(qvec, scope)
            if candidates is not None:
                scope.ann_used = True
                return self._exact_cosine_rank(qvec, candidates)
        return self._exact_cosine_rank(qvec, pool)

    def _ann_candidates(self, qvec: list[float],
                        scope: _Scope) -> list[int] | None:
        """Union of per-field ANN candidates, defensively
        re-filtered to the permitted set. ``None`` means the
        backend failed and the caller must brute-force."""
        # Masking is a no-op when the policy permits everything;
        # passing None avoids an O(allowed) scan inside the index.
        allowed_ids = scope.allowed_ids
        if scope.allowed is not None and \
                len(scope.allowed) == len(self.catalogue):
            allowed_ids = None
        candidates: set[int] = set()
        try:
            for index in self._ann_indexes:
                results = index.search(
                    qvec, k=scope.fetch_k,
                    allowed_ids=allowed_ids)
                for tool_id, _score in results:
                    i = self._index_of_id.get(tool_id)
                    if i is None:
                        continue  # unknown id: cannot leak, drop
                    if scope.allowed is not None and \
                            i not in scope.allowed:
                        continue  # forbidden id from a buggy backend
                    candidates.add(i)
        except Exception as exc:  # fallback is the contract
            scope.ann_fallback = True
            scope.ann_fallback_reason = type(exc).__name__
            logger.warning(
                "ANN search failed (%s); falling back to exact "
                "brute-force embedding scan for this call",
                scope.ann_fallback_reason)
            return None
        if not candidates:
            scope.ann_fallback = True
            scope.ann_fallback_reason = "empty_ann_result"
            logger.warning(
                "ANN search returned no usable candidates; "
                "falling back to exact brute-force scan")
            return None
        return sorted(candidates)

    def _exact_cosine_rank(self, qvec: list[float],
                           pool: Sequence[int]
                           ) -> list[tuple[int, float]]:
        scored = []
        for i in pool:
            cosines = [sum(q * d for q, d in zip(qvec, field[i]))
                       for field in self._doc_vectors]
            scored.append((i, self._combine_cosines(cosines)))
        return sorted(scored, key=lambda kv: (
            -kv[1], self.catalogue.tools[kv[0]].id))

    def _combine_cosines(self, cosines: Sequence[float]) -> float:
        """Per-field cosine combination (E4). Without a
        multi-vector config this is the historical mean over
        ``embedding_fields``; with one, max or weighted mean
        per the config."""
        cfg = self.multi_vector_config
        if cfg is None:
            return sum(cosines) / len(cosines)
        if cfg.combine == "max":
            return max(cosines)
        return sum(w * c for w, c in
                   zip(cfg.normalised_weights, cosines))

    def _rerank_head(self, subqueries: Sequence[str],
                     head: Sequence[int], scope: _Scope
                     ) -> dict[int, float] | None:
        """Cross-encoder scores for ``head`` tool indices,
        max-aggregated over clauses. ``None`` on reranker
        failure (fallback recorded on scope; retrieval order
        then serves unchanged). Only permitted tools are ever
        in ``head`` -- callers build it from ranked candidates
        or the cold live set, both post-policy."""
        assert self.reranker is not None
        texts = [index_text(self.catalogue.tools[i]) for i in head]
        try:
            best: dict[int, float] = {}
            for sub in subqueries:
                scores = validate_rerank_scores(
                    self.reranker(sub, texts), len(texts))
                for i, score in zip(head, scores):
                    if i not in best or score > best[i]:
                        best[i] = score
        except Exception as exc:  # fallback is the contract
            scope.rerank_fallback = True
            scope.rerank_fallback_reason = type(exc).__name__
            logger.warning(
                "reranker failed (%s); keeping retrieval order",
                scope.rerank_fallback_reason)
            return None
        scope.rerank_used = True
        scope.rerank_candidates = len(head)
        return best

    def _rerank_scores(self, subqueries: Sequence[str],
                       final: list[float], live: list[int],
                       scope: _Scope
                       ) -> tuple[list[float],
                                  dict[int, dict[str, float]]]:
        """Blend rerank into cold ``final`` scores in place of
        the head: top-``depth`` by final score get
        ``+ weight * minmax(rerank)``; the tail is untouched,
        so a reranker cannot promote a tool retrieval ranked
        below the depth (that ceiling is measured, E3)."""
        cfg = self.rerank_config
        head = sorted(live, key=lambda i: (
            -final[i], self.catalogue.tools[i].id))[:cfg.depth]
        raw = self._rerank_head(subqueries, head, scope)
        if raw is None:
            return final, {}
        normalised = minmax([raw[i] for i in head])
        signals: dict[int, dict[str, float]] = {}
        out = list(final)
        for i, norm in zip(head, normalised):
            out[i] = final[i] + cfg.weight * norm
            signals[i] = {"rerank_score": raw[i],
                          "rerank_blend": cfg.weight * norm}
        return out, signals

    def _apply_rerank(self, subqueries: Sequence[str],
                      candidates: list[_Candidate],
                      scope: _Scope) -> list[_Candidate]:
        """Non-cold rerank: rescore the top-``depth`` ranked
        candidates, blend, re-sort the head; tail order and
        scores are preserved after it."""
        if self.cold_config is not None:
            return candidates  # cold path reranks pre-MMR
        cfg = self.rerank_config
        head = candidates[:cfg.depth]
        raw = self._rerank_head(
            subqueries, [i for i, _, _ in head], scope)
        if raw is None:
            return candidates
        normalised = minmax([raw[i] for i, _, _ in head])
        rescored = [
            (i, score + cfg.weight * norm,
             {**signals, "rerank_score": raw[i],
              "rerank_blend": cfg.weight * norm})
            for (i, score, signals), norm
            in zip(head, normalised)]
        rescored.sort(key=lambda c: (
            -c[1], self.catalogue.tools[c[0]].id))
        return rescored + candidates[cfg.depth:]

    def _hybrid_rank(self, query: str,
                     scope: _Scope) -> list[_Candidate]:
        """Reciprocal-rank fusion; a tool enters only if at least
        one arm finds it plausible (BM25 match or cosine above the
        floor), so hybrid can still abstain."""
        bm25_ranked = [(i, s)
                       for i, s in self._bm25_rank(query, scope)
                       if s > self._bm25_floor()]
        emb_ranked = self._embedding_rank(query, scope)
        emb_floor = self._embedding_floor()
        fused: dict[int, float] = collections.defaultdict(float)
        signals: dict[int, dict[str, Any]] = collections.defaultdict(dict)
        for rank, (i, score) in enumerate(bm25_ranked, 1):
            fused[i] += self.bm25_weight / (self.rrf_k + rank)
            signals[i].update(bm25_rank=rank, bm25_score=score)
        for rank, (i, cosine) in enumerate(emb_ranked, 1):
            if cosine <= emb_floor:
                continue
            fused[i] += self.embedding_weight / (self.rrf_k + rank)
            signals[i].update(embedding_rank=rank,
                              embedding_cosine=cosine)
        return sorted(
            ((i, s, dict(signals[i])) for i, s in fused.items()),
            key=lambda c: (-c[1], self.catalogue.tools[c[0]].id))

    def _apply_namespace_boost(self, query: str,
                               ranked: list[_Candidate],
                               scope: _Scope) -> list[_Candidate]:
        """Namespace-as-feature (Phase C lever, alpha=0.3 there):
        score *= 1 + alpha * normalised namespace BM25 score.
        A boost, never a hard filter — namespace-first routing
        lost on public data. With a policy the namespace index is
        rebuilt from permitted tools only (cached per policy
        version + permitted set), so forbidden tool names cannot
        shape the boost."""
        if not ranked:
            return ranked
        if scope.allowed is None:
            index, namespaces = (self._namespace_index,
                                 self._namespaces)
        else:
            index, namespaces = self._permitted_namespace_index(scope)
        if index is None:
            return ranked
        raw = index.scores(query)
        top = max(raw.values(), default=0.0) or 1.0
        ns_score = {namespaces[i]: s / top
                    for i, s in raw.items()}
        boosted = []
        for i, score, signals in ranked:
            ns = self.catalogue.tools[i].namespace
            factor = 1 + self.namespace_alpha * ns_score.get(ns, 0.0)
            boosted.append((i, score * factor, {
                **signals, "namespace_score": ns_score.get(ns, 0.0)}))
        return sorted(boosted, key=lambda c: (
            -c[1], self.catalogue.tools[c[0]].id))

    def _permitted_namespace_index(
            self, scope: _Scope) -> tuple[Bm25Index | None, list[str]]:
        assert scope.allowed is not None
        key = (scope.policy_version, scope.allowed)
        if self._ns_cache_key != key:
            tools = [self.catalogue.tools[i]
                     for i in sorted(scope.allowed)]
            self._ns_cache_value = self._namespace_index_for(tools)
            self._ns_cache_key = key
        return self._ns_cache_value

    # -- usage-history prior / discovery entrypoints ----------------
    def with_history(self, history: UsageHistory,
                     prior_config: PriorConfig | None = None
                     ) -> Router:
        """Copy sharing catalogue indexes/embeddings (no re-embed)
        with history boosts configured; original is unaffected."""
        clone = copy.copy(self)
        clone.history = history
        clone.prior_config = prior_config or PriorConfig()
        if clone.prior_config.needs_history and history is None:
            raise ValueError(
                "prior/cooccurrence weights require a UsageHistory")
        clone._prior_norm = clone._build_prior_norm()
        clone._entrypoints_by_ns = clone._build_entrypoints()
        return clone

    def _build_prior_norm(self) -> dict[str, float]:
        if not self.history or not self.history.counts:
            return {}
        top = max(self.history.counts.values())
        denom = math.log1p(top) or 1.0
        return {tid: math.log1p(c) / denom
                for tid, c in self.history.counts.items()}

    def _build_entrypoints(self) -> dict[str, list[int]]:
        by_ns: dict[str, list[int]] = collections.defaultdict(list)
        for i, tool in enumerate(self.catalogue.tools):
            if tool.entrypoint or \
                    tool.id in self.prior_config.discovery_ids:
                by_ns[tool.namespace].append(i)
        return dict(by_ns)

    def _cooccurrence_term(self, tool_id: str,
                           context_ids: tuple[str, ...]) -> float:
        """Max cosine co-occurrence with any context (loaded) tool;
        max, not sum, so popular seeds cannot pile up."""
        if not self.history or not context_ids:
            return 0.0
        counts = self.history.counts
        best = 0.0
        for seed in context_ids:
            co = self.history.cooccurrence.get(seed, {}).get(
                tool_id, 0)
            denom = math.sqrt(counts.get(seed, 0) *
                              counts.get(tool_id, 0))
            if co and denom:
                best = max(best, co / denom)
        return min(1.0, best)

    def _apply_prior_boost(self, candidates: list[_Candidate],
                           excluded: set,
                           context_ids: tuple[str, ...],
                           scope: _Scope
                           ) -> tuple[list[_Candidate], list[str]]:
        # Candidates/context are already permitted-only; injection
        # and the prior normalisation denominator are restricted
        # here too, so a forbidden tool's history cannot move a
        # permitted tool's score or enter via discovery.
        cfg = self.prior_config
        if not cfg.enabled or not candidates:
            return candidates, []
        # Discovery namespaces come from the base ranking's top-N;
        # entrypoints there are boosted, and injected if absent.
        top_ns = {self.catalogue.tools[i].namespace
                  for i, _, _ in candidates[:cfg.discovery_top_n]}
        present = {i for i, _, _ in candidates}
        injected: list[str] = []
        work = list(candidates)
        if cfg.discovery_weight:
            floor_score = candidates[
                min(cfg.discovery_top_n, len(candidates)) - 1][1]
            for ns in sorted(top_ns):
                for i in self._entrypoints_by_ns.get(ns, []):
                    tool = self.catalogue.tools[i]
                    if i in present or tool.id in excluded:
                        continue
                    if scope.allowed is not None and \
                            i not in scope.allowed:
                        continue
                    work.append((i, floor_score,
                                 {"injected": True}))
                    injected.append(tool.id)
        prior_norm = self._prior_norm_for(scope)
        boosted: list[_Candidate] = []
        for i, score, signals in work:
            tool = self.catalogue.tools[i]
            prior = prior_norm.get(tool.id, 0.0)
            cooc = self._cooccurrence_term(tool.id, context_ids)
            discovery = 1.0 if (
                cfg.discovery_weight and
                (tool.entrypoint or
                 tool.id in cfg.discovery_ids) and
                tool.namespace in top_ns) else 0.0
            extra = min(cfg.max_boost,
                        cfg.prior_weight * prior +
                        cfg.cooccurrence_weight * cooc +
                        cfg.discovery_weight * discovery)
            multiplier = 1.0 + extra
            boosted.append((i, score * multiplier, {
                **signals,
                "usage_prior": prior,
                "cooccurrence": cooc,
                "discovery": discovery,
                "boost_multiplier": multiplier,
            }))
        boosted.sort(key=lambda c: (
            -c[1], self.catalogue.tools[c[0]].id))
        return boosted, injected

    def _prior_norm_for(self, scope: _Scope) -> dict[str, float]:
        if scope.allowed_ids is None or not self.history:
            return self._prior_norm
        counts = {tid: self.history.counts[tid]
                  for tid in scope.allowed_ids
                  if tid in self.history.counts}
        if not counts:
            return {}
        denom = math.log1p(max(counts.values())) or 1.0
        return {tid: math.log1p(c) / denom
                for tid, c in counts.items()}
