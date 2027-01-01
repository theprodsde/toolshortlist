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
"""
from __future__ import annotations

import collections
import copy
import math
import time
from typing import (Any, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Tuple, Union)

from .bm25 import Bm25Index
from .catalogue import Catalogue
from .embedding import Embedder, normalize, validate_vectors
from .models import (ColdConfig, PriorConfig, RouteResult, RouteTrace,
                     ScoredTool, UsageHistory)
from .text import decompose_query, field_text, index_text, split_name

STRATEGIES = ("auto", "bm25", "embedding", "hybrid")
# Cosine floor for "plausible" with a real embedder; unrelated text
# still scores ~0.2-0.4 with bge-style models, so 0 would never
# abstain. Tune per embedder via abstain_threshold.
DEFAULT_EMBEDDING_ABSTAIN = 0.15

_Candidate = Tuple[int, float, Dict[str, Any]]  # (tool index, score, signals)


class Router:
    def __init__(self, catalogue: Catalogue,
                 embedder: Optional[Embedder] = None, *,
                 strategy: str = "auto",
                 decompose: Optional[bool] = None,
                 namespace_alpha: float = 0.0,
                 abstain_threshold: Optional[float] = None,
                 rrf_k: int = 60,
                 bm25_weight: float = 1.0,
                 embedding_weight: float = 1.0,
                 embedding_fields: Tuple[str, ...] = ("index",),
                 history: Optional[UsageHistory] = None,
                 prior_config: Optional[PriorConfig] = None,
                 cold_config: Optional[ColdConfig] = None) -> None:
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
        self.history = history
        self.prior_config = prior_config or PriorConfig()
        if self.prior_config.needs_history and history is None:
            raise ValueError(
                "prior/cooccurrence weights require a UsageHistory")
        self._prior_norm = self._build_prior_norm()
        self._entrypoints_by_ns = self._build_entrypoints()

        texts = [index_text(t) for t in catalogue.tools]
        self._bm25 = Bm25Index(texts, tie_keys=catalogue.ids)
        self._namespace_index = self._build_namespace_index()
        self.embedding_fields = tuple(embedding_fields)
        if not self.embedding_fields:
            raise ValueError("embedding_fields must be non-empty")
        # One vector set per field; query cosine is the mean over
        # fields (Phase D multi-field scoring).
        self._doc_vectors: List[List[List[float]]] = []
        if embedder is not None:
            for field in self.embedding_fields:
                field_texts = [field_text(t, field)
                               for t in catalogue.tools]
                vectors = validate_vectors(
                    embedder(field_texts), len(field_texts),
                    "catalogue")
                self._doc_vectors.append(
                    [normalize(v) for v in vectors])

    # -- public API ---------------------------------------------------
    def route(self, query: str, top_k: int = 10, *,
              token_budget: Optional[int] = None,
              budget: Optional[int] = None,
              exclude: Iterable[str] = (),
              context_ids: Iterable[str] = ()) -> RouteResult:
        """Shortlist tools for ``query``.

        ``top_k`` caps the count; ``token_budget`` (alias
        ``budget``) caps summed estimated schema tokens — oversized
        candidates are skipped in favour of smaller ones that fit,
        and recorded in the trace. Abstains when nothing plausible
        matches or nothing fits.
        """
        return self._route(query, top_k, token_budget, budget,
                           tuple(exclude), expansion=False,
                           context_ids=tuple(context_ids))

    def expand(self, query: str,
               loaded: Union[RouteResult, Iterable[str]] = (),
               top_k: int = 5, *,
               token_budget: Optional[int] = None,
               budget: Optional[int] = None) -> RouteResult:
        """Next batch for a (sub)task: route again excluding the
        tools already loaded. This is the iterative shape Phase C
        supports — completeness comes from expansion per subtask,
        not from one large shortlist."""
        loaded_ids = self._loaded_ids(loaded)
        return self._route(query, top_k, token_budget, budget,
                           loaded_ids, expansion=True,
                           context_ids=loaded_ids)

    def request_more_tools(self, query: str,
                           loaded: Union[RouteResult,
                                         Iterable[str]] = (),
                           top_k: int = 5, **kwargs: Any) -> RouteResult:
        """Escape hatch, named for the agent-facing tool an agent
        calls mid-task when the loaded set is missing something.
        Same behaviour as :meth:`expand`."""
        return self.expand(query, loaded=loaded, top_k=top_k, **kwargs)

    # -- internals ----------------------------------------------------
    @staticmethod
    def _loaded_ids(loaded: Union[RouteResult, Iterable[str]]
                    ) -> Tuple[str, ...]:
        if isinstance(loaded, RouteResult):
            return loaded.ids
        return tuple(loaded)

    def _build_namespace_index(self) -> Optional[Bm25Index]:
        by_ns: Dict[str, List[str]] = collections.defaultdict(list)
        for tool in self.catalogue.tools:
            if tool.namespace:
                by_ns[tool.namespace].append(tool.name)
        if not by_ns:
            return None
        self._namespaces = sorted(by_ns)
        docs = [" ".join(split_name(ns)) + " " + " ".join(
            " ".join(split_name(n)) for n in by_ns[ns])
            for ns in self._namespaces]
        return Bm25Index(docs, tie_keys=self._namespaces)

    def _route(self, query: str, top_k: int,
               token_budget: Optional[int], budget: Optional[int],
               exclude: Tuple[str, ...],
               expansion: bool,
               context_ids: Tuple[str, ...] = ()) -> RouteResult:
        started = time.perf_counter()
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k!r}")
        limit = self._resolve_budget(token_budget, budget)
        excluded = set(exclude)

        if self.cold_config is not None:
            cfg = self.cold_config
            subqueries = decompose_query(
                query, max_queries=cfg.max_subqueries,
                min_clause_words=cfg.min_clause_words,
                split_commas=cfg.split_commas)
            candidates, score_kind = self._rank_cold(
                query, subqueries, excluded)
        else:
            subqueries = (decompose_query(query) if self.decompose
                          else [query])
            candidates, score_kind = self._rank(subqueries, excluded)
        candidates, injected = self._apply_prior_boost(
            candidates, excluded, context_ids)
        chosen, skipped = self._apply_budget(candidates, top_k, limit)
        abstained, reason = self._abstention(
            candidates, chosen, excluded, limit)
        tools = tuple(
            ScoredTool(tool=self.catalogue.tools[i], score=score,
                       rank=rank, signals=signals)
            for rank, (i, score, signals) in enumerate(chosen, 1))
        estimated = sum(s.tool.schema_tokens for s in tools)
        trace = RouteTrace(
            query=query, strategy=self.strategy,
            catalogue_size=len(self.catalogue), top_k=top_k,
            estimated_tokens=estimated,
            flat_tokens=self.catalogue.flat_tokens,
            latency_ms=(time.perf_counter() - started) * 1000,
            subqueries=tuple(subqueries), token_budget=limit,
            abstained=abstained, abstain_reason=reason,
            expansion=expansion, excluded_ids=tuple(sorted(excluded)),
            skipped_over_budget=tuple(skipped), score_kind=score_kind,
            history_uses=(self.history.total_uses
                          if self.history else 0),
            injected_ids=tuple(injected))
        return RouteResult(tools=tools, trace=trace)

    @staticmethod
    def _resolve_budget(token_budget: Optional[int],
                        budget: Optional[int]) -> Optional[int]:
        if (token_budget is not None and budget is not None
                and token_budget != budget):
            raise ValueError("pass token_budget or budget, not both")
        limit = token_budget if token_budget is not None else budget
        if limit is not None and limit < 0:
            raise ValueError(f"token budget must be >= 0, got {limit}")
        return limit

    def _apply_budget(self, candidates: List[_Candidate], top_k: int,
                      limit: Optional[int]
                      ) -> Tuple[List[_Candidate], List[str]]:
        chosen: List[_Candidate] = []
        skipped: List[str] = []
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

    def _abstention(self, candidates: List[_Candidate],
                    chosen: List[_Candidate], excluded: set,
                    limit: Optional[int]) -> Tuple[bool, str]:
        if chosen:
            return False, ""
        if candidates:
            smallest = min(self.catalogue.tools[i].schema_tokens
                           for i, _, _ in candidates)
            return True, (f"no tool fits within token budget {limit} "
                          f"(smallest candidate is {smallest} tokens)")
        if excluded and len(excluded) >= len(self.catalogue):
            return True, ("no tool remaining: every catalogue tool "
                          "is already loaded")
        return True, ("no tool matched the query above the "
                      "abstention threshold")

    def _rank(self, subqueries: Sequence[str], excluded: set
              ) -> Tuple[List[_Candidate], str]:
        per_query = [self._rank_single(q) for q in subqueries]
        if len(per_query) == 1:
            ranked = [(i, s, sig) for i, s, sig in per_query[0]
                      if self.catalogue.tools[i].id not in excluded]
            return ranked, self.strategy
        # Max-score aggregation across subqueries: a tool's score
        # is its best subquery match. Measured on MCP-Atlas dev
        # above round-robin quota merge (Phase D); each intent can
        # still surface its best tool because scores are per-tool
        # maxima, not averages over intents.
        best: Dict[str, _Candidate] = {}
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

    def _rank_cold(self, query: str, subqueries: Sequence[str],
                   excluded: set) -> Tuple[List[_Candidate], str]:
        """Cold candidate pipeline (dev-tuned, configurable):
        clause-max embedding cosine + small min-max BM25 blend on
        the full prompt, additive discovery/search entrypoint
        boosts for namespaces in the blended top-N, then greedy
        namespace-MMR over the top-K. No usage history."""
        cfg = self.cold_config
        assert cfg is not None
        n = len(self.catalogue.tools)
        base = [-1e9] * n
        best_sub = [0] * n
        for qi, sub in enumerate(subqueries):
            for i, cosine in self._embedding_rank(sub):
                if cosine > base[i]:
                    base[i] = cosine
                    best_sub[i] = qi
        if max(base, default=0.0) <= self._embedding_floor():
            return [], "cold_clause_max_embedding"
        raw_bm25 = self._bm25.scores(query)
        bm25 = [raw_bm25.get(i, 0.0) for i in range(n)]
        lo, hi = min(bm25), max(bm25)
        blend = [cfg.bm25_blend_weight * (v - lo) / (hi - lo)
                 if hi > lo else 0.0 for v in bm25]
        blended = [base[i] + blend[i] for i in range(n)]
        live = [i for i in range(n)
                if self.catalogue.tools[i].id not in excluded]
        order = sorted(live, key=lambda i: (
            -blended[i], self.catalogue.tools[i].id))
        top_ns = {self.catalogue.tools[i].namespace
                  for i in order[:cfg.entrypoint_top_n]}
        boost = []
        for i in range(n):
            tool = self.catalogue.tools[i]
            kind = tool.entrypoint_kind or (
                "discovery" if tool.entrypoint else "")
            amount = 0.0
            if tool.namespace in top_ns:
                if kind == "discovery":
                    amount = cfg.discovery_boost
                elif kind == "search":
                    amount = cfg.search_boost
            boost.append(amount)
        final = [blended[i] + boost[i] for i in range(n)]
        # Greedy namespace-MMR for the head, plain order for rest.
        # With mmr_head_k set, MMR orders only the head; the tail
        # fills by final score subject to namespace_cap (see
        # ColdConfig). Default mmr_head_k=0 keeps MMR over the
        # whole shortlist, exactly as before.
        chosen: List[int] = []
        penalties: Dict[int, float] = {}
        counts: Dict[str, int] = collections.Counter()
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
        while len(chosen) < shortlist_k:
            eligible = [i for i in remaining
                        if not cfg.namespace_cap
                        or counts[self.catalogue.tools[i]
                                  .namespace] < cfg.namespace_cap]
            # Never return a short shortlist because of the cap.
            pool = eligible or list(remaining)
            pick = min(pool, key=lambda i: (
                -final[i], self.catalogue.tools[i].id))
            counts[self.catalogue.tools[pick].namespace] += 1
            chosen.append(pick)
            remaining.discard(pick)
        chosen_set = set(chosen)
        rest = sorted(remaining, key=lambda i: (
            -final[i], self.catalogue.tools[i].id))
        out = [(i, final[i], {
            "embedding_cosine": base[i],
            "subquery_index": best_sub[i],
            "bm25_blend": blend[i],
            "entrypoint_boost": boost[i],
            "namespace_mmr_penalty": penalties.get(i, 0.0),
            "namespace_shortlist_count": (
                counts[self.catalogue.tools[i].namespace]
                if i in chosen_set else 0),
        }) for i in chosen + rest]
        return out, "cold_clause_max_embedding"

    def _rank_single(self, query: str) -> List[_Candidate]:
        if self.strategy == "bm25":
            ranked = [(i, s, {"bm25_score": s})
                      for i, s in self._bm25.rank(query)
                      if s > self._bm25_floor()]
        elif self.strategy == "embedding":
            ranked = [(i, s, {"embedding_cosine": s})
                      for i, s in self._embedding_rank(query)
                      if s > self._embedding_floor()]
        else:
            ranked = self._hybrid_rank(query)
        if self.namespace_alpha:
            ranked = self._apply_namespace_boost(query, ranked)
        return ranked

    def _bm25_floor(self) -> float:
        return (self.abstain_threshold
                if self.abstain_threshold is not None else 0.0)

    def _embedding_floor(self) -> float:
        return (self.abstain_threshold
                if self.abstain_threshold is not None
                else DEFAULT_EMBEDDING_ABSTAIN)

    def _embedding_rank(self, query: str) -> List[Tuple[int, float]]:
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
        n_tools = len(self.catalogue.tools)
        scored = []
        for i in range(n_tools):
            cosines = [sum(q * d for q, d in zip(qvec, field[i]))
                       for field in self._doc_vectors]
            scored.append((i, sum(cosines) / len(cosines)))
        return sorted(scored, key=lambda kv: (
            -kv[1], self.catalogue.tools[kv[0]].id))

    def _hybrid_rank(self, query: str) -> List[_Candidate]:
        """Reciprocal-rank fusion; a tool enters only if at least
        one arm finds it plausible (BM25 match or cosine above the
        floor), so hybrid can still abstain."""
        bm25_ranked = [(i, s) for i, s in self._bm25.rank(query)
                       if s > self._bm25_floor()]
        emb_ranked = self._embedding_rank(query)
        emb_floor = self._embedding_floor()
        fused: Dict[int, float] = collections.defaultdict(float)
        signals: Dict[int, Dict[str, Any]] = collections.defaultdict(dict)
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
                               ranked: List[_Candidate]
                               ) -> List[_Candidate]:
        """Namespace-as-feature (Phase C lever, alpha=0.3 there):
        score *= 1 + alpha * normalised namespace BM25 score.
        A boost, never a hard filter — namespace-first routing
        lost on public data."""
        if self._namespace_index is None or not ranked:
            return ranked
        raw = self._namespace_index.scores(query)
        top = max(raw.values(), default=0.0) or 1.0
        ns_score = {self._namespaces[i]: s / top
                    for i, s in raw.items()}
        boosted = []
        for i, score, signals in ranked:
            ns = self.catalogue.tools[i].namespace
            factor = 1 + self.namespace_alpha * ns_score.get(ns, 0.0)
            boosted.append((i, score * factor, {
                **signals, "namespace_score": ns_score.get(ns, 0.0)}))
        return sorted(boosted, key=lambda c: (
            -c[1], self.catalogue.tools[c[0]].id))

    # -- usage-history prior / discovery entrypoints ----------------
    def with_history(self, history: UsageHistory,
                     prior_config: Optional[PriorConfig] = None
                     ) -> "Router":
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

    def _build_prior_norm(self) -> Dict[str, float]:
        if not self.history or not self.history.counts:
            return {}
        top = max(self.history.counts.values())
        denom = math.log1p(top) or 1.0
        return {tid: math.log1p(c) / denom
                for tid, c in self.history.counts.items()}

    def _build_entrypoints(self) -> Dict[str, List[int]]:
        by_ns: Dict[str, List[int]] = collections.defaultdict(list)
        for i, tool in enumerate(self.catalogue.tools):
            if tool.entrypoint or \
                    tool.id in self.prior_config.discovery_ids:
                by_ns[tool.namespace].append(i)
        return dict(by_ns)

    def _cooccurrence_term(self, tool_id: str,
                           context_ids: Tuple[str, ...]) -> float:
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

    def _apply_prior_boost(self, candidates: List[_Candidate],
                           excluded: set,
                           context_ids: Tuple[str, ...]
                           ) -> Tuple[List[_Candidate], List[str]]:
        cfg = self.prior_config
        if not cfg.enabled or not candidates:
            return candidates, []
        # Discovery namespaces come from the base ranking's top-N;
        # entrypoints there are boosted, and injected if absent.
        top_ns = {self.catalogue.tools[i].namespace
                  for i, _, _ in candidates[:cfg.discovery_top_n]}
        present = {i for i, _, _ in candidates}
        injected: List[str] = []
        work = list(candidates)
        if cfg.discovery_weight:
            floor_score = candidates[
                min(cfg.discovery_top_n, len(candidates)) - 1][1]
            for ns in sorted(top_ns):
                for i in self._entrypoints_by_ns.get(ns, []):
                    tool = self.catalogue.tools[i]
                    if i in present or tool.id in excluded:
                        continue
                    work.append((i, floor_score,
                                 {"injected": True}))
                    injected.append(tool.id)
        boosted: List[_Candidate] = []
        for i, score, signals in work:
            tool = self.catalogue.tools[i]
            prior = self._prior_norm.get(tool.id, 0.0)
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
