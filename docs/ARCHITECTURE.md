# Architecture (proposed, pre-code)

> **Historical design proposal (2026-12-20, pre-code).** The
> shipped library differs: there is no CLI, registry service, or
> OpenAI/Anthropic importer, and namespace-first routing lost on
> public data (namespace is a score feature, not the route). For
> the implemented design see [how selection works](how-selection-works.md)
> and [API contracts](api-contracts.md); for evidence see
> [results.md](results.md).

Status: proposal for review. No code exists yet; interfaces below are
contracts to agree before implementation. Requirements: REQUIREMENTS.md.

## 1. Shape

A small library with a CLI and an eval harness. No service, no database
requirement, deterministic core.

```
            ┌─────────────┐   import    ┌──────────────┐
 catalog ──▶│  Importers  │────────────▶│   Registry   │  tools, namespaces,
 (MCP/OpenAI│ MCP/OpenAI/ │             │  + Taxonomy  │  tags, aliases
  /JSON)    │ Anthropic   │             │  lint        │
            └─────────────┘             └──────┬───────┘
                                               │ index
 query ──▶ ┌─────────────┐  ranked     ┌──────▼───────┐
           │   Router    │◀────────────│    Index     │ BM25/tag index,
           │  strategies │  namespaces │              │ embeddings (opt)
           └──────┬──────┘             └──────────────┘
                  │ top-k + scores + reasons
           ┌──────▼──────┐   subset    ┌──────────────┐
           │   Loader    │────────────▶│  Host agent  │ model selects
           │ budget,     │  schemas    │  (external)  │ tool as usual
           │ pinned,     │             └──────┬───────┘
           │ fallback    │◀── no-fit / expand ─┘
           └──────┬──────┘
                  │ trace (JSON, schema-versioned)
           ┌──────▼──────┐
           │ Eval harness│ labelled dataset, flat baseline,
           │             │ Recall@k / accuracy / tokens / latency
           └─────────────┘
```

## 2. Components

- **Registry** — owns tool records and taxonomy. Validates on write
  (FR-1/FR-2): namespace required, tags normalised, duplicates and
  overlaps reported. Quarantine, don't silently drop.
- **Index** — derived, rebuildable: BM25/tag index over names, tags,
  aliases, descriptions; optional embedding vectors per tool/namespace.
  Index is a cache of the registry, never a second source of truth.
- **Router** — strategy interface (below). Pure function of
  (query, index, config) for deterministic strategies. Returns ranked
  namespaces with scores and matched evidence, plus a confidence signal.
- **Loader** — turns ranked namespaces into a concrete tool subset
  under a token budget: pinned tools first, namespaces in rank order,
  explicit overflow policy. Owns fallback/expansion state per session.
- **Trace** — every decision emitted as versioned JSON (FR-8). Eval and
  debugging consume traces; no hidden state.
- **Eval harness** — dataset runner, metrics (REQUIREMENTS §7), flat
  baseline, negative control. Treats router+loader as a black box via
  the same public API users get.

## 3. Interfaces (contracts, not code)

```
Tool        { name, namespace, tags[], aliases[], description,
              input_schema, version }
Namespace   { name, description, tags[], parent? }
RouteResult { ranked: [{namespace, score, evidence[]}],
              confidence, abstain: bool, strategy, latency_ms }
LoadResult  { tools[], schema_tokens, budget, truncated: [...],
              fallback_taken: none|expand|flat, trace_id }
Router      route(query, config) -> RouteResult
Loader      load(route_result, budget, pinned[]) -> LoadResult
            expand(session, reason) -> LoadResult   # no-fit escape
```

Design rules: strategies are interchangeable behind `Router`; loader
never re-scores; trace schema versioned from day one; token counting
uses a named tokenizer and reports which one.

## 4. Data flow (one turn)

1. Host sends query (+ optional session state: already-loaded namespaces).
2. Router scores namespaces; confidence decides k and abstention.
3. Loader builds subset under budget; emits trace.
4. Host gives subset to the model; model selects a tool or reports no-fit.
5. No-fit ⇒ `expand` (next namespaces, then flat search); each expansion
   traced with its trigger. Multi-step tasks re-route per step (FR-6).

## 5. Alternatives considered

| Approach | Tokens | Accuracy risk | Latency/cost | Verdict |
|---|---|---|---|---|
| **Flat** (all schemas) | 75k–150k/turn | Model confusion at 500 tools; the baseline | None added | Baseline to beat; fine <~50 tools |
| **Pure embedding tool retrieval** (top-m tools directly) | Very low | No namespace coherence; near-duplicates crowd top-m; multi-tool tasks starve | Embedding call/index | Strong contender; included as strategy/comparison, not the core bet |
| **LLM-only routing** (small model picks namespace) | Low + router tokens | Non-deterministic, cost per turn, hard to audit | +LLM latency/cost every turn | Included as strategy; not default |
| **Namespace hierarchy + tag/hybrid routing** (chosen) | Low, budget-capped | Routing cascade (mitigated: top-k, fallback, Recall@k ceiling measured) | ~ms deterministic core | Core bet: explainable, offline, taxonomy is governable by catalog owners |
| **Progressive disclosure via skills** (load skill docs, then tools) | Low | Depends on skill authoring quality; coarse granularity | None | Complementary; namespaces ≈ skills with measured routing |

Honest note: BM25/embedding MCP tool routers already exist. The
differentiation claimed here is narrow and testable: namespace-first
hierarchy, explicit fallback semantics, and a validation protocol that
reports router recall separately from selection accuracy with a flat
baseline and a negative control. If eval shows pure embedding retrieval
wins on the same protocol, the report says so. (First numbers,
2026-12-21, dev + hard-dev: BM25 beats namespace tag-overlap
narrowly on hard queries and clearly on dev; corpus-only LSA
embedding loses to both. See `phase2-baselines.md`.)

## 6. Key decisions to confirm before code

- D1. Language: Python (matches agent-memory-sdk/SecondShift, eval
  ecosystem) unless a reason emerges otherwise.
- D2. Tokenizer for budget accounting (model-specific counts reported
  per eval config).
- D3. Embedding provider for the embedding strategy (local model vs
  API) — affects determinism/privacy labelling (NFR-6).
- D4. Dataset catalog source (OQ6): **decided 2026-12-20** —
  hybrid (synthetic 500 + GitHub MCP real slice, multi-vendor in
  E6). See `dataset.md`.
- D5. Session state ownership: loader holds expansion state; host
  passes session id. No global mutable state.

## 7. Refined design (2026-12-20)

- **Recipes** sit before the router: deterministic pattern → namespace
  path/tool subset, traced as `recipe:<id>`, zero screening tokens.
- **Capability index** is the only screening input: per node, name +
  one-line summary + tag keywords + counts. Root ≤ ~500 tokens,
  each level ≤ ~250. Screening tokens measured separately.
- **Recursive tree descent:** router scores children of the current
  node, descends on confidence+margin, loads top-2/3 branches on low
  margin, stops at nodes with ≤15 tools, loads the leaf subset under
  budget. Cost ~ depth, not catalogue size.
- **Graph overlay:** tag cross-links give tools secondary homes;
  primary tree path remains canonical for audit. Overlay retained
  only on measured recall gain.
- **Escape/abstain:** `request_more_tools(query)` expands
  sideways/upward mid-task; no branch above threshold abstains with
  reasons. Trace attributes failure to the level that lost the tool.
- **Dataset:** labelled + adversarial-paraphrase queries;
  dev/held-out split; stage-wise (per-level) Recall@k in eval.
  Catalogue source decided 2026-12-20: hybrid (see `dataset.md`;
  inventory in `phase1-source-inventory.md`: MCP reference repo: 7 maintained
  servers, Slack/Postgres/Drive archived; GitHub MCP: 92 tools /
  22 toolsets; Dec 2026 audit: 25 servers, 688 tools, ~311k schema
  tokens, tool count ≠ token cost → record actual schema tokens
  per tool). Recommendation: hybrid synthetic 500 + GitHub MCP 92
  real slice, multi-vendor catalogue in E6.
