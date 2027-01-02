# Changelog

## [Unreleased]

- Trained stack wired as an optional default-off seam + dev
  measurement record (`docs/benchmarks/trained-stack.md`,
  fixture tests in `tests/test_trained.py` and
  `tests/test_trained_stack.py`). MCP-Atlas **dev only,
  n=150**, dataset values unchanged, **frozen test never
  scored and remains unspent**: diagonal adapter blended
  entry score as one extra learned-ranker feature
  (`adapter_entry`, 26-feature `STACK_FEATURES`), nested CV
  with cross-fitted adapter scores for ranker training rows,
  scored R@10 0.4408 / R@20 0.6205 / complete C@20 31/150
  (**promotion bar 26 met on dev**; candidate_v2 23/150,
  learned alone 25/150, adapter alone 23/150), deep misses
  148->24, 0 negative folds, latency p50/p99 8.33/14.29 ms
  per task score construction, encoder excluded. Dev is not
  test: no frozen claim, `recommended()` and headlines
  unchanged. Code: `toolshortlist.trained`
  (`DiagonalAdapter`, `train_diagonal`, caller trains, no
  bundled weights), `STACK_FEATURES`/`zblend_entry` in
  `toolshortlist.learned`, router hooks `diagonal_adapter=` +
  `adapter_blend_weight=` alongside `learned_ranker=`
  (either half alone rejected at construction; single
  index field only; policy pre-filter still first,
  `adapter_entry` computed over the permitted live pool
  only; `adapter_used` trace flag + `adapter_entry` signal).

- Completeness fix lanes implemented as optional default-off
  seams + dev measurement record
  (`docs/benchmarks/completeness-learned-expansion.md`, raw JSON
  under `benchmarks/completeness_learned_expansion/`, 14 fixture
  tests in `tests/test_learned_expansion.py`). MCP-Atlas **dev
  only, n=150**, frozen test never scored, baselines reproduced
  exactly (candidate_v2 23/150 complete). Learned linear ranker
  (pointwise/pairwise over router signals incl. per-field sims,
  z-blend with entry): nested-CV deployable 25/150, R@10
  0.3824, deep misses 148->71 -- **one task short of the +3
  bar**; core features without field sims gain nothing (23/150
  nested); no weights bundled, callers train on their own
  labels. Query expansion PRF/RM3 + Qwen/bge ensemble: **does
  not promote** (best 24/150 post-hoc, ensemble 18/150, drift
  with weight). Usage-history co-occurrence tail (smoothed
  conditional on MMR head picks): 31/150 at beta=0.2, 41/150
  at beta=0.4 in honest 5-fold CV proxy, with popularity-prior
  control at 34/150 and template-repetition caveats -- history
  mode only, never a cold claim, exact fallback with no
  history. Code: `toolshortlist.learned` (`LinearRanker`,
  training utilities), `toolshortlist.expansion` (Rocchio/RM3),
  `QueryExpansionConfig`/`CooccurrenceTailConfig`,
  `UsageHistory.episodes`, router integration in fixed order
  expansion -> learned -> rerank -> MMR head -> tail, policy
  pre-filter still first (feedback/features/history restricted
  to permitted tools), trace flags for each stage.
  `recommended()` unchanged, no headline change.

- E3/E4 completeness lanes implemented as optional default-off
  seams + dev measurement record
  (`docs/benchmarks/completeness-e3-e4.md`, raw JSON
  `benchmarks/completeness_e34/results.json`, 10 fixture tests
  in `tests/test_rerank_multivector.py`). **Neither promotes**
  on MCP-Atlas dev n=150 (frozen test never scored):
  cross-encoder rerank (ms-marco-MiniLM-L-6-v2, depth 50/100)
  best ΔC@20 = 0 tasks vs candidate_v2 23/150, two negative
  folds, rerank latency p50 1.36s/2.62s per task; multi-vector
  name/description/params fields best ΔC@20 = -3 tasks,
  deep-miss rate 0.2885 vs 0.2399 baseline. Code:
  `toolshortlist.rerank` (`Reranker` protocol,
  `FastEmbedCrossEncoder`, `toolshortlist[rerank]` extra),
  `RerankConfig`/`MultiVectorConfig`, `params` embedding
  field, router integration (cold pipeline reranks before
  namespace-MMR/cap; policy pre-filter still first, reranker
  only sees permitted texts; reranker failure falls back to
  retrieval order, recorded in trace). `recommended()`
  unchanged, no headline change, lanes closed as measured.

- Benchmarks: head-to-head vs Anthropic-style BM25 tool search
  (`docs/benchmarks/head-to-head-anthropic-bm25.md`, harness +
  raw JSON under `benchmarks/head_to_head/`, 7 fixture tests in
  `tests/test_head_to_head.py`). MCP-Atlas **dev only, n=150**;
  the Anthropic arm is a reimplementation of the documented
  BM25 variant, NOT the Anthropic API/product. Losses first:
  core BM25+aliases ties the reimplementation on C@20
  (0.0333, 5/150 each), loses R@20 (0.2728 vs 0.2822), costs
  more tokens and time; its R@10 edge (0.1928 vs 0.1827) is
  within noise. Cold `recommended()` dev R@10 0.3785 /
  C@20 0.1200 (18/150) vs reimplementation 0.1827 / 0.0333,
  at ~106 ms router-only p50 with cached vectors (embedding
  excluded) vs 0.42 ms. candidate_v2 dev 0.3917 / 0.1533 is
  reported with its frozen-confirmation FAIL (39/350) next to
  it. Harness adapted to repo layout (lazy numpy, env
  overrides for the gitignored schemas and the non-repo Phase
  D vector cache, documented honestly — not turnkey from a
  fresh clone); fixture tests need no data/cache/numpy.
  Docs index links the benchmark doc.

- Benchmarks: candidate_v2 frozen-test confirmation **FAIL**
  (`docs/benchmarks/candidate-v2-confirmation.md`, raw JSON
  `data/mcpatlas_candidate_v2_confirmation.json`). One
  registered run 2027-01-01; control `recommended()`
  reproduced the published headline exactly (R@10 0.3746,
  R@20 0.5116, C@20 0.1057, 37/350); candidate_v2 scored
  R@10 0.3701, R@20 0.5130, C@20 0.1114 (39/350) against the
  registered pass rule of >= 53/350 with R@10/R@20 guardrails
  (guardrails passed, primary failed). Paired bootstrap C@20
  delta +0.0057, 95% CI [-0.0171, +0.0286]. Dev C@20 was
  0.1533 (23/150) — dev->test gap / selection bias.
  `recommended()` unchanged, candidate_v2 stays experimental
  and non-default (docstring updated with the fail), C@20
  >= 0.15 cold bar NOT met, no second look or re-tuning,
  issue #19 closes not confirmed. Kill clock unchanged
  (K4 2027-02-14 v3 dev bar); deep retrieval (E3/E4) is next
  since E1/E2 and tail reordering are closed. README and
  `docs/results.md` record the failed arm next to the
  unchanged headline; docs index links the confirmation doc.

- Benchmarks: candidate_v2 frozen-test confirmation
  pre-registration (`docs/benchmarks/candidate-v2-preregistration.md`)
  + hash-guarded one-run script
  (`scripts/run_candidate_v2_confirmation.py`), registered
  against main 8817221 before scoring; decision rule pass iff
  C@20 >= 53/350 and R@10 >= 0.3646 and R@20 >= 0.50, control
  gate asserts the published headline aggregates before
  candidate scoring (mismatch = invalid run, no candidate
  score). Frozen test not yet run, no bar claim. Completeness
  E1/E2 dev experiment record
  (`docs/benchmarks/completeness-e1-e2.md` + raw JSON under
  `docs/benchmarks/results/`): dev reproduction exact, E1
  coverage +1 task (C@20 0.160), E2 typed dependency +1,
  stacked +1 — neither clears the +3 promotion bar, lanes
  closed for this generation, no code merged. Docs index
  links both benchmark docs.

- Router integration: `Router(policy=...)` + per-call `principal`
  permission pre-filter before scoring in every strategy (BM25
  IDF, namespace boost, prior/discovery and ANN masking all
  permitted-only; zero-leak trace with `policy_version` /
  `allowed_count`; empty permission abstains like no match;
  revocation immediate). `ann_index_factory` ANN candidate
  generation for embedding/hybrid with exact re-scoring,
  `allowed_ids` masking and trace-recorded brute-force fallback
  (cold+ANN rejected until benchmarked). `Gateway(router=...)`
  ranks through the integrated router under the same policy
  engine. Default no-policy/no-ANN behaviour unchanged (golden
  fixture; BM25 term summation now sorted so scores are
  hash-seed deterministic, 1-ulp change possible vs some prior
  runs). 24 integration tests. Docs: permissions-gateway and
  ann-serving integration sections.

- ANN serving: `toolshortlist.ann_index` int8-quantized index
  with IVF coarse-cluster pruning, permission `allowed_ids`
  masking, optional lazy hnswlib adapter; synthetic clustered
  p99 1.89 ms at 50k / 7.55 ms at 200k (recall@10 0.98/0.98 vs
  exact), isotropic-random caveat published in
  `docs/ann-serving.md`. Benchmark script + raw JSON under
  `benchmarks/`. 18 tests.

- Permission pre-filter + MCP gateway: `toolshortlist.policy`
  (deny-by-default, deny-overrides-allow, tenant/principal/group/
  namespace/tag/tool selectors, hashed-query audit) and
  `toolshortlist.gateway` (`find_tool` partitions by policy before
  ranking, `call_tool` re-decides at call time, unknown and
  forbidden indistinguishable). 20 tests. Docs:
  `docs/permissions-gateway.md`.

- Docs: `docs/background.md` — market research (Claude/OpenAI/
  Gemini tool search), TC/SC/token tables at 1k-200k tools,
  honest verdict vs the market, wedge direction and dated
  kill criteria; linked from the docs index.

- Docs: adding-tools, how-selection-works and run-in-terminal
  guides plus `examples/add_your_tools.py`; every Python block
  executed against the package. Architecture doc bannered as
  historical. README test command corrected to pytest (unittest
  discovery misses the pytest-importing module).

- Candidate v2 cold config (`ColdConfig.candidate_v2()`):
  head-10 namespace-MMR + tail namespace cap 5. Dev-only
  evidence (MCP-Atlas dev n=150: R@10 0.3917, C@20 0.1533
  vs recommended 0.3785/0.1200); `recommended()` unchanged,
  frozen test not yet run, no bar claim.

- CI first-run fixes: ruff clean, mypy clean, explicit
  UTF-8 reads for Windows.
- Terminal demo in README: animated SVG + asciinema cast
  generated from a real routing run on the 98-tool catalogue
  (mean shortlist ~1,483 vs ~18,955 flat tokens), with
  `docs/assets/generate_terminal_demo.py` to regenerate.

- Measured-results clarity: canonical `docs/results.md` with
  best-by-mode tables (core BM25+aliases R@10 0.167/C@20 0.020
  vs embedding cold 0.3746/0.1057, MCP-Atlas test n=350;
  history opt-in separate), README measured-results replaced,
  stale C@20 0.057 claim and blanket bar verdict fixed,
  superseded banners on Phase D / scaling-curve docs.
  No new measurements; numbers copied from phase docs with
  dev/test and sample sizes labelled.
- Dev tooling config for CI lint/type jobs: `ruff` + `mypy`
  in the `dev` extra with conservative baseline config in
  `pyproject.toml` (workflow files themselves land separately).

- LICENSE: restored verbatim Apache-2.0 APPENDIX heading
  and boilerplate for GitHub license detection.

- Product docs: offers table + mermaid flow in README,
  where-to-use, measured token-saving guide
  (`examples/token_savings.py`: 92.2% fewer tokens on the
  98-tool catalogue at a 1,500 budget), API contracts,
  docs index, doc-example tests.

- OSS community surface: CONTRIBUTING, SECURITY,
  CODE_OF_CONDUCT, issue forms (bug/feature/feedback),
  discussion templates, PR template.

## 0.1.0 (unreleased, local)

- First package: `src/toolshortlist/` (stdlib-only core,
  Apache-2.0), `pyproject.toml` with optional `embedding` extra.
- `Catalogue.from_mcp` / `from_json` / `from_tools`;
  `Router.route(query, top_k, token_budget)` with BM25+aliases
  no-LLM default, optional embedder callable, hybrid RRF,
  heuristic decomposition, namespace-as-feature boost.
- Iterative `expand()` / `request_more_tools()` escape hatch,
  abstention, auditable `RouteTrace`, token estimation.
- Offline examples and README with honest Phase A/C numbers
  (Phase C bar not met: R@10 0.268 vs 0.35, C@20 0.057).
