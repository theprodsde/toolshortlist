# Head-to-head: toolshortlist vs Anthropic-style BM25 tool search

**Run 2027-01-01. Dev split only (n=150). The Anthropic arm is a
reimplementation of the documented BM25 variant — it is NOT the Anthropic API,
and no number here is a measurement of Anthropic's product.** Raw output:
[`benchmarks/head_to_head/results.json`](../../benchmarks/head_to_head/results.json);
harness: [`benchmarks/head_to_head/run_head_to_head.py`](../../benchmarks/head_to_head/run_head_to_head.py)
(local requirements, including the non-repo vector cache, are stated in its
docstring and in Limitations below).

## Losses first

| Where toolshortlist loses or merely ties | Evidence (dev, n=150) |
|---|---|
| Core BM25+aliases does **not** beat the Anthropic-style BM25 reimplementation on completeness | C@20 tied 0.0333 (5/150 each); paired diff 0.000, 95% CI [−0.020, +0.020]; 1 task each way, 148 tied |
| Core BM25+aliases **loses R@20** to the reimplementation | 0.2728 vs 0.2822 |
| Core BM25+aliases costs more tokens at the same top-k | mean schema tokens @20: 8,735 vs 8,501 (estimator, see below) |
| Core BM25+aliases is slower than plain BM25 | p50 0.73 ms vs 0.42 ms (min-of-5 per task, n=150) |
| Core's R@10 edge is within noise | 0.1928 vs 0.1827; paired diff +0.010, 95% CI [−0.006, +0.027] — includes 0 |
| Embedding arms are ~250× slower per query than BM25, **before** query embedding | p50 ~106–108 ms router-only with cached vectors vs 0.42 ms; query/clause embedding time excluded (no fastembed in this env), so true end-to-end is worse |
| Even the best arm completes few tasks | candidate_v2 C@20 0.1533 (23/150) on dev; cold recommended 0.1200 (18/150). ~85% of dev tasks still miss ≥1 gold tool in top-20 |
| candidate_v2's dev number did **not** confirm | Dev C@20 0.1533 (23/150) here, but its single pre-registered frozen-test confirmation **failed**: 39/350, C@20 0.1114 vs ≥53/350 required ([confirmation](candidate-v2-confirmation.md)). It stays experimental/non-default; never quote 0.1533 as test performance |
| The reimplementation likely **understates** the real Anthropic product | In the product the model writes the search query (and can search repeatedly as the task unfolds); here one search with the raw task prompt stands in. A model-written, intent-focused query per subtask should do better than a whole multi-tool prompt |

## Results (MCP-Atlas dev, 150 tasks, 331 tools / 36 servers, top_k=20 all arms)

| Arm | R@5 | R@10 | R@20 | C@20 | Complete | Tokens@10 | Tokens@20 | R@4k-budget | C@4k-budget | p50 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (a) Anthropic-style BM25 **reimplementation** | 0.1217 | 0.1827 | 0.2822 | 0.0333 | 5/150 | 4,199 | 8,501 | 0.1978 | 0.0200 | 0.42 | 0.61 |
| (a2) same, full prompt (no 500-char truncation; sensitivity) | 0.1233 | 0.1810 | 0.2822 | 0.0333 | 5/150 | 4,203 | 8,476 | 0.1978 | 0.0200 | 0.42 | 0.60 |
| (b) toolshortlist core BM25+aliases | 0.1262 | 0.1928 | 0.2728 | 0.0333 | 5/150 | 4,478 | 8,735 | 0.2047 | 0.0200 | 0.73 | 1.02 |
| (c) toolshortlist cold embedding `recommended()` | 0.2564 | 0.3785 | 0.5176 | 0.1200 | 18/150 | 2,427 | 5,383 | 0.4833 | 0.1000 | 106.5* | 176.9* |
| (d) toolshortlist `candidate_v2` (dev arm; frozen confirmation failed, 39/350) | 0.2584 | 0.3917 | 0.5184 | 0.1533 | 23/150 | 2,397 | 5,137 | 0.4783 | 0.1200 | 108.0* | 178.1* |

\* Router-only with cached Qwen3-Embedding-0.6B-Q vectors; query embedding
excluded. Latency = min-of-repeats per task (BM25 ×5, embedding ×2), n=150
tasks; an optimistic bound under VM contention, not a serving tail (raw
wall-clock showed 30 ms+ contention spikes even on the sub-ms arm; Phase C's
dedicated run measured BM25+aliases p99.99 3.09 ms at n=10,500).
Tokens = package estimator `ceil(utf8_bytes/4)`, same for every arm
(tiktoken unavailable in this environment; the published flat-catalogue
total 84,659 used tiktoken cl100k_base — estimator flat total here is
82,311; do not mix). "4k-budget" = ranked list truncated to a 4,000-token
prefix (oversized tools skipped), the equal-token-budget view; mean kept
tools: (a) 11.6, (b) 11.2, (c) 16.6, (d) 16.8 — the embedding arms pick
smaller schemas, which is part of why their token cost is lower at equal k.

Paired bootstrap vs arm (a), 10,000 resamples, seed 20270101:
core R@10 +0.010 [−0.006, +0.027], C@20 0.000 [−0.020, +0.020];
cold R@10 +0.196 [+0.145, +0.247], C@20 +0.087 [+0.047, +0.133]
(13 tasks complete only under cold, 0 only under (a));
candidate_v2 R@10 +0.209 [+0.158, +0.261], C@20 +0.120 [+0.073, +0.173]
(18 vs 0). Arms (c)/(d) reproduce their published dev numbers exactly
(0.3785/0.5176/0.1200 and 0.3917/0.5184/0.1533), which validates the
cache mapping and catalogue construction in this harness.

## Methodology

- **Corpus:** MCP-Atlas (ScaleAI, CC BY 4.0) public split, 500 tasks;
  this run scores the **dev split only** (150 tasks, seed 20261222,
  stratified by gold-server count). The frozen test (350) was not scored
  and nothing here was selected using it. Pool: 331 harvested tools /
  36 servers (schema snapshot sha256 `bba2a4f7…`, matching the published
  baselines file). Gold = distinct tools in the reference trajectory —
  one reference path, so recall is a lower bound. ToolRet not used here
  (download-only, never vendored).
- **Arm (a) reimplementation:** Anthropic's docs (platform.claude.com,
  tool-search tool, accessed 2027-01-01) say the BM25 variant
  (`tool_search_tool_bm25_20251119`) searches tool names, descriptions,
  argument names and argument descriptions; the model writes a
  natural-language query (max 500 chars); results default to up to 5
  (limit settable); deferred tools load on discovery. Parameters and
  tokenizer are unpublished, so this arm assumes standard BM25
  (k1=1.2, b=0.75) and the same tokenizer as toolshortlist
  (`[a-z0-9]+`, length > 1), indexes exactly the documented fields
  (name = full namespaced id), and queries once with the task prompt
  truncated to 500 chars (7/150 dev prompts exceed it; arm (a2) shows
  truncation is immaterial: R@10 0.1810 vs 0.1827). Top-k is 20 for
  comparability with the completeness metric, not the product default 5
  (R@5/C@5 are in `results.json`: C@5 ≤ 0.02 for every arm — five tools
  cannot complete a median-4-gold task set reliably in one shot, which
  is precisely why the real product searches repeatedly).
- **Arms (b)–(d):** this repo's package (`src/toolshortlist/`,
  candidate_v2 present) plus `scripts/phasec.py` for entrypoint-kind
  derivation. (b) `Router(strategy="bm25")` — BM25 over full
  schema text + mechanical schema-derived aliases, single ranking, no
  decomposition. (c)/(d) `ColdConfig.recommended()` / `.candidate_v2()`
  with cached Qwen3-Embedding-0.6B-Q tool/clause vectors from the Phase D
  cache (733 dev clause texts, all present; harness refuses to embed or
  download on a cache miss). The cache and the harvested
  `data/mcpatlas/schemas.json` are not in the repo — see Limitations.
  Entrypoint kind derived in-harness as in prior phases. No usage
  history anywhere (cold).
- **Determinism:** every arm ran the full dev set twice with identical
  rankings asserted; fixture tests cover documented-fields-only indexing,
  argument-field searchability, order-independent tie-breaking, metric
  and budget arithmetic, and bootstrap sanity
  (`tests/test_head_to_head.py`, 7 fixture tests, no data/cache/numpy
  needed).
- **No arm sees gold labels** during ranking; gold is read only by the
  metrics function.

## Limitations (read before quoting)

1. **Not Anthropic's product.** No live API run (no spend approved);
   unpublished BM25 parameters/tokenizer; and the biggest gap — no
   model-written query, no repeated searching, no round-trip/model
   latency, no defer_loading context accounting. Arm (a) measures
   "one BM25 search over documented fields with the raw prompt", which
   is a floor-shaped proxy for the product, not the product.
2. **Dev only, n=150.** C@20 differences of ±0.02 are 3 tasks. The
   frozen test was deliberately not touched by this harness;
   candidate_v2 has since had its one pre-registered frozen look and
   failed it (39/350, C@20 0.1114 —
   [confirmation](candidate-v2-confirmation.md)), so its dev number
   here is a selection-split number, not expected test performance.
3. **Latency is not comparable end-to-end.** BM25 arms are complete;
   embedding arms exclude query embedding (cached vectors, pure-Python
   ranking); arm (a) excludes network + model round-trip that the real
   product pays per search. Min-of-repeats makes all tails optimistic.
4. **Token estimator**, not a model tokenizer (see above). Relative
   comparisons at equal k/budget are meaningful; absolute token counts
   are approximate.
5. **Gold is one reference trajectory** (lower-bound recall); a tool
   that would also work but wasn't called counts as a miss for every arm.
6. **Not turnkey-reproducible from a fresh clone.** The embedding arms
   need numpy, the gitignored harvested `data/mcpatlas/schemas.json`
   (regenerable via the harvest scripts; sha256 recorded in
   `results.json`, which also records the original local file paths),
   and the Phase D Qwen vector cache, which is not in the repo at all
   (`TOOLSHORTLIST_PHASE_D_CACHE` points the harness at a copy; exact
   requirements in the harness docstring). The BM25 arms and the
   fixture tests need none of that. Re-running overwrites
   `benchmarks/head_to_head/results.json`; latency will differ.
7. Permission-filtering (the wedge differentiator) is a capability row,
   not measured here: only a client-side router can pre-filter by
   tenant/scope before ranking; the server-side search tool has no such
   documented control. Not an accuracy claim.

## Honest summary

Plain BM25 over the documented fields is already a strong, sub-millisecond
baseline, and toolshortlist's core BM25+aliases does not beat it on
completeness — it ties C@20, loses R@20, and costs more tokens and time.
The measured wedge is the embedding completeness pipeline: ~2× R@10 and
3.6× complete tasks for the shipped cold config vs the BM25
reimplementation on dev (candidate_v2's 4.6× dev figure did not
survive its frozen confirmation — 39/350, bar not met), at ~40%
fewer loaded tokens, paid for with ~100 ms+ router latency (plus query
embedding) and a model dependency. Whether that trade is worth it depends
on whether the deployment can use Anthropic's server-side search at all
(provider neutrality, permission pre-filtering, offline/client-side) —
on pure one-shot BM25-vs-BM25, there is no win to claim.

## Reproduce

```bash
python3 -m pytest tests/test_head_to_head.py -q   # fixture tests, no data/cache
python3 benchmarks/head_to_head/run_head_to_head.py  # dev n=150, ~3 min;
# needs numpy + harvested schemas + Phase D vector cache (see Limitations 6
# and the harness docstring); overwrites benchmarks/head_to_head/results.json
```
