# Trained stack: diagonal adapter feature + learned ranker

MCP-Atlas **dev only, n=150 tasks, 331 tools, 617 gold
instances**. **Dataset values unchanged. The frozen test was
never opened or scored for this lane and remains unspent
(HOLD)** — nothing here is a frozen-test claim, a headline
change, or a `ColdConfig.recommended()` change. Selection on
top of every arm is `candidate_v2` ordering, unchanged.
Promotion bar vs candidate_v2: complete C@20 ≥ 26/150
(+3 tasks), R@10 drop ≤ 0.01, at most 1 of 5 folds negative
(Random(0) shuffle, fold = order[i::5]). C@20 = tasks with
**all** gold tools in the top-20.

Question: the diagonal metric adapter alone was the best
retrieval measured (R@10 0.4329, R@20 0.5847, deep>100 misses
41) but complete stayed 23/150; the deployable learned ranker
alone reached 25/150, deep 71. Does stacking — the adapter's
blended entry score as one extra learned-ranker feature,
`adapter_entry` — move completeness past the bar?

## Best by mode (outer-OOF, same folds, candidate_v2 selection)

| Arm (dev n=150) | R@10 | R@20 | Complete C@20 | Deep >100 | Latency p50/p99 ms |
|---|---:|---:|---:|---:|---:|
| candidate_v2 | 0.3917 | 0.5184 | 23/150 (0.1533) | 148 | 2.55 / 4.14 |
| learned ranker (no rerank) | 0.3824 | 0.5482 | 25/150 (0.1667) | 71 | 6.06 / 11.24 |
| diagonal adapter v2 | 0.4329 | 0.5847 | 23/150 (0.1533) | 41 | 2.46 / 4.49 |
| **stack (adapter_entry + ranker)** | **0.4408** | **0.6205** | **31/150 (0.2067)** | **24** | 8.33 / 14.29 |

**Stack complete 31/150 meets the 26/150 promotion bar on
dev** (+8 over candidate_v2, +6 over the learned ranker
alone, +8 over the adapter alone), best on every metric in
the table, and every outer fold positive vs candidate_v2
(fold complete 5/6/6/6/8 vs candidate 3/5/3/5/7; 0 negative
folds).

Latency is score construction per task, n=150, from cached
clause sims/vecs, **encoder excluded** (Qwen clause encoding
~2.2 s/clause on CPU remains the bottleneck), selection
ordering excluded, shared VM — read it as a within-table
comparison, not a serving number. The learned-arm latency
here is lower than the earlier 9.59/18.91 ms because
cross-encoder rerank columns are not built in this run. The
adapter arm costs about the same as candidate_v2, as
expected: it folds into tool vectors offline. No p99.9 was
measured for this lane; do not quote one.

## Split verdict

- **Completeness moves, not only recall.** This is the first
  arm where the adapter's retrieval gains convert: R@20
  0.5847 → 0.6205 over the adapter alone and complete
  23 → 31. Mechanism: the adapter pulls deep gold into range
  (deep misses 148 → 41 alone, → 24 stacked); the ranker's
  other signals (clause coverage, per-field sims, BM25,
  entrypoint type) then push the last gold tool into the
  top-20, which neither arm did alone. The `adapter_entry`
  standardised weight is large and positive in every outer
  fold (1.47–2.85); the plain `entry` weight goes negative
  (collinear — the adapter feature already contains the
  entry blend).
- **R@10 also improves** (0.4408, best measured; no head
  wreckage — the R@10-drop condition is satisfied with
  margin, it is a gain).
- **Latency cost is real but second-order:** p50 8.33 ms /
  p99 14.29 ms per task for score construction, encoder
  excluded. The encoder, not the stack, is the serving
  bottleneck to fix first.
- **Generalisation is unproven.** Dev is 150 tasks; +6 tasks
  over the learned ranker is a real nested-CV gain, but
  candidate_v2's dev→frozen drop (23/150 dev, 0.1114 frozen)
  is the standing warning that dev flatters. 31/150 crosses
  the ≥30/150 dev threshold for *considering* a frozen
  spend — it does not by itself prove frozen C@20 ≥ 0.15,
  and no frozen run is part of this change. No unseen-tools
  slice, permission-leak benchmark, or serving-artifact
  measurement was run for the stack; the wiring tests cover
  policy pre-filter behaviour on fixtures, which is not a
  benchmark leak test.

## Protocol (no leakage)

Outer 5-fold, `Random(0)` shuffle, fold = `order[i::5]` —
identical to both parent lanes. Per outer fold, everything
derives from the 120 train tasks only:

1. Adapter config (λ / temperature / gold-weight scheme /
   entry-blend w) chosen by inner 4-fold CV on train,
   adapter-v2 grid/protocol exactly. Chosen: λ 0.0003
   (0.001 once), temperature 0.02–0.05, uniform gold weights,
   w = 0.5 in every fold.
2. Ranker train rows get **cross-fitted** adapter scores
   (each train task scored by an adapter that never trained
   on it); test rows get the adapter trained on all 120
   train tasks. One extra feature, `adapter_entry` (the
   adapter-v2 blended entry score: adapted entry z-blended
   with original entry at w, mapped back to entry scale), on
   top of the deployable no-rerank 25 features = 26
   (`STACK_FEATURES`).
3. Ranker config (pointwise/pairwise, λ, entry-blend)
   chosen by inner 4-fold CV on train, learned-ranker
   grid/protocol exactly, with adapter features **recomputed
   inside each inner split** (3-fold cross-fit within
   inner-train; adapter trained on inner-train scores
   inner-test). Adapter config reuse across the inner loop
   makes inner estimates mildly optimistic (inner complete
   25–30/120); the outer test fold is untouched by adapter,
   ranker, and both selections. Chosen ranker blends: 0.75
   in four folds, 1.0 in one; model/λ vary by fold.
4. `candidate_v2` selection unchanged for every arm.

Sanity gates, all exact: adapter a=1 reproduces candidate_v2
(23/150, R@10 0.3917); the adapter arm reproduces published
adapter-v2 (0.4329/0.5847/23/41); the learned arm reproduces
published no-rerank (0.3824/0.5482/25/71) including per-fold
choices; **the stack with the adapter feature zeroed
reproduces learned-ranker-alone exactly** (same choices and
metrics), proving the gain comes from the adapter feature,
not a protocol change.

## What ships

Opt-in, default off, **no bundled weights** — the caller
trains both halves on their own labelled tasks (no ToolRet
weights ship, so the fine-tune licence question does not
apply to this arm). `recommended()` and every headline are
unchanged; without both halves the router is byte-for-byte
the previous behaviour, and either half alone is rejected at
construction instead of silently unused.

```python
from toolshortlist import (
    STACK_FEATURES, ColdConfig, DiagonalAdapter, Router,
    train_diagonal, train_pointwise,
)

# Caller-labelled tasks: (query_vec, gold_tool_vecs, negatives).
adapter = train_diagonal(examples)
# Ranker rows over STACK_FEATURES; their adapter_entry values
# must be cross-fitted (adapter never trained on that task),
# or the feature leaks. Validate the blend out-of-fold; the
# dev folds chose 0.75 (once 1.0), which is not a prescription.
ranker = train_pointwise(rows, labels,
                         feature_names=STACK_FEATURES, blend=0.75)
router = Router(catalogue, embedder=embedder,
                cold_config=ColdConfig.candidate_v2(),
                learned_ranker=ranker,
                diagonal_adapter=adapter,
                adapter_blend_weight=0.5,   # chosen in every fold
                policy=policy)              # pre-filter still first
```

Serving notes: the adapter adapts the single index-field
embedding space (multi-field/multi-vector entry is a
different, unmeasured composition and is rejected); the
policy pre-filter runs before any scoring and
`adapter_entry` is computed over the permitted live pool
only, so a forbidden tool cannot move a permitted tool's
feature through blend statistics, BM25 min-max, or boost
namespaces. Trace flag `adapter_used` and per-tool signal
`adapter_entry` record the stage. Code:
`toolshortlist.trained` (`DiagonalAdapter`, `train_diagonal`),
`toolshortlist.learned` (`STACK_FEATURES`, `zblend_entry`),
router hooks `learned_ranker=` + `diagonal_adapter=`
(requires `cold_config`).

## What this does not fix

Cold completeness on dev is now 31/150 (20.7%) for the stack
vs 23/150 candidate_v2 — still 119/150 tasks incomplete, and
dev is not test. The frozen confirmation decision (spend the
one run vs gather more labelled tasks first) is separate and
has not been taken; until then the stack is an opt-in seam
with strong dev evidence, not the recommended path. Encoder
latency (~2.2 s/clause CPU) and an unseen-tools slice remain
open.
