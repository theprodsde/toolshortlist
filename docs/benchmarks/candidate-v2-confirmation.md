# candidate_v2 frozen-test confirmation — FAIL (bar not met)

Status: run once, 2027-01-01, under the
[pre-registration](candidate-v2-preregistration.md) committed
and mirrored on issue #19 before scoring. **Verdict: fail.**
`recommended()` is unchanged, `candidate_v2` stays experimental
and non-default, and the C@20 ≥ 0.15 cold bar is **not met**.
Raw results, unedited:
[`data/mcpatlas_candidate_v2_confirmation.json`](../../data/mcpatlas_candidate_v2_confirmation.json).

## Losses first

- **Primary rule failed by a wide margin:** candidate_v2
  completed 39/350 tasks (C@20 0.1114); the registered pass
  threshold was ≥ 53/350 (C@20 ≥ 0.15). That is 14 complete
  tasks short — not a near miss, and 52/350 would also have
  been a fail under the registered rule.
- **The dev gain mostly did not transfer.** On dev (n=150)
  candidate_v2 scored C@20 0.1533 (23/150) vs recommended
  0.1200; on the frozen test it scored 0.1114 vs 0.1057 —
  +2 complete tasks over control, not the +5-per-150 the dev
  split suggested. The pre-registration's honest expectation
  was a test result around ~0.14; the actual 0.1114 came in
  below even that. This is the dev→test gap / selection-bias
  pattern: candidate_v2's parameters were chosen because they
  looked good on the same 150 dev tasks they were measured on.
- **R@10 went backwards:** 0.3701 vs control 0.3746
  (paired delta −0.0045, 95% CI [−0.0129, +0.0040]). The
  guardrail (R@10 ≥ 0.3646) passed, but the point estimate is
  a small recall loss bought for a small completeness gain.
- **Neither delta is distinguishable from zero.** Paired
  bootstrap vs control (10,000 resamples, seed 0): C@20 delta
  +0.0057, 95% CI [−0.0171, +0.0286], p(>0) = 0.636; R@10
  delta −0.0045, 95% CI [−0.0129, +0.0040], p(>0) = 0.151.
  The bootstrap does not override the decision rule in either
  direction (registered in advance); it is reported so nobody
  mistakes +2 tasks for an established improvement.
- **C@20 uncertainty is wide:** Wilson 95% CI for candidate_v2
  C@20 is [0.0826, 0.1487] — the entire interval sits below
  the 0.15 bar.
- **Latency is not the problem, and not a win either:**
  router-only p50 104.7 ms / p99 177.5 ms / p99.9 187.7 ms
  (n=350, cached vectors, embedding excluded) vs control
  104.3 / 175.5 / 183.7 ms. Essentially identical cost for a
  result that does not clear the bar. p99.9 at n=350 is a
  near-max, not a reliable tail percentile.

## Protocol (as registered, as run)

- One registered run, 2027-01-01. No second look, no tuning
  after seeing the result, no parameter changes in response
  to the outcome.
- **Control gate passed exactly:** `recommended()` reproduced
  the published headline aggregates on the registered code —
  R@10 0.3746, R@20 0.5116, C@20 0.1057 (37/350) — before
  candidate scoring, so the run is valid and the paired
  comparison is against the real published headline, not a
  drifted re-implementation.
- candidate_v2 = recommended with exactly the registered
  changes (namespace-MMR penalty 0.05 / free 2, MMR orders
  only the head 10, tail namespace cap 5); everything else
  identical: comma decomposition, clause-max
  Qwen3-Embedding-0.6B-Q cosine over cached vectors,
  +0.03·minmax(BM25), entrypoint boosts, no usage history,
  no LLM. Missing clause vectors embedded during the run: 0.
- Decision rule (fixed in the pre-registration): pass iff
  complete ≥ 53/350 **and** R@10 ≥ 0.3646 **and** R@20 ≥ 0.50.
- Test labels / per-task outcomes are not used for subsequent
  tuning or error analysis by task identity. Aggregate only.

## Results (MCP-Atlas frozen test, n=350, 331-tool pool)

| Arm | R@10 | R@20 | C@20 | Complete | Router-only p50 / p99 / p99.9 ms (n=350)* |
|---|---:|---:|---:|---:|---|
| Control `recommended()` (published headline, reproduced exactly) | 0.3746 | 0.5116 | 0.1057 | 37/350 | 104.3 / 175.5 / 183.7 |
| `candidate_v2` (experimental) | 0.3701 | 0.5130 | 0.1114 | 39/350 | 104.7 / 177.5 / 187.7 |
| Paired delta (candidate − control) | −0.0045 [−0.0129, +0.0040] | +0.0014 [−0.0084, +0.0109] | +0.0057 [−0.0171, +0.0286] | +2 | — |
| Registered pass rule | ≥ 0.3646 ✓ | ≥ 0.50 ✓ | ≥ 0.15 (≥ 53/350) ✗ | — | — |

\* Cached vectors; query/clause embedding excluded, so this is
not end-to-end latency. Bootstrap: 10,000 paired resamples,
seed 0; p(>0) = 0.151 (R@10), 0.607 (R@20), 0.636 (C@20).
Wilson 95% CI for candidate_v2 C@20: [0.0826, 0.1487].
Dev reference (n=150, where candidate_v2 was selected):
recommended R@10 0.3785 / C@20 0.1200 (18/150);
candidate_v2 R@10 0.3917 / C@20 0.1533 (23/150). Do not quote
the dev 0.1533 as test performance — the frozen test says
0.1114.

**Verdict: fail.** Both guardrails passed (R@10 0.3701 ≥
0.3646; R@20 0.5130 ≥ 0.50); the primary completeness rule
did not (39/350 < 53/350).

## Consequences

- `recommended()` unchanged; it remains the cold headline
  (R@10 0.3746, C@20 0.1057, C@20 bar not met cold — stated
  in README and [measured results](../results.md), the same
  places a pass would have been announced).
- `candidate_v2` stays in the tree as explicitly experimental,
  non-default, with this fail recorded in its docstring. It
  is not promoted, and its dev numbers must not be quoted
  without the frozen-test result next to them.
- Issue #19 closes as **not confirmed**. No re-run, no
  re-tuning against this test split, no "close enough"
  reinterpretation of the rule.
- Kill clock unchanged: K4 (2027-02-14) v3 dev bar stands —
  per the registered fail path, a v3 candidate needs dev
  C@20 ≥ 0.20 before any further frozen run is even
  considered. The frozen test is not a tuning signal.
- Next completeness work is deep retrieval (E3/E4): the
  tail-reordering lanes are closed for this generation —
  candidate_v2's head/tail namespace shaping failed its
  confirmation here, and the E1/E2 dev experiments
  ([record](completeness-e1-e2.md)) each added only +1 dev
  task against a +3 promotion bar. Reordering a top-20 that
  does not contain the gold tools cannot complete the task;
  getting more gold tools into the candidate pool is the
  remaining lever.
