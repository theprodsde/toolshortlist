# Completeness E3/E4 record — cross-encoder + multi-vector (dev only)

**Verdict: neither lane promotes.** Both seams ship as optional,
default-off code (`Router(reranker=...)`,
`Router(multi_vector_config=...)`); `recommended()` and every
published headline are unchanged. This page is the measured
record, losses first, so the lanes are not re-run on hope.

MCP-Atlas **dev only, n=150 tasks, 331 tools**. Frozen test was
never scored in either experiment. Baselines reproduced exactly
before any ablation was believed: `recommended()` R@10 0.3785 /
R@20 0.5176 / C@20 0.1200 (18/150 complete); `candidate_v2`
0.3917 / 0.5184 / 0.1533 (23/150; its frozen confirmation
already failed, see candidate-v2-confirmation.md).

Promotion bar, stated before measuring: dev C@20 improves by
**≥ +3 complete tasks** over candidate_v2, R@10 drop ≤ 0.01,
at most one negative fold (5 folds); E3 additionally had to
meet a millisecond-scale latency budget, E4 additionally had
to reduce the deep-miss rate (gold ranked > 100).

Raw results: `benchmarks/completeness_e34/results.json`.
The experiment scripts ran against the gitignored harvested
schemas and the local Phase D vector cache, so they are not
turnkey from a fresh clone (same limitation as the head-to-head
harness); the JSON records every grid row, fold delta and
latency sample summary needed to audit the verdict.

## E3 — cross-encoder rerank of top-50/100

Model: `Xenova/ms-marco-MiniLM-L-6-v2` via fastembed (ONNX,
87 MB, threads=2). Candidates: top-50/100 by cold entry score;
blend `final = entry + w * minmax(rerank)` for
w in {0.05, 0.1, 0.2, 0.3, 0.5, pure}; then candidate_v2 or
recommended selection. Doc text per tool: server, name,
description, parameter names (capped).

Sanity check failed first: raw rerank order R@10 **0.2365**
(top-50) / **0.1846** (top-100) vs entry order **0.3640**.
MS-MARCO passage relevance is a much worse tool ranker than
the embedding entry score.

Best row (depth 100, w=0.1, candidate_v2 selection):
R@10 0.3926, R@20 0.5305, C@20 0.1533 (**23/150, Δ0 tasks**),
folds [1, 1, 0, -1, -1] (two negative). R@20 gains ~+0.012 at
small w; completeness never moves. Every w ≥ 0.2 degrades
all metrics; pure rerank collapses to 2–8 complete.

Latency, rerank only, per task (n=150, shared 1.5-CPU VM;
p99.9 at n=150 is near-max, treat as unreliable):

| depth | p50 | p99 | mean |
|---|---:|---:|---:|
| 50 | 1,357 ms | 5,274 ms | 1,531 ms |
| 100 | 2,624 ms | 9,266 ms | 2,976 ms |

Seconds, not milliseconds — orders of magnitude over the
router's speed claim even allowing for the VM. The per-clause
arm was stopped at 21/150 tasks (~8 s/task, same sanity
failure, Δ0 on the subset) and is labelled partial in the
JSON. A larger reranker (bge-reranker-base, cache incomplete
locally) was not run: it could rank better, that remains
untested, but it cannot fix CPU latency. Deep misses are
untouched by construction: 148/617 gold tools sit beyond
entry top-100 and can never enter via rerank.

**E3 fails the bar on completeness, folds and latency. Lane
closed as measured** for off-the-shelf MS-MARCO rerankers on
CPU. The seam remains for callers with a domain-tuned
reranker or GPU serving, with the trace recording use,
candidate count and fallback.

## E4 — multi-vector tool representation

Qwen3-Embedding-0.6B-Q field vectors for name / description /
params (993 texts; 13/331 tools have no description and
70/331 no parameters, those fields fall back to the name),
combined per clause by max / mean / weighted mean, plus
index+field blends, then the identical cold pipeline
(clause-max, BM25 blend, entrypoint boost, selection).

Every multi-vector combination is worse than the single
index vector on every headline metric under both selections.
Best non-baseline (index + max(fields), α=0.5 on fields,
candidate_v2 selection): R@10 0.3382, R@20 0.4919,
C@20 0.1333 (**20/150, Δ-3 tasks**), folds
[1, 0, -1, -1, -2], deep-miss rate **0.2885 vs baseline
0.2399** — rises instead of falling. Field-max alone:
15/150. Best single field (description): R@10 0.3060 vs
index 0.3917. Even α=0.25 (mostly index) loses 5 tasks, so
weight tuning inside this family is not promising: the
concatenated index text already carries name + description +
params + alias, and coarse field splitting dilutes it.

Cost, for the record: index size multiplies by field count
(331 tools × 1024 dims float32 = 1.356 MB per field set;
fields+index 5.423 MB), query scoring ~1.4–2.4× at this
catalogue size. Cost was not the blocker; quality was.

**E4 fails all four promotion conditions. Lane closed as
measured.** `MultiVectorConfig` remains available for
catalogues whose fields are cleaner than MCP-Atlas schemas,
default off, with `embedding_fields` recorded in the trace.

## What this means for v3

E1/E2 (+1 task each), E3 (Δ0, seconds) and E4 (Δ-3) are all
closed. No stacked candidate reaches the v3 dev bar
(C@20 ≥ 0.20, 30/150) from these lanes; the best dev config
remains candidate_v2 at 23/150, already failed on frozen
test. Remaining completeness ideas need a different mechanism
(learned ranker on public train data, query-side expansion,
or a fresh corpus), not more reordering of the same scores.
Kill criteria unchanged (K4 2027-02-14).
