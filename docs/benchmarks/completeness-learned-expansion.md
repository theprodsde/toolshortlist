# Completeness fix lanes: learned ranker, query expansion, co-occurrence tail

MCP-Atlas **dev only, n=150 tasks, 331 tools, 617 gold
instances**. Frozen test never scored in any lane below. No LLM
in any decision path, no hand-made word lists. Baselines
reproduced exactly in every lane before any ablation was
believed: `recommended()` R@10 0.3785 / R@20 0.5176 / C@20
18/150 complete; `candidate_v2` 0.3917 / 0.5184 / 23/150.
C@20 = tasks with **all** gold tools in the top-20. Promotion
bar vs candidate_v2: C@20 ≥ 26/150 (+3 tasks), R@10 drop
≤ 0.01, at most 1 of 5 folds negative (Random(0) shuffle,
fold = order[i::5]).

Diagnosis being fixed: 148/617 gold instances rank below 100 by
entry score (deep misses); 127/150 tasks incomplete under
candidate_v2, missing-gold median rank 91, 63% of missing gold
namespaces absent from the top-20 entirely. Selection tuning is
exhausted (136 grid cells over entrypoint boost, namespace cap
× MMR λ, per-clause quota, type quota: nothing above baseline
except one bar-breaking +1). The fix has to move retrieval
scores or use history, not reshuffle the tail.

## 1. Learned linear ranker — closest cold lane, fails deployable bar by 1 task

Pointwise logistic and pairwise RankNet-style linear models
over router signals (entry, clause sims, BM25, per-field
name/description/params sims, entrypoint kind, namespace shape,
schema shape, rank transforms, clause coverage), z-blended with
the entry score. Primary evidence is **nested** selection:
config (model, feature set, λ, blend) chosen by inner 4-fold CV
on train folds only, scored out-of-fold.

| config | R@10 | R@20 | C@20 | deep >100 | fold Δ |
|---|---:|---:|---:|---:|---|
| candidate_v2 | 0.3917 | 0.5184 | 23/150 | 148 | — |
| learned, nested CV (full features incl. cross-encoder) | 0.4006 | 0.5510 | 26/150 | 68 | [1,3,-1,0,0] |
| learned, nested CV deployable (no cross-encoder) | 0.3824 | 0.5482 | 25/150 | 71 | [1,2,-1,0,0] |
| learned, best outer-OOF grid cell (sensitivity, peeking) | 0.3863 | 0.5509 | 27/150 | 84 | [1,2,0,0,1] |
| learned, core features only (no field, no rerank), nested | 0.3773 | 0.5326 | 23/150 | 91 | [1,0,0,-1,0] |

Reading: the learned reweighting is the closest cold lane yet
and deep misses halve (148 → 68-71) — it moves retrieval, not
just the tail. But the honest deployable estimate is 25/150,
one task short of the bar: the 26/150 nested run chose the
cross-encoder feature in 3 of 5 folds, and that pass costs
~4.14 s/task, failing the latency leg. The best deployable
grid cell (27/150) is a hypothesis to pre-register, not
evidence — inner CV never selected it. Two caveats are load-bearing.
First, per-field similarities are part of the win: without
them (core subset) nested CV gains nothing, so the shipped
hook embeds name/description/params fields additionally when a
model asks for them. Second, this is dev-trained/dev-selected
evidence: weights are **not bundled**, callers train on their
own labelled tasks with `train_pointwise` / `train_pairwise`
and validate out-of-fold; a frozen-test claim would need a
pre-registered confirmation with a model trained without test
labels, which has not been run. Feature build + linear score
latency p50 9.6 ms / p99 18.9 ms per task (n=150, cached
embeddings, shared VM; embedding inference excluded).

Code: `toolshortlist.learned` (`LinearRanker`,
`CORE_FEATURES` / `FIELD_FEATURES`, training utilities,
z-blend), router hook `learned_ranker=` (requires
`cold_config`; default off, blend 0 = entry exactly).

## 2. Query expansion (PRF / RM3) + ensemble — does not promote

Pseudo-relevance feedback (Rocchio toward top-k entry tools,
48 configs), RM3 lexical expansion, and Qwen+bge-base ensemble
fusion, all rebuilt through the full cold pipeline:

| config | R@10 | R@20 | C@20 | deep >100 |
|---|---:|---:|---:|---:|
| candidate_v2 | 0.3917 | 0.5184 | 23/150 | 148 |
| best PRF (excl. entrypoints, k=5, α=0.2) | 0.3840 | 0.5215 | 24/150 | 154 |
| best PRF + RM3 (post-hoc stack) | 0.3818 | 0.5243 | 24/150 | 151 |
| RM3 at pipeline blend 0.03 (all configs) | ~0.388 | ~0.517 | 23/150 | ~147 |
| best ensemble (RRF, w_bge=0.25) | 0.3896 | 0.5140 | 18/150 | 141 |
| bge-base alone | 0.2832 | 0.3844 | 9/150 | 234 |

Feedback reinforces the head and drifts with weight; the
deep-miss tools are dissimilar to the head by construction.
Ensemble with the weaker model monotonically destroys
completeness. The seams ship opt-in default-off
(`QueryExpansionConfig`, `toolshortlist.expansion`) because the
mechanism is cheap (~4 ms/task) and sound for other
catalogues, not because dev promotes it here. Do not spend
frozen-test budget on these configs.

## 3. Usage-history co-occurrence tail — large lever, proxy evidence

Tail candidates boosted by smoothed conditional
`P(candidate | head pick)` (max over MMR head seeds), built
from train-fold gold only in honest 5-fold CV — a proxy for
real usage episodes:

| config | R@20 | C@20 | fold Δ |
|---|---:|---:|---|
| candidate_v2 | 0.5184 | 23/150 | — |
| co-occurrence β=0.2, smoothing 5 | 0.5895 | 31/150 | [2,1,2,1,2] |
| co-occurrence β=0.4, smoothing 5 | 0.6480 | 41/150 | [4,3,4,3,4] |
| co-occurrence β=0.8, smoothing 5 | 0.6702 | 44/150 | [5,4,3,4,5] |
| popularity prior only, β=2.0 (control) | 0.6435 | 34/150 | [3,3,3,1,1] |
| PMI variant | ~0.42-0.45 | 10-14/150 | negative |

R@10 untouched (tail-only). Caveats: roughly half the gain is
popularity (gold is a small reused subset, ~80/331 tools ever
in train gold), dev templates repeat (mean max gold-set
Jaccard vs train 0.597), and production history comes from the
router's own past selections (feedback-loop and cold-start
risks). Read as: **history mode is the largest lever, opt-in
and never blended into cold numbers**. Code:
`CooccurrenceTailConfig` + `UsageHistory.from_episodes`
(requires history and an MMR head; no history = exact
fallback to the unboosted tail).

## What this does not fix

Cold completeness is still 25/150 (16.7%) deployable on dev, and
candidate_v2's frozen confirmation already failed (39/350).
Nothing here changes `recommended()` or any headline. The
remaining cold gap needs a better retriever (trained embedding
/ larger model / fresh corpus), not another reshuffle; the
history lever needs real usage logs to validate. Kill criteria
in `docs/background.md` are unchanged.
