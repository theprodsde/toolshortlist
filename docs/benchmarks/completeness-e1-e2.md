# Completeness E1/E2 — dev experiment record (lanes closed)

2027-01-01. Dev only (MCP-Atlas dev split, n=150). The frozen
test was not scored for any of this; no test labels, prompts,
or clause texts were read for tuning. Raw rows, folds, and
bootstrap: [results/dev-ablation-e1-e2.json](results/dev-ablation-e1-e2.json).

Verdict up front: **neither lane clears the +3-task promotion
bar, so E1 and E2 close for this candidate generation.** This
page is the experiment record. No completeness code is merged
as a router flag — the bar was not met, so there is nothing to
ship, default-off or otherwise. The staging implementation
(`completeness.py`, opt-in with alpha/beta=0 exactly
candidate_v2) stays out of tree; only this record and the raw
JSON land.

## Method

The dev pipeline was reimplemented fresh in staging from the
spec text and **reproduced both published dev numbers exactly**
before any ablation was believed:

- recommended: R@10 0.3785 / R@20 0.5176 / C@20 0.1200 (18/150)
- candidate_v2: R@10 0.3917 / R@20 0.5184 / C@20 0.1533 (23/150)

E1/E2 were then layered on candidate_v2 as opt-in tail
reshuffling (head-10 untouched, so R@10 = 0.3917 in every row;
tail namespace cap 5 kept). Five unit tests passed on the
staging implementation, including alpha/beta=0 reproducing
candidate_v2 exactly. Fold and bootstrap scheme identical to
the earlier c20 dev work. Promotion bar, fixed before the
sweep: **+3 complete tasks** over candidate_v2's 23/150.

- **E1 — coverage tail:** bonus for tail candidates whose
  clause coverage complements what the head already covers
  (strength alpha; variants: mean-normalised, saturation
  threshold, namespace novelty gamma).
- **E2 — typed dependency expansion:** bonus for tools whose
  input schema matches output properties of already-shortlisted
  tools (strength beta), from a typed producer→consumer graph
  built from the catalogue schemas.

## Results (dev, vs candidate_v2 23/150)

| Arm | R@20 | C@20 | Complete | Δ tasks | Fold Δ |
|---|---:|---:|---:|---:|---|
| E1 coverage alpha 0.05–0.3 | 0.518–0.520 | 0.1533 | 23 | +0 | all 0 |
| E1 coverage alpha 0.5 / 1.0 | 0.520 / 0.518 | 0.1600 | 24 | **+1** | [0,0,1,0,0] |
| E1 mean-norm alpha 3.0 | 0.520 | 0.1600 | 24 | +1 | [0,0,1,0,0] |
| E1 saturation thr 0.7 alpha 0.5–1.0 | 0.518–0.520 | 0.1600 | 24 | +1 | — |
| E1 + namespace novelty gamma 0.03 | 0.520–0.523 | 0.140–0.147 | 21–22 | −1/−2 | negative folds |
| E2 typed dep beta 0.01 | 0.5247 | 0.1600 | 24 | **+1** | [1,0,0,0,0] |
| E2 beta 0.02 / 0.03 / 0.05 | 0.511/0.498/0.480 | 0.153/0.147/0.133 | 23/22/20 | 0/−1/−3 | mixed/negative |
| E1 alpha 0.3 + E2 beta 0.01 (stacked) | 0.5264 | 0.1600 | 24 | +1 | [1,0,0,0,0] |

- **E1** reproduces the prior stacked signal exactly (+1 task,
  C@20 0.160) and no principled variant — mean-normalised,
  saturation-threshold, namespace novelty — beats it. Bootstrap
  ΔC@20 95% CI [0.000, +0.020], P(>0) 0.635: a signal, not a
  result. The +1 sits in a single fold.
- **E2**'s typed graph is real but sparse: 500 edges, only
  42/331 producers have usable `outputSchema` properties and
  57/331 consumers. Best beta 0.01 gives +1 task and action
  R@20 0.344 → 0.347; larger beta actively hurts (action R@20
  falls to 0.308 at beta 0.05). This is the third
  schema-expansion variant to fail the bar, after
  same-namespace, sibling, and shared-param expansion.
- **Stacked E1+E2 is still +1.** The two lanes are finding the
  same marginal task, not independent headroom.

## What this means

Promotion bar is +3; neither lane meets it, alone or stacked.
Per the wedge plan, E1 and E2 close for this candidate
generation — record and move on; do not keep sweeping
alpha/beta. Tail reshuffling has hit its ceiling at dev
C@20 ~0.16 (24/150): the completeness gap is the
deep-retrieval problem the diagnosis already named, with
73.7% of missing gold tools ranking below 50, where no tail
bonus over the current candidate pool can reach them.

Next real levers are deep retrieval, gated behind the
candidate_v2 frozen confirmation
([candidate-v2-preregistration.md](candidate-v2-preregistration.md)):

- **E3 — cross-encoder rerank** over a deeper candidate pool
  (needs the reranker download completed; cache still
  incomplete at record time).
- **E4 — multi-vector / late-interaction retrieval** so gold
  tools enter the pool in the first place.

No bar claim is made from these numbers: dev C@20 0.160 is a
+1-task wobble inside one fold, and `recommended()` is
unchanged.
