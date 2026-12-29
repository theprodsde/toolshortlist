# Cold candidate: R@10 bar crossed cold, completeness still below

Phase D cold headline was R@10 0.328 / C@20 0.071 against the
pre-declared bar R@10 ≥ 0.35, C@20 ≥ 0.15. This follow-up tuned
a candidate pipeline on MCP-Atlas **dev only** (150 tasks,
`scripts/analyze_cold_dev.py`, frozen test never scored during
tuning), implemented it as configurable package stages
(`ColdConfig`), and confirmed it **once** on the frozen test
split through the actual `Router`
(`scripts/run_cold_candidate.py`, which refuses to re-run).

## Result

| Arm | Dev R@10 | Dev C@20 | Test R@10 | Test R@20 | Test C@20 |
|---|---:|---:|---:|---:|---:|
| Frozen Phase D cold (Qwen clause-max + discovery) | 0.3457 | 0.0933 | 0.328 | 0.434 | 0.071 |
| Cold candidate (`ColdConfig.recommended`) | 0.3785 | 0.120 | **0.3746** | **0.5116** | **0.1057** |

Straight read: **the R@10 bar is crossed cold** (0.3746 ≥ 0.35,
no usage history), completeness improved by half again
(0.071 → 0.1057) but **C@20 ≥ 0.15 is still not met cold**.
Dev ΔR@10 +0.033, paired bootstrap 95% CI [+0.006, +0.059];
test ΔR@10 +0.047, ΔC@20 +0.035 vs frozen. Raw aggregates:
`data/mcpatlas_cold_candidate.json`.

## Pipeline (all stages configurable, zeroable)

1. Comma decomposition: split on sentence/semicolon/comma
   boundaries, clauses ≥ 4 words, cap 8 subqueries incl. the
   full prompt (was: sequencing conjunctions only, cap 6).
2. Clause-max Qwen3-Embedding-0.6B-Q cosine (unchanged).
3. `+ 0.03 * minmax(BM25 full prompt)` blend. Small: larger
   weights drag (BM25 fusion hurt Qwen in Phase D at RRF scale;
   at 0.03 it adds exact-token signal the embedder misses).
4. Additive entrypoint boosts for namespaces present in the
   blended top-40: discovery (list/browse) +0.10, search +0.05.
   Entrypoint kind is explicit `Tool.entrypoint_kind` metadata
   in the package; in this benchmark harness it is derived from
   tool names (`phasec.gold_type`), disclosed as in Phase D.
5. Greedy namespace-MMR over the top-20: penalty 0.01 per
   already-selected same-namespace tool beyond the first free
   one, so one namespace cannot fill the shortlist.

Caveats that travel with the number: action-tool recall fell on
dev (0.280 → 0.220) while discovery/search gold rose — part of
the gain is gold-mix, not uniform improvement. Completeness for
tasks spanning ≥3 namespaces remains near zero cold. Qwen
embedding latency is unchanged (~seconds/clause on this CPU VM;
serving optimisation is a separate lane). No history anywhere
in this arm; the history arm (0.511 / 0.326) remains opt-in and
separately caveated.

## Token budget, not tool count

The expand simulation (`docs/expand-simulation.md`) showed
token-budgeting beats count-budgeting by +6–7 completeness
points at matched token spend, and blind per-clause expansion
does not beat a budget-matched one-shot. Docs/examples now lead
with `token_budget`; `top_k` is a safety cap. Caveat: token
budgets admit many small tools (p90 45–64), which may cost
tool-choice accuracy in a real agent — unmeasured.

## Reproduce

```bash
python3 scripts/analyze_cold_dev.py --clause-variants  # dev tuning
python3 scripts/run_cold_candidate.py  # one test confirmation
```

Needs the Phase D embedding cache
(`~/workspace/.toolshortlist-phase-d-cache`) and fastembed for
any uncached clause texts. Dataset: MCP-Atlas CC BY 4.0,
schemas in gitignored `data/mcpatlas/`.
