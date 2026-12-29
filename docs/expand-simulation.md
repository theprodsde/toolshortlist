# Expand simulation: does iterative per-clause expansion beat one-shot?

Cold one-shot completeness@20 is 0.071 (Phase D, bar 0.15), and the
product answer has been "expand iteratively per subtask". This
simulation tests that claim in the only form measurable without an
LLM in the loop: a blind agent that starts from the initial top-10
and repeatedly asks `Router.expand` for more tools per clause.

**Answer, straight: blind per-clause expansion does not beat a
budget-matched one-shot shortlist on completeness.** It raises
recall (+2 points at 30 tools, CI excludes 0) but completeness is
slightly *worse* at every cap ≥30 (within noise). What does win,
clearly, is budgeting by schema tokens instead of tool count.
Expand's remaining value is the part this simulation cannot see:
an agent that reformulates the subtask query from execution
feedback and stops when the subtask is done.

## Setup

- MCP-Atlas, 331 tools, frozen split: dev 150 (tuning), test 350
  (reported once, frozen config). Mean 4.11 gold tools/task,
  mean 2.74 clauses/task on test. No gold tool missing from pool.
- Scores: cached Phase D embeddings, Qwen3-Embedding-0.6B-Q,
  clause-max + discovery-entrypoint boost (+0.10, top-20
  namespaces). No usage history, no LLM. Sanity: the one-shot arm
  reproduces Phase D exactly (test R@10 0.328, C@20 0.071).
- Initial load top-10 for every expand arm. Expand rounds are
  round-robin: one next unseen tool per subtask per round, from
  that subtask's own ranking, loaded ids excluded — `Router.expand`
  semantics. Batch size per clause changes only round count, not
  the final set, so it is reported as rounds, not tuned.
- Dev tuning (completeness@30): subtasks = full prompt + clauses
  (0.140) beat clauses-only (0.133); per-clause discovery boost on
  (0.140) beat off (0.120). Frozen: both. On dev, expand@30 tied
  one-shot@30 on completeness (0.140 vs 0.140, recall 0.513 vs
  0.495) — dev did not predict the small test completeness loss.
- Tokens: package estimator `ceil(bytes/4)` over name+description+
  schema, what `Router` budgets with. Flat catalogue = 82,311.
  Schema sizes vary enough that mean ≫ median (one-shot@30 mean
  9,651 vs p50 6,802), which drives the token-budget result below.
- Cumulative tokens = sum of loaded-set tokens over init + each
  expand round, i.e. schema-token-turns *if* each expand round is
  its own API turn resending all schemas and one-shot executes in
  one turn. That is an upper-bound accounting against expand: a
  real one-shot agent also resends its set every execution turn,
  and expand requests can piggyback on those turns. Final-set
  tokens are the lower-bound accounting. Truth is between.

## Budget-matched, count caps (test)

| Cap | One-shot C | Expand C | ΔC 95% CI | One-shot R | Expand R | ΔR 95% CI | Expand final tok | Expand cumul. tok | Rounds |
|---:|---:|---:|---|---:|---:|---|---:|---:|---:|
| 20 | 0.071 | 0.074 | [−0.017, +0.020] | 0.434 | 0.444 | [−0.006, +0.026] | 5,924 | 23,007 | 4.0 |
| 30 | 0.131 | 0.117 | [−0.037, +0.009] | 0.509 | 0.529 | [+0.003, +0.039] | 9,202 | 52,573 | 7.5 |
| 40 | 0.174 | 0.160 | [−0.040, +0.011] | 0.556 | 0.578 | [+0.004, +0.040] | 12,381 | 94,978 | 11.1 |
| 60 | 0.283 | 0.271 | [−0.040, +0.020] | 0.645 | 0.660 | [−0.005, +0.034] | 18,308 | 215,519 | 18.6 |
| 100 | 0.466 | 0.446 | — | 0.774 | 0.774 | — | 28,668 | 568,322 | 33.1 |

Paired bootstrap CIs (2,000 resamples). Expand-global (next tools
from the clause-max ranking) is identical to one-shot by
construction — asserted in the script — so per-clause allocation
is the only thing being tested here, and it trades completeness
for recall: quota diversification surfaces more gold per task but
spends slots that clause-max would give to the last hard tool.
Stratified at cap 30: recall gains concentrate in many-gold tasks
(≥6 gold: R 0.428 vs 0.373, n=32) while completeness losses
concentrate in few-gold tasks (≤3 gold: C 0.185 vs 0.219, n=119).

The 0.15 completeness bar, by cap (step-5 curve): one-shot crosses
at cap 35 (0.154, ~11k tokens); expand crosses at cap 40 (0.160;
0.143 at 35). Neither is a shortlist an agent would call small —
cold completeness remains expensive however it is allocated.

## Budget-matched, token caps (test) — the actual lever

Token caps frozen from dev one-shot mean spend (5,691 ≈ @20,
9,020 ≈ @30). One-shot token-cap uses `Router` budget semantics
(skip tools that don't fit, keep smaller ones that do); expand
token-cap stops a subtask when its next tool doesn't fit.

| Arm | Complete | Recall | Tools (mean/p90) | Final tokens |
|---|---:|---:|---:|---:|
| One-shot count@20 | 0.071 | 0.434 | 20 / 20 | 6,285 |
| Expand count@20 | 0.074 | 0.444 | 20 / 20 | 5,924 |
| **One-shot token-cap 5,691** | **0.129** | 0.471 | 27.5 / 45 | 5,678 |
| Expand token-cap 5,691 | 0.120 | 0.478 | 26.4 / 43 | 5,923 |
| One-shot count@30 | 0.131 | 0.509 | 30 / 30 | 9,651 |
| Expand count@30 | 0.117 | 0.529 | 30 / 30 | 9,202 |
| **One-shot token-cap 9,020** | **0.206** | 0.531 | 40.3 / 64 | 9,007 |
| Expand token-cap 9,020 | 0.171 | 0.537 | 38.9 / 61 | 9,023 |

At the same token spend, token-budgeting beats count-budgeting by
+6 to +7 completeness points, and one-shot token-cap beats expand
token-cap. Cheap schemas are nearly free slots; a count cap wastes
the budget on whichever expensive tools rank first. **Product
implication: default the budget in tokens, not top_k** — the API
already supports it (`token_budget`), the docs/examples lead with
`top_k`. Note the p90 tool counts (45–64): token budgets admit
many small tools, which may cost tool-choice accuracy in a real
agent — unmeasured here, and the honest caveat on this lever.

## Stopping rules (test)

Score-floor: a subtask stops asking when its next candidate's
boosted cosine < τ. τ tuned on dev under mean-tools budgets
(τ=0.70 → dev 16.9 tools; τ=0.65 → dev 29.9 tools; the dev curve
is steep — τ=0.60 still loads 47 tools).

| Arm | Complete | Recall | Tools mean/p50/p90 | Final tok | Cumul. tok |
|---|---:|---:|---:|---:|---:|
| Expand τ=0.70 (budget ~20) | 0.077 | 0.397 | 17.0 / 11 / 31 | 4,346 | 25,550 |
| Expand τ=0.65 (budget ~30) | 0.129 | 0.507 | 30.7 / 28 / 60 | 8,651 | 95,385 |
| Oracle-stop cap 30 | 0.117 | 0.529 | 28.5 / 30 / 30 | 8,866 | 49,573 |
| Oracle-stop cap 60 | 0.271 | 0.660 | 52.8 / 60 / 60 | 16,553 | 184,476 |
| Oracle-stop cap 100 | 0.446 | 0.774 | 78.2 / 100 / 100 | 23,184 | 415,150 |

τ=0.70 is a real frontier point: completeness 0.077 at 4,346 final
tokens vs one-shot@20's 0.071 at 6,285 — most tasks stop early,
spend concentrates where scores stay high. Recall is lower
(0.397), so it is an efficiency point, not a quality win. τ=0.65
roughly matches one-shot@30 completeness (0.129 vs 0.131) at fewer
final tokens (8,651 vs 9,651) but with p90 = 60 tools: variance is
the price.

Oracle-stop (gold used only to stop, never to select — an upper
bound, not a policy) saves little overall because most tasks never
complete: cap 60 saves 60 → 52.8 mean tools. Conditional on
completing by cap 60 (95/350 tasks), the needed exposure was mean
33.4 tools / 9,764 tokens / 8.6 rounds — even successful tasks
need far more than the initial 10 under blind expansion.

## Round trajectory (test, expand cap 60)

| Stage | Tools | Complete | Recall | Final tok | Cumul. tok |
|---:|---:|---:|---:|---:|---:|
| init | 10.0 | 0.037 | 0.328 | 2,931 | 2,931 |
| +2 rounds | 17.2 | 0.071 | 0.418 | 5,009 | 11,882 |
| +4 rounds | 24.4 | 0.089 | 0.485 | 7,320 | 25,366 |
| +6 rounds | 31.7 | 0.120 | 0.526 | 9,683 | 43,508 |
| +8 rounds | 38.9 | 0.157 | 0.565 | 12,038 | 66,414 |
| +12 rounds | 49.2 | 0.217 | 0.608 | 15,176 | 111,486 |

## What this does and does not establish

Established, cold/no-history/no-LLM, on MCP-Atlas:

1. Blind per-clause quota expansion ≈ one-shot at matched count,
   recall up, completeness flat-to-down. "Expand iteratively" is
   not, by itself, a completeness fix.
2. Token-budgeting is a bigger lever than allocation strategy:
   +6–7 completeness points at matched token spend.
3. A score-floor stop buys a genuine efficiency frontier point
   (τ≈0.70); a perfect stopper would not rescue completeness,
   because the tools simply are not ranked high enough.

Not modelled, and where expand could still win in production: the
agent reformulating the subtask query after seeing results (new
vocabulary from tool outputs — the discovery-tool hole), stopping
from execution success rather than score, and unloading finished
subtasks' tools. Those need an agent-in-loop harness with a real
model, which would put an LLM in the loop by design; this
simulation deliberately does not.

Reproduce: `scripts/simulate_expand.py` (cached Phase D
embeddings only, fails loud if absent; ~15 s). Raw aggregates:
`data/mcpatlas_expand_sim.json`.
