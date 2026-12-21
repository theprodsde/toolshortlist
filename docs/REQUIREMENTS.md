# Requirements — toolshortlist

Status: **requirements phase. No code yet.** This document is the founding
spec; implementation starts only after it is reviewed and accepted.
Version: 0.1 · Date: 2026-12-20 · Owner: Karan Gehlod (TheProdSDE)

---

## 1. Problem statement

An agent with 400–500 tools cannot put every tool schema in context on
every turn:

- **Token cost.** At ~150–300 tokens per tool schema (name, description,
  parameters), 500 tools = 75k–150k tokens before the user says anything.
  Paid on every turn, mostly for tools that will not be used.
- **Selection quality.** Large flat tool lists degrade model tool choice:
  near-duplicate tools, similar names, and long descriptions compete, and
  the model picks a plausible-but-wrong tool more often.
- **Latency and cost compound** with every agent step, not once per task.

The question is not "can the model pick a tool" — it is:

> Given a catalog of 400–500 tools and a user query, how do we load only
> the small subset that could plausibly serve the query, prove the right
> tool was in that subset, and measure what we saved and what we lost?

### Origin

This problem came up repeatedly in interviews (2–3 times): *"You have
400–500 tools defined in an agent. How does the agent select the right
tool correctly, without using too many tokens — and how do you validate
that the selection is correct?"* The approach below is the answer,
turned into a measurable system instead of an interview claim.

## 2. Proposed approach (summary)

**Hierarchical routing with progressive disclosure:**

1. Tools are registered in a **catalog**, each belonging to one primary
   **namespace** (e.g. `payments`, `comms`, `crm`, `infra`) and carrying
   **tags** (capability keywords, aliases, verbs).
2. A **router** scores namespaces/tags against the query and selects the
   top-k namespaces (k small, typically 1–3).
3. Only tools from the selected namespaces are **loaded** into the
   model's context (progressive disclosure — the "skill" is loaded only
   when the query needs it).
4. The model selects the tool within the loaded subset as usual.
5. **Fallback/escape:** if routing confidence is low, or the model finds
   no suitable tool, the system expands (more namespaces, then flat
   search) rather than failing silently.
6. Every routing decision is **logged with scores and reasons**, and an
   offline evaluation harness measures router recall, end-to-end
   selection accuracy, tokens, and latency against a flat baseline.

Validation is a first-class requirement, not an afterthought: router
Recall@k is the ceiling on end-to-end accuracy, so it is measured
separately and reported honestly (see §7).

## 3. Goals and non-goals

### Goals

- G1. Cut per-turn tool-schema tokens by ≥80% vs flat loading at 500
  tools, measured, not estimated.
- G2. Keep end-to-end tool-selection accuracy within a measured,
  reported margin of the flat baseline (target: ≤2 points lower, or
  better; the number is published either way).
- G3. Router Recall@k (correct tool inside loaded subset) measured
  independently, per strategy, per namespace.
- G4. Deterministic, offline-capable routing strategies available
  (tag-score/BM25) with no LLM call required; embedding and LLM-router
  strategies pluggable for comparison.
- G5. Multi-namespace tasks and mid-task expansion handled explicitly,
  not by accident.
- G6. Every decision explainable: scores, matched tags, chosen
  namespaces, fallback taken — in a trace a human can audit.

### Non-goals

- NG1. Executing tools / being an agent framework. This layer selects
  and loads tools; execution stays with the host agent.
- NG2. Replacing MCP or any tool protocol. Catalogs are imported from
  MCP `tools/list`, OpenAI/Anthropic function formats, or plain JSON.
- NG3. Training/fine-tuning models. Strategies are retrieval and
  routing, evaluated as-is.
- NG4. A hosted service. Library + CLI + eval harness, self-hosted.
- NG5. Guaranteeing correctness. We measure and bound error; the
  fallback path exists because routing *will* sometimes be wrong.

## 4. Personas and use cases

- **Agent platform engineer** with 400+ MCP tools across teams; context
  budget and wrong-tool incidents are their pain. Needs: drop-in router,
  token/accuracy report to justify adoption.
- **Interview candidate / staff engineer** who must explain tool
  selection with numbers, not hand-waving. Needs: reproducible benchmark.
- **Tool catalog owner** (many teams publishing tools into one agent).
  Needs: taxonomy governance — namespace/tag quality checks, overlap and
  near-duplicate detection.
- **Evaluator/researcher** comparing routing strategies fairly. Needs:
  labelled dataset, fixed protocol, raw per-query outputs.

Use cases: UC1 single-tool query; UC2 multi-tool/multi-namespace task
("refund the order and email the customer"); UC3 ambiguous query
("cancel it" — subscription? order? meeting?); UC4 no-tool query
(general question; router must load nothing / abstain); UC5 mid-task
expansion (step 2 needs a namespace not loaded at step 1); UC6 catalog
change (tool added/renamed/retagged; routing must not silently rot).

## 5. Functional requirements

Each requirement has acceptance criteria in Given/When/Then form.
IDs are stable; tests and issues reference them.

### FR-1 Tool registry / catalog
Register tools with: name, description, input schema, namespace
(primary, required), tags (≥1), optional aliases/examples, version.
Importers for MCP `tools/list`, OpenAI functions, Anthropic tools, JSON.
- Given a catalog file with 500 tools, when imported, then all tools are
  registered with namespace+tags, and import errors name the offending
  tool and field (no silent drops).
- Given a tool with no namespace or no tags, when registered, then it is
  rejected or quarantined with a named reason — never silently routed.

### FR-2 Namespace/tag taxonomy
Namespaces form a flat or two-level hierarchy; tags are free-form but
validated (normalised case, no duplicates). Taxonomy lint: orphan tags,
namespaces with 1 tool, near-duplicate tool names/descriptions across
namespaces, tools whose tags match another namespace better than their own.
- Given a catalog with two near-identical tools in different namespaces,
  when lint runs, then both are reported as an overlap risk with scores.

### FR-3 Router strategies (pluggable, comparable)
At minimum: (a) **tag-score** (BM25/keyword over tags, aliases,
description), (b) **embedding** retrieval over tool/namespace text,
(c) **hybrid** (tag + embedding, weighted), (d) **LLM-router** (small
model classifies namespace; cost/latency counted). Same interface, same
eval protocol for all.
- Given the same catalog and query set, when each strategy runs, then
  each returns ranked namespaces with scores and reasons in the same
  trace format.

### FR-4 Top-k namespace loading under token budget
Router returns top-k namespaces; loader emits only their tool schemas,
respecting a configurable token budget (counted with a real tokenizer,
not character heuristics). Pinned/always-on tools supported, counted
against budget.
- Given 500 tools and budget 4,000 tokens, when a query routes to
  `payments`, then loaded schema tokens ≤ budget and the trace lists
  exactly which tools were loaded and their token counts.

### FR-5 Fallback and escape
Low routing confidence (top score below threshold, or top-2 margin too
small) expands k; model signalling "no suitable tool" triggers
expansion, then flat search over the full catalog. Every expansion is
logged with its trigger.
- Given an ambiguous query with near-equal namespace scores, when routed,
  then both namespaces load (or fallback fires) and the trace says why.
- Given a query needing a tool outside loaded namespaces, when the model
  reports no fit, then the system expands instead of forcing a wrong tool.

### FR-6 Multi-namespace tasks
A query may route to the union of top-k namespaces; per-step re-routing
is supported so step 2 can load namespaces step 1 did not need
(mid-task expansion, UC5), with already-loaded tools retained or evicted
by explicit policy.
- Given "refund and email the customer", when routed, then both
  `payments` and `comms` tools are available in the loaded subset.

### FR-7 Abstention / no-tool queries
Queries needing no tool load nothing (or pinned only) above a confidence
bar; abstention is a measured outcome, not a failure hidden in accuracy.
- Given a general-knowledge question, when routed, then no namespace is
  loaded and the trace records an abstention with scores.

### FR-8 Decision trace / audit
Per query: query, strategy, namespace scores, matched tags/terms,
loaded tools + tokens, fallback/expansion events, final selected tool
(if known), latency per stage. JSON, schema-versioned.
- Given any routing decision, when inspected, then a human can answer
  "why was this subset loaded, and what was excluded" from the trace alone.

### FR-9 Evaluation harness
Labelled dataset runner (see §7), flat-baseline comparison, per-strategy
and per-namespace breakdowns, raw per-query outputs published with the
report. Negative control: a deliberately broken router (random
namespaces) must score near chance — if it doesn't, the harness is wrong
and results are invalid. (Same discipline as agent-memory-sdk.)
- Given the random-router control, when evaluated, then Recall@k ≈ k/N
  namespaces; any materially higher score invalidates the run.

### FR-10 CLI and library API
Library first (embed in an agent loop), CLI for catalog lint, route
one query with trace, and run eval. No network required for tag-score
strategy; embedding/LLM strategies declare their external dependency.

## 6. Non-functional requirements

- NFR-1 **Token budget:** hard cap enforced by loader; overflow policy
  explicit (truncate lowest-scored namespace, never silently exceed).
- NFR-2 **Latency:** tag-score routing p95 < 10 ms at 500 tools on a
  laptop CPU; embedding/LLM strategies report their added latency.
- NFR-3 **Determinism:** same catalog + query + strategy config ⇒ same
  routing decision (seeded/tie-broken deterministically). LLM-router is
  exempt but labelled non-deterministic in traces.
- NFR-4 **No silent failure:** unknown namespace, empty catalog,
  malformed schema, embedding service down — each fails loudly or falls
  back to a declared strategy with the fallback in the trace. A
  non-critical failure quarantines only its dependents (house principle).
- NFR-5 **Catalog scale:** design point 500 tools / ~25 namespaces;
  must not fall over at 5,000 (index, don't scan-and-hope).
- NFR-6 **Privacy:** queries may contain user data; default strategies
  run locally; any strategy sending query text externally is opt-in and
  labelled.
- NFR-7 **Quality bar:** code follows codingharnes-kg rules (TDD,
  boundary error handling, logging, SOLID); no quality claim without
  the eval numbers to back it.

## 7. Validation and evaluation requirements

This section is the point of the project. Claims without these numbers
do not ship.

- **Dataset:** labelled query→tool(s) set over a realistic 400–500 tool
  catalog (synthetic-but-plausible namespaces: payments, comms, crm,
  calendar, infra, docs, analytics, support…). Each query labelled with
  correct tool(s) and namespace(s). Splits: dev (tuning) / held-out
  (reported). Paraphrase variants per intent; adversarial cases:
  ambiguous verbs, entity-only queries, multi-namespace, no-tool,
  near-duplicate tools, renamed-tool aliases.
- **Metrics, always reported together (no single aggregate score):**
  - Router **Recall@k** — correct tool inside loaded subset (the ceiling).
  - **Selection accuracy** — model picks correct tool from loaded subset.
  - **End-to-end accuracy** — correct tool actually chosen overall.
  - **Tokens:** loaded schema tokens per query (mean/p95), vs flat.
  - **Latency:** routing ms (mean/p95) per strategy.
  - **Fallback rate** and accuracy after fallback.
  - **Abstention precision/recall** on no-tool queries.
  - Per-namespace breakdown; worst namespaces named, not averaged away.
- **Baseline:** flat loading (all 500 schemas) with the same model and
  queries. Routed strategies must beat it on tokens and be compared
  honestly on accuracy — including where flat wins.
- **Protocol:** fixed dataset version + hash, fixed model/version,
  raw per-query outputs, command lines, and failures published with
  every report. Negative control (FR-9) gates validity.
- **Hard slice (added 2026-12-21):** because template queries leak
  tool-name words to lexical routers (BM25 Recall@10 1.000 on dev),
  strategy comparisons must also run on the hard slice
  (`docs/hard-slice.md`): no-name-word, synonym-shift,
  near-duplicate, and ambiguous/abstain queries, dev/held-out split,
  held-out never tuned against. Dev-only numbers are not evidence.
- **Acceptance bar for MVP claim:** ≥80% token reduction with
  end-to-end accuracy within 2 points of flat on held-out set — or the
  report says plainly that the bar was missed and why.

## 8. Risks

- R1 **Routing cascade:** wrong namespace ⇒ correct tool unloaded ⇒
  unrecoverable without fallback. Mitigation: top-k union, confidence
  thresholds, escape path (FR-5); Recall@k measured as the ceiling.
- R2 **Taxonomy drift:** tools added/retagged over time; tags rot;
  routing quality decays silently. Mitigation: lint (FR-2), eval in CI
  on catalog change, per-namespace recall alarms.
- R3 **Tool overlap / near-duplicates:** two tools do almost the same
  thing in different namespaces; even flat selection is ambiguous.
  Mitigation: overlap detection, dataset includes these cases, accuracy
  reported with overlap cases separated.
- R4 **Paraphrase gap:** tag scoring misses "cancel my subscription"
  vs `billing.terminate`. Mitigation: aliases/examples in registry,
  hybrid embedding strategy, paraphrase-heavy dataset.
- R5 **Multi-step tasks:** namespace needed later wasn't loaded.
  Mitigation: per-step re-routing + expansion (FR-6).
- R6 **Benchmark gaming:** tuning to the synthetic catalog. Mitigation:
  held-out split, adversarial cases, negative control, publish raw
  outputs; invite external catalogs.
- R7 **Prior art / duplication:** tool-retrieval and MCP routers exist
  (BM25/embedding tool routers, progressive disclosure in skills).
  Differentiation must be the measured validation protocol +
  namespace-first hierarchy + fallback semantics — stated honestly,
  not "first ever" claims.

## 9. Open questions

- OQ1. Namespace granularity: ~10 broad vs ~25 narrow at 500 tools?
  (Eval should answer with Recall@k vs tokens curves.)
- OQ2. Who authors tags — tool owners, auto-generated from schema/
  description, or both with lint? Auto-tagging quality bar?
- OQ3. Confidence threshold calibration: fixed, per-namespace, or
  learned from dev split?
- OQ4. Model-in-the-loop selection eval: which model(s), and how to
  keep eval cost sane while staying credible?
- OQ5. Should the router also rank tools *within* loaded namespaces
  (shortlist), or is namespace loading enough?
- OQ6. Real catalog source: build synthetic, adapt public MCP catalogs,
  or both (synthetic for control, public for realism)? Source
  inventory in `phase1-source-inventory.md` recommends hybrid
  (synthetic 500 + GitHub MCP 92 real slice, multi-vendor in E6);
  **Decided 2026-12-20 (M0 approved): hybrid** — see `dataset.md`.

## 10. Out of scope for MVP

Tool execution, auth/permissions per tool, billing/metering, hosted
routing service, fine-tuned router models, UI dashboard (CLI + JSON
traces first; a report view may follow once numbers exist).


## 11. Refined design (2026-12-20, pre-repo review)

Agreed direction after design review; these refine §2/§5 and take
precedence where they differ.

### 11.1 Recipes library (FR-11)
Known task patterns ("all open PRs in my repo") map deterministically
to required namespace paths/tools. Recipe hit = known-correct subset,
no screening guess. Recipes are versioned, tested like code, and
recipe-hit rate is a reported metric. Screening handles non-recipe
queries. Acceptance: given a recipe-matched query, when routed, then
the recipe's subset loads with a `recipe:<id>` trace reason and zero
screening tokens spent.

### 11.2 Compact capability index (FR-12)
Screening input is a capability index — node name, one-line summary,
tag keywords, child/tool counts — never full schemas or full tag
lists. Budget: root index ≤ ~500 tokens at 25 namespaces; each tree
level ≤ ~250 tokens. Acceptance: given 500 tools, when screening
runs, then screening tokens are measured and within budget, reported
separately from loaded-schema tokens.

### 11.3 Recursive namespace tree + graph overlay (FR-13)
Namespaces form a tree; a node may hold 100+ tools via children.
Screening descends level by level and stops descending when a node
holds ≤15 tools (further screening costs more than it saves) or the
token budget is met; the leaf subset loads. Tools have one primary
home (tree path) plus optional tag/graph cross-links for secondary
homes; both paths' recall measured separately, graph overlay kept
only if it measurably improves recall. Acceptance: given
`github` with 100 tools across 5 children, when routed to
`github.pull_requests`, then only that leaf's schemas load and the
trace shows every level's scores.

### 11.4 Confidence, margin, escape, abstention (refines FR-5/FR-7)
Router returns score + margin over runner-up at each level. High
confidence+margin: descend/load one branch. Low margin: load top-2/3
branches. Agent may call `request_more_tools(query)` at any point to
expand sideways/upward mid-task. No branch above threshold: abstain
with reasons. Every outcome traced. Acceptance: given a wrong first
screen, when the agent requests more tools, then expansion recovers
the correct tool and the trace attributes the failure to the level
where screening went wrong.

### 11.5 Stage-wise validation (refines §7)
Recall@k measured per tree level (where in the tree is the tool
lost?), plus recipe-hit rate, screening tokens, loaded tokens,
selection accuracy, end-to-end accuracy, fallback/escape rate,
abstention precision/recall — reported together, no aggregate score.
Dataset: labelled queries per tool with adversarial paraphrases,
multi-tool and no-tool cases; dev/held-out split, held-out never
used for tuning taxonomy, thresholds, or recipes. Catalogue source
was **decided 2026-12-20 (M0 approved): hybrid** (see `phase1-source-inventory.md`):
this section originally said real MCP tool lists combined to
400–500 tools, while §7/ROADMAP say synthetic-first with real MCP
in E6. Source check (2026-12-20): the MCP reference repo maintains
only 7 servers (Slack/Postgres/Drive archived), so a real
400–500-tool catalogue requires capturing many vendor OAuth
servers; GitHub's official MCP server alone has 92 tools in 22
toolsets; a Dec 2026 audit of 25 servers (688 tools, ~311k schema
tokens) shows tool count does not predict token cost, so actual
schema tokens must be recorded per tool, never assumed ~200.
Recommendation: hybrid — synthetic controlled 500 for stage-wise
Recall@k plus GitHub MCP 92 as the real external slice from the
start, full multi-vendor catalogue in E6. Approved by Karan
2026-12-20; Phase 1 dataset built (GitHub slice captured at 98
tools — server grew since the 92 cited above). See `dataset.md`.
