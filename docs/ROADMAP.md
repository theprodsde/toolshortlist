# Roadmap — agile plan

Requirements first, then thin vertical slices, each ending in measured
numbers. No epic is "done" on code alone; done = acceptance criteria
met + eval/report updated (definition of done, §4).

## MVP slice (the smallest honest version)

Registry + taxonomy lint → tag-score router → budget loader with
fallback → labelled dataset (≥300 queries, 400–500 synthetic tools) →
eval vs flat baseline with negative control → published report with
Recall@k, accuracy, tokens, latency. If MVP numbers miss the bar
(REQUIREMENTS §7), that is reported, not hidden.

## Epics and stories (priority order)

### E0. Requirements & repo foundation
- S0.1 Requirements/architecture/roadmap reviewed and accepted (this doc set).
- S0.2 Repo created with full details (description, topics, homepage,
  README, CI, license) + project entry on theprodsde.github.io.
- S0.3 Dataset design: catalog taxonomy (~25 namespaces, 400–500 tools),
  query labelling guide, dev/held-out split rules.

### E1. Registry & taxonomy (FR-1, FR-2)
- S1.1 Tool/namespace/tag model with validation and quarantine.
- S1.2 Importers: JSON first, then MCP `tools/list`, OpenAI, Anthropic.
- S1.3 Taxonomy lint: overlaps, orphans, near-duplicates, mis-tagged tools.

### E2. Router core (FR-3, FR-7)
- S2.1 Tag-score/BM25 strategy with evidence in trace.
- S2.2 Confidence + abstention (no-tool queries).
- S2.3 Hybrid strategy (tag + embedding); embedding strategy standalone.
- S2.4 LLM-router strategy (labelled non-deterministic, cost counted).

### E3. Loader & fallback (FR-4, FR-5, FR-6)
- S3.1 Token-budget loader with pinned tools and overflow policy.
- S3.2 Fallback: low-confidence expansion, no-fit escape to flat search.
- S3.3 Multi-namespace union + per-step re-routing / mid-task expansion.

### E4. Evaluation harness (FR-8, FR-9) — starts early, gates everything
- S4.1 Trace schema + recorder.
- S4.2 Dataset runner: Recall@k, selection/end-to-end accuracy, tokens,
  latency, fallback rate, abstention P/R; per-namespace breakdown.
- S4.3 Flat baseline + random-router negative control.
- S4.4 Adversarial set: paraphrases, ambiguity, near-duplicates, no-tool. ✅ Pulled forward 2026-12-21: hard slice (238 queries) + Phase 2 baselines on dev/hard-dev; see `hard-slice.md`, `phase2-baselines.md`. BM25 still beats namespace tag-overlap; held-out untouched.
- S4.5 Report generator: raw outputs + summary table, dataset hash,
  model/version, command lines.

### E5. CLI & docs (FR-10)
- S5.1 CLI: lint, route (with trace), eval.
- S5.2 README quick start verified from a fresh clone; architecture doc
  updated to as-built.
- S5.3 Write-up: interview-answer article with real numbers (TheProdSDE).

### E6. Hardening & external validity
- S6.1 Public MCP catalog import + eval on real-world tools.
- S6.2 Catalog-change regression: eval in CI, recall alarms (R2).
- S6.3 Scale check at 5,000 tools (NFR-5); latency budgets verified.

## Milestones

- M0 Requirements accepted (E0) — gate for all code. ✅ Approved
  2026-12-20 (hybrid dataset shape); Phase 1 dataset delivered.
- M1 Router+loader work end-to-end on synthetic catalog (E1–E3 core).
- M2 First honest numbers vs flat baseline, negative control passing (E4). ◐ Dev/hard-dev numbers published 2026-12-21 (control at chance); held-out bar not yet claimed.
- M3 Public repo + report + article (E5).
- M4 External catalog results (E6). ◐ ToolRet Phase A (44,453 tools) + MCP-Atlas Phase B (331-tool real catalogue, namespace test) published 2026-12-21/22; namespace routing does not beat embedding/hybrid on either.

## Definition of done (every story)

Acceptance criteria (REQUIREMENTS.md) pass as tests; TDD red→green;
boundary errors loud, no silent fallback; logging + trace where a
decision is made; codingharnes-kg rules checked; docs updated in the
same PR; eval numbers regenerated when behaviour changes; CI green
before merge. A story that changes routing without regenerating the
report is not done.

## Refined-design stories (2026-12-20)

- E1+: namespace tree model (parent/children, leaf ≤15 stop rule),
  capability-index generator with token accounting, tag/graph
  cross-links.
- E2+: recipes library (pattern → subset, hit-rate metric) before
  screening; confidence+margin branch loading; `request_more_tools`
  escape; abstention.
- E4+: per-level Recall@k failure attribution; paraphrase/adversarial
  queries, dev/held-out split enforced. Dataset shape **approved 2026-12-20 (M0)**: hybrid — synthetic
  controlled 500 + GitHub MCP real slice (captured 98 tools) from
  the start, full multi-vendor catalogue stays E6. Phase 1 dataset
  built; see `dataset.md`. Record actual schema tokens per tool
  (tool count ≠ token cost).
