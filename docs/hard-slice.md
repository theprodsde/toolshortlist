# Hard query slice + Phase 2 baselines — design (2026-12-21)

Status: approved by Karan 2026-12-21 ("design the hard query slice
first, then run Phase 2 baselines"). This doc is the requirements
record for that work, written before the generator/evaluator code.

## Why

A dev-set baseline probe (2026-12-21, private) showed BM25 over
name+namespace+description+tags reaching Recall@10 = 1.000 at a 98%
token cut on `queries_dev.json`, while namespace tag-overlap top-2
reached 0.892 at similar cost. That is not evidence BM25 solves tool
routing: Phase 1 queries are template-generated from the tool's own
verb/object name (`phrase_for()` in `scripts/generate_dataset.py`),
so the query literally contains the words BM25 indexes. Publishing
strategy comparisons on that set would measure template regularity,
not routing quality — hype by this project's own standard
(REQUIREMENTS §7). The roadmap's adversarial set (E4 S4.4) is
therefore pulled forward, before Phase 2 numbers.

## Hard slice design

Files: `data/queries_hard_dev.json`,
`data/queries_hard_heldout.json`, generated deterministically by
`scripts/generate_hard_slice.py` (seeded; same input catalogues ⇒
byte-identical output). The generator reads only the two catalogues,
never the existing query splits, so held-out queries cannot leak
into construction. Target ~240 queries, split ~70/30 dev/held-out,
stratified by kind, disjoint by id and by text. **Baselines run on
dev + hard-dev only. Hard held-out is generated and integrity-tested
but never evaluated or tuned against in this phase** — it is the
reported set for the MVP bar later (REQUIREMENTS §7).

Each query: `id` (`hq####`), `text`, `kind`, `expected_tools`,
`expected_namespace_paths`, `expected_behaviour`
(`route` | `abstain_or_clarify`), `confusable_tools` (near-duplicate
and ambiguous kinds), `rationale` (why the label is correct / what
context disambiguates; audit only, never shown to a strategy).

Kinds:

1. **`no_name_word`** (~80) — goal described without the tool's
   verb/object words. Enforced mechanically: query tokens share
   **no token** with the expected tool's name and no token with its
   namespace path (e.g. "the customer says they were charged twice,
   give the money back" → a refund tool). This is the paraphrase gap
   (R4) in its strongest form: lexical overlap is zero by
   construction, so only semantic/contextual matching can succeed.
2. **`synonym_shift`** (~80) — verb replaced by a synonym
   (remove→delete, look up→search, add→create, modify→update,
   show→list, download a copy→export, put away→archive,
   pull up→get); half also shift the object word (invoice→bill,
   employee→staff member). Query must not contain the expected
   verb token. Object-retained cases test top-1 discrimination
   among verb siblings; object-shifted cases test alias handling.
3. **`near_duplicate`** (~48) — same verb+object exists in ≥2
   namespaces (real collisions in the catalogue: `list_label` in
   email/shipping/github, `create_folder` in email/files,
   `delete_contact` in crm/email, `update_comment` in docs/social,
   …). Query carries a disambiguating context clue; the losing
   sibling(s) are recorded in `confusable_tools`. Lexical matching
   alone ties; namespace context must decide (R3).
4. **`ambiguous_abstain`** (~32) — underspecified requests where
   routing to any single tool would be a guess ("delete it",
   "show me the report" with several report tools across
   namespaces). `expected_tools` is empty,
   `expected_behaviour` is `abstain_or_clarify`, and the plausible
   candidates are recorded. Scored as an abstention diagnostic,
   never folded into recall.

## Phase 2 baseline protocol

Evaluator: `scripts/run_baselines.py`, deterministic, offline.
Input: both catalogues (598 tools, flat cost 60,662 estimated
schema tokens) + `queries_dev.json` + `queries_hard_dev.json`.
Output: `data/baselines_dev.json` (aggregates + raw per-query
rankings, per REQUIREMENTS §7 protocol) and the tables in
`docs/phase2-baselines.md`.

Strategies (all over the same tool text: name + namespace path +
description + tags, unless stated):

- **Flat** — load every schema. Recall 1.0 by construction; the
  token/latency reference, not a routing result. Selection
  accuracy under flat is *not* measured (no model in the loop).
- **BM25** top-k tools, k ∈ {1, 5, 10, 20}.
- **Namespace tag-overlap** — rank namespace paths by query-token
  overlap with the namespace's tag/name profile, load **all** tools
  in the top 1/2/3 namespaces. Stage-wise reporting: namespace
  Recall@k (stage 1) and tool recall inside the loaded set
  (stage 2 ceiling).
- **Embedding (LSA)** — TF-IDF + truncated SVD (64 dims) cosine
  top-k, computed locally with numpy. This is a *corpus-only*
  embedding: it cannot represent words absent from the catalogue
  text, so it is **not** a verdict on pretrained neural embeddings
  (no local neural model was available; D3 remains open). Labelled
  as such everywhere the number appears.
- **Random top-10** — negative control (FR-9); recall must be
  ≈ 10/598 or the harness is broken and numbers are void.

Metrics, always together: Recall@k (mean per-query fraction of
expected tools retrieved; answerable queries only), top-1 hit rate
(labelled a proxy, **not** selection accuracy), loaded schema
tokens/query (mean + p95, same estimator as the dataset card) and
cut vs flat, routing latency/query (mean + p95, this machine,
index-build time reported separately). Per-kind breakdown on the
hard slice; worst kinds named. Ambiguous/no-tool queries: report
the abstention signal available to a router (zero-overlap rate,
top-1/top-2 score margin) as a diagnostic — no threshold is tuned
and no abstention accuracy is claimed in this phase.

Token accounting caveat: loaded-schema tokens exclude the
screening/capability-index cost every routed strategy would also
pay per turn; the index size is estimated and reported separately
so the cut is not overstated.

## Acceptance criteria

- Given the generator, when run twice, then outputs are identical;
  split ids/texts disjoint; every label resolves to a catalogue
  tool; kind-specific rules above hold mechanically (tests).
- Given the evaluator, when run on dev + hard-dev, then the random
  control recall is within noise of chance, flat tokens equal the
  catalogue totals, and every strategy reports recall + tokens +
  latency together, per set and per hard kind.
- The report states plainly where namespace routing wins and loses
  against BM25, including if BM25 wins overall (ARCHITECTURE §5).
  No MVP-bar claim is made from dev numbers; the bar is a held-out
  claim (REQUIREMENTS §7).

## Honest limitations (by construction)

- Hard queries are still template-generated from curated
  synonym/context maps in the generator — harder than Phase 1, not
  human-written. A strategy could in principle be tuned to the
  maps; the held-out hard split and the no-tuning rule are the
  guard, and human/adversarial expansion remains future work.
- `no_name_word` zero-overlap is stricter than most real queries
  (users usually name *something*); it is a stress bound, not a
  prevalence estimate. Per-kind numbers must not be averaged into
  a single "hard accuracy" without the kind mix stated.
- Synthetic descriptions remain template-regular; the GitHub slice
  is one vendor. Near-duplicate groups are limited to collisions
  that actually exist in the 598-tool catalogue (13 verb+object
  groups), so that kind is small.
- LSA embedding ≠ neural embedding (above). Latency is
  single-machine Python; treat as order-of-magnitude.
