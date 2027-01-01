# candidate_v2 frozen-test confirmation — pre-registration

Status: registered 2027-01-01. This document is committed (PR)
and mirrored as a comment on issue #19 **before** the frozen
test is scored. The frozen test has not been scored for
candidate_v2 at the time of writing. One run only.

Base: theprodsde/toolshortlist main `8817221` (PR #27 router
integration merged, CI 10/10). This registration updates the
local draft prepared earlier the same day against main `6f1c9b3`:
the router integration landed after the draft was written, so
the frozen source hashes below are the post-merge ones. See
"Router integration disclosure" in §2 for why the registered
comparison is unaffected in intent and how the control gate
guards it in practice. The decision rule (§5) is unchanged
from the draft.

## 1. What is being confirmed

`ColdConfig.candidate_v2()` vs the published cold headline
`ColdConfig.recommended()` on the MCP-Atlas frozen test split
(350 tasks, 331-tool pool).

- recommended (published): R@10 0.3746, R@20 0.5116, C@20 0.1057
  (37/350 complete, implied by 0.1057). Bar C@20 ≥ 0.15 not met.
- candidate_v2 (dev only, n=150): R@10 0.3917, R@20 0.5184,
  C@20 0.1533 (23/150) vs recommended dev 0.3785 / 0.5176 / 0.1200.
- Honest expectation stated in advance: dev C@20 0.1533 with a test
  baseline ~0.014 below dev suggests a test result around ~0.14 is
  plausible. A fail is a live possibility and is planned for in §5.

## 2. Frozen configuration (verbatim)

candidate_v2 = recommended with exactly these changes:
`namespace_mmr_penalty=0.05` (was 0.01), `namespace_mmr_free=2`
(was 1), `mmr_head_k=10` (MMR orders only the head 10),
`namespace_cap=5` (tail fill by final score, at most 5 tools per
namespace in the whole shortlist; cap ignored when all remaining
tools are capped so the shortlist never shortens).
Everything else byte-identical to the published headline run:
comma decomposition (min 4 words, cap 8 incl. full prompt),
clause-max Qwen3-Embedding-0.6B-Q cosine, +0.03·minmax(BM25 full
prompt), entrypoint boosts discovery +0.10 / search +0.05 for
namespaces in the blended top-40 (entrypoint kind derived from
tool names by `phasec.gold_type` in the harness, disclosed),
no usage history, no LLM.

Base: theprodsde/toolshortlist main `8817221` (candidate_v2
already in tree; `recommended()` unchanged). Candidate patch as
originally prepared: `candidate-v2.patch` sha256
`65b5c725302a4e94912fd82a2413b4124a14431234caf956bb121aebac54b102`.

### Router integration disclosure (merged after the draft)

PR #27 (router integration) merged to main `8817221` after the
local draft of this registration was prepared. Disclosure, so
the frozen hashes in §3 are not mistaken for the draft-time
ones:

- The permission policy (`Router(policy=...)` + per-call
  `principal`) and the ANN candidate generation
  (`ann_index_factory`) are opt-in and default off. The
  confirmation run constructs `Router` with neither, so neither
  is in the scored path.
- The only default-path change is in BM25: term summation is
  now sorted so scores are hash-seed deterministic. This can
  change a score by ~1 ulp versus some prior runs; it does not
  change the ranking rule, weights, or configuration.
- Because of that 1-ulp possibility, the control gate in §4 is
  load-bearing, not ceremonial: it asserts the published
  headline aggregates (R@10 0.3746, R@20 0.5116, C@20 0.1057,
  each ±0.00005 rounding) on the post-merge code **before**
  candidate scoring. A mismatch aborts the run as invalid and
  no candidate score is produced. The confirmation therefore
  either reproduces the published headline exactly on the
  registered code, or it does not run at all.

## 3. Frozen assets (sha256)

Data, harness, and cache hashes verified 2027-01-01 local;
`models.py` / `router.py` / `bm25.py` hashes and sizes are the
post-merge main `8817221` values, recomputed from that tree at
registration.

| Asset | Bytes | sha256 |
|---|---:|---|
| data/mcpatlas_split.json (seed 20261222, dev 150 / test 350, stratified by gold-server count) | 15105 | e9b8c1f1a987d2440ae551348f872afc7892638e6cd87f84b8ff12811290d54c |
| data/mcpatlas_tasks.json | 531553 | 6d9ae79629c36b0ab799bbde130781a9e90f3f59f4cdf71a11a0deb2ef36a7e5 |
| data/mcpatlas/schemas.json (gitignored; copy verified identical in two checkouts) | 462853 | bba2a4f761a45cde70503b1db30e1471bc741b48fdfd16b957a55766ac14ed1c |
| data/mcpatlas_cold_candidate.json (published headline) | 522 | 9aadcce710af81edc894bfcd2d7e9172321cf2bf5e950fc957fab1b73d9ae168 |
| src/toolshortlist/models.py | 12634 | 35a1db68029f75acd69bb5681d898a1d94ef73dba29394113a1c5f8a6a99ac29 |
| src/toolshortlist/router.py | 47435 | 9681e58371f0718d04a7b561d3aae7f8e0bcf5844399a3908018670b485dacf3 |
| src/toolshortlist/text.py | 5417 | d48f6c1cb6b4c5cbaabb65de26a2ccc0fe8c8580c50470cf9cbe6a65c0500837 |
| src/toolshortlist/bm25.py | 2605 | cd9dba1affe0b6771fad0ebbd3218b91b696bfa6b1e5dc4541ff5a09345f327c |
| scripts/phasec.py | 4384 | a2a18720a710176000acc7f2e911ad995b5af545a304a32cd7fada4be41de862 |
| scripts/run_mcpatlas_baselines.py | 12107 | 3802c1925d6e498d507eff65c9b60ad1f5b2157a1b730382d2a88a77566c278c |
| cache qwen3-0.6b-q-tools-95b97c78d3df4336.npy (331×1024 f32) | 1355904 | c39ab238048ceb9c74c522eb9f87b35c622ecb7bade3cb4c58e66e0a7c7068ee |
| cache qwen3-0.6b-q-clauses-241faeb1e6744212.npy (1820×1024 f32) | 7454848 | bf231e7a2b0a7af32042af8884d6305c7f5b5e36bf29914faaece6926139534d |
| cache cold-clause-variants.npz (685 texts, dev) | 3567984 | 00f2921301d5f1a1785ebc30974fbc85128506fbb78e480898b43585a7d1dfdb |
| cache cold-test-clauses.npz (894 texts, test comma clauses from the headline run) | 4549176 | 98efb5ffef40aed33418f90e345aaecffe93804a6f66da6fa70c41965dde357e |
| embedder Qwen/Qwen3-Embedding-0.6B-Q via fastembed, cache snapshot af95f2c416ffe9379369ad64f9113e865db6112c, onnx/model_quantized.onnx | 1120604114 | (snapshot id recorded; file hash to be added at registration if the guard hashes it) |

Cache location: `~/workspace/.toolshortlist-phase-d-cache`;
embedder cache: `~/workspace/.fastembed_cache`. ToolRet data is
not involved. MCP-Atlas is CC BY 4.0; schemas stay gitignored.

Known gap at draft time: `data/mcpatlas/schemas.json` is absent
from the wedge checkout (gitignored download) and must be restored
from the verified identical copy above (or re-harvested and hash-
checked) before the run. The confirmation script refuses to run
on any hash mismatch, so a wrong restore cannot silently score.

## 4. Protocol

1. This document committed + commented on issue #19 before scoring.
2. `scripts/run_candidate_v2_confirmation.py` verifies every
   hash in §3, refuses if the results file already exists, then:
   a. **Control gate:** scores `recommended()` on the test split
      and asserts the aggregates reproduce the published headline
      (R@10 0.3746, R@20 0.5116, C@20 0.1057, each ±0.00005
      rounding). Mismatch = invalid run, abort before candidate
      scoring, record the failure, and no candidate score is
      produced. Rationale: per-task recommended outcomes were
      not stored with the headline, so a paired bootstrap needs
      this deterministic control arm; it is an integrity check,
      not a tuning look — no parameter may change in response
      to it.
   b. Scores `candidate_v2()` once on the same split, same cached
      vectors. Any clause text missing from cache is embedded with
      the registered embedder + prefix and the count recorded
      (expected 0: the headline run already cached test comma
      clauses; a non-zero count is reported, not hidden).
   c. Writes results JSON + log unedited: R@10, R@20, C@20,
      complete count /350, paired bootstrap vs control
      (10000 resamples, seed 0), Wilson 95% CI for C@20,
      router-only latency p50/p99/p99.9 with n=350 (embedding
      excluded, cached vectors; end-to-end embedding latency
      reported separately from prior measurement, not re-measured
      in the confirmation run).
3. No parameter changes after seeing the result. No second look.
   Invalid-run re-run only for documented infrastructure failure
   detected by metric-independent integrity checks (hash mismatch,
   crash, truncated cache), recorded in the results doc.
4. Test labels / per-task outcomes are not used for subsequent
   tuning or error analysis by task identity. Aggregate only.

## 5. Decision rule (fixed now)

- **Primary:** C@20 ≥ 0.15, i.e. **≥ 53/350** complete (0.1514).
  52/350 = 0.1486 is a fail. No "close enough".
- **Guardrail:** R@10 ≥ 0.3646 (headline −0.01) and R@20 ≥ 0.50.
- **Pass = primary + guardrail.** Bootstrap CI is reported for
  honesty; it does not override the rule in either direction.
- Pass: candidate_v2 promoted to `recommended()` (old config kept
  under an explicit name), docs headline updated, issue #19 closed
  with results link. Frozen test retired for candidate_v2 follow-ups.
- Fail: `recommended()` unchanged, bar still not met stated in the
  same places a pass would have been, candidate_v2 stays explicitly
  experimental or is removed (PR review), issue #19 closed as
  "not confirmed", next step is dev-only completeness work (v3
  protocol: dev C@20 ≥ 0.20 before any further frozen run).
- Checkpoint: 2027-01-03 (wedge plan K1). A missed date triggers
  park review; it does not silently slide.

## 6. Runtime estimate (from evidence)

Dev verification through the package Router with cached vectors:
n=150, router-only p50 ~110 ms, p99 ~180 ms (2027-01-01 report).
Scaling linearly to 350 tasks × 2 arms: ~80 s router time at p50
rate, plus catalogue/BM25 construction and cache load (seconds).
No embedding expected (cache complete). Total wall-clock estimate:
**2–4 minutes** on this VM. If clause embedding were needed,
Qwen CPU embedding is ~seconds/clause (cold-candidate doc), which
would dominate — another reason the missing-clause count is a
pre-flight print, not a surprise.
