# Measured results

One page for every headline number. If another doc disagrees
with this page, this page wins and the other doc is stale
(see the fix list at the bottom).

**Ground rules for every table below**

- Public data only for headline claims. Synthetic data is used
  for controlled ablations and never headlined.
- **Dev ≠ test.** Dev numbers are for tuning/serving decisions
  and are labelled `dev` wherever they appear. Headlines are
  frozen-test numbers.
- Every table states its sample size. Small-n tails are
  labelled; a p99.99 from n < 10,000 is the max, not a
  percentile.
- Cold start and usage-history are separate headlines, always.
  History is opt-in, off by default, and never blended into a
  cold number.
- No LLM in the decision path in any arm.

## 1. Best by mode — the short answer

MCP-Atlas, frozen test split, **n=350 tasks**, 331 real MCP
tools, avg 4.11 gold tools/task. Pre-declared bar:
**R@10 ≥ 0.35 and completeness@20 ≥ 0.15**.

- **R@10** — share of gold tools present in the top 10.
- **C@20 (completeness@20)** — share of tasks whose *entire*
  gold set is present in the top 20. This is the hard metric
  for multi-tool tasks, and the one still not met cold.

| Mode | What you install / run | Config | R@10 | R@20 | C@20 | Bar verdict |
|---|---|---|---:|---:|---:|---|
| **Core** | stdlib only, no dependencies | BM25+aliases | 0.167 | — | 0.020 | Not met |
| **Embedding, cold** | `pip install ".[embedding]"` + Qwen embedder | `ColdConfig.recommended()`: Qwen3-Embedding-0.6B-Q clause-max, comma decomposition, +0.03 min-max BM25 blend, discovery/search entrypoint boosts, namespace-MMR | **0.3746** | **0.5116** | **0.1057** | R@10 met, C@20 not met |
| Hybrid | core + embedder | BM25+embedding RRF | — on MCP-Atlas (lost to embedding alone; no headline claimed) | — | — | Best on ToolRet instead (§3) |
| History (opt-in) | embedding + past-episode log | Phase D Qwen + usage-history prior, trained on dev episodes only | 0.511 | — | 0.326 | Both met, caveat below |

**The honest one-paragraph read.** The core router is fast and
weak: 0.167 R@10 means most gold tools are *not* in a top-10
shortlist, so core alone only works with iterative expansion
and abstention. The embedding cold config is the quality arm:
it crosses the R@10 bar cold (0.3746 ≥ 0.35) but completeness
is still 0.1057 < 0.15, so one-shot loading will usually miss
a required tool — expand per subtask. The history arm
(0.511 / 0.326) surpasses both bars, but a frequency prior
**alone, ignoring the query**, scores **dev R@10 0.262**, so
much of that gain is MCP-Atlas trajectory-frequency bias, not
query understanding. Expect near-zero history gain on novel
workloads; it can also hurt rare-but-correct tools.

Reproduce: §2 commands (cold candidate + Phase D).

## 2. MCP-Atlas — all arms

Dataset: 331 real MCP tools across real servers (real
namespaces), multi-tool tasks, avg 4.11 gold tools/task,
prompt-only. Frozen split: **dev n=150 / test n=350**. The
cold candidate was tuned on dev only and confirmed **once** on
the frozen test split. At n=350, deltas under ~3–4 R@10 points
are noise.

| Arm | Phase | Split | R@10 | C@20 | Status |
|---|---|---|---:|---:|---|
| BM25 | B | test (350) | 0.133 | 0.011 | Baseline |
| BM25+aliases | B | test (350) | 0.167 | 0.020 | **Core default** |
| Embedding MiniLM | B | test (350) | 0.207 | 0.026 | Superseded |
| Namespace tree routing | C | test (350) | 0.072–0.096 | 0.000–0.003 | Lost; not a supported mode |
| bge-base: decompose + full-schema + aliases + namespace-feature α=0.3 | C | test (350) | 0.268 | 0.057 | Best Phase C; superseded |
| Qwen3-Embedding-0.6B-Q clause-max + discovery entrypoints | D | test (350) | 0.328 | 0.071 | Cold; superseded by ColdConfig |
| **`ColdConfig.recommended()`** (comma decomposition + BM25 blend + entrypoint boosts + namespace-MMR) | D follow-up | test (350) | **0.3746** (R@20 0.5116) | **0.1057** | **Best cold** |
| `ColdConfig.candidate_v2()` (head-10 namespace-MMR + tail namespace cap 5) | D follow-up | test (350) | 0.3701 (R@20 0.5130) | 0.1114 (39/350) | Experimental, **not promoted**: pre-registered confirmation failed (needed ≥53/350); dev was 0.1533 — see [confirmation](benchmarks/candidate-v2-confirmation.md) |
| Qwen + usage history | D | test (350), trained on dev only | 0.511 | 0.326 | Opt-in; separate headline |
| Frequency prior alone (ignores the query) | D | **dev (150)** | 0.262 | — | Caveat control, not a product arm |

What the progression actually shows: namespace-first routing
(the original thesis) lost; decomposition + full-schema
embedding + aliases won Phase C; a stronger embedder
(Qwen vs bge-base) plus clause-max aggregation and
discovery-entrypoint boosts won Phase D; comma decomposition,
a small BM25 blend, entrypoint boosts and namespace-MMR
crossed the R@10 bar cold. Hybrid BM25+embedding RRF lost to
embedding alone on this dataset. Discovery/orientation tools
were the Phase C hole (action R@10 0.322 vs discovery 0.137 in
that config — Phase C numbers, not ColdConfig numbers).

Reproduce:

```bash
pip install -r requirements-mcpatlas.txt
python3 scripts/download_mcpatlas.py
python3 scripts/harvest_mcpatlas_schemas.py        # needs node/npx + uv
python3 scripts/extract_mcpatlas_fallback_schemas.py
python3 scripts/run_mcpatlas_baselines.py          # Phase B arms
python3 scripts/run_phasec.py                      # Phase C dev
python3 scripts/run_phasec.py --final              # Phase C test, once
python3 scripts/run_phase_d.py                     # Phase D (embeddings cached)
python3 scripts/analyze_cold_dev.py --clause-variants  # cold dev tuning
python3 scripts/run_cold_candidate.py              # one test confirmation; refuses to re-run
```

Raw aggregates: `data/mcpatlas_baselines.json`,
`data/mcpatlas_phasec_final.json`, `data/mcpatlas_phase_d.json`,
`data/mcpatlas_cold_candidate.json`. Phase reports:
[Phase B](mcpatlas-phase-b.md) · [Phase C](mcpatlas-phase-c.md) ·
[Phase D](mcpatlas-phase-d.md) · [cold candidate](mcpatlas-cold-candidate.md).
Dataset: MCP-Atlas, CC BY 4.0.

## 3. ToolRet — retrieval at 44k-tool scale

Dataset: 44,453 tools (documentation blobs; no
namespace/server/schema fields), **test split n=6,369
queries**, one pool for every query. Headline is **query-only**:
ToolRet's instruction field was generated with the target tools
in view (target-aware), so query+instruction is an upper bound
only, reported in the phase doc, never headlined. This
measures retrieval only — no schema-token or namespace claim
comes from ToolRet. No licence is declared on the dataset
cards, so the data is download-only and never vendored.

| Arm | Split | R@10 | C@10 |
|---|---|---:|---:|
| BM25 | test (6,369) | 0.383 | 0.295 |
| Embedding (MiniLM, docs truncated for embedding) | test (6,369) | 0.281 | 0.225 |
| **Hybrid RRF** | test (6,369) | **0.398** | **0.308** |

Read: hybrid wins here and loses on MCP-Atlas; BM25 beats the
small MiniLM embedder here. Both are reasons `hybrid` is
opt-in rather than a default, and neither dataset alone
settles the strategy question. Even the best arm leaves at
least one gold tool out of the top 10 on ~70% of tasks
(C@10 0.308) at 44k-tool scale.

Reproduce:

```bash
pip install -r requirements-toolret.txt
python3 scripts/download_toolret.py       # pinned revisions, SHA-256 verified
python3 scripts/run_toolret_baselines.py
```

Raw aggregates: `data/toolret_baselines.json`,
`data/toolret_split.json`. Report: [ToolRet Phase A](toolret-phase-a.md).

## 4. Latency — tail first, with n

Warm, single query, 1.5-CPU VM, unless labelled otherwise.
Percentiles without n are not reported; where n < 10,000,
p99.99 would just be the max and is labelled as such instead
of dressed up as a percentile.

| Arm | Quality reference | n | p50 | p99 | p99.99 / tail |
|---|---|---:|---:|---:|---|
| BM25+aliases (core) | test R@10 0.167 | 10,500 | 0.53 ms | — | p99.99 3.09 ms (true tail sample) |
| bge-base embedding (Phase C config) | test R@10 0.268 | 1,050 | 104 ms | — | tail ~300 ms (small-n; p99.99 = max) |
| Qwen3-Embedding-0.6B-Q (best cold quality) | test R@10 0.3746 via ColdConfig | — | ~2.2 s/clause amortised on this VM | — | Not a single-query percentile; batch-amortised CPU cost |
| bge-small (**dev** serving frontier) | **dev** R@10 0.262 | not recorded | 60–90 ms | ~180 ms | Dev only — do not compare against test rows |
| MiniLM (**dev** serving frontier) | **dev** R@10 0.243 | not recorded | 19 ms | 91 ms | Dev only — do not compare against test rows |

Notes that travel with these numbers:

- The two dev serving-frontier rows answer "what would a
  smaller embedder cost to serve?" — they are dev-split
  quality numbers with unrecorded latency n, so they support a
  serving decision, not a quality claim. (The bge-small dev
  R@10 0.262 is a coincidence with the frequency-prior dev
  R@10 0.262 in §2; they are unrelated measurements.)
- Qwen quality currently costs seconds/clause on this CPU.
  Millisecond serving of the quality arm needs ONNX
  optimisation, a smaller distilled model, or a GPU — not yet
  done, no latency claim made for it.
- Core BM25 is ~200× faster at the tail than bge-base and
  much less relevant. Route BM25 first and expand with an
  embedder, or pick per surface.

Reproduce: `python3 scripts/bench_latency.py` (Phase C arms;
raw aggregates `data/mcpatlas_phasec_latency.json`). Qwen cost
is from the Phase D embedding run (`scripts/run_phase_d.py`,
embeddings cached). Dev serving-frontier rows: re-measure with
recorded n before quoting them outside this page.

## 5. Token saving — budget-set, small-n

Bundled catalogue: 98 real GitHub MCP tools
(`data/github_mcp_catalogue.json`), BM25 default,
`token_budget=1_500`, **4 example queries**.

| | Schema tokens/turn |
|---|---:|
| Flat (all 98 tools) | ≈18,955 |
| Mean shortlist | ≈1,481 |
| **Saving** | **92.2% fewer** |

Caveats, in full: the saving is largely **set by the budget
you choose** (a 1,500-token budget against an 18,955-token flat
list is ~92% by construction); n=4 queries is a worked
example, not a benchmark; and the saving is only real if the
needed tool is in the shortlist — §1 recall is the ceiling
(core R@10 0.167, best cold 0.3746). Token counts are
`ceil(utf8_bytes/4)` estimates of name+description+schema, not
a model tokenizer. No 400–500-tool token claim is made from
this table.

Reproduce: `python3 examples/token_savings.py`.
Detail: [token-saving](token-saving.md).

## What is not yet demonstrated

- **C@20 ≥ 0.15 cold** on MCP-Atlas (recommended 0.1057;
  candidate_v2's pre-registered frozen confirmation failed at
  0.1114, 39/350 vs ≥53/350 required —
  [confirmation](benchmarks/candidate-v2-confirmation.md)).
- **Project success bar:** ≥80% fewer schema tokens than flat
  at 500 tools with selection accuracy within 2 points of
  flat. The token table above is 98 tools and budget-set;
  end-to-end selection accuracy with a model in the loop is
  not yet measured. Router recall is the current ceiling
  evidence.
- **Millisecond serving of the quality (Qwen) arm.**
- Any ToolRet claim beyond retrieval (no namespace/schema in
  that data), and any hybrid claim on MCP-Atlas.
