# Scaling curve: 40 → 98 → 331 → 44,453 tools

> **Superseded as project headline:** recorded Phase C arms below are
> not the current best. Cold `ColdConfig` reaches R@10 0.3746 /
> C@20 0.1057. See [results.md](results.md).

One command, schema-versioned results, generated plots:

```bash
python benchmarks/run_benchmark.py --quick --with-perf
python benchmarks/run_benchmark.py --full  --with-perf
```

`--quick` newly runs the 40- and 98-tool scales and reuses the
recorded 331-tool (MCP-Atlas) and 44,453-tool (ToolRet) aggregates
from `data/*.json`, labelled **recorded** in every output.
`--full` additionally reruns BM25 from raw local data when present
(MCP-Atlas schemas harvested locally; ToolRet download-only, never
vendored) as a verification check that never replaces the recorded
headline arms. Outputs land in `benchmarks/results/`:
`scaling_results.json` (schema 1.0, environment + source-file
hashes captured), `summary.md` (generated from the JSON), and
`plots/*.png|svg` (scaling curve, recall/completeness by arm,
tokens-vs-completeness Pareto, latency percentiles).
Plots need matplotlib (`pip install -r requirements-benchmark.txt`,
or pass `--no-plots`); the 40/98 arms need numpy for the LSA
embedding arm. Core metrics/validation are stdlib-only.

## Why this figure exists

An external BM25 router reports **96% recall@6 over 25 single-tool
cases with a 40-tool pool** (40 tools → shortlist of 6). That
setting is the easy sub-case: one gold tool, small pool. This
benchmark replicates its *shape* newly, then walks up pool size
and gold count to the multi-tool settings where completeness —
**all** gold tools in the shortlist — is the metric that decides
whether an agent can finish the task. Headline claim this
supports, with the caveats below: single-tool recall@6 saturates
while multi-tool completeness@20 collapses; completeness is the
real metric. No superiority claim at 40 tools is made or
supported — BM25 matches everything there, which is the point.

## Scales and arms

| Pool | Setting | Queries | Mean gold | Provenance |
|---:|---|---:|---:|---|
| 40 | GitHub MCP catalogue, deterministic hash subset (seed 20261229) of the 98; single-tool, recall@6 headline | 40 dev | 1.0 | newly run |
| 98 | Full GitHub MCP catalogue; single-tool | 98 dev | 1.0 | newly run |
| 331 | MCP-Atlas native catalogue, 36 servers, prompt-only multi-tool | 350 test | 4.11 | recorded (`data/mcpatlas_phasec_final.json`, `data/mcpatlas_baselines.json`) |
| 44,453 | ToolRet all-tools-in-one pool, query-only | 6,369 test | n/a (1.77 overall) | recorded (`data/toolret_baselines.json`) |

Arms at each scale, where the data allows: BM25, embedding, RRF
hybrid, Phase C, seeded random control. The arm *variants* differ
by scale and are named in the JSON: embedding is corpus TF-IDF+SVD
LSA at 40/98 (newly run, not a neural embedder), bge-base
full-schema at 331, MiniLM truncated-docs at 44,453. Phase C at
40/98 is a **lexical proxy** (heuristic decompose + BM25 over
full-schema+alias text + namespace-as-feature α=0.3, namespace
index tokens charged); the recorded 331 Phase C arm is decompose +
bge-base + aliases + namespace feature. Phase C was not run at
44,453: ToolRet tools have no namespace/server/schema fields.

## Results (recall@10 / completeness@20 / tokens@10)

| Pool | BM25 | Embedding | Hybrid | Phase C | Random |
|---:|---|---|---|---|---|
| 40 | 1.000 / 1.000 / 2,169 | 1.000 / 1.000 / 2,112 | 1.000 / 1.000 / 2,180 | 1.000† / 1.000 / 3,258 | 0.325 / 0.625 / 2,101 |
| 98 | 1.000 / 1.000 / 2,067 | 1.000 / 1.000 / 2,105 | 1.000 / 1.000 / 2,067 | 1.000† / 1.000 / 2,717 | 0.092 / 0.214 / 1,887 |
| 331 | 0.133 / 0.011 / 4,227 | 0.244 / 0.060 / 4,153 | 0.205 / 0.037 / 5,678 | 0.268 / 0.057 / 4,526 | 0.028 / 0.000 / 2,559 |
| 44,453 | 0.383 / n/a / 3,053 | 0.281 / n/a / 1,988 | 0.398 / n/a / 2,475 | not run | 0.001 / n/a / 1,614 |

† lexical proxy, see above. Recall@6 at 40/98 is 1.000 for every
non-random arm (random 0.175 / 0.071); recall@6 was not recorded
at 331/44,453 and completeness@20 was not recorded at 44,453
(completeness@10 there: BM25 0.295, embedding 0.225, hybrid
0.308) — null/n/a in the JSON, never interpolated. Tokens are not
one unit across scales: ceil(bytes/4) schema estimator at 40/98,
tiktoken cl100k_base schema tokens at 331 (Phase C tokens@10
includes the 1,497-token namespace index), ceil(bytes/4)
*documentation* tokens at 44,453. Full per-arm tables, including
recall@20 and completeness@10, are in
`benchmarks/results/summary.md`.

Straight read:

- **40/98 saturate.** The dev queries are synthetic templates
  generated from tool names (direct + paraphrase), so every real
  arm scores recall@6 = 1.000. This replicates the external
  setting's shape, not its tools or queries, and proves only that
  the easy sub-case is easy. The random control (R@6 0.175 at 40,
  chance 6/40 = 0.150) confirms the scoring.
- **331 multi-tool is the cliff.** Mean 4.11 gold tools/task:
  best arm (recorded Phase C) R@10 0.268, completeness@20 0.057 —
  on ~94% of tasks at least one needed tool is missing from a
  top-20 shortlist. The pre-declared Phase C bar (R@10 ≥ 0.35,
  C@20 ≥ 0.15) was **not met** (docs/mcpatlas-phase-c.md).
  One-shot shortlisting cannot deliver completeness here;
  iterative per-subtask expansion is the product shape.
- **44,453 retrieval is not completeness either.** Hybrid R@10
  0.398, completeness@10 0.308 over mostly single/few-gold
  queries. BM25 beats the small truncated-doc MiniLM embedding;
  that is a baseline result, not a verdict on embeddings.
- This is **not a controlled pool-size sweep**: dataset, queries,
  gold count, token kind and embedding model all change across
  scales. The curve contrasts settings; it does not isolate pool
  size as the cause of the drop.

## Latency

Newly run (`--with-perf`): BM25 / LSA embedding / hybrid / Phase C
proxy at 98 tools, warm single-query, n = 10,094 per arm (so
p99.99 is a measured percentile), GC disabled during measurement,
CPU-ms/query, index-size estimate and process peak RSS in the
JSON. Recorded 331-tool latency (`data/mcpatlas_phasec_latency.json`)
is carried alongside: BM25+aliases n=10,500, p50 0.534 ms,
p99.99 3.089 ms; bge embedding and hybrid n=1,050, p50 ~104 ms,
p99.99 = max (labelled); decompose+hybrid n=300, p50 251 ms,
p99.99 = max. Recorded p95 was never captured: n/a, not
interpolated. Machines differ between newly run and recorded;
both are stated (environment block in the JSON; recorded on a
1.5-CPU VM). The newly run wall-clock tail was measured on a
shared VM and includes scheduler preemption (periodic ~30–50 ms
stalls); `cpu_percentiles` / `cpu_ms_per_query` in the JSON
exclude preemption and are the stable arm-comparison numbers.
Exact newly run percentiles are in `benchmarks/results/summary.md`
— they move between runs on shared hardware, so this doc does not
freeze them.

## Data, licences, reproducibility

- GitHub MCP catalogue: captured from github/github-mcp-server
  (MIT; commit and token method in `data/github_mcp_catalogue.json`).
  Queries: synthetic dev split; held-out is never read.
- MCP-Atlas: ScaleAI/MCP-Atlas, **CC BY 4.0** (attribution in
  NOTICE); derived task file vendored, schemas harvested locally
  (some reconstructed, labelled), snapshot sha256 recorded.
  Gold is trajectory-derived: recall is a lower bound.
- ToolRet: no declared licence — **download-only, never
  vendored** (`scripts/download_toolret.py`, pinned revisions +
  SHA-256); only aggregates and frozen split ids are published.
  Query-only is the headline; the target-aware instruction field
  is an upper bound and is not used.
- `--full` verification reruns BM25 at 331/44,453 from raw local
  data when present and reports the delta vs the recorded
  aggregates (44,453 uses a numpy-accelerated BM25 with identical
  scoring, equivalence unit-tested). In the committed run both
  deltas are exactly 0.0000 (R@10 and completeness), the MCP-Atlas
  schema snapshot hash matches the recorded one, and the rerun
  also yields the never-recorded BM25 recall@6 (0.091 at 331,
  0.338 at 44,453) and ToolRet completeness@20 (0.349) — in the
  JSON verification block, not the headline table. When raw data
  is absent the
  check reports `unavailable` with the exact command to fetch it;
  it never silently skips and never replaces headline arms.
- Tests: `python3 -m unittest discover -s tests` (benchmark
  logic in `tests/test_scaling_benchmark.py`).
