# Phase B — MCP-Atlas native-catalogue namespace test

Status: design frozen before results (2026-12-22). Results section is
appended after the run; nothing above it changes after seeing numbers.

## Why

ToolRet Phase A measured retrieval over 44,453 tools but cannot test
namespace routing: its tools have no server/namespace fields. MCP-Atlas
(Scale AI) is the public track that can: 500 human-written tasks over
real MCP servers, CC BY 4.0. This phase asks one question:

> On MCP-Atlas public tasks over the real MCP catalogue, does
> namespace-first routing beat flat BM25 / embedding / hybrid
> retrieval at the same shortlist size and schema-token budget?

## Data and pins

- Dataset `ScaleAI/MCP-Atlas` at revision
  `8c563b55d7c967755f474299848049834d624617`, parquet SHA-256
  `2d7bc052…58d0` (verified on download). Licence CC BY 4.0; a slim
  derived file (task id, prompt, gold ids, enabled ids) is vendored
  with attribution in NOTICE. Trajectories/claims are not vendored.
- Server template from `scaleapi/mcp-atlas` at commit
  `a0b3c97962e5b5e5b5dd7c519cdd699e9804ac16` (36 servers, pinned
  package versions). Schemas are harvested by running each pinned
  server and calling MCP `tools/list` with dummy credentials
  (`scripts/harvest_mcpatlas_schemas.py`). Schemas are third-party
  works under per-server licences: **not vendored**. The repo keeps
  the harvest script, the snapshot SHA-256, tool names, and
  aggregates; the snapshot itself stays in gitignored `data/mcpatlas/`.
- Harvest deviations, declared: `uvx` servers are run with
  `--with "mcp<2"` because current `mcp` 2.x breaks the pinned
  servers' imports (dependency resolution only; server package
  versions unchanged). `/data` paths are redirected to a local dir.
  Key-gated servers get dummy values; only `tools/list` is called,
  nothing is executed against real services.
- **4 of 36 servers could not answer `tools/list`** (github/weather:
  npm Arborist bug on git-based specs; mongodb: connects at startup,
  no instance; slack: validates workspace tokens at startup). Their
  schemas are reconstructed by parsing pinned source text
  (`scripts/extract_mcpatlas_fallback_schemas.py`, nothing executed):
  names/descriptions/parameters exact, inputSchema JSON approximate,
  so their schema-token counts are approximate. MongoDB's count
  includes Atlas tools the server may only expose with Atlas
  credentials. Actual pool: **331 tools / 36 servers**, all 106 gold
  tools present.

## Pool, gold, leakage rules

- **Pool** = every tool the 36 pinned servers expose, named
  `<server>_<tool>` as in the dataset. Expected ≈307 tools;
  actual 331 (see harvest deviations). Any gold tool missing from
  the pool would be reported (recall ceiling), never silently
  dropped from gold; in the event, none is missing.
- **No 400+ claim.** The native catalogue caps below 400; reaching
  400+ needs constructed distractors (Phase B option 2, not approved).
- **Gold** = distinct tools called in the reference trajectory
  (106 distinct over 500 tasks). One reference path, not a labelled
  gold set: alternative valid tools count as misses, so recall is a
  **lower bound**. Exact-id headline only; equivalence duplicates
  (brave/exa/ddg search, weather/weather-data, …) tax exact recall
  and are named as a caveat, not adjusted away.
- **Headline input = PROMPT only.** `ENABLED_TOOLS` is a gold-aware
  shortlist (median 15): excluded from headline, reported once as a
  labelled upper-bound diagnostic (BM25 restricted to the enabled
  set). Trajectories/claims are labels, never routing input.
- **Namespace text is mechanical**: server name + its tools' names
  and descriptions from the harvested schemas. No hand-written
  server summaries (that would rebuild the synthetic guessability
  problem). The compact capability index charged to namespace
  routing is server names + tool-name lists, token-counted.
- **Split**: dev 150 / test 350, deterministic hash split stratified
  by gold-server count, ids published. Any tuning (namespace count,
  index shape) is chosen on dev; test is reported once. The private
  500 tasks are Scale's leaderboard set — results are public-split
  only, never leaderboard-comparable. 500 tasks resolve deltas of
  roughly ≥3–4 points; smaller differences are reported as noise.

## Strategies (all prompt-only, same pool)

1. `bm25` — BM25 over tool name + description.
2. `embedding` — all-MiniLM-L6-v2 (fastembed, optional dep) over
   name + description. Contamination declared: public since
   Dec 2025, the model may have seen prompts.
3. `hybrid_rrf` — reciprocal-rank fusion of 1+2.
4. `namespace` — score servers by BM25 over mechanical namespace
   text, load top-m servers (m chosen on dev from 1–4), rank loaded
   tools by tool-level BM25. Reported at fixed k (comparable) and
   as loaded-set recall/tokens (the actual product shape).
5. `random` — control.
6. `bm25_enabled_upper_bound` — diagnostic only (see leakage rules).

## Metrics

Recall@5/10/20, Completeness@10/20, server-level Recall@10,
schema tokens@10/20 (tool serialized as name+description+inputSchema
JSON, counted with tiktoken `cl100k_base`), flat-pool schema tokens,
namespace index overhead tokens, loaded-set recall + tokens for
namespace routing. Latency per query, single machine, indicative.

## Claims boundary

Supported if numbers hold: "On MCP-Atlas public tasks (500
human-written) over the N-tool real MCP catalogue, namespace routing
achieves Recall@10/completeness X at Y schema tokens/query vs
BM25/embedding/hybrid at the same budget (public split, trajectory
gold = lower-bound recall)."

Not supported: any 400+-tool claim, end-to-end task success,
"MCP-Atlas score", namespace superiority from a <3-point delta.

## Results (run 2026-12-22)

Pool: **331 tools / 36 servers**, flat **84,659 schema tokens**
(tiktoken cl100k_base), compact namespace index 1,497 tokens, all
106 gold tools in pool, snapshot SHA-256 in
`data/mcpatlas_baselines.json`. Test split 350 tasks, prompt-only.
Dev tuning disclosure: namespace index shape was tuned on dev as the
design allowed — names-only namespace documents beat
full-description documents on dev (Recall@10 0.156 vs 0.118), so
both are reported; top-m=3 chosen on dev for both. Other dev
variants tried and not adopted: tool-score aggregation
(max/sum-top3) and embedding-aggregated namespace screening
(dev Recall@10 0.195, ≈ flat embedding 0.193 — no namespace gain).

| Strategy (test) | Recall@10 | Recall@20 | Completeness@20 | Server R@10 | Schema tok@10 |
|---|---|---|---|---|---|
| BM25 | 0.133 | 0.187 | 0.011 | 0.344 | 4,227 |
| Namespace (full-doc index, m=3) | 0.106 | 0.152 | 0.006 | 0.204 | 4,980 |
| Namespace (names index, m=3) | 0.153 | 0.194 | 0.017 | 0.218 | 2,012 |
| Embedding (MiniLM) | **0.207** | 0.276 | 0.026 | 0.341 | 4,609 |
| Hybrid RRF | 0.195 | **0.277** | **0.026** | **0.398** | 4,575 |
| Random | 0.028 | 0.057 | 0.000 | 0.257 | 2,559 |
| BM25 in ENABLED_TOOLS (upper bound, diagnostic) | 0.751 | 0.994 | 0.974 | 0.904 | 2,260 |

Namespace loaded set (names index, m=3, test): loaded recall 0.258,
loaded completeness 0.026, at 7,125 loaded schema tokens + 1,497
index tokens per query. Latency: BM25 0.35 ms/query, namespace
0.50 ms/query (single machine, indicative).

### Straight read

- **Namespace routing does not beat flat retrieval on real MCP
  tasks.** The frozen full-document namespace index loses to BM25
  (0.106 vs 0.133 Recall@10). The dev-tuned names-only index beats
  BM25 (0.153 vs 0.133, at half the schema tokens@10) but loses
  clearly to embedding (0.207) and hybrid (0.195). The namespace
  bet, as implemented, is not winning on public data either —
  consistent with the synthetic hard slice and ToolRet.
- **Absolute numbers are low for everyone.** Best completeness@20
  is 0.026: on 97% of tasks at least one trajectory tool is outside
  the top-20 of 331. Prompts describe the end task; intermediate
  discovery/orientation tools (list-tables, list-collections) are
  weakly implied by prompt text, and trajectory gold is a lower
  bound (equivalent tools count as misses). The enabled-set upper
  bound (Recall@10 0.751) shows how much of the difficulty is pool
  size + gold-aware shortlisting, not ranking within a shortlist.
- **Loading whole servers is token-expensive.** Top-3 servers =
  7,125 schema tokens/query for 0.258 loaded recall; flat top-10
  embedding gives 0.207 recall at 4,609 tokens. Server granularity
  is too coarse at this catalogue shape (servers of 20–35 tools);
  sub-namespace routing or tool-level retrieval with namespace as a
  feature, not a hard filter, is the direction the numbers support.
- No 400+ claim: pool is 331. No end-to-end claim. Public split
  only. Deltas under ~3–4 points are noise at 350 test tasks; the
  embedding-vs-namespace gap (5+ points) is the resolvable signal.

Reproduce: `pip install -r requirements-mcpatlas.txt`, then
`scripts/download_mcpatlas.py`, `scripts/harvest_mcpatlas_schemas.py`
(needs node/npx + uv; 4 servers will fail as documented),
`scripts/extract_mcpatlas_fallback_schemas.py`,
`scripts/run_mcpatlas_baselines.py`.
