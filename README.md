# toolshortlist

**Route an agent query to a budgeted subset of tools — no LLM in
the decision path, with an auditable trace, iterative expansion,
and abstention instead of a forced wrong tool.**

An agent with 400–500 tools can't put every schema in context
(75k–150k schema tokens per turn before the user speaks, plus
degraded tool choice from near-duplicates competing in one flat
list). toolshortlist loads only the shortlist a query needs, and
the repo measures — on public data, losses included — how often
the right tool is in it.

**Status: v0.1.0 package built locally, not yet on PyPI.** Install
from a checkout (below). The measured results are ahead of the
product polish; the honest numbers are in
[Measured results](#measured-results-honest-numbers): the cold
R@10 bar is crossed, the C@20 bar is not met cold — read that
before adopting.

Docs:
[Adding your tools](docs/adding-tools.md) ·
[How selection works](docs/how-selection-works.md) ·
[Run in terminal](docs/run-in-terminal.md) ·
[Requirements](docs/REQUIREMENTS.md) ·
[Architecture](docs/ARCHITECTURE.md) ·
[Roadmap](docs/ROADMAP.md) ·
[Dataset card](docs/dataset.md) ·
[ToolRet Phase A](docs/toolret-phase-a.md) ·
[MCP-Atlas Phase B](docs/mcpatlas-phase-b.md) ·
[MCP-Atlas Phase C](docs/mcpatlas-phase-c.md) ·
[Scaling curve benchmark](docs/scaling-curve.md) ·
[Where to use](docs/where-to-use.md) ·
[Token saving](docs/token-saving.md) ·
[API contracts](docs/api-contracts.md) ·
[Measured results](docs/results.md) ·
[Docs index](docs/README.md)

## What this offers

| Offer | Detail |
|---|---|
| Budgeted shortlist | `route(query, token_budget=1500)` — measured 92.2% fewer schema tokens than flat on the bundled 98-tool catalogue, 4 example queries (budget-set, recall caveat in [token-saving](docs/token-saving.md)) |
| No LLM in decision path | BM25+aliases default, deterministic, millisecond, offline |
| Iterative expansion + abstention | `request_more_tools()` mid-task; abstain instead of a forced wrong tool |
| Auditable trace | tokens vs flat, latency, abstention reason, per-tool signals |
| Honest benchmarks | MCP-Atlas test n=350 cold R@10 0.3746 (bar 0.35 crossed), C@20 0.1057 (bar 0.15 not met cold); core BM25 0.167/0.020 |

```mermaid
flowchart LR
    A["MCP tools/list<br/>400-500 tools"] --> B["Catalogue"]
    B --> C["Router<br/>BM25 or embedder"]
    Q["Subtask query"] --> C
    C --> D["Shortlist within<br/>token budget"]
    C --> E["Abstain with reason"]
    D --> F["Agent loads only<br/>shortlist schemas"]
    F --> G["request_more_tools<br/>mid-task expansion"]
    G --> C
```

## Terminal demo

![Animated terminal demo: routing three queries against the bundled 98-tool catalogue, each shortlist about 92% fewer schema tokens than flat loading](docs/assets/terminal-demo.svg)

Real run on the bundled 98-tool catalogue (not a mock-up):
`python3 examples/token_savings.py` routes each query within a
1,500-token budget — mean shortlist ~1,483 tokens vs ~18,955 flat.
The saving counts only if the needed tool is shortlisted; expand
with `request_more_tools()` mid-task and measure recall on your own
queries. Replay the recording with
`asciinema play docs/assets/terminal-demo.cast`, or regenerate both
assets with `python3 docs/assets/generate_terminal_demo.py`.

## Where this is used / where it is not

Use it when:

- Your agent connects to many MCP servers / tools (dozens to
  hundreds) and schema tokens or tool-choice confusion hurt.
- You want deterministic, millisecond, zero-LLM-token routing
  (BM25 fast path), with an optional local embedder when relevance
  matters more than latency.
- Your agent can expand iteratively: route per subtask, and call
  `request_more_tools` mid-task when the loaded set is missing
  something. That is the shape the data supports.
- You need an audit trail: every decision returns a trace
  (strategy, subqueries, tokens vs flat, latency, abstention
  reason, per-tool signals).

Do **not** use it (yet) when:

- You need one-shot completeness for multi-tool tasks. Measured
  completeness@20 is 0.1057 at the best cold config (0.326
  with opt-in usage history) — one shortlist will usually miss
  some required tool. Expand iteratively or load flat.
- Your catalogue is small (≲20 tools): flat loading is simpler
  and exact.
- You need semantic matching with no embedder and vocabulary that
  never overlaps tool descriptions: BM25 cannot bridge that gap
  (measured: BM25 R@10 0.133 on MCP-Atlas). Inject an embedder.
- You need a hosted service: there is no server in this repo, so
  there is deliberately no Docker image. It is a library.

## Install

```bash
git clone https://github.com/theprodsde/toolshortlist
cd toolshortlist
pip install .            # core: stdlib only, no dependencies
pip install ".[embedding]"   # optional: sentence-transformers
```

Python ≥ 3.10. Examples also run straight from a checkout without
installing: `python3 examples/quickstart.py`.

## Quick start

Verified by running `examples/quickstart.py` (offline, no LLM):

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_mcp([
    {"name": "list_directory", "server": "filesystem",
     "description": "List the contents of a directory on disk.",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string",
                  "description": "Directory path to inspect"}}}},
    {"name": "create_issue", "server": "github",
     "description": "Create a new issue in a GitHub repository.",
     "inputSchema": {"type": "object", "properties": {
         "repo": {"type": "string", "description": "Repository name"},
         "title": {"type": "string", "description": "Issue title"}}}},
    # ... the rest of your MCP tools/list output
])

router = Router(catalogue)  # BM25+aliases, no LLM, no network
# Budget in schema tokens, not tool count: at matched token spend
# token-budgeting beat count-budgeting by +6-7 completeness points
# on MCP-Atlas (docs/expand-simulation.md). top_k is a safety cap.
result = router.route("list the contents of a directory",
                      token_budget=1_500, top_k=20)
if result.abstained:
    ...  # nothing plausible: ask / fall back, don't guess
for scored in result.tools:
    print(scored.rank, scored.tool.id, scored.score)
print(result.estimated_tokens, "vs flat", result.trace.flat_tokens)

# Mid-task escape hatch: load the next batch for a subtask,
# excluding what is already in context.
more = router.request_more_tools("create an issue in the repo",
                                 loaded=result, top_k=5)
```

Catalogues also load from a `{server: [tools]}` mapping, a
`{"tools": [...]}` tools/list response, a JSON file
(`Catalogue.from_json(path)` — including this repo's
`data/github_mcp_catalogue.json`, 98 real GitHub MCP tools), or
plain dicts / `Tool` objects (`Catalogue.from_tools(...)`).

## API in brief

- `Router(catalogue, embedder=None, strategy="auto", ...)`
  - `strategy="bm25"` — default without an embedder. BM25 over
    full schema text + mechanical, schema-only aliases (name
    words, use-when phrasing, parameter text, your `aliases`/
    `tags`). No hand-maintained synonym lists.
  - `strategy="embedding"` — default when an embedder is
    injected. Cosine over the same index text. Any callable
    `texts -> vectors` works; `SentenceTransformerEmbedder`
    (bge-base default) comes with the `embedding` extra.
  - `strategy="hybrid"` — reciprocal-rank fusion of both.
    Opt-in: hybrid won on ToolRet but lost to embedding alone on
    MCP-Atlas, so it is your call, not a default.
  - `decompose=True` — heuristic clause decomposition (0 LLM
    tokens), round-robin merge across subqueries. Default on
    when an embedder is present (Phase C lever), off for BM25.
  - `namespace_alpha=0.3` — namespace-as-feature score boost
    (Phase C lever). A boost, never a hard filter: namespace-first
    routing lost on public data.
  - `abstain_threshold=...` — plausibility floor (BM25 score, or
    cosine with an embedder; default cosine floor 0.15).
  - `cold_config=ColdConfig.recommended()` — configurable
    cold-start stages for embedding routers: comma decomposition
    (min 4 words, cap 8), clause-max + 0.03 min-max BM25 blend,
    additive discovery (+0.10) / search (+0.05) entrypoint boosts
    for namespaces in the blended top-40 (explicit
    `Tool.entrypoint_kind` metadata), namespace-MMR 0.01.
    Dev-tuned, no usage history; see
    [cold candidate](docs/mcpatlas-cold-candidate.md).
- `router.route(query, token_budget=..., top_k=20)` →
  lead with `token_budget`: cheap schemas are nearly free slots,
  a count cap wastes budget on expensive tools that rank first
  (+6–7 completeness points at matched spend, MCP-Atlas).
  `RouteResult` (`.tools`, `.ids`, `.abstained`,
  `.estimated_tokens`, `.trace`). Oversized candidates are
  skipped for smaller ones that fit the budget, and recorded in
  `trace.skipped_over_budget`.
- `router.expand(query, loaded, top_k=5)` /
  `router.request_more_tools(...)` — next batch, excluding loaded
  ids (or a previous `RouteResult`). Abstains when the catalogue
  is exhausted.
- Token counts are `ceil(utf8_bytes/4)` estimates of
  name+description+schema — a budgeting approximation, not a
  model tokenizer count. `estimate_tokens()` is exported.

Examples (all offline): `examples/quickstart.py`,
`examples/from_github_catalogue.py` (98-tool GitHub MCP catalogue:
top-5 shortlist ≈1,088 tokens vs ≈18,955 flat for that query),
`examples/embedding_callable.py` (inject-your-own embedder seam),
`examples/add_your_tools.py` (multi-server catalogue, aliases,
expand, abstain).

## Measured results (honest numbers)

Public data only for headline claims; synthetic data is demoted
to controlled ablations. Full tables, methodology and
reproduction commands: [docs/results.md](docs/results.md).

**How to read this:** there are two different products here.
The **core** router is BM25+aliases — stdlib-only, no
dependencies, millisecond latency, and weak recall. The
**embedding** router is where the recall is, and it costs
100 ms to seconds per query depending on the model. The best
number for each mode, side by side:

### Best by mode (MCP-Atlas, test split, n=350 tasks)

331 real MCP tools, multi-tool tasks, avg 4.11 gold tools/task.
Pre-declared bar: **R@10 ≥ 0.35 and completeness@20 ≥ 0.15**.
R@10 = share of gold tools in the top 10; C@20 = share of tasks
whose *entire* gold set is in the top 20.

| Mode | Config | R@10 | C@20 | Latency (see below) | Bar |
|---|---|---:|---:|---|---|
| **Core (no deps)** | BM25+aliases, stdlib only | 0.167 | 0.020 | p50 0.53 ms | ✗ |
| **Embedding, cold** | `ColdConfig.recommended()` — Qwen3-Embedding-0.6B-Q clause-max + comma decomposition + 0.03 BM25 blend + entrypoint boosts + namespace-MMR | **0.3746** (R@20 0.5116) | **0.1057** | ~2.2 s/clause on this CPU VM | R@10 ✓, C@20 ✗ |
| Hybrid | BM25+embedding RRF — won on ToolRet (below), lost to embedding alone on MCP-Atlas, so no MCP-Atlas hybrid headline is claimed | — | — | — | — |
| History (opt-in, off by default) | Phase D Qwen + usage-history prior, dev-trained | 0.511 | 0.326 | — | ✓, with caveat ↓ |

**Verdict, split honestly:** cold start **crosses the R@10 bar**
(0.3746 ≥ 0.35, dev-tuned on 150 tasks, confirmed once on the
frozen 350-task test split) but **does not meet C@20 ≥ 0.15 cold**
(0.1057). One shortlist will usually miss some required tool —
that is why the API is per-subtask expansion + abstention, not
one-shot loading.

The history arm surpasses both bars, but read it separately: a
frequency prior **alone, ignoring the query**, scores dev
R@10 0.262 on this benchmark, so much of the history gain is
trajectory-frequency bias (MCP-Atlas reuses a small set of
popular tools), not better query understanding. History is
opt-in, off by default, and never blended into the cold headline.

### MCP-Atlas: all arms (test split, n=350, unless labelled dev)

| Arm | Phase | R@10 | C@20 |
|---|---|---:|---:|
| BM25 | B | 0.133 | 0.011 |
| BM25+aliases (**core default**) | B | 0.167 | 0.020 |
| Embedding MiniLM | B | 0.207 | 0.026 |
| bge-base, decompose + full-schema + aliases + namespace-feature α=0.3 (best Phase C) | C | 0.268 | 0.057 |
| Qwen3-Embedding-0.6B-Q clause-max + discovery entrypoints, cold | D | 0.328 | 0.071 |
| **`ColdConfig.recommended()`, cold (best cold)** | D follow-up | **0.3746** | **0.1057** |
| `ColdConfig.candidate_v2()`, cold (experimental, not promoted) | D follow-up | 0.3701 (R@20 0.5130) | 0.1114 (39/350) — frozen confirmation **failed** the pre-registered ≥53/350 rule; see [confirmation](docs/benchmarks/candidate-v2-confirmation.md) |
| Qwen + usage history (opt-in, dev-trained — separate headline) | D | 0.511 | 0.326 |

Namespace-first/tree routing (the original thesis) lost badly
(R@10 0.072–0.096, C@20 0.000–0.003, Phase C) and is not a
supported mode; namespace survives only as a score feature /
MMR penalty. At n=350, deltas under ~3–4 R@10 points are noise.

Reproduce: `scripts/run_mcpatlas_baselines.py` (Phase B),
`scripts/run_phasec.py` / `--final` (Phase C dev/test),
`scripts/run_phase_d.py` (Phase D),
`scripts/analyze_cold_dev.py --clause-variants` (cold dev tuning) +
`scripts/run_cold_candidate.py` (one frozen-test confirmation; it
refuses to re-run). Details: [docs/results.md](docs/results.md).

### ToolRet: retrieval at 44k-tool scale (test split, n=6,369 queries)

44,453 tools, query-only headline (the instruction field is
target-aware and reported only as an upper bound in the phase
doc). Documentation blobs, no namespace/schema — retrieval only,
no schema-token claim. Data has no declared licence:
download-only, never vendored.

| Arm | R@10 | C@10 |
|---|---:|---:|
| BM25 | 0.383 | 0.295 |
| Embedding (MiniLM) | 0.281 | 0.225 |
| **Hybrid RRF (best here)** | **0.398** | **0.308** |

Note the flip vs MCP-Atlas: hybrid wins here, embedding alone
wins there. That is why `strategy="hybrid"` is opt-in, not a
default. Reproduce: `scripts/download_toolret.py`, then
`scripts/run_toolret_baselines.py`.

### Latency (warm, single query, 1.5-CPU VM unless labelled)

| Arm | n | p50 | Tail | Read |
|---|---:|---:|---|---|
| BM25+aliases (core) | 10,500 | 0.53 ms | p99.99 3.09 ms | True tail sample (n ≥ 10,000) |
| bge-base embedding (Phase C) | 1,050 | 104 ms | ~300 ms | Small-n: p99.99 would be the max, labelled as such |
| Qwen3-Embedding-0.6B-Q (best cold quality) | — | ~2.2 s/clause amortised on this VM | — | Not a single-query p50; serving optimisation is a separate lane |
| bge-small (**dev** serving frontier) | not recorded | 60–90 ms | p99 ~180 ms | Dev R@10 0.262 — dev only, not comparable to the test table above |
| MiniLM (**dev** serving frontier) | not recorded | 19 ms | p99 91 ms | Dev R@10 0.243 — dev only |

The trade-off in one line: core is ~200× faster at the tail
than bge and far less relevant (0.167 vs 0.3746 R@10); the
best cold quality (Qwen) costs seconds/clause on this CPU.
Pick per surface, or route BM25 first and expand with an
embedder. Reproduce: `scripts/bench_latency.py`.

### Token saving (bundled catalogue, small-n example)

98 real GitHub MCP tools, BM25 default, `token_budget=1_500`,
4 example queries: flat ≈18,955 schema tokens/turn, mean
shortlist ≈1,481 tokens = **92.2% fewer**. Read honestly: the
saving is largely set by the budget you choose, n=4 queries is
an example, not a benchmark, and it is only real if the needed
tool is in the shortlist — recall above is the ceiling. Token
counts are `ceil(utf8_bytes/4)` estimates, not a model
tokenizer. Reproduce: `python3 examples/token_savings.py`.

Success bar for the project (≥80% fewer schema tokens than flat
at 500 tools, selection accuracy within 2 points of flat) is
**not yet demonstrated**: the token number above is 98 tools
and budget-set, router recall is the current ceiling evidence,
and end-to-end selection accuracy is not yet measured with a
model in the loop.

## Development

```bash
pip install -e ".[dev]"
python3 -m pytest tests -q
python3 examples/quickstart.py
```

Benchmark scripts live in `scripts/` (see each phase doc for
reproduction commands and dataset licences/attribution:
MCP-Atlas CC BY 4.0, ToolRet download-only).

## Community & feedback

Questions, setup help, ideas and real-world token-saving
reports belong in
[Discussions](https://github.com/theprodsde/toolshortlist/discussions)
(Q&A · Ideas · Show and tell). Bugs and feature requests use
the issue forms; feedback from running it in a real agent is
especially wanted — catalogue size, flat vs shortlist tokens,
and where routing missed. See [CONTRIBUTING.md](CONTRIBUTING.md),
[SECURITY.md](SECURITY.md) and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
