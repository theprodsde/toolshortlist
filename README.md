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
[Measured results](#measured-results-honest-numbers) and the bar
we set ourselves was **not met** — read that before adopting.

Docs:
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
[Docs index](docs/README.md)

## What this offers

| Offer | Detail |
|---|---|
| Budgeted shortlist | `route(query, token_budget=1500)` — measured 92.2% fewer schema tokens than flat on the bundled 98-tool catalogue (budget-set, recall caveat in [token-saving](docs/token-saving.md)) |
| No LLM in decision path | BM25+aliases default, deterministic, millisecond, offline |
| Iterative expansion + abstention | `request_more_tools()` mid-task; abstain instead of a forced wrong tool |
| Auditable trace | tokens vs flat, latency, abstention reason, per-tool signals |
| Honest benchmarks | MCP-Atlas cold R@10 0.375 (bar 0.35 crossed), C@20 0.106 (bar 0.15 not met cold) |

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
  completeness@20 is 0.057 at the best config (below) — one
  shortlist will usually miss some required tool. Expand
  iteratively or load flat.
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
`examples/embedding_callable.py` (inject-your-own embedder seam).

## Measured results (honest numbers)

Public data only for headline claims; synthetic data is demoted
to controlled ablations. Full reports:
[Phase A](docs/toolret-phase-a.md) ·
[Phase B](docs/mcpatlas-phase-b.md) ·
[Phase C](docs/mcpatlas-phase-c.md) ·
[Phase D](docs/mcpatlas-phase-d.md) ·
[cold candidate](docs/mcpatlas-cold-candidate.md) ·
[expand simulation](docs/expand-simulation.md).

**MCP-Atlas** (331 real MCP tools, multi-tool tasks, avg 4.11 gold
tools/task; Phase C, test split). Pre-declared bar: R@10 ≥ 0.35
and completeness@20 ≥ 0.15. **Bar not met.**

| Arm | R@10 | C@20 | P@1 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 0.133 | 0.011 | 0.111 | 0.195 |
| BM25+aliases | 0.167 | 0.020 | 0.126 | 0.218 |
| Embedding (MiniLM, Phase B) | 0.207 | 0.026 | 0.194 | 0.295 |
| Best Phase C: decompose + bge-base full-schema + aliases + namespace-feature α=0.3 | **0.268** | **0.057** | 0.246 | 0.366 |
| Namespace tree routing | 0.072–0.096 | 0.000–0.003 | — | — |
| Phase D cold: Qwen3-Embedding-0.6B-Q clause-max + discovery entrypoints | 0.328 | 0.071 | — | — |
| Cold candidate: comma decomposition + BM25 blend + entrypoint boosts + namespace-MMR (`ColdConfig`) | **0.375** | **0.106** | — | — |
| Phase D + usage history (opt-in, dev-trained) | **0.511** | **0.326** | — | — |

Phase D read: with usage history the bar is surpassed
(0.511 ≥ 0.35, 0.326 ≥ 0.15). The cold candidate (dev-tuned,
one frozen-test confirmation) **crosses the R@10 bar cold**
(0.375 ≥ 0.35) and lifts completeness to 0.106, but
**C@20 ≥ 0.15 is still not met cold**. A frequency prior alone scores dev R@10 0.262
on this benchmark, so much of the history gain is
trajectory-frequency bias — history is opt-in, off by default,
and never blended into the cold-start headline. See
[Phase D](docs/mcpatlas-phase-d.md) for the full caveat and
latency trade-off (Qwen quality costs seconds/query on CPU).

Straight read: real improvement over Phase B (+6 R@10 points),
still far from one-shot completeness — loaded-set size for
completeness is >100 tools at p50. That is why the API is built
around per-subtask expansion + abstention, not one-shot magic.
Namespace-first routing (the original thesis) lost; what won was
decomposition + full-schema embedding + aliases, with namespace
kept only as a score feature. Hybrid BM25+embedding also lost to
embedding alone here. Discovery/orientation tools remain the hole
(action R@10 0.322 vs discovery 0.137).

**ToolRet** (44,453 tools, query-only headline, test split):
BM25 R@10 0.383, embedding 0.281, **hybrid RRF R@10 0.398**
(completeness@10 0.308). ToolRet tools are documentation blobs
with no namespace/schema, so this measures retrieval only; its
data has no declared licence and is download-only, never vendored.

**Latency** (warm, single query, 1.5-CPU VM; Phase C): BM25+aliases
p50 0.53 ms, p99.99 3.09 ms (n=10,500); bge embedding p50 104 ms,
tail ~300 ms (n=1,050, so p99.99 = max, labelled as such);
decomposition ~250–500 ms. The fast path is ~200× faster at the
tail and much less relevant — pick per surface, or route BM25
first and expand with embedding.

Success bar for the project (≥80% fewer schema tokens than flat
at 500 tools, selection accuracy within 2 points of flat) is
**not yet demonstrated**; router recall above is the current
ceiling evidence, and end-to-end selection accuracy is not yet
measured with a model in the loop.

## Development

```bash
python3 -m unittest discover -s tests -v   # stdlib only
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
