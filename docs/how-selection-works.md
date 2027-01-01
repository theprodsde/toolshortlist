# How selection works

One query in, a budgeted shortlist (or an abstention) out, with a
trace explaining the decision. No LLM is in the decision path in
any strategy. This page describes the implemented pipeline; the
measured quality of each arm — including where it loses — is in
[results.md](results.md). Read the honest summary first:
one-shot completeness is weak (cold completeness@20 0.106 on
MCP-Atlas), so the intended shape is **route per subtask, expand
mid-task, abstain instead of guessing**.

## The pipeline

```text
query
  │  1. (optional) decompose into clause subqueries
  ▼
rank every tool          BM25 · embedding cosine · hybrid RRF
  │  2. plausibility floor → candidates (or none → abstain)
  │  3. optional boosts: namespace feature, usage history,
  │     cold-config entrypoint/MMR stages
  ▼
apply budget             top_k count cap AND token_budget cap;
  │                      oversized candidates skipped for smaller
  │                      ones that fit, recorded in the trace
  ▼
RouteResult              ranked ScoredTool list + RouteTrace,
                         or abstained=True with a reason
```

### 1. What text is matched

Each tool is indexed as one text: namespace words + name words
(`list_pull_requests` → "list pull requests") + description +
parameter names/descriptions, plus a mechanical alias text
("use when you need to list pull requests" + first description
sentence + parameter text + your `aliases`/`tags`). Everything
derives from the schema you supplied — there is no hand-maintained
synonym or stop-word list in the package.

### 2. Ranking strategies

`Router(catalogue, strategy="auto")` picks by what you injected:

| Strategy | When | Score | Character |
|---|---|---|---|
| `bm25` | Default, no embedder | BM25 over index text | Millisecond, deterministic, offline; weakest relevance (MCP-Atlas R@10 0.167) |
| `embedding` | Default when an embedder is passed | Cosine over index text | Strongest measured arm; needs a model (local extra or your callable) |
| `hybrid` | Opt-in only | Reciprocal-rank fusion of both | Won on ToolRet, lost to embedding alone on MCP-Atlas — your call |

An embedder is any callable `texts -> vectors`; the
`toolshortlist[embedding]` extra provides
`SentenceTransformerEmbedder`. Asking for `embedding`/`hybrid`
without one raises `ValueError` at construction.

Multi-intent queries: with `decompose=True` (default on when an
embedder is present, off for BM25) the query is split heuristically
into clause subqueries — full prompt first, then clauses of ≥4
words split on sentence/sequencing boundaries — each tool keeps its
best subquery score, and `trace.subqueries` shows the split. Zero
LLM tokens; it is string surgery, not understanding.

### 3. The plausibility floor and abstention

Candidates must clear a floor: BM25 score > 0 by default, cosine
> 0.15 with an embedder (unrelated text still scores ~0.2–0.4 with
bge-style models, so 0 would never abstain). Tune with
`abstain_threshold=...` per embedder. If nothing clears it — or
nothing fits the budget, or expansion has exhausted the catalogue —
the result is `abstained=True`, `tools=()`, and
`trace.abstain_reason` says which. **Abstention means load
nothing**: ask, fall back to flat, or rephrase — do not force the
least-bad tool into context.

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_mcp([
    {"name": "list_directory", "server": "filesystem",
     "description": "List the contents of a directory on disk."},
    {"name": "create_issue", "server": "github",
     "description": "Create a new issue in a GitHub repository."},
])
router = Router(catalogue)

nothing = router.route("quantum chromodynamics lattice")
print(nothing.abstained, nothing.tools)
print(nothing.trace.abstain_reason)
# True ()
# no tool matched the query above the abstention threshold
```

### 4. Budget: lead with `token_budget`, cap with `top_k`

`route(query, token_budget=1_500, top_k=20)` applies both caps:
at most `top_k` tools (default 10) **and** at most `token_budget`
estimated schema tokens in total. Candidates are taken in rank
order; one that does not fit is skipped in favour of smaller ones
that do, and named in `trace.skipped_over_budget`. Lead with the
token budget — at matched token spend it beat count-budgeting by
+6–7 completeness points on MCP-Atlas, because cheap schemas are
nearly free slots. `budget=` is an alias; passing both with
different values, a negative budget, an empty query, or
`top_k < 1` raises `ValueError`.

Token counts are `ceil(utf8_bytes/4)` estimates over
name+description+schema unless you supplied `schema_tokens` — a
budgeting approximation, not a model tokenizer count.
`result.estimated_tokens` vs `result.trace.flat_tokens` is the
saving for that query.

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_json("data/github_mcp_catalogue.json")
router = Router(catalogue)

result = router.route("list open pull requests in a repository",
                      token_budget=1_500, top_k=20)
print(result.estimated_tokens, "vs flat", result.trace.flat_tokens)
print("skipped over budget:", result.trace.skipped_over_budget)
for scored in result.tools:
    print(scored.rank, scored.tool.id,
          round(scored.score, 3), scored.signals)
```

### 5. Expansion: the mid-task escape hatch

One shortlist will often miss a tool a multi-step task needs.
`expand(query, loaded=...)` — alias `request_more_tools(...)`,
named for the agent-facing tool — routes again excluding
already-loaded ids. `loaded` accepts a previous `RouteResult` or
any iterable of ids; `top_k` defaults to 5 and `token_budget`
works the same as in `route`. It abstains when every catalogue
tool is already loaded. Route per subtask and expand on miss;
that is the shape the data supports.

```python
from toolshortlist import Catalogue, Router

catalogue = Catalogue.from_mcp([
    {"name": "list_directory", "server": "filesystem",
     "description": "List the contents of a directory on disk."},
    {"name": "read_file", "server": "filesystem",
     "description": "Read the full contents of a text file."},
    {"name": "create_issue", "server": "github",
     "description": "Create a new issue in a GitHub repository."},
])
router = Router(catalogue)

first = router.route("list the contents of a directory",
                     token_budget=1_500, top_k=1)
print("loaded:", first.ids)

more = router.request_more_tools("read a text file",
                                 loaded=first, top_k=2,
                                 token_budget=1_500)
print("expanded:", more.ids, "expansion:", more.trace.expansion)
# loaded: ('filesystem/list_directory',)
# expanded: ('filesystem/read_file',) expansion: True
```

Hand the shortlist to your agent/model as MCP-shaped dicts with
`scored.tool.to_mcp()` (`name`/`description`/`inputSchema`, plus
`server` when namespaced) — or map ids back to your own tool
objects; ids are stable for a fixed catalogue.

### 6. Reading the trace

Every result carries a `RouteTrace`: `strategy`, `score_kind`,
`subqueries`, `catalogue_size`, `estimated_tokens`,
`flat_tokens`, `token_budget`, `latency_ms`, `abstained` +
`abstain_reason`, `expansion`, `excluded_ids`,
`skipped_over_budget`, and per-tool `signals` on each
`ScoredTool` (`bm25_score`, or `embedding_cosine`, or both ranks
under hybrid; boost terms when boosts are on). Log it: when a
route misses in production, the trace is how you tell a vocabulary
gap (fix the description/alias) from a budget skip (raise the
budget) from a floor abstention (tune the threshold).

## Optional levers (all off unless you ask)

- `namespace_alpha=0.3` — namespace-as-feature boost:
  `score *= 1 + alpha * normalised namespace match`. A boost,
  never a hard filter; namespace-first routing lost on public data.
- `cold_config=ColdConfig.recommended()` — embedding-only
  cold-start stages (comma decomposition, clause-max cosine +
  small BM25 blend, discovery/search entrypoint boosts,
  namespace-MMR). Dev-tuned; crossed the R@10 bar cold, C@20 bar
  still not met. Requires an embedder.
- Usage history — `UsageHistory.from_episodes([...])` +
  `PriorConfig(...)` via `Router(..., history=...)` or
  `router.with_history(...)`. Opt-in because it encodes workload
  repetitiveness: it lifted MCP-Atlas to R@10 0.511 / C@20 0.326,
  but a frequency prior alone scores dev R@10 0.262 there, so much
  of the gain is trajectory-frequency bias. Never blend history
  numbers into a cold-start claim. Boosts are bounded
  multiplicative factors and visible in `signals`.

## What selection is not

- Not a model call: the router never asks an LLM which tool to use;
  your model still picks among the shortlisted schemas as usual.
- Not completeness: if the right tool is not in the shortlist, the
  model cannot call it. Recall is the ceiling — measure it on your
  catalogue (see [token-saving.md](token-saving.md#measure-yours))
  and expand per subtask.
- Not semantic without an embedder: BM25 cannot bridge vocabulary
  that never overlaps your descriptions. Add aliases or inject an
  embedder.

Next: [adding your tools](adding-tools.md) ·
[run it in the terminal](run-in-terminal.md) ·
[measured results](results.md)
