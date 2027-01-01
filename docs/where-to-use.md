# Where to use toolshortlist — and where not

## What it offers

| Offer | What you get |
|---|---|
| Budgeted shortlist | `route(query, token_budget=...)` loads only schemas that fit your per-turn budget |
| No LLM in decision path | Deterministic BM25+aliases default, millisecond, zero routing tokens |
| Optional embedder | Inject any `texts -> vectors` callable, or the `embedding` extra |
| Iterative expansion | `expand()` / `request_more_tools()` loads the next batch mid-task |
| Abstention | No plausible tool → abstain with a reason, instead of a forced wrong tool |
| Auditable trace | Strategy, subqueries, tokens vs flat, latency, skipped-over-budget |
| Honest benchmarks | Public data, losses published, cold vs history never blended |

## Use it when

- Your agent connects to dozens–hundreds of MCP tools and
  schema tokens or tool-choice confusion hurt.
- You route per subtask and can expand mid-task — the shape
  the data supports (one-shot completeness is weak, see README).
- You need deterministic, offline, zero-LLM-token routing, or
  can inject a local embedder for relevance.

## Do not use it (yet) when

- You need one-shot completeness for multi-tool tasks:
  completeness@20 is 0.106 cold at best config — expand
  iteratively or load flat.
- Catalogue is small (≲20 tools): flat is simpler and exact.
- Vocabulary never overlaps tool descriptions and you cannot
  inject an embedder: BM25 R@10 was 0.133 on MCP-Atlas.
- You need a hosted service: this is a library, no server,
  deliberately no Docker image.

Setup and measured saving: [token-saving.md](token-saving.md).
Contracts: [api-contracts.md](api-contracts.md).
