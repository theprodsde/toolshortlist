# API contracts

Public surface (`toolshortlist.__all__`): `Catalogue`,
`Router`, `Tool`, `ScoredTool`, `RouteResult`, `RouteTrace`,
`ColdConfig`, `PriorConfig`, `UsageHistory`, `Embedder`,
`SentenceTransformerEmbedder`, `decompose_query`,
`estimate_tokens`. Pre-1.0: contracts below are the intended
stable core; tuning defaults may change with benchmark
evidence, shapes should not.

## Catalogue

```python
from toolshortlist import Catalogue

catalogue = Catalogue.from_mcp(tools_list)   # list, {server: [tools]}, or {"tools": [...]}
catalogue = Catalogue.from_json("tools.json")
catalogue = Catalogue.from_tools([tool_dict_or_Tool, ...])
```

Contract: tool ids are stable and unique; `Tool` requires
non-empty `id` and `name` (`ValueError` otherwise);
`entrypoint_kind` is `""`, `"discovery"` or `"search"` —
explicit metadata, never inferred from the name.
`schema_tokens` is estimated from name+description+schema
unless supplied.

## Router

```python
from toolshortlist import Router

router = Router(catalogue)                    # BM25+aliases, no LLM
router = Router(catalogue, embedder=callable) # embedding default
result = router.route("list open pull requests",
                      token_budget=1_500, top_k=20)
more = router.request_more_tools("create an issue", loaded=result)
```

Contract:

- Deterministic for a fixed catalogue/config/query; no network,
  no LLM call in any strategy.
- `route` never exceeds `token_budget` in estimated tokens;
  oversized candidates are skipped for smaller ones and named
  in `trace.skipped_over_budget`.
- `result.abstained` means load nothing: no plausible tool, or
  none fits. `trace.abstain_reason` says why.
- `expand`/`request_more_tools` exclude already-loaded ids and
  abstain when the catalogue is exhausted.
- Usage history is opt-in (`with_history(...)`), off by
  default, and its boosts are visible in the trace.

## Result and trace

`RouteResult.tools` is ranked `ScoredTool(tool, score, rank,
signals)`; `.ids`, `.estimated_tokens`, `.abstained` are
convenience views. `RouteTrace` records strategy, subqueries,
catalogue size, tokens vs flat, latency, budget, abstention
and expansion state — enough to audit a decision afterwards.

## Errors

Invalid `Tool` construction raises `ValueError`. Routing a
query with no plausible match is not an error: it abstains.
Token counts everywhere are `estimate_tokens()` estimates
(`ceil(utf8_bytes/4)`), a budgeting approximation.
