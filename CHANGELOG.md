# Changelog

## [Unreleased]

- OSS community surface: CONTRIBUTING, SECURITY,
  CODE_OF_CONDUCT, issue forms (bug/feature/feedback),
  discussion templates, PR template.

## 0.1.0 (unreleased, local)

- First package: `src/toolshortlist/` (stdlib-only core,
  Apache-2.0), `pyproject.toml` with optional `embedding` extra.
- `Catalogue.from_mcp` / `from_json` / `from_tools`;
  `Router.route(query, top_k, token_budget)` with BM25+aliases
  no-LLM default, optional embedder callable, hybrid RRF,
  heuristic decomposition, namespace-as-feature boost.
- Iterative `expand()` / `request_more_tools()` escape hatch,
  abstention, auditable `RouteTrace`, token estimation.
- Offline examples and README with honest Phase A/C numbers
  (Phase C bar not met: R@10 0.268 vs 0.35, C@20 0.057).
