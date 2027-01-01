# Permissions and MCP gateway

Provider-neutral, no-LLM, permission-aware routing: `toolshortlist.policy` + `toolshortlist.gateway` (pure stdlib, Python >= 3.10).

Kill criteria this lane is judged against (unchanged): cold C@20
< 0.15 after completeness work, **or** p99 serving > 200 ms at 50k
tools → park. The permission layer must not be what blows the latency
budget; see "Performance" below.

## Files

| File | What it is |
|---|---|
| `src/toolshortlist/policy.py` | `Principal`, `PolicyRule`, `PolicyEngine` (deny-by-default, deny-overrides-allow), `AuditRecord`/`AuditSink`, `hash_query` |
| `src/toolshortlist/gateway.py` | `Gateway.find_tool` / `Gateway.call_tool`, `ToolRecord` (mirror of `Tool`), default lexical ranker, MCP tool descriptors |
| `tests/test_policy_gateway.py` | Tenant isolation, deny-overrides, pre-filter-before-ranking, call-time revocation, audit privacy, executor delegation |
| `src/toolshortlist/router.py` | `Router(policy=...)` pre-filter before scoring in every strategy; permitted-only trace counts |
| `tests/test_router_integration.py` | Zero-leak trace, filter-before-scoring rank flip, permitted-only oracle, revocation, gateway+router |

Run: `python -m pytest tests/test_policy_gateway.py -q`

## Design in one paragraph

The model sees two MCP tools — `find_tool` and `call_tool` — however
large the catalogue behind them is. `find_tool` snapshots the
catalogue, **partitions it by policy before any ranking**, ranks only
the permitted subset, defensively re-filters the ranker's output,
trims to `top_k`/`token_budget`, audits a salted hash of the query
(never the raw text), and returns permitted schemas only — no denied
ids, no denied counts, no entrypoints. `call_tool` re-decides
permission against the *current* policy (a `find_tool` result is not a
capability, so revocation bites immediately), raises one generic
`ToolUnavailableError` for unknown and forbidden ids alike (no
enumeration oracle), and delegates execution to an injected executor
callable. The gateway never imports or runs a tool entrypoint itself.
`Principal` comes from the authenticated transport session; the MCP
descriptors deliberately expose no tenant/principal fields for the
model to fill in.

Why pre-filter instead of post-filter: post-filtering a ranked top-k
leaks forbidden-tool existence (short/empty shortlists) and breaks
multi-tool completeness (forbidden tools consume top-k slots that
permitted tools needed). Pre-filtering ranks within the permitted set,
so top-k completeness is measured against what the caller may actually
use — which is the wedge claim.

Policy semantics: deny by default; any matching deny rule beats any
allow rule (no ordering to get wrong); a rule matches when every
non-empty selector (tenant / principal / group / namespace / tag /
tool id) matches; empty selector = wildcard for that dimension, so an
all-empty allow rule is an explicit allow-everything. Tag selectors
are any-of, the safe direction for deny rules.

## Router integration (implemented)

`Router` owns the pre-filter; `Gateway` is the MCP front door and
can delegate ranking to that same router. One policy engine, one
owner of the decision per layer, no split check:

```python
from toolshortlist import (Catalogue, Effect, PolicyEngine,
                           PolicyRule, Principal, Router)
from toolshortlist.gateway import Gateway

policy = PolicyEngine([
    PolicyRule("allow-readers", Effect.ALLOW,
               tenant_ids=frozenset({"tenant-1"}),
               groups=frozenset({"readers"}),
               namespaces=frozenset({"filesystem", "github"})),
])
router = Router(catalogue, policy=policy)
principal = Principal("user-1", "tenant-1", frozenset({"readers"}))

result = router.route("list open pull requests", top_k=5,
                      token_budget=1500, principal=principal)
more = router.expand("create an issue", loaded=result,
                     principal=principal)

gateway = Gateway(tools=catalogue.tools, policy=policy,
                  executor=executor_registry.call, router=router,
                  audit_sink=durable_sink, query_salt=secret)
found = gateway.find_tool(principal, "list open pull requests")
```

Semantics, all enforced by `tests/test_router_integration.py`:

- **Fail closed.** Policy set + no `principal` raises; principal
  supplied to a policy-free router raises instead of silently
  routing unrestricted. No policy at all remains the
  local/benchmark mode.
- **Pre-filter before scoring, every strategy** (BM25, embedding,
  hybrid, cold): the permitted set is decided fresh per call, and
  scoring restricts to it before ranking/truncation. BM25 corpus
  statistics (N, df, average length), the namespace-boost index,
  prior normalisation, discovery injection and ANN `allowed_ids`
  masking are all permitted-only, so a forbidden tool cannot move
  a permitted tool's score either. Routing with a policy equals
  routing a catalogue that only contained the permitted tools
  (the permitted-only oracle test), for every strategy.
- **Zero-leak trace.** `RouteTrace.policy_version` and
  `allowed_count` record the pre-filter; `catalogue_size` and
  `flat_tokens` then describe the permitted universe, and
  `excluded_ids` / `skipped_over_budget` / `injected_ids` never
  name a forbidden tool (ids the caller passes back in that are
  forbidden or unknown are dropped, not echoed). An empty
  permitted set abstains with the same reason as a query with no
  match. The trace still contains the raw query text (pre-existing
  field): it is operator/caller-facing audit, never return it to
  the model — `Gateway.find_tool` does not.
- **Revocation is immediate.** Policy is re-decided on every
  `route`/`expand`/`find_tool`, and `call_tool` re-decides again.
  Decisions within one call must all carry the same policy
  version; a mutation mid-partition retries (bounded), then fails
  closed rather than ranking under a mixed-version policy.
- **Gateway + router contract.** `Gateway(router=...)` requires
  the router to carry a policy, the *same* `PolicyEngine`
  instance the gateway currently resolves, and a catalogue with
  the same tool ids as the gateway snapshot; divergence fails
  loud at `find_tool` instead of ranking a stale/divergent set.
  The gateway still partitions first and defensively re-filters
  the router's output, and audits the policy version the router
  actually ranked under. `ranker=` remains for custom rankers
  over the permitted subset; pass one or the other, not both.

## Performance (the 50k / p99 ≤ 200 ms kill criterion)

Policy evaluation is O(tools × rules) per `route`/`find_tool` (gateway + router each evaluate; no permitted-set cache yet). At 50k tools with a handful of rules
that is fine in Python only if it stays a tight loop — measure it as
part of the serving benchmark, do not assume. If it shows up in p99,
cache the permitted-id set keyed by `(tenant_id, principal_id,
groups, policy_version)` and invalidate on version change (every
mutation bumps `version`, which is what makes this cache safe).
Revocation latency then equals cache invalidation on version bump —
still immediate for `call_tool`, which re-decides the single tool
directly and never uses the cached set. Report partition cost inside
the same p99/p99.9/p99.99 table as routing; a permission layer that
is fast at p50 and slow at p99.99 fails the wedge bar.

## Audit & privacy rules

- Audit records contain a salted HMAC of the query, its length, tool
  ids returned/denied, principal/tenant, policy version, outcome —
  never raw query text, never call arguments, never executor error
  messages (exception type only).
- Denied ids/counts are operator-facing only. Returning them, or a
  result whose size reveals them, defeats the pre-filter.
- Use a real secret salt (vault/env, rotatable) in production; plain
  SHA-256 of a short query is dictionary-reversible.
- Sink failures propagate: an unauditable operation fails rather than
  proceeding silently. Pick a sink (append-only file/queue/table)
  whose availability you are willing to couple to serving.
- One record is written after a call's outcome is known; a process
  crash mid-execution can lose that record. If that gap matters, emit
  a pre-execution "decision=allow" record as well.

## Explicitly not in this lane

Authentication itself (who the principal is), argument validation
against `input_schema` (do it in the executor layer, e.g. jsonschema),
executor sandboxing/egress control, rate limiting, and policy storage/
distribution (rules are in-memory; load them from config/DB into
`PolicyEngine.replace_rules` on change). Each is a separate, named
follow-up — none should be smuggled into the router.
