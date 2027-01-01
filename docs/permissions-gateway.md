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

## Integration into Router (exact hook points)

Existing API assumed: `Tool(id, name, description, namespace,
input_schema, tags, aliases, schema_tokens, entrypoint,
entrypoint_kind)`, `Catalogue`, `Router.route(query, top_k,
token_budget, exclude, context_ids) -> RouteResult(tools:
tuple[ScoredTool], trace: RouteTrace)`, `expand` / `request_more_tools`.
`Tool` already satisfies `policy.ToolLike` structurally — no changes
to `Tool` or `Catalogue` are needed.

1. **`Router.__init__`** — add optional `policy: PolicyEngine | None`
   and `audit_sink: AuditSink | None`. Keep `None` meaning "no
   permission layer" only for local/benchmark use; a serving
   deployment must pass a policy. (Alternative, preferred if Router
   stays pure: keep Router untouched and let `Gateway` own policy —
   see step 6. Pick one owner; do not split the check across both.)

2. **`Router.route(...)` signature** — add `principal: Principal |
   None = None`. Fail closed: if `self._policy is not None and
   principal is None: raise ValueError`. A missing principal must
   never silently mean "unrestricted".

3. **`Router.route(...)` first step, before scoring / candidate
   generation** — partition, then rank the permitted half only:

```python
permitted, denied = self._policy.partition(principal, catalogue.tools)
permitted_ids = {t.id for t in permitted}
# existing scoring loop iterates `permitted`, not `catalogue.tools`;
# `exclude` is intersected with permitted_ids, and any id in
# `context_ids` outside permitted_ids is dropped before use.
```

   If candidate generation uses an index over the full catalogue, mask
   to `permitted_ids` **before** top-k truncation — truncating first
   and filtering after reintroduces both the leak and the completeness
   bug. The index itself may cover all tools (it is operator-side);
   only the candidate set handed to scoring/truncation is masked.

4. **`RouteTrace`** — add fields, all operator-facing, none returned
   to the model: `policy_version: int`, `candidate_count: int`,
   `permitted_count: int`, `denied_tool_ids: tuple[str, ...]`,
   `query_hash: str` (via `hash_query(query, salt=...)`; stop putting
   raw query text in traces if it is there today). `RouteResult.tools`
   stays exactly as-is — permitted `ScoredTool`s only.

5. **`expand` / `request_more_tools`** — same partition-then-rank path
   as `route`, re-decided fresh (policy may have changed since the
   original route). Ids the caller passes back in are re-checked
   against the permitted set and silently dropped if forbidden;
   never confirm whether a dropped id exists.

6. **Call path (outside Router)** — Router routes; it does not
   execute. Wire `Gateway` as the MCP front door:

```python
gateway = Gateway(
    tools=lambda: catalogue.tools,          # fresh snapshot per call
    policy=lambda: current_policy_engine(),  # revocation takes effect
    executor=executor_registry.call,         # resolves entrypoint_kind
    ranker=lambda q, permitted, k: [         # Router over permitted set
        s.tool for s in router.route(
            q, top_k=k, principal=principal,
            exclude=all_ids - {t.id for t in permitted},
        ).tools
    ],
    audit_sink=durable_sink,
    query_salt=secret_from_vault,
)
```

   Note the ranker adapter above uses `exclude` to restrict Router to
   the permitted subset — workable today with zero Router changes, but
   it makes Router score-then-exclude internally, so prefer hook 3
   (partition inside `route`, before candidate generation) for the
   real integration and keep the adapter only as a migration step.
   Either way the gateway's defensive re-filter guarantees no forbidden
   schema reaches the model even if the ranker misbehaves.

7. **MCP server** — advertise `mcp_tool_descriptors()`; build
   `Principal` from the authenticated session (API key / OAuth claims
   → tenant + groups) in the transport handler, then call
   `gateway.find_tool(principal, ...)` / `gateway.call_tool(...)`
   with model-supplied `query`/`tool_id`/`arguments` only.

### Integration diff sketch (illustrative, not applied)

```diff
 class Router:
-    def __init__(self, catalogue, ...):
+    def __init__(self, catalogue, ..., policy=None, audit_sink=None):
+        self._policy = policy
+        self._audit_sink = audit_sink

-    def route(self, query, top_k=..., token_budget=..., exclude=(), context_ids=()):
+    def route(self, query, top_k=..., token_budget=..., exclude=(),
+              context_ids=(), principal=None):
+        if self._policy is not None:
+            if principal is None:
+                raise ValueError("principal required when policy is set")
+            permitted, denied = self._policy.partition(
+                principal, self._catalogue.tools)
+        else:
+            permitted, denied = self._catalogue.tools, ()
+        permitted_ids = {t.id for t in permitted}
+        context_ids = tuple(i for i in context_ids if i in permitted_ids)
-        scored = self._score(query, self._catalogue.tools, ...)
+        scored = self._score(query, permitted, ...)   # rank permitted only
         ...
         trace = RouteTrace(
             ...,
+            policy_version=self._policy.version if self._policy else 0,
+            candidate_count=len(self._catalogue.tools),
+            permitted_count=len(permitted),
+            denied_tool_ids=tuple(t.id for t in denied),
+            query_hash=hash_query(query, salt=self._query_salt),
         )
```

## Performance (the 50k / p99 ≤ 200 ms kill criterion)

`partition` is O(tools × rules). At 50k tools with a handful of rules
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
