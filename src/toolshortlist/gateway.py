"""MCP-style gateway: ``find_tool`` + ``call_tool`` over a policy filter.

The model sees exactly two tools, however large the catalogue behind
them is:

* ``find_tool(query, top_k, token_budget)`` -- permission pre-filter
  first, ranking second, over the permitted subset only. Returns
  schemas of permitted tools and nothing else: no denied ids, no
  denied counts, no entrypoints.
* ``call_tool(tool_id, arguments)`` -- permission is re-checked at
  call time against the *current* policy, so a revocation between
  ``find_tool`` and ``call_tool`` takes effect immediately. Execution
  is delegated to an injected executor callable; the gateway itself
  never imports, resolves, or runs a tool entrypoint.

Provider-neutral and LLM-free by construction: ranking is either an
injected callable over the permitted subset, or a policy-carrying
toolshortlist ``Router`` (``Gateway(router=...)``) which pre-filters
by the same policy before scoring. The default ranker here is a
small lexical scorer so the module is usable and testable standalone.

The ``Principal`` always comes from the authenticated transport
session, never from model-supplied arguments. The MCP descriptors at
the bottom therefore deliberately have no tenant/principal fields.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from toolshortlist.policy import (
    AuditRecord,
    AuditSink,
    NullAuditSink,
    PolicyEngine,
    Principal,
    hash_query,
)

__all__ = [
    "CallToolResult",
    "Executor",
    "FindToolResult",
    "Gateway",
    "Ranker",
    "RouterLike",
    "ToolRecord",
    "ToolSchema",
    "ToolUnavailableError",
    "lexical_ranker",
    "mcp_tool_descriptors",
]


@dataclass(frozen=True, slots=True)
class ToolRecord:
    """Standalone mirror of toolshortlist's ``Tool`` fields.

    The gateway accepts any object with these attributes (duck-typed),
    so the real ``Tool``/``Catalogue`` plug in without conversion; this
    record exists so the module and its tests stand alone.
    """

    id: str
    name: str
    description: str
    namespace: str
    input_schema: Mapping[str, Any]
    tags: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    schema_tokens: int = 0
    entrypoint: str | None = None
    entrypoint_kind: str | None = None

    def __post_init__(self) -> None:
        for name in ("id", "name", "namespace"):
            if not getattr(self, name).strip():
                raise ValueError(f"{name} must be non-empty")
        if self.schema_tokens < 0:
            raise ValueError("schema_tokens must be >= 0")
        # Defensive copies: callers must not mutate a live catalogue
        # entry (or a schema already handed to a model) after the fact.
        object.__setattr__(self, "input_schema", dict(self.input_schema))
        object.__setattr__(self, "tags", tuple(self.tags))
        object.__setattr__(self, "aliases", tuple(self.aliases))


class Ranker(Protocol):
    """Ranks *permitted* tools for a query. Must not see forbidden ones.

    The gateway re-filters whatever the ranker returns, so a buggy
    ranker still cannot leak a schema. For toolshortlist's own
    ``Router`` prefer ``Gateway(router=...)`` instead: the router
    then receives the principal and pre-filters before scoring,
    rather than ranking a permitted subset handed to it.
    """

    def __call__(
        self, query: str, permitted_tools: tuple[Any, ...], top_k: int
    ) -> Sequence[Any]: ...


class RouterLike(Protocol):
    """Structural subset of ``toolshortlist.Router`` the gateway needs.

    The router must carry the *same* ``PolicyEngine`` instance as
    the gateway: two divergent policies would make the audit
    record's permitted count disagree with the set actually ranked,
    so the gateway fails loud instead of intersecting silently.
    """

    policy: PolicyEngine | None
    catalogue: Any

    def route(self, query: str, top_k: int = ..., *,
              token_budget: int | None = ...,
              principal: Principal | None = ...) -> Any: ...


class Executor(Protocol):
    """Runs one tool. Injected; the gateway never executes anything."""

    def __call__(
        self, tool_id: str, arguments: Mapping[str, Any], principal: Principal
    ) -> Any: ...


class ToolUnavailableError(Exception):
    """Raised for unknown *and* forbidden tools, indistinguishably.

    Distinct errors would let a model enumerate forbidden tool ids by
    probing. The audit record (operator-facing) keeps the real reason.
    """

    def __init__(self, tool_id: str) -> None:
        super().__init__("tool is not available")
        self.tool_id = tool_id


@dataclass(frozen=True, slots=True)
class ToolSchema:
    """What the model may see of a permitted tool. No entrypoint, ever."""

    id: str
    name: str
    description: str
    namespace: str
    input_schema: Mapping[str, Any]
    schema_tokens: int = 0

    @classmethod
    def from_tool(cls, tool: Any) -> ToolSchema:
        return cls(
            id=tool.id,
            name=tool.name,
            description=tool.description,
            namespace=tool.namespace,
            input_schema=dict(tool.input_schema),
            schema_tokens=int(getattr(tool, "schema_tokens", 0)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "namespace": self.namespace,
            "input_schema": dict(self.input_schema),
            "schema_tokens": self.schema_tokens,
        }

    def to_mcp_dict(self) -> dict[str, Any]:
        """MCP tool shape; ``name`` is the id so ``call_tool`` round-trips."""
        return {
            "name": self.id,
            "description": self.description,
            "inputSchema": dict(self.input_schema),
        }


@dataclass(frozen=True, slots=True)
class FindToolResult:
    """Permitted shortlist only -- no denied ids or counts leak here."""

    tools: tuple[ToolSchema, ...]
    trace_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "tools": [tool.to_dict() for tool in self.tools],
            "trace_id": self.trace_id,
        }


@dataclass(frozen=True, slots=True)
class CallToolResult:
    tool_id: str
    output: Any
    trace_id: str


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall(text.lower()))


def lexical_ranker(
    query: str, permitted_tools: tuple[Any, ...], top_k: int
) -> tuple[Any, ...]:
    """Default no-LLM ranker: token overlap over name/description/tags.

    Deterministic (ties break on tool id) and returns only tools with
    at least one overlapping token, so an unrelated query returns an
    empty shortlist instead of padding it with irrelevant schemas.
    Production ranking is toolshortlist's Router; this exists so the
    gateway is complete and testable on its own.
    """
    query_tokens = _tokens(query)
    if not query_tokens:
        return ()
    scored: list[tuple[int, str, Any]] = []
    for tool in permitted_tools:
        haystack = _tokens(
            " ".join(
                [
                    tool.name,
                    tool.description,
                    tool.namespace,
                    " ".join(tool.tags),
                    " ".join(getattr(tool, "aliases", ())),
                ]
            )
        )
        score = len(query_tokens & haystack)
        if score:
            scored.append((-score, tool.id, tool))
    scored.sort(key=lambda item: (item[0], item[1]))
    return tuple(tool for _, _, tool in scored[:top_k])


class Gateway:
    """Permission-aware ``find_tool``/``call_tool`` over a catalogue.

    ``tools`` and ``policy`` may each be a value or a zero-arg provider
    callable. Providers are resolved on *every* operation, which is
    what makes call-time revocation and catalogue updates take effect
    without restarting the gateway.
    """

    def __init__(
        self,
        *,
        tools: Sequence[Any] | Callable[[], Sequence[Any]],
        policy: PolicyEngine | Callable[[], PolicyEngine],
        executor: Executor,
        ranker: Ranker | None = None,
        router: RouterLike | None = None,
        audit_sink: AuditSink | None = None,
        query_salt: bytes | str | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if ranker is not None and router is not None:
            raise ValueError("pass ranker or router, not both")
        if router is not None:
            if not callable(getattr(router, "route", None)):
                raise TypeError("router must provide route(...)")
            if getattr(router, "policy", None) is None:
                raise ValueError(
                    "router must carry a policy (Router(policy=...)) "
                    "so find_tool pre-filters before scoring; a "
                    "policy-free router would score forbidden tools "
                    "and rely on the gateway re-filter alone")
        self._tools_source = tools
        self._policy_source = policy
        self._executor = executor
        self._router = router
        self._ranker: Ranker = ranker if ranker is not None else lexical_ranker
        self._audit_sink: AuditSink = (
            audit_sink if audit_sink is not None else NullAuditSink()
        )
        self._query_salt = query_salt
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        if not callable(tools):
            self._validated_snapshot(tuple(tools))  # fail fast on dup ids

    # -- internals -----------------------------------------------------

    @staticmethod
    def _validated_snapshot(tools: tuple[Any, ...]) -> tuple[Any, ...]:
        seen: set[str] = set()
        for tool in tools:
            if tool.id in seen:
                raise ValueError(f"duplicate tool id: {tool.id!r}")
            seen.add(tool.id)
        return tools

    def _snapshot_tools(self) -> tuple[Any, ...]:
        source = self._tools_source
        tools = tuple(source()) if callable(source) else tuple(source)
        return self._validated_snapshot(tools)

    def _current_policy(self) -> PolicyEngine:
        source = self._policy_source
        return source() if callable(source) else source

    def _audit(self, record: AuditRecord) -> None:
        # Deliberately not swallowed: if auditing is broken, the
        # operation should fail rather than proceed unaudited. Choose a
        # sink whose failure mode you accept (see README).
        self._audit_sink.record(record)

    def _new_trace_id(self) -> str:
        return uuid.uuid4().hex

    def _timestamp(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat()

    # -- MCP surface ---------------------------------------------------

    def find_tool(
        self,
        principal: Principal,
        query: str,
        *,
        top_k: int = 5,
        token_budget: int | None = None,
    ) -> FindToolResult:
        """Return schemas of permitted tools relevant to ``query``.

        Order is the security property: snapshot -> policy partition ->
        rank permitted subset -> defensive re-filter -> budget trim ->
        audit (hashed query) -> return. The ranker and the model only
        ever see permitted tools.
        """
        if not query.strip():
            raise ValueError("query must be non-empty")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if token_budget is not None and token_budget < 1:
            raise ValueError("token_budget must be >= 1 when provided")

        policy = self._current_policy()
        catalogue = self._snapshot_tools()
        permitted, denied = policy.partition(principal, catalogue)
        permitted_by_id = {tool.id: tool for tool in permitted}

        ranked: Sequence[Any]
        audit_policy_version = policy.version
        if self._router is not None:
            ranked, audit_policy_version = self._rank_with_router(
                principal, query, top_k, token_budget, policy,
                catalogue)
        else:
            ranked = self._ranker(query, permitted, top_k)

        # Defensive re-filter: even a compromised/buggy ranker cannot
        # smuggle a forbidden schema past this point.
        selected: list[Any] = []
        seen: set[str] = set()
        spent = 0
        for candidate in ranked:
            cid = getattr(candidate, "id", None)
            tool = permitted_by_id.get(cid) if isinstance(cid, str) else None
            if tool is None or tool.id in seen:
                continue
            cost = int(getattr(tool, "schema_tokens", 0))
            if token_budget is not None and spent + cost > token_budget:
                continue  # skip oversized, keep scanning for smaller fits
            selected.append(tool)
            seen.add(tool.id)
            spent += cost
            if len(selected) >= top_k:
                break

        trace_id = self._new_trace_id()
        self._audit(
            AuditRecord(
                trace_id=trace_id,
                timestamp_utc=self._timestamp(),
                action="find_tool",
                principal_id=principal.principal_id,
                tenant_id=principal.tenant_id,
                outcome="allowed",
                policy_version=audit_policy_version,
                query_hash=hash_query(query, salt=self._query_salt),
                query_length=len(query),
                candidate_count=len(catalogue),
                permitted_count=len(permitted),
                returned_tool_ids=tuple(tool.id for tool in selected),
                denied_tool_ids=tuple(tool.id for tool in denied),
            )
        )
        return FindToolResult(
            tools=tuple(ToolSchema.from_tool(tool) for tool in selected),
            trace_id=trace_id,
        )

    def _rank_with_router(
        self,
        principal: Principal,
        query: str,
        top_k: int,
        token_budget: int | None,
        policy: PolicyEngine,
        catalogue: tuple[Any, ...],
    ) -> tuple[list[Any], int]:
        """Rank via the integrated Router: same policy instance,
        same catalogue ids, principal passed through so the
        pre-filter runs inside the router before scoring. The
        gateway's defensive re-filter still applies afterwards."""
        router = self._router
        assert router is not None
        if router.policy is not policy:
            raise ValueError(
                "router policy is not the gateway's current policy "
                "engine; rebuild the gateway/router pair so the "
                "audited permitted set is the set actually ranked")
        router_ids = {tool.id for tool in router.catalogue.tools}
        if router_ids != {tool.id for tool in catalogue}:
            raise ValueError(
                "router catalogue ids differ from the gateway "
                "catalogue snapshot; rebuild the router for the "
                "current catalogue instead of ranking a stale one")
        result = router.route(
            query, top_k=top_k, token_budget=token_budget,
            principal=principal)
        # Audit the version that actually ranked, which the
        # router decided atomically for this call.
        return ([scored.tool for scored in result.tools],
                result.trace.policy_version)

    def call_tool(
        self,
        principal: Principal,
        tool_id: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> CallToolResult:
        """Execute ``tool_id`` via the injected executor, if still allowed.

        Permission is decided fresh here -- a ``find_tool`` result is
        not a capability. Unknown and forbidden ids raise the same
        ``ToolUnavailableError``; arguments are passed to the executor
        and never written to the audit record.
        """
        args: Mapping[str, Any] = {} if arguments is None else arguments
        policy = self._current_policy()
        catalogue = self._snapshot_tools()
        tool = next((t for t in catalogue if t.id == tool_id), None)
        trace_id = self._new_trace_id()

        decision = policy.decide(principal, tool) if tool is not None else None
        if tool is None or decision is None or not decision.allowed:
            detail = (
                "unknown_tool"
                if tool is None
                else f"policy_{decision.reason if decision else 'default_deny'}"
            )
            self._audit(
                AuditRecord(
                    trace_id=trace_id,
                    timestamp_utc=self._timestamp(),
                    action="call_tool",
                    principal_id=principal.principal_id,
                    tenant_id=principal.tenant_id,
                    outcome="denied",
                    policy_version=policy.version,
                    candidate_count=len(catalogue),
                    tool_id=tool_id,
                    detail=detail,
                )
            )
            raise ToolUnavailableError(tool_id)

        try:
            output = self._executor(tool_id, args, principal)
        except Exception as exc:
            self._audit(
                AuditRecord(
                    trace_id=trace_id,
                    timestamp_utc=self._timestamp(),
                    action="call_tool",
                    principal_id=principal.principal_id,
                    tenant_id=principal.tenant_id,
                    outcome="error",
                    policy_version=decision.policy_version,
                    candidate_count=len(catalogue),
                    permitted_count=1,
                    tool_id=tool_id,
                    detail=f"executor_error:{type(exc).__name__}",
                )
            )
            raise

        self._audit(
            AuditRecord(
                trace_id=trace_id,
                timestamp_utc=self._timestamp(),
                action="call_tool",
                principal_id=principal.principal_id,
                tenant_id=principal.tenant_id,
                outcome="allowed",
                policy_version=decision.policy_version,
                candidate_count=len(catalogue),
                permitted_count=1,
                returned_tool_ids=(tool_id,),
                tool_id=tool_id,
            )
        )
        return CallToolResult(tool_id=tool_id, output=output, trace_id=trace_id)


def mcp_tool_descriptors() -> tuple[dict[str, Any], dict[str, Any]]:
    """The two MCP tools a server should advertise for this gateway.

    Note the absence of tenant/principal fields: identity comes from
    the authenticated MCP session, so the model cannot impersonate
    another tenant by filling in a form field.
    """
    find_tool = {
        "name": "find_tool",
        "description": (
            "Find tools you are permitted to use that match a task "
            "description. Returns a shortlist of tool schemas within "
            "the token budget. Call this before call_tool."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "What you are trying to do.",
                },
                "top_k": {"type": "integer", "minimum": 1, "default": 5},
                "token_budget": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Max total schema tokens to return.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }
    call_tool = {
        "name": "call_tool",
        "description": (
            "Call a tool returned by find_tool. Permission is "
            "re-checked at call time; unavailable tools return a "
            "generic error."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool_id": {"type": "string"},
                "arguments": {"type": "object", "default": {}},
            },
            "required": ["tool_id"],
            "additionalProperties": False,
        },
    }
    return find_tool, call_tool
