"""Deny-by-default permission policy for toolshortlist.

Standalone module (pure stdlib). It knows nothing about ranking: its one
job is to decide, for an authenticated principal, which tools that
principal may even *see*. The gateway applies it as a pre-filter before
any ranking, so a model is never shown the name, description, or schema
of a forbidden tool.

Semantics
---------
* Deny by default: with no matching allow rule, a tool is denied.
* Deny overrides allow: any matching deny rule wins, however specific
  the allow rule is. There is no rule ordering to get wrong.
* A rule matches when every non-empty selector matches. An empty
  selector is a wildcard for that dimension, so an allow rule with all
  selectors empty deliberately allows everything -- write that only if
  you mean it.
* Tag selectors are any-of: a rule with ``tags={"destructive"}``
  matches a tool carrying that tag among others. Any-of is the safe
  direction for deny rules; for allow rules, prefer namespace/tool
  selectors when you need precision.

Audit records never contain the raw query or call arguments. Queries
are stored as a salted HMAC-SHA256 hash (plain SHA-256 if no salt is
configured) so repeat queries can be correlated without keeping text
that may contain customer data. Denied tool ids appear only in the
audit record, which is operator-facing; they must never be returned to
the model, or the pre-filter leaks what it exists to hide.
"""

from __future__ import annotations

import hashlib
import hmac
import threading
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "AuditRecord",
    "AuditSink",
    "Decision",
    "Effect",
    "InMemoryAuditSink",
    "NullAuditSink",
    "PolicyEngine",
    "PolicyRule",
    "Principal",
    "ToolLike",
    "hash_query",
]


class Effect(str, Enum):
    """Whether a rule grants or revokes access."""

    ALLOW = "allow"
    DENY = "deny"


@runtime_checkable
class ToolLike(Protocol):
    """Structural subset of toolshortlist's ``Tool`` the policy needs.

    The real ``Tool`` (id, name, description, namespace, input_schema,
    tags, aliases, schema_tokens, entrypoint, entrypoint_kind) satisfies
    this without modification. Members are read-only properties so the
    frozen ``Tool`` dataclass satisfies the protocol statically, not
    just at runtime.
    """

    @property
    def id(self) -> str: ...

    @property
    def namespace(self) -> str: ...

    @property
    def tags(self) -> Collection[str]: ...


@dataclass(frozen=True, slots=True)
class Principal:
    """An authenticated caller, built by the transport/auth layer.

    Never construct this from model-supplied tool arguments: the model
    must not be able to choose its own tenant or groups.
    """

    principal_id: str
    tenant_id: str
    groups: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.principal_id.strip():
            raise ValueError("principal_id must be non-empty")
        if not self.tenant_id.strip():
            raise ValueError("tenant_id must be non-empty")
        object.__setattr__(self, "groups", _coerce_selector(self.groups, "groups"))


def _coerce_selector(values: Collection[str], name: str) -> frozenset[str]:
    """Normalise a selector to frozenset, rejecting a bare string.

    ``tags="read"`` iterating into ``{"r", "e", "a", "d"}`` is exactly
    the kind of silent policy bug that must fail loudly instead.
    """
    if isinstance(values, str):
        raise TypeError(f"{name} must be a collection of strings, not a string")
    coerced = frozenset(values)
    if any(not isinstance(v, str) or not v.strip() for v in coerced):
        raise ValueError(f"{name} entries must be non-empty strings")
    return coerced


@dataclass(frozen=True, slots=True)
class PolicyRule:
    """One allow/deny rule over principal, tenant, and tool selectors."""

    rule_id: str
    effect: Effect
    tenant_ids: frozenset[str] = frozenset()
    principal_ids: frozenset[str] = frozenset()
    groups: frozenset[str] = frozenset()
    namespaces: frozenset[str] = frozenset()
    tags: frozenset[str] = frozenset()
    tool_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.rule_id.strip():
            raise ValueError("rule_id must be non-empty")
        if not isinstance(self.effect, Effect):
            raise TypeError("effect must be an Effect")
        for name in (
            "tenant_ids",
            "principal_ids",
            "groups",
            "namespaces",
            "tags",
            "tool_ids",
        ):
            object.__setattr__(self, name, _coerce_selector(getattr(self, name), name))

    def matches(self, principal: Principal, tool: ToolLike) -> bool:
        """True when every non-empty selector matches."""
        return all(
            (
                not self.tenant_ids or principal.tenant_id in self.tenant_ids,
                not self.principal_ids or principal.principal_id in self.principal_ids,
                not self.groups or bool(self.groups & principal.groups),
                not self.namespaces or tool.namespace in self.namespaces,
                not self.tags or bool(self.tags & frozenset(tool.tags)),
                not self.tool_ids or tool.id in self.tool_ids,
            )
        )


@dataclass(frozen=True, slots=True)
class Decision:
    """Outcome of a policy check, with the rules that produced it."""

    allowed: bool
    reason: str  # "allow_rule" | "deny_rule" | "default_deny"
    matched_allow_rule_ids: tuple[str, ...] = ()
    matched_deny_rule_ids: tuple[str, ...] = ()
    policy_version: int = 0


@dataclass(frozen=True, slots=True)
class AuditRecord:
    """One operator-facing audit event. Contains no raw query/arguments.

    ``denied_tool_ids`` is internal-only: it proves the pre-filter ran,
    but returning it (or even its length) to the model would leak the
    existence of forbidden tools.
    """

    trace_id: str
    timestamp_utc: str
    action: str  # "find_tool" | "call_tool"
    principal_id: str
    tenant_id: str
    outcome: str  # "allowed" | "denied" | "error"
    policy_version: int
    query_hash: str | None = None
    query_length: int | None = None
    candidate_count: int = 0
    permitted_count: int = 0
    returned_tool_ids: tuple[str, ...] = ()
    denied_tool_ids: tuple[str, ...] = ()
    tool_id: str | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form for a durable audit sink."""
        return {
            "trace_id": self.trace_id,
            "timestamp_utc": self.timestamp_utc,
            "action": self.action,
            "principal_id": self.principal_id,
            "tenant_id": self.tenant_id,
            "outcome": self.outcome,
            "policy_version": self.policy_version,
            "query_hash": self.query_hash,
            "query_length": self.query_length,
            "candidate_count": self.candidate_count,
            "permitted_count": self.permitted_count,
            "returned_tool_ids": list(self.returned_tool_ids),
            "denied_tool_ids": list(self.denied_tool_ids),
            "tool_id": self.tool_id,
            "detail": self.detail,
        }


class AuditSink(Protocol):
    """Destination for audit records (append-only log, queue, table...)."""

    def record(self, record: AuditRecord) -> None:
        """Persist one record. Implementations should not raise lightly:
        a gateway that cannot audit should fail closed (see README)."""
        ...


class NullAuditSink:
    """Discards records. For local experiments only, not production."""

    def record(self, record: AuditRecord) -> None:
        return None


class InMemoryAuditSink:
    """Thread-safe in-memory sink, for tests and local debugging."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._records: list[AuditRecord] = []

    def record(self, record: AuditRecord) -> None:
        with self._lock:
            self._records.append(record)

    @property
    def records(self) -> tuple[AuditRecord, ...]:
        with self._lock:
            return tuple(self._records)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


def hash_query(query: str, *, salt: bytes | str | None = None) -> str:
    """Hash a query for audit correlation without storing its text.

    Whitespace is collapsed so trivial reformatting correlates. Pass a
    secret ``salt`` (from a secret store, never logged) to get
    HMAC-SHA256; without it, short predictable queries are vulnerable
    to dictionary reversal of the plain hash.
    """
    normalised = " ".join(query.split()).encode("utf-8")
    if salt is None:
        return hashlib.sha256(normalised).hexdigest()
    key = salt.encode("utf-8") if isinstance(salt, str) else salt
    if not key:
        raise ValueError("salt must be non-empty when provided")
    return hmac.new(key, normalised, hashlib.sha256).hexdigest()


class PolicyEngine:
    """Evaluates rules; safe to mutate (revoke) while calls are in flight.

    Every mutation bumps ``version`` so audit records and caches can
    tell exactly which policy produced a decision. ``decide`` snapshots
    rules+version under a lock, then evaluates lock-free.
    """

    def __init__(self, rules: Iterable[PolicyRule] = (), *, version: int = 1) -> None:
        if version < 1:
            raise ValueError("version must be >= 1")
        self._lock = threading.Lock()
        self._rules = self._validated(tuple(rules))
        self._version = version

    @staticmethod
    def _validated(rules: tuple[PolicyRule, ...]) -> tuple[PolicyRule, ...]:
        seen: set[str] = set()
        for rule in rules:
            if rule.rule_id in seen:
                raise ValueError(f"duplicate rule_id: {rule.rule_id!r}")
            seen.add(rule.rule_id)
        return rules

    @property
    def rules(self) -> tuple[PolicyRule, ...]:
        with self._lock:
            return self._rules

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def add_rule(self, rule: PolicyRule) -> int:
        """Add a rule (e.g. an emergency deny); returns the new version."""
        with self._lock:
            self._rules = self._validated((*self._rules, rule))
            self._version += 1
            return self._version

    def remove_rule(self, rule_id: str) -> int:
        """Remove a rule by id; returns the new version."""
        with self._lock:
            remaining = tuple(r for r in self._rules if r.rule_id != rule_id)
            if len(remaining) == len(self._rules):
                raise KeyError(f"unknown rule_id: {rule_id!r}")
            self._rules = remaining
            self._version += 1
            return self._version

    def replace_rules(self, rules: Iterable[PolicyRule]) -> int:
        """Atomically swap the whole rule set; returns the new version."""
        validated = self._validated(tuple(rules))
        with self._lock:
            self._rules = validated
            self._version += 1
            return self._version

    def decide(self, principal: Principal, tool: ToolLike) -> Decision:
        """Decide one (principal, tool) pair. Deny overrides allow."""
        with self._lock:
            rules, version = self._rules, self._version
        allow_ids: list[str] = []
        deny_ids: list[str] = []
        for rule in rules:
            if rule.matches(principal, tool):
                target = allow_ids if rule.effect is Effect.ALLOW else deny_ids
                target.append(rule.rule_id)
        if deny_ids:
            return Decision(
                allowed=False,
                reason="deny_rule",
                matched_allow_rule_ids=tuple(allow_ids),
                matched_deny_rule_ids=tuple(deny_ids),
                policy_version=version,
            )
        if allow_ids:
            return Decision(
                allowed=True,
                reason="allow_rule",
                matched_allow_rule_ids=tuple(allow_ids),
                policy_version=version,
            )
        return Decision(allowed=False, reason="default_deny", policy_version=version)

    def is_allowed(self, principal: Principal, tool: ToolLike) -> bool:
        return self.decide(principal, tool).allowed

    def partition(
        self, principal: Principal, tools: Sequence[ToolLike]
    ) -> tuple[tuple[ToolLike, ...], tuple[ToolLike, ...]]:
        """Split tools into (permitted, denied), preserving input order.

        This is the pre-filter: call it before ranking, and rank only
        the permitted half. Post-filtering a ranked top-k instead would
        both leak existence (short/empty results) and break multi-tool
        completeness (forbidden tools consume top-k slots).
        """
        permitted: list[ToolLike] = []
        denied: list[ToolLike] = []
        for tool in tools:
            bucket = permitted if self.is_allowed(principal, tool) else denied
            bucket.append(tool)
        return tuple(permitted), tuple(denied)

    def filter_tools(
        self, principal: Principal, tools: Sequence[ToolLike]
    ) -> tuple[ToolLike, ...]:
        """Only the tools this principal may see."""
        return self.partition(principal, tools)[0]
