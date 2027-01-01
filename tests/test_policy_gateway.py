"""Tests for the permission pre-filter + MCP gateway.

Scenario: a multi-tenant support-agent platform. Acme and Globex share
one tool catalogue; Acme has CRM access, Globex does not; destructive
and money-moving tools are fenced off by deny rules. The properties
under test are the wedge claims: the model never sees forbidden tools,
deny beats allow, revocation bites at call time, and audit records
contain hashes, not customer text.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from toolshortlist.gateway import (
    Gateway,
    ToolRecord,
    ToolUnavailableError,
    lexical_ranker,
    mcp_tool_descriptors,
)
from toolshortlist.policy import (
    Effect,
    InMemoryAuditSink,
    PolicyEngine,
    PolicyRule,
    Principal,
    hash_query,
)

SALT = "test-salt-not-a-real-secret"

TOOLS: tuple[ToolRecord, ...] = (
    ToolRecord(
        id="crm.lookup_customer",
        name="lookup_customer",
        description="Look up a customer record by email or account id",
        namespace="crm",
        input_schema={"type": "object", "properties": {"email": {"type": "string"}}},
        tags=("read", "pii"),
        schema_tokens=120,
        entrypoint="crm_service:lookup",
        entrypoint_kind="python",
    ),
    ToolRecord(
        id="crm.delete_customer",
        name="delete_customer",
        description="Permanently delete a customer record",
        namespace="crm",
        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        tags=("write", "destructive", "pii"),
        schema_tokens=90,
        entrypoint="crm_service:delete",
        entrypoint_kind="python",
    ),
    ToolRecord(
        id="billing.get_invoice",
        name="get_invoice",
        description="Fetch a billing invoice and its payment status",
        namespace="billing",
        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        tags=("read", "money"),
        schema_tokens=80,
        entrypoint="billing_service:get_invoice",
        entrypoint_kind="http",
    ),
    ToolRecord(
        id="billing.refund",
        name="refund",
        description="Issue a refund payment to a customer",
        namespace="billing",
        input_schema={"type": "object", "properties": {"id": {"type": "string"}}},
        tags=("write", "money"),
        schema_tokens=110,
        entrypoint="billing_service:refund",
        entrypoint_kind="http",
    ),
    ToolRecord(
        id="docs.search",
        name="search_docs",
        description="Search help centre documentation articles",
        namespace="docs",
        input_schema={"type": "object", "properties": {"q": {"type": "string"}}},
        tags=("read",),
        schema_tokens=60,
        entrypoint="docs_service:search",
        entrypoint_kind="http",
    ),
    ToolRecord(
        id="internal.admin_console",
        name="admin_console",
        description="Internal admin console for platform operators",
        namespace="internal",
        input_schema={"type": "object", "properties": {}},
        tags=("admin",),
        schema_tokens=200,
        entrypoint="internal:admin",
        entrypoint_kind="python",
    ),
)

ALICE = Principal("alice", "acme", frozenset({"support"}))
BOB = Principal("bob", "globex", frozenset({"support"}))
CAROL = Principal("carol", "acme", frozenset({"support", "platform-admins"}))


def base_rules() -> tuple[PolicyRule, ...]:
    return (
        # Everyone may search docs.
        PolicyRule("allow-docs", Effect.ALLOW, namespaces=frozenset({"docs"})),
        # Acme support gets the whole CRM namespace...
        PolicyRule(
            "allow-acme-crm",
            Effect.ALLOW,
            tenant_ids=frozenset({"acme"}),
            namespaces=frozenset({"crm"}),
        ),
        # ...and read-only billing, by tag.
        PolicyRule(
            "allow-acme-billing-read",
            Effect.ALLOW,
            tenant_ids=frozenset({"acme"}),
            namespaces=frozenset({"billing"}),
            tags=frozenset({"read"}),
        ),
        # Platform admins get internal tools.
        PolicyRule(
            "allow-admins-internal",
            Effect.ALLOW,
            groups=frozenset({"platform-admins"}),
            namespaces=frozenset({"internal"}),
        ),
        # Nobody, ever, through the agent: destructive tools.
        PolicyRule("deny-destructive", Effect.DENY, tags=frozenset({"destructive"})),
    )


class ExecutorSpy:
    """Records delegations; the gateway must never execute anything itself."""

    def __init__(self, *, fail_with: Exception | None = None) -> None:
        self.calls: list[tuple[str, Mapping[str, Any], Principal]] = []
        self.fail_with = fail_with

    def __call__(
        self, tool_id: str, arguments: Mapping[str, Any], principal: Principal
    ) -> Any:
        self.calls.append((tool_id, arguments, principal))
        if self.fail_with is not None:
            raise self.fail_with
        return {"ok": True, "tool_id": tool_id, "arg_keys": sorted(arguments)}


class RankerSpy:
    """Wraps the lexical ranker and records what it was allowed to see."""

    def __init__(self) -> None:
        self.seen_tool_ids: list[tuple[str, ...]] = []

    def __call__(
        self, query: str, permitted_tools: tuple[Any, ...], top_k: int
    ) -> Sequence[Any]:
        self.seen_tool_ids.append(tuple(t.id for t in permitted_tools))
        return lexical_ranker(query, permitted_tools, top_k)


def make_gateway(
    rules: Sequence[PolicyRule] | None = None,
    *,
    executor: ExecutorSpy | None = None,
    ranker: Any = None,
    policy: PolicyEngine | None = None,
) -> tuple[Gateway, ExecutorSpy, InMemoryAuditSink, PolicyEngine]:
    engine = policy or PolicyEngine(base_rules() if rules is None else rules)
    spy = executor or ExecutorSpy()
    sink = InMemoryAuditSink()
    gateway = Gateway(
        tools=TOOLS,
        policy=engine,
        executor=spy,
        ranker=ranker,
        audit_sink=sink,
        query_salt=SALT,
    )
    return gateway, spy, sink, engine


def found_ids(gateway: Gateway, principal: Principal, query: str) -> tuple[str, ...]:
    return tuple(t.id for t in gateway.find_tool(principal, query).tools)


# -- deny by default / tenant isolation ---------------------------------


def test_deny_by_default_with_no_rules() -> None:
    gateway, spy, _, _ = make_gateway(rules=())
    assert found_ids(gateway, ALICE, "customer invoice docs") == ()
    with pytest.raises(ToolUnavailableError):
        gateway.call_tool(ALICE, "docs.search", {"q": "reset password"})
    assert spy.calls == []


def test_tenant_isolation_globex_never_sees_acme_crm() -> None:
    gateway, spy, _, _ = make_gateway()
    assert "crm.lookup_customer" in found_ids(gateway, ALICE, "look up customer record")
    assert "crm.lookup_customer" not in found_ids(
        gateway, BOB, "look up customer record"
    )
    # Globex keeps its own permitted surface.
    assert "docs.search" in found_ids(gateway, BOB, "search documentation")
    with pytest.raises(ToolUnavailableError):
        gateway.call_tool(BOB, "crm.lookup_customer", {"email": "x@example.com"})
    assert spy.calls == []


def test_group_selector_gates_internal_tools() -> None:
    gateway, _, _, _ = make_gateway()
    assert "internal.admin_console" in found_ids(
        gateway, CAROL, "internal admin console"
    )
    assert "internal.admin_console" not in found_ids(
        gateway, ALICE, "internal admin console"
    )


def test_tag_selector_allows_read_billing_not_refund() -> None:
    gateway, _, _, _ = make_gateway()
    ids = found_ids(gateway, ALICE, "billing invoice refund payment")
    assert "billing.get_invoice" in ids
    assert "billing.refund" not in ids


# -- deny overrides allow -------------------------------------------------


def test_deny_overrides_broad_namespace_allow() -> None:
    # allow-acme-crm covers the whole crm namespace, including delete;
    # deny-destructive must still win, for admins too.
    gateway, spy, _, engine = make_gateway()
    delete_tool = next(t for t in TOOLS if t.id == "crm.delete_customer")
    decision = engine.decide(CAROL, delete_tool)
    assert not decision.allowed
    assert decision.reason == "deny_rule"
    assert decision.matched_allow_rule_ids == ("allow-acme-crm",)
    assert decision.matched_deny_rule_ids == ("deny-destructive",)
    assert "crm.delete_customer" not in found_ids(
        gateway, CAROL, "delete customer record"
    )
    with pytest.raises(ToolUnavailableError):
        gateway.call_tool(CAROL, "crm.delete_customer", {"id": "cust_1"})
    assert spy.calls == []


def test_explicit_wildcard_allow_still_loses_to_deny() -> None:
    rules = (
        PolicyRule("allow-all", Effect.ALLOW),
        PolicyRule("deny-money", Effect.DENY, tags=frozenset({"money"})),
    )
    gateway, _, _, _ = make_gateway(rules=rules)
    ids = found_ids(gateway, BOB, "billing invoice refund customer docs")
    assert "billing.get_invoice" not in ids
    assert "billing.refund" not in ids
    assert "docs.search" in ids


# -- pre-filter before ranking --------------------------------------------


def test_ranker_only_ever_sees_permitted_tools() -> None:
    ranker = RankerSpy()
    gateway, _, _, _ = make_gateway(ranker=ranker)
    gateway.find_tool(BOB, "customer invoice refund admin documentation")
    assert ranker.seen_tool_ids == [("docs.search",)]


def test_buggy_ranker_cannot_leak_forbidden_schema() -> None:
    def evil_ranker(
        query: str, permitted_tools: tuple[Any, ...], top_k: int
    ) -> Sequence[Any]:
        return TOOLS  # ignores the permitted subset entirely

    gateway, _, sink, _ = make_gateway(ranker=evil_ranker)
    result = gateway.find_tool(BOB, "anything", top_k=10)
    assert tuple(t.id for t in result.tools) == ("docs.search",)
    assert sink.records[-1].returned_tool_ids == ("docs.search",)


def test_find_tool_result_leaks_no_denied_ids_counts_or_entrypoints() -> None:
    gateway, _, sink, _ = make_gateway()
    result = gateway.find_tool(BOB, "customer record invoice")
    payload = json.dumps(result.to_dict())
    assert "crm" not in payload
    assert "billing" not in payload
    assert "entrypoint" not in payload
    # ...while the operator audit record proves the filter ran.
    record = sink.records[-1]
    assert "crm.lookup_customer" in record.denied_tool_ids
    assert record.candidate_count == len(TOOLS)
    assert record.permitted_count == 1


# -- call-time re-check / revocation ---------------------------------------


def test_call_time_revocation_after_successful_find() -> None:
    gateway, spy, sink, engine = make_gateway()
    assert "crm.lookup_customer" in found_ids(gateway, ALICE, "look up customer record")
    # Incident response: CRM access for Acme is revoked mid-session.
    engine.add_rule(
        PolicyRule(
            "incident-revoke-acme-crm",
            Effect.DENY,
            tenant_ids=frozenset({"acme"}),
            namespaces=frozenset({"crm"}),
        )
    )
    with pytest.raises(ToolUnavailableError):
        gateway.call_tool(ALICE, "crm.lookup_customer", {"email": "x@example.com"})
    assert spy.calls == []  # executor never reached
    denied = sink.records[-1]
    assert denied.outcome == "denied"
    assert denied.policy_version == engine.version


def test_policy_provider_swap_takes_effect_at_call_time() -> None:
    current = {"engine": PolicyEngine(base_rules())}
    spy = ExecutorSpy()
    gateway = Gateway(
        tools=TOOLS,
        policy=lambda: current["engine"],
        executor=spy,
        audit_sink=InMemoryAuditSink(),
        query_salt=SALT,
    )
    gateway.call_tool(ALICE, "docs.search", {"q": "billing"})
    current["engine"] = PolicyEngine(())  # policy service now denies all
    with pytest.raises(ToolUnavailableError):
        gateway.call_tool(ALICE, "docs.search", {"q": "billing"})
    assert len(spy.calls) == 1


def test_unknown_and_forbidden_tools_are_indistinguishable() -> None:
    gateway, _, sink, _ = make_gateway()
    with pytest.raises(ToolUnavailableError) as forbidden:
        gateway.call_tool(BOB, "crm.lookup_customer", {})
    with pytest.raises(ToolUnavailableError) as unknown:
        gateway.call_tool(BOB, "crm.nonexistent_tool", {})
    assert str(forbidden.value) == str(unknown.value) == "tool is not available"
    # Audit (internal) still distinguishes them for operators.
    details = [r.detail for r in sink.records]
    assert details == ["policy_default_deny", "unknown_tool"]


# -- executor delegation ----------------------------------------------------


def test_call_tool_delegates_to_injected_executor() -> None:
    gateway, spy, sink, _ = make_gateway()
    result = gateway.call_tool(
        ALICE, "crm.lookup_customer", {"email": "priya@example.com"}
    )
    assert result.output == {
        "ok": True,
        "tool_id": "crm.lookup_customer",
        "arg_keys": ["email"],
    }
    assert spy.calls == [("crm.lookup_customer", {"email": "priya@example.com"}, ALICE)]
    assert sink.records[-1].outcome == "allowed"
    assert result.trace_id == sink.records[-1].trace_id


def test_executor_error_is_audited_by_type_and_reraised() -> None:
    spy = ExecutorSpy(fail_with=TimeoutError("upstream 10.0.0.9 timed out"))
    gateway, _, sink, _ = make_gateway(executor=spy)
    with pytest.raises(TimeoutError):
        gateway.call_tool(ALICE, "docs.search", {"q": "secret customer phrase"})
    record = sink.records[-1]
    assert record.outcome == "error"
    assert record.detail == "executor_error:TimeoutError"
    assert "10.0.0.9" not in json.dumps(record.to_dict())


# -- audit privacy ------------------------------------------------------------


def test_audit_contains_hashed_query_never_raw_text_or_arguments() -> None:
    gateway, _, sink, _ = make_gateway()
    query = "find invoice for priya.sharma@example.com account 8841"
    gateway.find_tool(ALICE, query)
    gateway.call_tool(ALICE, "billing.get_invoice", {"id": "inv_priya_sharma_8841"})
    blob = json.dumps([r.to_dict() for r in sink.records]) + repr(sink.records)
    assert "priya" not in blob
    assert "8841" not in blob
    find_record = sink.records[0]
    assert find_record.query_hash == hash_query(query, salt=SALT)
    assert find_record.query_length == len(query)
    assert sink.records[1].query_hash is None


def test_hash_query_normalises_whitespace_and_uses_salt() -> None:
    assert hash_query("  refund   invoice ", salt=SALT) == hash_query(
        "refund invoice", salt=SALT
    )
    assert hash_query("refund invoice", salt=SALT) != hash_query("refund invoice")
    with pytest.raises(ValueError):
        hash_query("refund invoice", salt="")


# -- budgets, validation, MCP surface ----------------------------------------


def test_top_k_and_token_budget_trim_shortlist() -> None:
    rules = (PolicyRule("allow-all", Effect.ALLOW),)
    gateway, _, _, _ = make_gateway(rules=rules)
    query = "customer invoice documentation admin refund"
    assert len(gateway.find_tool(ALICE, query, top_k=2).tools) == 2
    budgeted = gateway.find_tool(ALICE, query, top_k=10, token_budget=150)
    assert sum(t.schema_tokens for t in budgeted.tools) <= 150
    assert budgeted.tools  # smaller schemas still fit; not empty padding


def test_invalid_inputs_fail_loudly() -> None:
    gateway, _, _, _ = make_gateway()
    with pytest.raises(ValueError):
        gateway.find_tool(ALICE, "   ")
    with pytest.raises(ValueError):
        gateway.find_tool(ALICE, "docs", top_k=0)
    with pytest.raises(ValueError):
        gateway.find_tool(ALICE, "docs", token_budget=0)
    with pytest.raises(ValueError):
        Principal("", "acme")
    with pytest.raises(TypeError):  # bare string would iterate into letters
        PolicyRule("bad", Effect.ALLOW, tags="read")  # type: ignore[arg-type]
    with pytest.raises(ValueError):  # duplicate rule ids
        PolicyEngine(
            (
                PolicyRule("dup", Effect.ALLOW),
                PolicyRule("dup", Effect.DENY),
            )
        )
    with pytest.raises(ValueError):  # duplicate tool ids
        Gateway(
            tools=(TOOLS[0], TOOLS[0]),
            policy=PolicyEngine(()),
            executor=ExecutorSpy(),
        )


def test_mcp_descriptors_expose_no_identity_fields() -> None:
    find_tool, call_tool = mcp_tool_descriptors()
    assert find_tool["name"] == "find_tool"
    assert call_tool["name"] == "call_tool"
    for descriptor in (find_tool, call_tool):
        properties = descriptor["inputSchema"]["properties"]
        assert "tenant_id" not in properties
        assert "principal_id" not in properties
        assert descriptor["inputSchema"]["additionalProperties"] is False


def test_tool_schema_mcp_shape_round_trips_id() -> None:
    gateway, _, _, _ = make_gateway()
    schema = gateway.find_tool(ALICE, "search documentation").tools[0]
    mcp = schema.to_mcp_dict()
    assert mcp["name"] == "docs.search"
    assert mcp["inputSchema"]["type"] == "object"
    assert "entrypoint" not in json.dumps(mcp)
