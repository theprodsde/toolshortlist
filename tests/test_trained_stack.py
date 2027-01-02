# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Trained-stack wiring tests: DiagonalAdapter + adapter_entry.

Fake embedder with hand-set geometry: the point is the seams --
opt-in/default-off, identity adapter reproducing entry, policy
pre-filter first (forbidden tools cannot move a permitted
tool's adapter_entry), construction-time rejection of either
half alone -- not retrieval quality, which the dev benchmark
measures (docs/benchmarks/trained-stack.md).
"""
import dataclasses

import pytest

from toolshortlist import (
    ADAPTER_FEATURES,
    CORE_FEATURES,
    FIELD_FEATURES,
    STACK_FEATURES,
    SUPPORTED_FEATURES,
    Catalogue,
    ColdConfig,
    DiagonalAdapter,
    Effect,
    LinearRanker,
    PolicyEngine,
    PolicyRule,
    Principal,
    Router,
    Tool,
    train_diagonal,
    train_pointwise,
    zblend_entry,
)


def tools():
    return [
        Tool(id="gh/list_issues", name="list_issues",
             namespace="gh", description="List repository issues",
             entrypoint_kind="discovery",
             input_schema={"properties": {
                 "repository": {"description": "owner/name"}}}),
        Tool(id="gh/create_issue", name="create_issue",
             namespace="gh", description="Create a new issue",
             input_schema={"properties": {
                 "title": {"description": "issue title"}},
                 "required": ["title"]}),
        Tool(id="mail/send_email", name="send_email",
             namespace="mail", description="Send an email message",
             input_schema={"properties": {
                 "recipient": {"description": "email address"}},
                 "required": ["recipient"]}),
        Tool(id="mail/list_messages", name="list_messages",
             namespace="mail", description="List email messages",
             entrypoint_kind="discovery",
             input_schema={"properties": {}}),
    ]


class FakeEmbedder:
    """Deterministic 2-d geometry keyed on marker words."""

    def __call__(self, texts):
        out = []
        for text in texts:
            low = text.lower()
            x = 1.0 if "issue" in low else 0.1
            y = 1.0 if "email" in low or "recipient" in low else 0.1
            out.append([x, y])
        return out


def cold_config():
    # Small head/tail so the 4-tool fixture has a tail fill.
    return dataclasses.replace(ColdConfig.candidate_v2(),
                               mmr_top_k=4, mmr_head_k=2)


def stack_model(blend=1.0):
    """Ranker that listens only to adapter_entry."""
    names = STACK_FEATURES
    weights = tuple(5.0 if n == "adapter_entry" else 0.0
                    for n in names)
    return LinearRanker(names, weights,
                        tuple(0.0 for _ in names),
                        tuple(1.0 for _ in names), blend=blend)


def stack_router(catalogue=None, **kwargs):
    kwargs.setdefault("learned_ranker", stack_model())
    # Emphasise dim 1 (email) over dim 0 (issue).
    kwargs.setdefault("diagonal_adapter",
                      DiagonalAdapter(weights=(0.1, 5.0)))
    return Router(catalogue or Catalogue.from_tools(tools()),
                  embedder=FakeEmbedder(),
                  cold_config=cold_config(), **kwargs)


def adapter_signals(result):
    return {t.tool.id: t.signals["adapter_entry"]
            for t in result.tools}


# -- feature contract ------------------------------------------------

def test_stack_feature_set_is_measured_26():
    assert len(CORE_FEATURES) == 22
    assert len(FIELD_FEATURES) == 3
    assert ADAPTER_FEATURES == ("adapter_entry",)
    assert STACK_FEATURES == (CORE_FEATURES + FIELD_FEATURES
                              + ADAPTER_FEATURES)
    assert len(STACK_FEATURES) == 26
    assert SUPPORTED_FEATURES == STACK_FEATURES


def test_zblend_entry_zero_weight_and_identity():
    entry = [0.9, 0.5, 0.1]
    assert zblend_entry(entry, [3.0, -1.0, 7.0], 0.0) == entry
    assert zblend_entry(entry, entry, 0.5) == pytest.approx(entry)
    with pytest.raises(ValueError, match="length mismatch"):
        zblend_entry(entry, [1.0], 0.5)


# -- opt-in / default off ---------------------------------------------

def test_default_off_plain_route_unchanged():
    plain = Router(Catalogue.from_tools(tools()),
                   embedder=FakeEmbedder(),
                   cold_config=cold_config())
    assert plain.diagonal_adapter is None
    result = plain.route("create issue title", top_k=4)
    assert result.trace.adapter_used is False
    assert result.trace.learned_used is False
    assert all("adapter_entry" not in t.signals
               for t in result.tools)
    # recommended() is not the stack/candidate config.
    assert ColdConfig.recommended() == ColdConfig()
    assert ColdConfig.recommended() != ColdConfig.candidate_v2()


def test_stack_routes_and_records_trace_and_signal():
    plain = Router(Catalogue.from_tools(tools()),
                   embedder=FakeEmbedder(),
                   cold_config=cold_config()).route(
                       "create issue title", top_k=4)
    result = stack_router().route("create issue title", top_k=4)
    assert result.trace.learned_used
    assert result.trace.adapter_used
    assert all("adapter_entry" in t.signals
               and "learned_score" in t.signals
               for t in result.tools)
    # The email-heavy adapter pulls a mail tool to the head
    # even though the plain entry ranking is issue-first.
    assert plain.tools[0].tool.namespace == "gh"
    assert result.tools[0].tool.id == "mail/list_messages"
    assert result.ids != plain.ids


def test_identity_adapter_reproduces_entry_feature():
    # Sanity gate from the benchmark: a=1 is candidate entry,
    # so adapter_entry must equal the blend-weight-0 feature
    # (which is entry exactly) tool for tool.
    identity = stack_router(
        diagonal_adapter=DiagonalAdapter(weights=(1.0, 1.0))
    ).route("create issue title", top_k=4)
    weight_zero = stack_router(adapter_blend_weight=0.0).route(
        "create issue title", top_k=4)
    assert adapter_signals(identity) == pytest.approx(
        adapter_signals(weight_zero))
    assert identity.ids == weight_zero.ids


# -- construction-time rejection of either half alone -----------------

def test_adapter_without_stack_ranker_rejected():
    with pytest.raises(ValueError, match="adapter_entry"):
        Router(Catalogue.from_tools(tools()),
               embedder=FakeEmbedder(), cold_config=cold_config(),
               diagonal_adapter=DiagonalAdapter(weights=(1.0, 1.0)))
    core_only = LinearRanker(
        CORE_FEATURES,
        tuple(0.0 for _ in CORE_FEATURES),
        tuple(0.0 for _ in CORE_FEATURES),
        tuple(1.0 for _ in CORE_FEATURES))
    with pytest.raises(ValueError, match="adapter_entry"):
        stack_router(learned_ranker=core_only)


def test_stack_ranker_without_adapter_rejected():
    with pytest.raises(ValueError, match="diagonal_adapter"):
        Router(Catalogue.from_tools(tools()),
               embedder=FakeEmbedder(), cold_config=cold_config(),
               learned_ranker=stack_model())


def test_adapter_requires_cold_config():
    with pytest.raises(ValueError, match="requires cold_config"):
        Router(Catalogue.from_tools(tools()),
               embedder=FakeEmbedder(),
               learned_ranker=stack_model(),
               diagonal_adapter=DiagonalAdapter(weights=(1.0, 1.0)))


def test_adapter_blend_weight_validated():
    with pytest.raises(ValueError, match="adapter_blend_weight"):
        stack_router(adapter_blend_weight=1.5)
    with pytest.raises(ValueError, match="adapter_blend_weight"):
        stack_router(adapter_blend_weight=float("nan"))


def test_adapter_dim_mismatch_rejected_at_construction():
    with pytest.raises(ValueError, match="dim"):
        stack_router(diagonal_adapter=DiagonalAdapter(
            weights=(1.0, 1.0, 1.0)))


def test_adapter_requires_single_index_field():
    with pytest.raises(ValueError, match="single index"):
        Router(Catalogue.from_tools(tools()),
               embedder=FakeEmbedder(), cold_config=cold_config(),
               embedding_fields=("index", "name"),
               learned_ranker=stack_model(),
               diagonal_adapter=DiagonalAdapter(weights=(1.0, 1.0)))


# -- policy pre-filter first -------------------------------------------

def test_policy_prefilter_first_and_feature_invariant():
    policy = PolicyEngine([PolicyRule(
        rule_id="allow-mail", effect=Effect.ALLOW,
        namespaces=frozenset({"mail"}))])
    result = stack_router(policy=policy).route(
        "create issue title", top_k=4,
        principal=Principal(principal_id="u1", tenant_id="t1"))
    assert {t.tool.namespace for t in result.tools} == {"mail"}
    assert result.trace.adapter_used
    assert result.trace.catalogue_size == 2
    assert result.trace.allowed_count == 2
    # Forbidden gh tools cannot move permitted tools' features:
    # identical adapter_entry to a catalogue with only mail.
    mail_only = Catalogue.from_tools(
        [t for t in tools() if t.namespace == "mail"])
    reference = stack_router(catalogue=mail_only).route(
        "create issue title", top_k=4)
    assert result.ids == reference.ids
    assert adapter_signals(result) == pytest.approx(
        adapter_signals(reference))


# -- caller trains both halves -----------------------------------------

def test_caller_trained_adapter_and_ranker_route():
    adapter = train_diagonal(
        [((1.0, 0.5), [(0.9, 0.4)], [(0.1, 0.9)])] * 20,
        lam=0.001, epochs=100)
    rows, labels = [], []
    for i in range(40):
        row = {name: 0.0 for name in STACK_FEATURES}
        row["adapter_entry"] = 2.0 if i % 2 else 0.0
        rows.append(row)
        labels.append(1 if i % 2 else 0)
    ranker = train_pointwise(rows, labels,
                             feature_names=STACK_FEATURES,
                             iters=200)
    assert ranker.score(rows[1]) > ranker.score(rows[0])
    result = stack_router(learned_ranker=ranker,
                          diagonal_adapter=adapter).route(
                              "create issue title", top_k=4)
    assert result.trace.adapter_used
    assert result.trace.learned_used
