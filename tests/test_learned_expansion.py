# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Learned ranker + query expansion + co-occurrence tail tests.

Fake embedder with hand-set geometry: the point is the seams --
blend arithmetic, feedback exclusion, policy pre-filter (feedback
and features never touch forbidden tools), training utilities,
cold-start fallback -- not retrieval quality, which the dev
benchmark measures (docs/benchmarks/
completeness-learned-expansion.md).
"""
import pytest

from toolshortlist import (
    CORE_FEATURES,
    Catalogue,
    ColdConfig,
    CooccurrenceTailConfig,
    Effect,
    LinearRanker,
    PolicyEngine,
    PolicyRule,
    Principal,
    QueryExpansionConfig,
    Router,
    Tool,
    UsageHistory,
    blend_entry_learned,
    rm3_expansion_terms,
    rocchio_expand,
    train_pairwise,
    train_pointwise,
)


def catalogue():
    return Catalogue.from_tools([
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
        Tool(id="gh/close_issue", name="close_issue",
             namespace="gh", description="Close an issue",
             input_schema={"properties": {
                 "number": {"description": "issue number"}},
                 "required": ["number"]}),
        Tool(id="mail/send_email", name="send_email",
             namespace="mail", description="Send an email message",
             input_schema={"properties": {
                 "recipient": {"description": "email address"}},
                 "required": ["recipient"]}),
        Tool(id="mail/list_messages", name="list_messages",
             namespace="mail", description="List email messages",
             entrypoint_kind="discovery",
             input_schema={"properties": {}}),
    ])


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


def cold_router(**kwargs):
    # Small head/tail so the 5-tool fixture has a tail fill.
    import dataclasses
    cfg = dataclasses.replace(ColdConfig.candidate_v2(),
                              mmr_top_k=5, mmr_head_k=2)
    return Router(catalogue(), embedder=FakeEmbedder(),
                  cold_config=cfg, **kwargs)


# -- learned ranker -------------------------------------------------

def test_blend_zero_is_entry_exactly():
    entry = [0.9, 0.5, 0.1]
    assert blend_entry_learned(entry, [3.0, -1.0, 7.0], 0.0) == entry


def test_learned_ranker_blends_and_records_trace():
    # Weight only on bm25_log: lexical match reorders the head.
    names = CORE_FEATURES
    weights = tuple(5.0 if n == "bm25_log" else 0.0 for n in names)
    model = LinearRanker(names, weights,
                         tuple(0.0 for _ in names),
                         tuple(1.0 for _ in names),
                         blend=0.75)
    plain = cold_router().route("create issue title", top_k=3)
    result = cold_router(learned_ranker=model).route(
        "create issue title", top_k=3)
    assert result.trace.learned_used
    assert result.tools[0].tool.id == "gh/create_issue"
    assert "learned_score" in result.tools[0].signals
    assert plain.trace.learned_used is False


def test_learned_ranker_field_features_embedded():
    names = CORE_FEATURES + ("field_name", "field_desc",
                             "field_params")
    weights = tuple(1.0 if n.startswith("field_") else 0.0
                    for n in names)
    model = LinearRanker(names, weights,
                         tuple(0.0 for _ in names),
                         tuple(1.0 for _ in names), blend=0.5)
    result = cold_router(learned_ranker=model).route(
        "create issue", top_k=3)
    assert result.trace.learned_used
    assert result.tools[0].tool.id == "gh/create_issue"


def test_learned_ranker_unknown_feature_rejected():
    model = LinearRanker(("nope",), (1.0,), (0.0,), (1.0,))
    with pytest.raises(ValueError, match="not computable"):
        cold_router(learned_ranker=model)


def test_learned_ranker_requires_cold_config():
    model = LinearRanker(("entry",), (1.0,), (0.0,), (1.0,))
    with pytest.raises(ValueError, match="requires cold_config"):
        Router(catalogue(), embedder=FakeEmbedder(),
               learned_ranker=model)


def test_train_pointwise_and_pairwise_learn_direction():
    rows = [{name: 0.0 for name in CORE_FEATURES} for _ in range(40)]
    labels = []
    for i, row in enumerate(rows):
        row["entry"] = float(i % 10)
        row["bm25_log"] = 2.0 if i % 2 else 0.0
        labels.append(1 if i % 2 else 0)
    model = train_pointwise(rows, labels, iters=200)
    assert model.score(rows[1]) > model.score(rows[0])
    restored = LinearRanker.from_dict(model.to_dict())
    assert restored.score(rows[1]) == pytest.approx(
        model.score(rows[1]))

    pos = [r for r, y in zip(rows, labels) if y]
    neg = [r for r, y in zip(rows, labels) if not y]
    pairwise = train_pairwise([(pos, neg)], iters=200)
    assert pairwise.score(pos[0]) > pairwise.score(neg[0])


# -- query expansion ------------------------------------------------

def test_rocchio_zero_weight_is_identity():
    q = rocchio_expand([3.0, 4.0], [[0.0, 1.0]], 0.0)
    assert q == pytest.approx([0.6, 0.8])


def test_rm3_terms_exclude_query_terms():
    terms = rm3_expansion_terms(
        ["issue title repository issue", "issue number repository"],
        ["issue"], top_terms=2, expansion_weight=0.6)
    assert "issue" not in terms
    assert terms["repository"] == pytest.approx(0.6)


def test_expansion_feedback_excludes_entrypoints():
    router = cold_router(query_expansion_config=QueryExpansionConfig(
        feedback_k=2, prf_weight=0.2, rm3_weight=0.6))
    result = router.route("issue", top_k=3)
    assert result.trace.expansion_used
    # Only two non-entrypoint gh tools exist in the fixture.
    assert result.trace.expansion_feedback == 2


def test_expansion_never_feeds_back_forbidden_tools():
    policy = PolicyEngine([PolicyRule(
        rule_id="allow-mail", effect=Effect.ALLOW,
        namespaces=frozenset({"mail"}))])
    router = cold_router(
        policy=policy,
        query_expansion_config=QueryExpansionConfig(
            feedback_k=5, prf_weight=0.2, rm3_weight=0.6))
    result = router.route("email", top_k=2,
                          principal=Principal(principal_id="u1", tenant_id="t1"))
    assert {t.tool.namespace for t in result.tools} == {"mail"}
    # Feedback came from the permitted set only: one action tool.
    assert result.trace.expansion_feedback == 1


# -- co-occurrence tail ----------------------------------------------

def history():
    return UsageHistory.from_episodes([
        ["gh/list_issues", "gh/close_issue"],
        ["gh/list_issues", "gh/close_issue"],
        ["gh/list_issues", "gh/create_issue"],
        ["mail/send_email"],
    ])


def test_cooccurrence_tail_boosts_companion_tool():
    router = cold_router(
        history=history(),
        cooccurrence_tail_config=CooccurrenceTailConfig(beta=2.0))
    result = router.route("list issues", top_k=5)
    assert result.trace.cooccurrence_tail_used
    boosted = [t for t in result.tools
               if "cooccurrence_tail_boost" in t.signals]
    assert boosted
    assert all(t.signals["cooccurrence_tail_boost"] > 0
               for t in boosted)


def test_cooccurrence_tail_cold_start_falls_back():
    router = cold_router(
        history=UsageHistory(),
        cooccurrence_tail_config=CooccurrenceTailConfig(beta=2.0))
    plain = cold_router().route("list issues", top_k=5)
    result = router.route("list issues", top_k=5)
    assert result.ids == plain.ids
    assert not result.trace.cooccurrence_tail_used


def test_cooccurrence_tail_requires_history_and_head():
    with pytest.raises(ValueError, match="UsageHistory"):
        cold_router(cooccurrence_tail_config=CooccurrenceTailConfig())
    with pytest.raises(ValueError, match="mmr_head_k"):
        Router(catalogue(), embedder=FakeEmbedder(),
               cold_config=ColdConfig.recommended(),
               history=history(),
               cooccurrence_tail_config=CooccurrenceTailConfig())


def test_usage_history_episode_count():
    hist = history()
    assert hist.episodes == 4
    assert hist.episode_count == 4
    manual = UsageHistory(counts={"a": 3, "b": 1})
    assert manual.episode_count == 3
