# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""E3 rerank + E4 multi-vector fixture tests (no models, no data).

Fake embedder/reranker with hand-set geometry: the point is the
seams -- blend arithmetic, depth ceiling, fallback, policy
pre-filter (reranker never sees forbidden texts), field combine
-- not retrieval quality, which the dev benchmark measures.
"""
import pytest

from toolshortlist import (
    Catalogue,
    ColdConfig,
    Effect,
    MultiVectorConfig,
    PolicyEngine,
    PolicyRule,
    Principal,
    RerankConfig,
    Router,
    Tool,
)
from toolshortlist.rerank import minmax, validate_rerank_scores
from toolshortlist.text import field_text


def catalogue():
    return Catalogue.from_tools([
        Tool(id="gh/list_issues", name="list_issues",
             namespace="gh", description="List repository issues",
             input_schema={"properties": {
                 "repository": {"description": "owner/name"}}}),
        Tool(id="gh/create_issue", name="create_issue",
             namespace="gh", description="Create a new issue",
             input_schema={"properties": {
                 "title": {"description": "issue title"}}}),
        Tool(id="mail/send_email", name="send_email",
             namespace="mail", description="Send an email message",
             input_schema={"properties": {
                 "recipient": {"description": "email address"}}}),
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


class RecordingReranker:
    def __init__(self, scores_by_marker):
        self.scores_by_marker = scores_by_marker
        self.seen = []

    def __call__(self, query, texts):
        self.seen.append((query, list(texts)))
        out = []
        for text in texts:
            score = 0.0
            for marker, value in self.scores_by_marker.items():
                if marker in text.lower():
                    score = max(score, value)
            out.append(score)
        return out


def test_rerank_blends_and_records_trace():
    reranker = RecordingReranker({"create": 10.0, "list": 0.0})
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    reranker=reranker,
                    rerank_config=RerankConfig(depth=2, weight=5.0))
    result = router.route("issue", top_k=2)
    assert result.trace.rerank_used
    assert result.trace.rerank_candidates == 2
    assert not result.trace.rerank_fallback
    top = result.tools[0]
    assert top.tool.id == "gh/create_issue"
    assert top.signals["rerank_score"] == 10.0
    assert top.signals["rerank_blend"] == pytest.approx(5.0)


def test_rerank_depth_ceiling_tail_untouched():
    reranker = RecordingReranker({"email": 100.0})
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    reranker=reranker,
                    rerank_config=RerankConfig(depth=1, weight=5.0))
    result = router.route("issue", top_k=3)
    # Only the retrieved head-1 was rescored; the email tool
    # cannot be promoted from below the depth.
    assert result.trace.rerank_candidates == 1
    assert result.tools[-1].tool.id == "mail/send_email"
    assert "rerank_score" not in result.tools[-1].signals


def test_reranker_failure_falls_back_to_retrieval_order():
    def broken(query, texts):
        raise RuntimeError("model exploded")

    plain = Router(catalogue(), embedder=FakeEmbedder())
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    reranker=broken)
    expected = plain.route("issue", top_k=2).ids
    result = router.route("issue", top_k=2)
    assert result.ids == expected
    assert result.trace.rerank_fallback
    assert result.trace.rerank_fallback_reason == "RuntimeError"
    assert not result.trace.rerank_used


def test_reranker_never_sees_forbidden_tools():
    policy = PolicyEngine([PolicyRule(
        rule_id="allow-gh", effect=Effect.ALLOW, namespaces=frozenset({"gh"}))])
    reranker = RecordingReranker({"issue": 1.0})
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    policy=policy, reranker=reranker)
    result = router.route("issue email", top_k=3,
                          principal=Principal(principal_id="u1", tenant_id="t1"))
    seen_text = " ".join(
        text for _, texts in reranker.seen for text in texts)
    assert "send email" not in seen_text.lower()
    assert "mail/send_email" not in result.ids


def test_rerank_config_without_reranker_rejected():
    with pytest.raises(ValueError, match="requires a reranker"):
        Router(catalogue(), embedder=FakeEmbedder(),
               rerank_config=RerankConfig())


def test_cold_pipeline_reranks_before_selection():
    reranker = RecordingReranker({"create": 10.0})
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    cold_config=ColdConfig.recommended(),
                    reranker=reranker,
                    rerank_config=RerankConfig(depth=3, weight=5.0))
    result = router.route("issue", top_k=2)
    assert result.trace.rerank_used
    assert result.tools[0].tool.id == "gh/create_issue"
    assert "rerank_blend" in result.tools[0].signals


def test_validate_and_minmax():
    assert minmax([2.0, 4.0]) == [0.0, 1.0]
    assert minmax([3.0, 3.0]) == [0.5, 0.5]
    with pytest.raises(ValueError, match="scores for"):
        validate_rerank_scores([1.0], 2)
    with pytest.raises(ValueError, match="non-finite"):
        validate_rerank_scores([float("nan")], 1)


def test_params_field_text():
    tool = catalogue().tools[0]
    assert "repository" in field_text(tool, "params")
    bare = Tool(id="x/ping", name="ping")
    assert field_text(bare, "params") == "ping"


def test_multi_vector_max_and_weighted_mean():
    cfg = MultiVectorConfig(
        fields=("name", "description", "params"), combine="max")
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    multi_vector_config=cfg)
    result = router.route("email", top_k=1)
    assert result.tools[0].tool.id == "mail/send_email"
    assert result.trace.embedding_fields == cfg.fields

    weighted = MultiVectorConfig(
        fields=("name", "params"), combine="weighted_mean",
        weights=(3.0, 1.0))
    assert weighted.normalised_weights == (0.75, 0.25)
    router = Router(catalogue(), embedder=FakeEmbedder(),
                    multi_vector_config=weighted)
    assert router.route("issue", top_k=1).tools


def test_multi_vector_validation():
    with pytest.raises(ValueError, match="unknown"):
        MultiVectorConfig(fields=("bogus",))
    with pytest.raises(ValueError, match="unique"):
        MultiVectorConfig(fields=("name", "name"))
    with pytest.raises(ValueError, match="weights must match"):
        MultiVectorConfig(fields=("name", "params"),
                          weights=(1.0,))
    with pytest.raises(ValueError, match="requires an embedder"):
        Router(catalogue(),
               multi_vector_config=MultiVectorConfig())
    with pytest.raises(ValueError, match="not both"):
        Router(catalogue(), embedder=FakeEmbedder(),
               embedding_fields=("name",),
               multi_vector_config=MultiVectorConfig())
