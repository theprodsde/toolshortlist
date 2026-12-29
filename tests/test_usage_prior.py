# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Usage-history prior, co-occurrence, discovery-entrypoint boost."""
import pytest

from toolshortlist import (Catalogue, PriorConfig, Router, Tool,
                           UsageHistory)


def catalogue():
    return Catalogue.from_tools([
        Tool(id="fs/list_directory", name="list_directory",
             description="List files in a directory",
             namespace="fs", entrypoint=True),
        Tool(id="fs/read_file", name="read_file",
             description="Read a file from disk", namespace="fs"),
        Tool(id="db/query", name="query",
             description="Run a database query", namespace="db"),
        Tool(id="db/list_tables", name="list_tables",
             description="List database tables", namespace="db",
             entrypoint=True),
    ])


def test_default_off_identical():
    plain = Router(catalogue()).route("read a file", top_k=4)
    hist = UsageHistory(counts={"db/query": 100})
    off = Router(catalogue(), history=hist).route("read a file",
                                                  top_k=4)
    assert plain.ids == off.ids
    assert [t.score for t in plain.tools] == \
        [t.score for t in off.tools]


def test_weight_without_history_raises():
    with pytest.raises(ValueError):
        Router(catalogue(),
               prior_config=PriorConfig(prior_weight=0.5))


def test_negative_count_raises():
    with pytest.raises(ValueError):
        UsageHistory(counts={"fs/read_file": -1})


def test_prior_boosts_popular_and_signals_visible():
    hist = UsageHistory(counts={"db/query": 100,
                                "fs/read_file": 1})
    router = Router(catalogue(), history=hist,
                    prior_config=PriorConfig(prior_weight=1.0))
    result = router.route("read a file database query", top_k=4)
    by_id = {t.tool.id: t for t in result.tools}
    assert by_id["db/query"].signals["usage_prior"] == \
        pytest.approx(1.0)
    assert by_id["db/query"].signals["boost_multiplier"] > 1.0
    assert result.trace.history_uses == 101


def test_multiplier_capped():
    hist = UsageHistory(counts={"db/query": 10 ** 9})
    router = Router(catalogue(), history=hist,
                    prior_config=PriorConfig(prior_weight=5.0,
                                             max_boost=0.5))
    result = router.route("database query", top_k=4)
    for t in result.tools:
        assert t.signals.get("boost_multiplier", 1.0) <= 1.5


def test_discovery_entrypoint_injected_for_top_namespace():
    router = Router(catalogue(),
                    prior_config=PriorConfig(discovery_weight=0.5))
    result = router.route("read a file from disk", top_k=4)
    assert "fs/list_directory" in result.ids
    injected = [t for t in result.tools
                if t.tool.id == "fs/list_directory"][0]
    assert injected.signals["discovery"] == 1.0


def test_discovery_no_candidates_injects_nothing():
    router = Router(catalogue(),
                    prior_config=PriorConfig(discovery_weight=0.5))
    result = router.route("zzzqqq nonexistent", top_k=4)
    assert result.abstained
    assert result.ids == ()


def test_cooccurrence_expand_boosts_neighbour():
    hist = UsageHistory.from_episodes(
        [["fs/list_directory", "fs/read_file"]] * 5 +
        [["db/query"]] * 5)
    router = Router(catalogue(), history=hist,
                    prior_config=PriorConfig(
                        cooccurrence_weight=1.0))
    result = router.expand("read file database query",
                           loaded=["fs/list_directory"], top_k=4)
    by_id = {t.tool.id: t for t in result.tools}
    assert by_id["fs/read_file"].signals["cooccurrence"] > 0
    assert "fs/list_directory" not in result.ids


def test_from_episodes_dedupes_and_symmetric():
    hist = UsageHistory.from_episodes([["a", "a", "b"], ["a"]])
    assert hist.counts == {"a": 2, "b": 1}
    assert hist.cooccurrence["a"]["b"] == 1
    assert hist.cooccurrence["b"]["a"] == 1


def test_with_history_shares_and_original_unaffected():
    router = Router(catalogue())
    hist = UsageHistory(counts={"db/query": 50})
    boosted = router.with_history(
        hist, PriorConfig(prior_weight=1.0))
    assert boosted.route("database query").ids
    assert router.route("read a file").ids[0] == "fs/read_file"
