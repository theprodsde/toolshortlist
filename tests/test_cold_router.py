# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Cold-candidate router stages (dev-tuned Phase D follow-up)."""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "src"))
from toolshortlist import Catalogue, ColdConfig, Router, Tool  # noqa
from toolshortlist.text import decompose_query  # noqa


def tool(tid, ns, kind=""):
    return Tool(id=tid, name=tid.split("/")[-1], namespace=ns,
                description=tid, entrypoint_kind=kind,
                entrypoint=bool(kind))


class Embedder:
    """Deterministic vectors keyed by exact text."""
    def __init__(self, vectors):
        self.vectors = vectors

    def __call__(self, texts):
        return [self.vectors.get(t, [0.0, 1.0]) for t in texts]


class TestColdConfig(unittest.TestCase):
    def test_recommended_values(self):
        cfg = ColdConfig.recommended()
        self.assertEqual(cfg.bm25_blend_weight, 0.03)
        self.assertEqual(cfg.discovery_boost, 0.10)
        self.assertEqual(cfg.search_boost, 0.05)
        self.assertEqual(cfg.entrypoint_top_n, 40)
        self.assertEqual(cfg.namespace_mmr_penalty, 0.01)
        self.assertEqual(cfg.namespace_mmr_free, 1)
        self.assertEqual(cfg.mmr_top_k, 20)
        self.assertEqual(cfg.max_subqueries, 8)
        self.assertEqual(cfg.min_clause_words, 4)

    def test_candidate_v2_values(self):
        cfg = ColdConfig.candidate_v2()
        self.assertEqual(cfg.namespace_mmr_penalty, 0.05)
        self.assertEqual(cfg.namespace_mmr_free, 2)
        self.assertEqual(cfg.mmr_head_k, 10)
        self.assertEqual(cfg.namespace_cap, 5)
        # recommended stays the test-confirmed configuration
        self.assertEqual(ColdConfig.recommended().mmr_head_k, 0)
        self.assertEqual(ColdConfig.recommended().namespace_cap, 0)

    def test_invalid_values_rejected(self):
        for kwargs in ({"bm25_blend_weight": -1},
                       {"entrypoint_top_n": 0},
                       {"namespace_mmr_free": -1},
                       {"max_subqueries": 0},
                       {"mmr_head_k": -1},
                       {"namespace_cap": -1},
                       {"mmr_head_k": 21, "mmr_top_k": 20},
                       {"namespace_cap": 5}):
            with self.assertRaises(ValueError):
                ColdConfig(**kwargs)

    def test_entrypoint_kind_validated(self):
        with self.assertRaises(ValueError):
            tool("a/x", "a", "bogus")
        self.assertEqual(tool("a/x", "a", "search").entrypoint_kind,
                         "search")

    def test_comma_decomposition(self):
        query = ("Find the repository issues, "
                 "then create a summary document, "
                 "and notify the whole team")
        parts = decompose_query(query, max_queries=8,
                                split_commas=True)
        self.assertEqual(parts[0], query)
        self.assertTrue(any("repository issues" in p for p in parts))
        self.assertLessEqual(len(parts), 8)


class TestColdRouting(unittest.TestCase):
    def catalogue(self):
        return Catalogue.from_tools([
            tool("github/create_issue", "github"),
            tool("github/list_issues", "github", "discovery"),
            tool("github/search_issues", "github", "search"),
            tool("slack/send_message", "slack"),
            tool("slack/list_channels", "slack", "discovery"),
        ])

    def router(self, **cfg):
        # Catalogue index texts are not query texts; default vector
        # [0,1] gives cosine 0, query [1,0]... instead map by
        # description-bearing index text containing tool id words.
        # Simpler: embedder returns per-call sequence for catalogue
        # then query vectors via embed_query seam below.
        class E:
            def __call__(self, texts):
                # catalogue order vectors
                return [[1.0, 0.0], [0.8, 0.6], [0.8, 0.6],
                        [0.6, 0.8], [0.0, 1.0]][:len(texts)] \
                    if len(texts) == 5 else [[1.0, 0.0]] * len(texts)

            def embed_query(self, query):
                return [1.0, 0.0]
        return Router(self.catalogue(), embedder=E(),
                      cold_config=ColdConfig(**cfg))

    def test_discovery_and_search_boosts_additive(self):
        result = self.router().route("create issue", top_k=5)
        signals = {s.tool.id: s.signals for s in result.tools}
        self.assertAlmostEqual(
            signals["github/list_issues"]["entrypoint_boost"], 0.10)
        self.assertAlmostEqual(
            signals["github/search_issues"]["entrypoint_boost"], 0.05)
        self.assertIn("bm25_blend", signals["github/create_issue"])

    def test_stages_configurable_off(self):
        result = self.router(
            bm25_blend_weight=0.0, discovery_boost=0.0,
            search_boost=0.0, namespace_mmr_penalty=0.0,
        ).route("create issue", top_k=5)
        for scored in result.tools:
            self.assertEqual(scored.signals["entrypoint_boost"], 0.0)
            self.assertEqual(scored.signals["bm25_blend"], 0.0)

    def _crowded_router(self, namespaces, **cfg):
        import math
        tools = [tool(f"{ns}/t{i}", ns)
                 for i, ns in enumerate(namespaces)]
        base_cos = {"a": 0.99, "b": 0.90, "c": 0.89, "d": 0.88}
        cosines = [base_cos[ns] - 0.001 * i
                   for i, ns in enumerate(namespaces)]

        class E:
            def __call__(self, texts):
                if len(texts) == len(cosines):
                    return [[c, math.sqrt(1 - c * c)]
                            for c in cosines]
                return [[1.0, 0.0]] * len(texts)

            def embed_query(self, query):
                return [1.0, 0.0]
        base = dict(bm25_blend_weight=0.0, discovery_boost=0.0,
                    search_boost=0.0)
        return Router(Catalogue.from_tools(tools), embedder=E(),
                      cold_config=ColdConfig(**{**base, **cfg}))

    def test_tail_namespace_cap_limits_crowding(self):
        namespaces = ["a"] * 15 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10
        capped = self._crowded_router(
            namespaces, namespace_mmr_penalty=0.05,
            namespace_mmr_free=2, mmr_head_k=10,
            namespace_cap=5).route("do the thing", top_k=20)
        self.assertEqual(len(capped.tools), 20)
        counts = {}
        for s in capped.tools:
            counts[s.tool.namespace] = counts.get(
                s.tool.namespace, 0) + 1
        # Tail adds nothing beyond the cap; only the MMR head
        # may already exceed it for the dominant namespace.
        for ns in ("b", "c", "d"):
            self.assertLessEqual(counts.get(ns, 0), 5)
        a_count = counts.get("a", 0)
        self.assertLessEqual(a_count, 6)
        uncapped = self._crowded_router(
            namespaces, namespace_mmr_penalty=0.0,
            namespace_mmr_free=2).route("do the thing", top_k=20)
        self.assertGreater(
            sum(1 for s in uncapped.tools
                if s.tool.namespace == "a"), 5)

    def test_namespace_cap_never_shortens_shortlist(self):
        result = self._crowded_router(
            ["a"] * 25, namespace_mmr_penalty=0.05,
            namespace_mmr_free=2, mmr_head_k=10,
            namespace_cap=5).route("do the thing", top_k=20)
        self.assertEqual(len(result.tools), 20)

    def test_cold_requires_embedding(self):
        with self.assertRaises(ValueError):
            Router(self.catalogue(), cold_config=ColdConfig())


if __name__ == "__main__":
    unittest.main()
