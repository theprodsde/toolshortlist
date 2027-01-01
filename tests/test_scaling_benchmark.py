# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Scaling-curve benchmark logic: metrics, deterministic subset,
recorded-arm adapters, schema validation, fast-BM25 equivalence.
No network, no raw ToolRet/MCP-Atlas data required."""
import importlib.util
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "scripts"))

import scaling_arms  # noqa: E402
import scaling_core as core  # noqa: E402
import toolret  # noqa: E402


class TestMetrics(unittest.TestCase):
    def test_evaluate_rankings_recall_completeness_tokens(self):
        rankings = {"q1": ["a", "b", "c"], "q2": ["x", "a", "b"]}
        gold = {"q1": {"a", "c"}, "q2": {"a", "b"}}
        tokens = {"a": 10, "b": 20, "c": 30, "x": 40}
        m = core.evaluate_rankings(rankings, gold, tokens,
                                   extra_tokens=5)
        self.assertEqual(m["queries"], 2)
        self.assertAlmostEqual(m["recall_at_6"], 1.0)
        self.assertAlmostEqual(m["completeness_at_20"], 1.0)
        # tokens@6: q1 10+20+30+5, q2 40+10+20+5 -> mean 70
        self.assertAlmostEqual(m["tokens_at_6"], 70.0)

    def test_percentiles_nearest_rank_and_max(self):
        p = core.percentiles(list(range(1, 10001)))
        self.assertEqual(p["n"], 10000)
        self.assertEqual(p["p50_ms"], 5000)
        self.assertEqual(p["p99_99_ms"], 9999)
        self.assertEqual(p["max_ms"], 10000)

    def test_percentiles_empty_fails_loud(self):
        with self.assertRaises(ValueError):
            core.percentiles([])

    def test_rrf_fusion_promotes_consensus(self):
        fused = core.rrf_fuse([["a", "b", "c"], ["b", "a", "d"]], 4)
        self.assertEqual(set(fused[:2]), {"a", "b"})
        self.assertEqual(len(fused), 4)

    def test_pareto_frontier_min_tokens_max_quality(self):
        pts = [{"id": "a", "tokens": 100, "quality": 0.5},
               {"id": "b", "tokens": 200, "quality": 0.4},
               {"id": "c", "tokens": 300, "quality": 0.9}]
        front = {p["id"] for p in core.pareto_frontier(pts)}
        self.assertEqual(front, {"a", "c"})


class TestDeterministicSubset(unittest.TestCase):
    def test_subset_is_deterministic_and_sized(self):
        tools = [{"id": f"t{i}"} for i in range(98)]
        a = core.deterministic_subset(tools, 40, seed=20261229)
        b = core.deterministic_subset(list(reversed(tools)), 40,
                                      seed=20261229)
        self.assertEqual([t["id"] for t in a], [t["id"] for t in b])
        self.assertEqual(len({t["id"] for t in a}), 40)

    def test_subset_larger_than_pool_fails_loud(self):
        with self.assertRaises(ValueError):
            core.deterministic_subset([{"id": "a"}], 2, seed=1)


class TestRecordedAdapters(unittest.TestCase):
    def test_mcpatlas_recorded_arms_labelled_with_nulls(self):
        scale = scaling_arms.recorded_mcpatlas_scale(ROOT)
        self.assertEqual(scale["pool_tools"], 331)
        arms = {a["arm"]: a for a in scale["arms"]}
        self.assertEqual(arms["phasec"]["provenance"], "recorded")
        self.assertAlmostEqual(arms["phasec"]["recall_at_10"], 0.2684)
        self.assertAlmostEqual(arms["phasec"]["completeness_at_20"],
                               0.0571)
        # recall@6 was never recorded at this scale: null, not invented
        self.assertIsNone(arms["bm25"]["recall_at_6"])
        # Phase C tokens@10 includes the charged namespace index
        self.assertAlmostEqual(arms["phasec"]["tokens_at_10"],
                               3028.92 + 1497, places=2)

    def test_toolret_recorded_arms_query_only(self):
        scale = scaling_arms.recorded_toolret_scale(ROOT)
        self.assertEqual(scale["pool_tools"], 44453)
        arms = {a["arm"]: a for a in scale["arms"]}
        self.assertAlmostEqual(arms["hybrid"]["recall_at_10"], 0.398)
        self.assertIsNone(arms["hybrid"]["completeness_at_20"])
        self.assertEqual(arms["phasec"]["provenance"], "unavailable")
        self.assertIn("never vendored", scale["notes"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy optional benchmark dependency not installed")
class TestNewlyRunArms(unittest.TestCase):
    def test_github_scales_newly_run_single_tool(self):
        for pool in (40, 98):
            scale = scaling_arms.github_scale(ROOT, pool)
            self.assertEqual(scale["pool_tools"], pool)
            self.assertEqual(scale["queries"], pool)
            arms = {a["arm"]: a for a in scale["arms"]}
            self.assertEqual(
                set(arms),
                {"bm25", "embedding", "hybrid", "phasec", "random"})
            for arm in arms.values():
                self.assertEqual(arm["provenance"], "newly_run")
                self.assertIsNotNone(arm["recall_at_6"])
            self.assertIn("proxy", arms["phasec"]["variant"])
            self.assertIn("LSA", arms["embedding"]["variant"])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numpy optional benchmark dependency not installed")
class TestFastBm25(unittest.TestCase):
    def test_fast_bm25_matches_reference_topk(self):
        docs = ["list pull requests in a repo",
                "create an issue in a repo",
                "list issues and pull requests",
                "search code in repositories",
                "delete a branch"]
        ref = toolret.Bm25(docs)
        fast = scaling_arms.FastBm25(docs)
        for q in ("list pull requests", "repo issue", "branch"):
            self.assertEqual(fast.rank(q, 3), ref.rank(q, 3))


class TestSchemaValidation(unittest.TestCase):
    def _minimal(self):
        arm = {"arm": "bm25", "provenance": "newly_run",
               "recall_at_10": 0.5}
        return {"schema_version": core.SCHEMA_VERSION,
                "environment": {}, "scales": [
                    {"pool_tools": p, "arms": [dict(arm)]}
                    for p in (40, 98, 331, 44453)],
                "latency": {"newly_run": [], "recorded": []},
                "caveats": []}

    def test_valid_results_pass(self):
        core.validate_results(self._minimal())

    def test_missing_scale_fails(self):
        bad = self._minimal()
        bad["scales"] = bad["scales"][:3]
        with self.assertRaises(ValueError):
            core.validate_results(bad)

    def test_recall_out_of_range_fails(self):
        bad = self._minimal()
        bad["scales"][0]["arms"][0]["recall_at_10"] = 1.5
        with self.assertRaises(ValueError):
            core.validate_results(bad)

    def test_committed_results_json_is_valid_if_present(self):
        path = ROOT / "benchmarks/results/scaling_results.json"
        if not path.exists():
            self.skipTest("results not generated yet")
        core.validate_results(json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
