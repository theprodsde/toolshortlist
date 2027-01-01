# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Fixture tests for the head-to-head benchmark harness
(benchmarks/head_to_head/run_head_to_head.py).

Self-contained: no network, no dataset files, no vector cache,
no numpy (the harness imports numpy lazily, only inside the
cached-embedder path these tests never call). Safe for CI.
"""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "head_to_head"))
sys.path.insert(0, str(ROOT / "src"))

import run_head_to_head as h  # noqa: E402

from toolshortlist.bm25 import Bm25Index  # noqa: E402

TOOLS = [
    {"id": "weather_get_forecast", "server": "weather",
     "name": "get_forecast", "description": "Get the weather forecast.",
     "inputSchema": {"properties": {
         "city_name": {"description": "City to forecast for"}}}},
    {"id": "mail_send_message", "server": "mail",
     "name": "send_message", "description": "Send an email message.",
     "inputSchema": {"properties": {
         "recipient": {"description": "Email address of recipient"}}}},
    {"id": "mail_list_inbox", "server": "mail",
     "name": "list_inbox", "description": "List inbox messages.",
     "inputSchema": {"properties": {}}},
]


class TestAnthropicDocText(unittest.TestCase):
    def test_documented_fields_only(self):
        text = h.anthropic_doc_text(TOOLS[0])
        for expected in ("weather", "get", "forecast", "city",
                         "City to forecast for"):
            self.assertIn(expected, text)
        # No toolshortlist alias enrichment leaks into the baseline.
        self.assertNotIn("use when", text)

    def test_argument_names_and_descriptions_searchable(self):
        idx = Bm25Index([h.anthropic_doc_text(t) for t in TOOLS],
                         tie_keys=[t["id"] for t in TOOLS])
        ranked = [TOOLS[i]["id"] for i, _ in idx.rank("recipient address")]
        self.assertEqual(ranked[0], "mail_send_message")


class TestDeterminism(unittest.TestCase):
    def test_bm25_ranking_deterministic_and_order_independent(self):
        docs = [h.anthropic_doc_text(t) for t in TOOLS]
        ids = [t["id"] for t in TOOLS]
        a = Bm25Index(docs, tie_keys=ids).rank("send email forecast")
        b = Bm25Index(docs, tie_keys=ids).rank("send email forecast")
        self.assertEqual(a, b)
        rev = list(reversed(range(len(TOOLS))))
        c = Bm25Index([docs[i] for i in rev],
                      tie_keys=[ids[i] for i in rev]).rank(
                          "send email forecast")
        self.assertEqual([ids[i] for i, _ in a],
                         [ids[rev[i]] for i, _ in c])

    def test_no_gold_leakage_by_construction(self):
        # rank_fn signature takes prompt only; metrics are the only
        # place gold is read.
        import inspect
        self.assertEqual(
            list(inspect.signature(h.run_arm).parameters),
            ["name", "rank_fn", "dev", "token_of", "latency_repeats"])


class TestMetrics(unittest.TestCase):
    def test_recall_completeness_budget(self):
        token_of = {"a": 100, "b": 100, "c": 10000, "d": 100}
        row = h.metrics(["a", "c", "b", "d"], ["a", "b"], token_of)
        self.assertEqual(row["recall@5"], 1.0)
        self.assertEqual(row["completeness@20"], 1.0)
        # Oversized c is skipped under the equal token budget, b kept.
        self.assertEqual(row[f"recall@budget{h.TOKEN_BUDGET}"], 1.0)
        self.assertEqual(row[f"kept@budget{h.TOKEN_BUDGET}"], 3)

    def test_percentile_bounds(self):
        self.assertEqual(h.percentile([1.0], 99), 1.0)
        self.assertEqual(h.percentile(list(range(101)), 50), 50)


class TestBootstrap(unittest.TestCase):
    def test_identical_arms_zero_diff(self):
        rows = [{"recall@10": 0.5, "completeness@20": 1.0}] * 10
        out = h.paired_bootstrap(rows, rows, "recall@10")
        self.assertEqual(out["mean_diff"], 0.0)
        self.assertEqual(out["tasks_tied"], 10)


if __name__ == "__main__":
    unittest.main()
