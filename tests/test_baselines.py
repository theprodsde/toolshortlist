# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 2 baseline strategies (docs/hard-slice.md)."""
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_baselines as rb  # noqa: E402


def tool(tid, name, ns, desc, tags, tokens=100):
    return {"id": tid, "name": name, "namespace_path": ns,
            "description": desc, "tags": tags, "schema_tokens": tokens,
            "input_schema": {"type": "object", "properties": {}},
            "source": "synthetic"}


TOY = [
    tool("billing/invoices/create_invoice", "create_invoice",
         "billing/invoices", "Create a new invoice", ["billing", "invoice"]),
    tool("billing/invoices/delete_invoice", "delete_invoice",
         "billing/invoices", "Delete an invoice", ["billing", "invoice"]),
    tool("email/messages/list_message", "list_message",
         "email/messages", "List messages", ["email", "message"]),
    tool("chat/messages/chat_list_message", "chat_list_message",
         "chat/messages", "List chat messages", ["chat", "message"]),
]


class Baselines(unittest.TestCase):
    def test_bm25_exact_name_ranks_first(self):
        index = rb.Bm25Index(TOY)
        ranked = index.rank("create invoice")
        self.assertEqual(TOY[ranked[0]]["id"],
                         "billing/invoices/create_invoice")

    def test_bm25_zero_overlap_scores_zero(self):
        index = rb.Bm25Index(TOY)
        scores = index.scores("zebra quantum banana")
        self.assertTrue(all(s == 0.0 for s in scores))

    def test_namespace_loader_loads_whole_namespace(self):
        router = rb.NamespaceRouter(TOY)
        chosen, loaded = router.route("invoice billing", top_namespaces=1)
        self.assertEqual(chosen, ["billing/invoices"])
        self.assertEqual({TOY[i]["id"] for i in loaded},
                         {"billing/invoices/create_invoice",
                          "billing/invoices/delete_invoice"})

    def test_recall_math(self):
        self.assertEqual(rb.recall_at([1, 2, 3], {2, 9}), 0.5)
        self.assertEqual(rb.recall_at([], {2}), 0.0)
        self.assertEqual(rb.recall_at([2], {2}), 1.0)

    def test_random_control_near_chance(self):
        tools = [tool(f"ns{i}/sub/tool_{i}", f"tool_{i}", f"ns{i}/sub",
                      f"tool {i}", [f"ns{i}"]) for i in range(200)]
        queries = [{"id": f"q{i}", "text": "anything", "kind": "direct",
                    "expected_tools": [tools[i]["id"]],
                    "expected_namespace_paths": [tools[i]["namespace_path"]]}
                   for i in range(200)]
        result = rb.evaluate_random(tools, queries, k=10, seed=7)
        self.assertTrue(0.01 <= result["recall"] <= 0.10, result)

    def test_flat_tokens_equal_catalogue_total(self):
        result = rb.evaluate_flat(TOY, [])
        self.assertEqual(result["mean_tokens"], 400)

    def test_lsa_embedding_related_beats_unrelated(self):
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("numpy not available")
        index = rb.LsaIndex(TOY, dims=2)
        ranked = index.rank("invoice")
        top_ids = {TOY[i]["id"] for i in ranked[:2]}
        self.assertEqual(top_ids, {"billing/invoices/create_invoice",
                                   "billing/invoices/delete_invoice"})

    def test_report_preserves_interpretation(self):
        existing = ("# Report\n\n<!-- INTERPRETATION:START -->\n"
                    "human words\n<!-- INTERPRETATION:END -->\n")
        merged = rb.merge_interpretation("# Report\n\ntables\n", existing)
        self.assertIn("human words", merged)
        self.assertIn("tables", merged)


if __name__ == "__main__":
    unittest.main()
