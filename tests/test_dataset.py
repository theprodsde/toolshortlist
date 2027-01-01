# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
def load(p): return json.loads((ROOT/p).read_text(encoding="utf-8"))
class Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.syn = load("data/synthetic_catalogue.json")
        cls.gh = load("data/github_mcp_catalogue.json")
        cls.dev = load("data/queries_dev.json")
        cls.held = load("data/queries_heldout.json")
    def test_synthetic_size_and_namespaces(self):
        tools = self.syn["tools"]
        self.assertTrue(480 <= len(tools) <= 520, len(tools))
        ns = {t["namespace_path"].split("/")[0] for t in tools}
        self.assertTrue(23 <= len(ns) <= 27, ns)
        self.assertTrue(all("/" in t["namespace_path"] for t in tools))
    def test_tool_fields_and_tokens(self):
        for cat in (self.syn, self.gh):
            ids = [t["id"] for t in cat["tools"]]
            self.assertEqual(len(ids), len(set(ids)), "duplicate tool ids")
            for t in cat["tools"]:
                for f in ("name","namespace_path","tags","description","input_schema","schema_tokens","source"):
                    self.assertIn(f, t)
                self.assertGreater(t["schema_tokens"], 0)
                self.assertTrue(t["tags"] and t["description"])
            self.assertEqual(cat["flat_schema_tokens"], sum(t["schema_tokens"] for t in cat["tools"]))
    def test_github_slice_real(self):
        self.assertGreaterEqual(len(self.gh["tools"]), 90)
        toolsets = {t["namespace_path"].split("/")[1] for t in self.gh["tools"]}
        self.assertGreaterEqual(len(toolsets), 20)
        self.assertIn("list_pull_requests", {t["name"] for t in self.gh["tools"]})
        self.assertTrue(self.gh["source_commit"] and self.gh["captured_at"])
    def test_queries_labels_and_splits(self):
        known = {t["id"] for t in self.syn["tools"]} | {t["id"] for t in self.gh["tools"]}
        dev_ids = {q["id"] for q in self.dev["queries"]}
        held_ids = {q["id"] for q in self.held["queries"]}
        self.assertFalse(dev_ids & held_ids)
        total = len(dev_ids) + len(held_ids)
        self.assertTrue(500 <= total <= 1100, total)
        kinds = set()
        for q in self.dev["queries"] + self.held["queries"]:
            kinds.add(q["kind"])
            for name in q["expected_tools"]:
                self.assertIn(name, known)
            if q["kind"] == "no_tool":
                self.assertEqual(q["expected_tools"], [])
            else:
                self.assertTrue(q["expected_tools"])
        self.assertTrue({"direct","paraphrase","multi_namespace","no_tool"} <= kinds, kinds)
if __name__ == "__main__":
    unittest.main()
