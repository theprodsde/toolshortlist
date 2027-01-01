# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Integrity tests for the hard query slice (docs/hard-slice.md)."""
import json
import pathlib
import re
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def load(p):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def tokens(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class HardSlice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tools = {t["id"]: t for t in
                     load("data/synthetic_catalogue.json")["tools"]
                     + load("data/github_mcp_catalogue.json")["tools"]}
        cls.dev = load("data/queries_hard_dev.json")
        cls.held = load("data/queries_hard_heldout.json")
        cls.all_q = cls.dev["queries"] + cls.held["queries"]

    def test_counts_kinds_and_splits(self):
        self.assertTrue(200 <= len(self.all_q) <= 300, len(self.all_q))
        dev_ids = {q["id"] for q in self.dev["queries"]}
        held_ids = {q["id"] for q in self.held["queries"]}
        self.assertFalse(dev_ids & held_ids)
        dev_texts = {q["text"] for q in self.dev["queries"]}
        held_texts = {q["text"] for q in self.held["queries"]}
        self.assertFalse(dev_texts & held_texts)
        kinds = {"no_name_word", "synonym_shift", "near_duplicate",
                 "ambiguous_abstain"}
        for split in (self.dev, self.held):
            self.assertEqual({q["kind"] for q in split["queries"]}, kinds)
            self.assertEqual(split["count"], len(split["queries"]))
        # roughly 70/30
        ratio = len(dev_ids) / len(self.all_q)
        self.assertTrue(0.6 <= ratio <= 0.8, ratio)

    def test_labels_resolve_and_behaviour(self):
        for q in self.all_q:
            for tid in q["expected_tools"] + q.get("confusable_tools", []):
                self.assertIn(tid, self.tools, q)
            self.assertTrue(q["rationale"], q)
            if q["kind"] == "ambiguous_abstain":
                self.assertEqual(q["expected_tools"], [])
                self.assertEqual(q["expected_behaviour"],
                                 "abstain_or_clarify")
            else:
                self.assertTrue(q["expected_tools"], q)
                self.assertEqual(q["expected_behaviour"], "route")
                for tid in q["expected_tools"]:
                    self.assertIn(self.tools[tid]["namespace_path"],
                                  q["expected_namespace_paths"])

    def test_no_name_word_zero_overlap(self):
        checked = 0
        for q in self.all_q:
            if q["kind"] != "no_name_word":
                continue
            checked += 1
            qt = tokens(q["text"])
            for tid in q["expected_tools"]:
                tool = self.tools[tid]
                name_tokens = tokens(tool["name"].replace("_", " "))
                ns_tokens = tokens(tool["namespace_path"].replace("/", " "))
                self.assertFalse(qt & name_tokens,
                                 (q["text"], tid, qt & name_tokens))
                self.assertFalse(qt & ns_tokens,
                                 (q["text"], tid, qt & ns_tokens))
        self.assertGreaterEqual(checked, 60)

    def test_synonym_shift_hides_verb(self):
        verbs = {"list", "get", "create", "update", "delete", "search",
                 "archive", "export"}
        checked = 0
        for q in self.all_q:
            if q["kind"] != "synonym_shift":
                continue
            checked += 1
            qt = tokens(q["text"])
            for tid in q["expected_tools"]:
                name_tokens = tokens(self.tools[tid]["name"].replace("_", " "))
                self.assertFalse(qt & (name_tokens & verbs),
                                 (q["text"], tid))
        self.assertGreaterEqual(checked, 60)

    def test_near_duplicate_confusables(self):
        checked = 0
        for q in self.all_q:
            if q["kind"] != "near_duplicate":
                continue
            checked += 1
            self.assertTrue(q["confusable_tools"], q)
            self.assertFalse(set(q["expected_tools"])
                             & set(q["confusable_tools"]))
            exp_ns = {self.tools[t]["namespace_path"]
                      for t in q["expected_tools"]}
            conf_ns = {self.tools[t]["namespace_path"]
                       for t in q["confusable_tools"]}
            self.assertTrue(conf_ns - exp_ns, q)
        self.assertGreaterEqual(checked, 30)

    def test_generator_deterministic(self):
        import generate_hard_slice as gen
        tools = list(self.tools.values())
        first = gen.build_hard_queries(tools)
        second = gen.build_hard_queries(tools)
        self.assertEqual(first, second)
        self.assertEqual(len(first), len(self.all_q))


if __name__ == "__main__":
    unittest.main()
