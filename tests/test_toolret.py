# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts"))
import toolret  # noqa: E402


class TestLabels(unittest.TestCase):
    def test_parse_json_list(self):
        self.assertEqual(toolret.parse_labels('["a", "b"]'), ["a", "b"])

    def test_parse_dict_labels(self):
        self.assertEqual(
            toolret.parse_labels('[{"id": "a", "doc": {}}, {"id": "b"}]'),
            ["a", "b"])

    def test_parse_python_list(self):
        self.assertEqual(toolret.parse_labels("['a']"), ["a"])

    def test_parse_fails_loud(self):
        for bad in ["", "not-a-list", "[1,2]", "[]", None]:
            with self.assertRaises(ValueError):
                toolret.parse_labels(bad)


class TestMetrics(unittest.TestCase):
    def test_recall_ndcg_completeness(self):
        ranked = ["x", "a", "b"]
        gold = {"a", "b"}
        self.assertEqual(toolret.recall_at(ranked, gold, 1), 0.0)
        self.assertEqual(toolret.recall_at(ranked, gold, 3), 1.0)
        self.assertEqual(toolret.completeness_at(ranked, gold, 3), 1.0)
        self.assertEqual(toolret.completeness_at(ranked, gold, 2), 0.0)
        self.assertAlmostEqual(toolret.ndcg_at(["a", "b"], gold, 2), 1.0)
        self.assertLess(toolret.ndcg_at(ranked, gold, 3), 1.0)


class TestSplit(unittest.TestCase):
    def test_stratified_disjoint_deterministic(self):
        queries = [{"id": f"{c}-{i}", "config": c}
                   for c in ("a", "b") for i in range(50)]
        dev, test = toolret.frozen_split(queries, dev_fraction=0.2, seed=7)
        self.assertEqual(len(dev), 20)
        self.assertEqual(len(test), 80)
        self.assertFalse(set(dev) & set(test))
        self.assertEqual((dev, test),
                         toolret.frozen_split(queries, 0.2, 7))


class TestBm25(unittest.TestCase):
    def test_ranks_matching_doc_first(self):
        docs = ["send email message", "delete file disk", "send sms"]
        idx = toolret.Bm25(docs)
        self.assertEqual(idx.rank("send email", 1), [0])


if __name__ == "__main__":
    unittest.main()
