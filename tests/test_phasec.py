# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "scripts"))
import phasec  # noqa: E402

TOOL = {
    "id": "filesystem_list_directory",
    "server": "filesystem",
    "name": "list_directory",
    "description": "List the contents of a directory.",
    "inputSchema": {"type": "object", "properties": {
        "path": {"type": "string",
                 "description": "Directory path to inspect"}}},
}


class TestPhaseC(unittest.TestCase):
    def test_decompose_keeps_full_prompt_and_clauses(self):
        qs = phasec.decompose(
            "Find the file on my local system. Then search the web "
            "for its author, and calculate the average price.")
        self.assertTrue(qs[0].startswith("Find the file"))
        self.assertGreaterEqual(len(qs), 3)
        self.assertTrue(any("search the web" in q for q in qs))

    def test_decompose_short_prompt_single_query(self):
        self.assertEqual(phasec.decompose("list my files"),
                         ["list my files"])

    def test_full_tool_text_includes_schema_params(self):
        text = phasec.full_tool_text(TOOL)
        self.assertIn("path", text)
        self.assertIn("Directory path to inspect", text)
        self.assertIn("list directory", text)

    def test_alias_text_schema_only_synonyms(self):
        text = phasec.alias_text(TOOL)
        self.assertIn("show", text)  # list -> show synonym
        self.assertIn("path", text)

    def test_merge_multiquery_quota_round_robin(self):
        merged = phasec.merge_multiquery(
            [["a", "b", "c"], ["d", "a", "e"]], k=4)
        self.assertEqual(merged, ["a", "d", "b", "e"])

    def test_namespace_boost_promotes_boosted_server(self):
        ranked = phasec.apply_namespace_boost(
            [("x_tool", 1.0), ("y_tool", 0.99)],
            {"x_tool": "x", "y_tool": "y"}, {"y": 1.0}, alpha=0.1)
        self.assertEqual(ranked[0], "y_tool")

    def test_gold_type(self):
        self.assertEqual(
            phasec.gold_type("filesystem_list_directory"), "discovery")
        self.assertEqual(
            phasec.gold_type("exa_web_search_exa"), "search")
        self.assertEqual(
            phasec.gold_type("calculator_calculate"), "action")


if __name__ == "__main__":
    unittest.main()


class TestNamespaceTree(unittest.TestCase):
    def test_tree_routes_to_matching_namespace_first(self):
        import nstree
        tools = [TOOL,
                 {"id": "slack_send_message", "server": "slack",
                  "name": "send_message",
                  "description": "Send a message to a channel",
                  "inputSchema": {"properties": {"channel": {}}}}]
        tree = nstree.NamespaceTree(tools)
        ranked = tree.route("list the directory contents at a path",
                            top_servers=1)
        self.assertEqual(ranked[0], "filesystem_list_directory")
