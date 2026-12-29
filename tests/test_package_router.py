# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Package API tests: Catalogue / Router / expand / abstain.

Fixtures are realistic MCP-shaped tools; assertions are on the
observable shortlist, budget, trace and abstention behaviour.
"""
import json
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]
                       / "src"))
from toolshortlist import (  # noqa: E402
    Catalogue, Router, Tool, estimate_tokens)

MCP_TOOLS = [
    {"name": "list_directory", "server": "filesystem",
     "description": "List the contents of a directory on disk.",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string",
                  "description": "Directory path to inspect"}}}},
    {"name": "read_file", "server": "filesystem",
     "description": "Read the full contents of a text file.",
     "inputSchema": {"type": "object", "properties": {
         "path": {"type": "string", "description": "File path"}}}},
    {"name": "create_issue", "server": "github",
     "description": "Create a new issue in a GitHub repository.",
     "inputSchema": {"type": "object", "properties": {
         "repo": {"type": "string", "description": "Repository name"},
         "title": {"type": "string", "description": "Issue title"}}}},
    {"name": "list_pull_requests", "server": "github",
     "description": "List open pull requests in a repository.",
     "inputSchema": {"type": "object", "properties": {
         "repo": {"type": "string", "description": "Repository name"}}}},
    {"name": "send_message", "server": "slack",
     "description": "Send a message to a Slack channel.",
     "inputSchema": {"type": "object", "properties": {
         "channel": {"type": "string", "description": "Channel name"},
         "text": {"type": "string", "description": "Message text"}}}},
    {"name": "calculate", "server": "calculator",
     "description": "Evaluate an arithmetic expression.",
     "inputSchema": {"type": "object", "properties": {
         "expression": {"type": "string",
                        "description": "Arithmetic expression"}}}},
]


def make_router(**kwargs):
    return Router(Catalogue.from_mcp(MCP_TOOLS), **kwargs)


class TestCatalogue(unittest.TestCase):
    def test_from_mcp_list_builds_namespaced_ids(self):
        cat = Catalogue.from_mcp(MCP_TOOLS)
        self.assertEqual(len(cat), 6)
        self.assertIn("filesystem/list_directory", cat.ids)
        tool = cat.get("github/create_issue")
        self.assertEqual(tool.namespace, "github")
        self.assertGreater(tool.schema_tokens, 0)

    def test_from_mcp_server_mapping(self):
        cat = Catalogue.from_mcp({"filesystem": [MCP_TOOLS[0]]})
        self.assertEqual(cat.ids, ("filesystem/list_directory",))

    def test_from_json_file_with_tools_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = pathlib.Path(tmp) / "cat.json"
            path.write_text(json.dumps({"tools": MCP_TOOLS}))
            cat = Catalogue.from_json(path)
        self.assertEqual(len(cat), 6)

    def test_from_tools_accepts_tool_objects_and_dicts(self):
        cat = Catalogue.from_tools([
            Tool(id="a/one", name="one", description="First tool"),
            {"name": "two", "description": "Second tool"}])
        self.assertEqual(set(cat.ids), {"a/one", "two"})

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            Catalogue.from_mcp([MCP_TOOLS[0], MCP_TOOLS[0]])

    def test_empty_catalogue_rejected(self):
        with self.assertRaises(ValueError):
            Catalogue.from_tools([])

    def test_missing_name_rejected(self):
        with self.assertRaises(ValueError):
            Catalogue.from_tools([{"description": "nameless"}])

    def test_estimate_tokens_ceil_bytes_over_four(self):
        self.assertEqual(estimate_tokens(""), 0)
        self.assertEqual(estimate_tokens("abcd"), 1)
        self.assertEqual(estimate_tokens("abcde"), 2)


class TestRouteBm25(unittest.TestCase):
    def test_route_ranks_matching_tool_first(self):
        result = make_router().route(
            "list the contents of a directory", top_k=3)
        self.assertFalse(result.abstained)
        self.assertEqual(result.tools[0].tool.id,
                         "filesystem/list_directory")
        self.assertEqual(result.ids[0], "filesystem/list_directory")
        self.assertLessEqual(len(result.tools), 3)

    def test_route_respects_token_budget(self):
        router = make_router()
        one = router.route("send a message to a slack channel",
                           top_k=1)
        budget = one.estimated_tokens
        result = router.route("send a message to a slack channel",
                              top_k=6, token_budget=budget)
        self.assertLessEqual(result.estimated_tokens, budget)
        self.assertEqual(result.trace.token_budget, budget)

    def test_budget_alias_accepted(self):
        result = make_router().route("create a github issue",
                                     budget=10_000)
        self.assertEqual(result.ids[0], "github/create_issue")

    def test_trace_records_strategy_and_tokens(self):
        result = make_router().route("evaluate an arithmetic "
                                     "expression", top_k=2)
        self.assertEqual(result.trace.strategy, "bm25")
        self.assertEqual(result.trace.catalogue_size, 6)
        self.assertEqual(result.trace.estimated_tokens,
                         result.estimated_tokens)
        self.assertGreater(result.trace.flat_tokens,
                           result.estimated_tokens)
        self.assertGreaterEqual(result.trace.latency_ms, 0.0)

    def test_abstains_when_nothing_matches(self):
        result = make_router().route("quantum chromodynamics lattice")
        self.assertTrue(result.abstained)
        self.assertEqual(result.tools, ())
        self.assertIn("no tool", result.trace.abstain_reason)

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            make_router().route("   ")

    def test_invalid_top_k_rejected(self):
        with self.assertRaises(ValueError):
            make_router().route("list directory", top_k=0)

    def test_aliases_are_indexed(self):
        tools = [dict(MCP_TOOLS[0], aliases=["browse folder"])]
        router = Router(Catalogue.from_mcp(tools + MCP_TOOLS[1:]))
        result = router.route("browse folder", top_k=1)
        self.assertEqual(result.ids[0], "filesystem/list_directory")


class TestExpand(unittest.TestCase):
    def test_expand_returns_only_new_tools(self):
        router = make_router()
        first = router.route("github repository issue pull requests",
                             top_k=1)
        more = router.expand("github repository issue pull requests",
                             loaded=first.ids, top_k=2)
        self.assertTrue(set(more.ids).isdisjoint(first.ids))
        self.assertTrue(more.tools)

    def test_request_more_tools_escape_hatch(self):
        router = make_router()
        first = router.route("list directory contents", top_k=1)
        more = router.request_more_tools(
            "read a text file", loaded=first.ids, top_k=2)
        self.assertEqual(more.ids[0], "filesystem/read_file")
        self.assertTrue(more.trace.expansion)

    def test_expand_abstains_when_catalogue_exhausted(self):
        router = make_router()
        all_ids = router.catalogue.ids
        more = router.expand("list directory", loaded=all_ids)
        self.assertTrue(more.abstained)
        self.assertEqual(more.tools, ())


class TestEmbeddingAndHybrid(unittest.TestCase):
    """Deterministic fake embedder: bag-of-words over a tiny vocab,
    injected as a plain callable (the optional-extra seam)."""

    VOCAB = ["directory", "file", "issue", "message", "arithmetic"]

    def embed(self, texts):
        return [[float(t.lower().count(w)) for w in self.VOCAB]
                for t in texts]

    def test_embedding_strategy_ranks_semantic_match(self):
        router = make_router(embedder=self.embed,
                             strategy="embedding")
        result = router.route("arithmetic", top_k=1)
        self.assertEqual(result.ids[0], "calculator/calculate")
        self.assertEqual(result.trace.strategy, "embedding")

    def test_hybrid_rrf_combines_signals(self):
        router = make_router(embedder=self.embed, strategy="hybrid")
        result = router.route("send message channel", top_k=2)
        self.assertEqual(result.ids[0], "slack/send_message")
        self.assertEqual(result.trace.strategy, "hybrid")
        self.assertIn("bm25_rank", result.tools[0].signals)
        self.assertIn("embedding_rank", result.tools[0].signals)

    def test_embedding_strategy_without_embedder_rejected(self):
        with self.assertRaises(ValueError):
            make_router(strategy="embedding")

    def test_embedder_wrong_vector_count_rejected(self):
        with self.assertRaises(ValueError):
            make_router(embedder=lambda texts: [[1.0]],
                        strategy="embedding")

    def test_decompose_multi_intent_covers_both_tools(self):
        router = make_router(decompose=True)
        result = router.route(
            "list the contents of a directory on disk. "
            "Then send a message to a slack channel.",
            top_k=4)
        self.assertIn("filesystem/list_directory", result.ids)
        self.assertIn("slack/send_message", result.ids)
        self.assertGreaterEqual(len(result.trace.subqueries), 2)


if __name__ == "__main__":
    unittest.main()


class TestNamespaceBoostAndBudgetEdge(unittest.TestCase):
    def test_namespace_alpha_keeps_match_first(self):
        router = make_router(namespace_alpha=0.3)
        result = router.route("github issue in a repository",
                              top_k=2)
        self.assertEqual(result.ids[0], "github/create_issue")
        self.assertIn("namespace_score", result.tools[0].signals)

    def test_abstains_when_no_tool_fits_budget(self):
        result = make_router().route("list directory contents",
                                     token_budget=1)
        self.assertTrue(result.abstained)
        self.assertIn("budget", result.trace.abstain_reason)
