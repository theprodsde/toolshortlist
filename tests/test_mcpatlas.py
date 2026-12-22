# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "scripts"))
import mcpatlas  # noqa: E402

SERVERS = ["github", "git", "weather", "weather-data", "fetch"]


class TestParse(unittest.TestCase):
    def test_gold_from_trajectory_distinct(self):
        traj = json.dumps([
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "github_search_repositories"}},
                {"function": {"name": "fetch_fetch"}}]},
            {"role": "assistant", "tool_calls": [
                {"function": {"name": "github_search_repositories"}}]},
            {"role": "user", "content": "hi"}])
        self.assertEqual(mcpatlas.gold_tools(traj),
                         ["fetch_fetch", "github_search_repositories"])

    def test_gold_empty_fails_loud(self):
        with self.assertRaises(ValueError):
            mcpatlas.gold_tools(json.dumps([{"role": "user"}]))

    def test_enabled_dict_variant(self):
        raw = json.dumps(["fetch_fetch",
                          {"name": "git_status", "requiredParams": []}])
        self.assertEqual(mcpatlas.enabled_tools(raw),
                         ["fetch_fetch", "git_status"])

    def test_enabled_garbage_fails_loud(self):
        with self.assertRaises(ValueError):
            mcpatlas.enabled_tools(json.dumps([{"nope": 1}]))

    def test_server_of_longest_prefix(self):
        self.assertEqual(mcpatlas.server_of("weather-data_get", SERVERS),
                         "weather-data")
        self.assertEqual(mcpatlas.server_of("github_search", SERVERS),
                         "github")
        self.assertIsNone(mcpatlas.server_of("anili_get_anime", SERVERS))


class TestSplit(unittest.TestCase):
    def test_disjoint_complete_deterministic(self):
        tasks = [{"id": f"t{i}", "gold_servers": 1 + i % 4}
                 for i in range(500)]
        dev, test = mcpatlas.frozen_split(tasks)
        self.assertEqual(len(dev), 150)
        self.assertEqual(len(test), 350)
        self.assertFalse(set(dev) & set(test))
        self.assertEqual(sorted(dev + test), sorted(t["id"]
                                                    for t in tasks))
        self.assertEqual((dev, test), mcpatlas.frozen_split(tasks))


class TestNamespace(unittest.TestCase):
    TOOLS = [
        {"id": "github_search_repositories", "server": "github",
         "name": "search_repositories",
         "description": "Search GitHub repositories by query"},
        {"id": "github_get_repository", "server": "github",
         "name": "get_repository", "description": "Get a repository"},
        {"id": "weather_get_forecast", "server": "weather",
         "name": "get_forecast", "description": "Weather forecast"},
        {"id": "fetch_fetch", "server": "fetch", "name": "fetch",
         "description": "Fetch a URL as markdown"},
    ]

    def test_namespace_ranks_right_server_first(self):
        ranked, loaded = mcpatlas.namespace_rank(
            "search github repositories", self.TOOLS, top_servers=1,
            k=10)
        self.assertEqual(ranked[0], "github_search_repositories")
        self.assertEqual(set(loaded), {"github_search_repositories",
                                       "github_get_repository"})

    def test_namespace_text_mechanical(self):
        text = mcpatlas.namespace_text("github", self.TOOLS[:2])
        self.assertIn("github", text)
        self.assertIn("search repositories", text)

    def test_index_text_names_only(self):
        text = mcpatlas.index_text(self.TOOLS)
        self.assertIn("github: get_repository, search_repositories",
                      text)
        self.assertNotIn("Search GitHub repositories by query", text)


class TestTokens(unittest.TestCase):
    def test_schema_tokens_positive_and_grows(self):
        small = {"name": "fetch", "description": "Fetch URL",
                 "inputSchema": {"type": "object", "properties": {}}}
        big = dict(small, description="Fetch URL " * 50)
        self.assertGreater(mcpatlas.schema_tokens(big), 0)
        self.assertGreater(mcpatlas.schema_tokens(big),
                           mcpatlas.schema_tokens(small))


if __name__ == "__main__":
    unittest.main()
