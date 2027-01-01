# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Measure your token saving on the bundled 98-tool catalogue.

Flat loading puts every schema in context every turn. Routing
loads only the shortlist. Run: python3 examples/token_savings.py
Swap in your own MCP tools/list via Catalogue.from_mcp/from_json
and your own queries to measure your catalogue the same way.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from toolshortlist import Catalogue, Router  # noqa: E402

QUERIES = [
    "list open pull requests in a repository",
    "create a new issue with a title and body",
    "search code for a function definition",
    "get the contents of a file from a branch",
]


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[1]
    catalogue = Catalogue.from_json(
        root / "data" / "github_mcp_catalogue.json")
    router = Router(catalogue)
    flat = sum(tool.schema_tokens for tool in catalogue.tools)
    print(f"catalogue: {len(catalogue.tools)} tools, "
          f"flat ~{flat:,} schema tokens/turn")
    total = 0
    for query in QUERIES:
        result = router.route(query, token_budget=1_500, top_k=20)
        total += result.estimated_tokens
        saving = 100 * (1 - result.estimated_tokens / flat)
        print(f"{result.estimated_tokens:>6,} tokens "
              f"({saving:.1f}% saved, {len(result)} tools, "
              f"{result.trace.latency_ms:.2f} ms)  {query}")
    mean = total / len(QUERIES)
    print(f"mean shortlist ~{mean:,.0f} tokens vs flat {flat:,} "
          f"= {100 * (1 - mean / flat):.1f}% fewer schema tokens")
    print("Caveat: saving is only real if the needed tool is in "
          "the shortlist; use expand()/request_more_tools() "
          "mid-task and measure recall on your own queries.")


if __name__ == "__main__":
    main()
