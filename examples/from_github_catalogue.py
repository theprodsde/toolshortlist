# Copyright 2026 Karan Gehlod / TheProdSDE
# SPDX-License-Identifier: Apache-2.0
"""Route over the repo's real 98-tool GitHub MCP catalogue.

Offline; uses data/github_mcp_catalogue.json (schemas reconstructed
from the GitHub MCP server README, token counts estimated).

    python3 examples/from_github_catalogue.py
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from toolshortlist import Catalogue, Router  # noqa: E402


def main():
    catalogue = Catalogue.from_json(
        ROOT / "data" / "github_mcp_catalogue.json")
    router = Router(catalogue)
    print(f"catalogue: {len(catalogue)} tools, "
          f"flat ~{catalogue.flat_tokens:,} schema tokens")

    result = router.route(
        "list open pull requests in a repository",
        top_k=5, token_budget=1_500)
    print(f"shortlist: ~{result.estimated_tokens:,} tokens, "
          f"{result.trace.latency_ms:.2f} ms")
    for scored in result.tools:
        print(f"  {scored.rank}. {scored.tool.id} "
              f"score={scored.score:.3f} "
              f"~{scored.tool.schema_tokens} tokens")


if __name__ == "__main__":
    main()
